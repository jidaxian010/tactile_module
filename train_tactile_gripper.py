import argparse
import json
import logging
import math
import os
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Optional, Tuple, Set, Union, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from .model import MultimodalForceTransformer, MultimodalTransformerConfig
    # from .data_utils import compute_gripper_deltas  # Not needed - data already filtered offline
except ImportError:
    from model import MultimodalForceTransformer, MultimodalTransformerConfig
    # from data_utils import compute_gripper_deltas  # Not needed - data already filtered offline

try:
    from my_dataset import ForceDataset  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    ForceDataset = None

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


class DummyForceDataset(Dataset):
    """
    Synthetic dataset that mimics the real data interface.

    Each item returns:
        image_left: (3, image_size, image_size) float tensor
        image_right: (3, image_size, image_size) float tensor
        tactile: (tactile_len, 6) float tensor
        delta: scalar tensor representing the gripper delta
    """

    def __init__(
        self,
        split: str,
        length: int = 128,
        image_size: int = 224,
        tactile_len: int = 500,
        seed: int = 0,
    ):
        self.split = split
        self.length = length
        self.image_size = image_size
        self.tactile_len = tactile_len
        self.seed = seed

    def __len__(self) -> int:
        return self.length

    def _make_generator(self, idx: int) -> torch.Generator:
        gen = torch.Generator()
        base = 17 if self.split == "train" else 79
        gen.manual_seed(self.seed + base * (idx + 1))
        return gen

    def __getitem__(self, idx: int):
        gen = self._make_generator(idx)
        image_left = torch.randn(3, self.image_size, self.image_size, generator=gen)
        # Generate slightly different image_right for realism
        gen_right = self._make_generator(idx + 1000)  # Different seed for right image
        image_right = torch.randn(3, self.image_size, self.image_size, generator=gen_right)
        tactile = torch.randn(self.tactile_len, 6, generator=gen)

        # Simple synthetic target correlated with both modalities
        delta = 5.0 * image_left.mean() + 2.0 * tactile.mean()
        delta = delta.clamp(min=0.0)

        return image_left.float(), image_right.float(), tactile.float(), delta.float()


class RobomimicForceDataset(Dataset):
    """Dataset wrapper for Robomimic-format HDF5 files that targets gripper deltas."""

    LOGGED_DATASETS = set()  # type: Set[str]

    def __init__(
        self,
        hdf5_path: Union[str, Path],
        image_key: str,
        image_key_right: Optional[str],
        tactile_key: str,
        gripper_key: str,
        tactile_length: int,
        tactile_channels: int,
        tactile_pad_value: float = 0.0,
        tactile_window: Optional[int] = None,
        image_size: Optional[int] = None,
        normalize_images: bool = True,
        action_chunk_size: int = 10,  # Number of future steps to predict
        split: Optional[str] = None,  # "train" or "val" to filter by mask
        normalize_gripper: bool = False,  # Whether to normalize gripper deltas
        gripper_mean: Optional[float] = None,  # Mean for z-score normalization
        gripper_std: Optional[float] = None,  # Std for z-score normalization
        gripper_min: Optional[float] = None,  # Min for min-max normalization
        gripper_max: Optional[float] = None,  # Max for min-max normalization
        gripper_norm_type: str = "zscore",  # "zscore", "minmax", or "symmetric"
        # idle_epsilon: Optional[float] = None,  # Not needed - data already filtered offline
    ):
        self.hdf5_path = Path(hdf5_path).expanduser()
        if not self.hdf5_path.exists():
            raise FileNotFoundError(f"Robomimic dataset '{self.hdf5_path}' does not exist.")

        try:
            import h5py  # type: ignore
        except ImportError as exc:  # pragma: no cover - dependency provided via requirements
            raise RuntimeError(
                "h5py is required to read Robomimic datasets. Install it via `pip install h5py`."
            ) from exc

        self.image_key = image_key
        # If image_key_right is not provided, use image_key as fallback (for backward compatibility)
        self.image_key_right = image_key_right if image_key_right is not None else image_key
        self.tactile_key = tactile_key
        self.gripper_key = gripper_key
        self.image_size = image_size
        self.normalize_images = normalize_images
        self.tactile_channels = int(tactile_channels)
        self.tactile_length = int(tactile_length)
        self.tactile_pad_value = float(tactile_pad_value)
        self.tactile_window = int(tactile_window) if tactile_window is not None else self.tactile_length
        self.action_chunk_size = int(action_chunk_size)
        self.split = split  # "train" or "val" to filter by mask
        self.normalize_gripper = bool(normalize_gripper)
        self.gripper_mean = float(gripper_mean) if gripper_mean is not None else None
        self.gripper_std = float(gripper_std) if gripper_std is not None else None
        self.gripper_min = float(gripper_min) if gripper_min is not None else None
        self.gripper_max = float(gripper_max) if gripper_max is not None else None
        self.gripper_norm_type = str(gripper_norm_type).lower()
        # self.idle_epsilon = float(idle_epsilon) if idle_epsilon not in (None, "", False) else None
        
        # Validate normalization parameters
        if self.normalize_gripper:
            if self.gripper_norm_type == "zscore":
                if self.gripper_mean is None or self.gripper_std is None:
                    raise ValueError("gripper_mean and gripper_std must be provided for z-score normalization")
                if self.gripper_std <= 0:
                    raise ValueError("gripper_std must be positive")
            elif self.gripper_norm_type == "minmax":
                if self.gripper_min is None or self.gripper_max is None:
                    raise ValueError("gripper_min and gripper_max must be provided for min-max normalization")
                if self.gripper_max <= self.gripper_min:
                    raise ValueError("gripper_max must be greater than gripper_min")
            elif self.gripper_norm_type == "symmetric":
                if self.gripper_max is None:
                    raise ValueError("gripper_max (abs_max) must be provided for symmetric normalization")
                if self.gripper_max <= 0:
                    raise ValueError("gripper_max (abs_max) must be positive")
            else:
                raise ValueError(f"Unknown normalization type: {self.gripper_norm_type}. Use 'zscore', 'minmax', or 'symmetric'")

        self._indices: List[Tuple[str, int]] = []
        # self.filtered_idle = 0  # Not needed - data already filtered offline
        # self.total_candidates = 0
        with h5py.File(self.hdf5_path, 'r') as handle:
            data_group = handle['data']
            demo_keys = sorted(data_group.keys(), key=lambda x: int(x.split("_")[1]))
            
            # Get mask if available and split is specified
            demo_mask = None
            if self.split is not None and 'mask' in handle:
                mask_grp = handle['mask']
                if self.split == "train":
                    demo_mask = np.array(mask_grp['train'])
                elif self.split == "val":
                    demo_mask = np.array(mask_grp['valid'])
            
            for i, episode_key in enumerate(demo_keys):
                # Filter by mask if available
                if demo_mask is not None and i < len(demo_mask):
                    if not demo_mask[i]:
                        continue  # Skip this demo if not in the requested split
                
                trajectory = data_group[episode_key]
                gripper_dataset = np.array(self._resolve_dataset(trajectory, self.gripper_key))
                if gripper_dataset.shape[0] < 2:
                    continue
                horizon = gripper_dataset.shape[0] - 1
                # active_mask = None
                # if self.idle_epsilon is not None:
                #     _, active_mask = compute_gripper_deltas(gripper_dataset, epsilon=self.idle_epsilon)
                #     if active_mask.size == 0:
                #         continue
                for timestep in range(horizon):
                    # self.total_candidates += 1
                    # if active_mask is not None and not active_mask[timestep]:
                    #     self.filtered_idle += 1
                    #     continue
                    self._indices.append((episode_key, timestep))

        if not self._indices:
            raise ValueError(f"No samples found in Robomimic dataset '{self.hdf5_path}'.")
        key_signature = f"{self.hdf5_path}:{self.image_key}:{self.image_key_right}:{self.tactile_key}:{self.gripper_key}"
        if key_signature not in self.LOGGED_DATASETS:
            episode_key, timestep = self._indices[0]
            with h5py.File(self.hdf5_path, 'r') as handle:
                trajectory = handle['data'][episode_key]
                image_shape = np.array(self._resolve_dataset(trajectory, self.image_key)[timestep]).shape
                image_right_shape = np.array(self._resolve_dataset(trajectory, self.image_key_right)[timestep]).shape
                tactile_shape = np.array(self._resolve_dataset(trajectory, self.tactile_key)).shape
                gripper_shape = np.array(self._resolve_dataset(trajectory, self.gripper_key)).shape
            # extra = ""
            args = [
                self.image_key,
                image_shape,
                self.image_key_right,
                image_right_shape,
                self.tactile_key,
                tactile_shape,
                self.gripper_key,
                gripper_shape,
                len(self._indices),
            ]
            # if self.idle_epsilon is not None:
            #     extra = ", filtered_idle=%d"
            #     args.append(self.filtered_idle)
            logger.info(
                "[RobomimicForceDataset] image_key_left='%s' shape=%s, image_key_right='%s' shape=%s, tactile_key='%s' shape=%s, gripper_key='%s' shape=%s, kept=%d",
                *args,
            )
            self.LOGGED_DATASETS.add(key_signature)

    @staticmethod
    def _resolve_dataset(group, key_path: str):
        node = group
        for key in key_path.split('/'):
            if not key:
                continue
            node = node[key]
        return node

    def _load_image(self, trajectory, timestep: int, image_key: Optional[str] = None) -> torch.Tensor:
        image_key_actual = image_key if image_key is not None else self.image_key
        image_np = np.array(self._resolve_dataset(trajectory, image_key_actual)[timestep])
        if image_np.ndim != 3:
            raise ValueError(f"Expected image tensor with 3 dimensions, got shape {image_np.shape}.")

        if image_np.shape[0] == 3:
            image = torch.from_numpy(image_np).float()
        else:
            image = torch.from_numpy(np.transpose(image_np, (2, 0, 1))).float()

        if self.normalize_images and image.max() > 1.5:
            image = image / 255.0

        if self.image_size is not None and (
            image.shape[1] != self.image_size or image.shape[2] != self.image_size
        ):
            image = F.interpolate(
                image.unsqueeze(0),
                size=(self.image_size, self.image_size),
                mode='bilinear',
                align_corners=False,
            ).squeeze(0)

        return image.contiguous()

    def _load_tactile(self, trajectory, timestep: int) -> torch.Tensor:
        tactile_dataset = self._resolve_dataset(trajectory, self.tactile_key)
        tactile_dataset = np.array(tactile_dataset)

        if tactile_dataset.ndim == 3:
            tactile_slice = tactile_dataset[timestep]
        else:
            window = min(self.tactile_window, tactile_dataset.shape[0])
            start = max(0, timestep + 1 - window)
            tactile_slice = tactile_dataset[start : timestep + 1]

        if tactile_slice.ndim != 2:
            raise ValueError(
                f"Expected tactile slice with shape (time, channels); received shape {tactile_slice.shape}."
            )

        tactile_tensor = torch.from_numpy(tactile_slice).float()
        if tactile_tensor.size(-1) != self.tactile_channels:
            if tactile_tensor.size(0) == self.tactile_channels:
                tactile_tensor = tactile_tensor.transpose(0, 1)
            else:
                raise ValueError(
                    f"Tactile channels mismatch: expected {self.tactile_channels}, got {tactile_tensor.size(-1)}."
                )

        if tactile_tensor.size(0) < self.tactile_length:
            pad = torch.full(
                (self.tactile_length - tactile_tensor.size(0), self.tactile_channels),
                self.tactile_pad_value,
                dtype=torch.float32,
            )
            tactile_tensor = torch.cat([pad, tactile_tensor], dim=0)
        elif tactile_tensor.size(0) > self.tactile_length:
            tactile_tensor = tactile_tensor[-self.tactile_length :]

        return tactile_tensor.contiguous()

    def _load_gripper_delta(self, trajectory, timestep: int) -> torch.Tensor:
        """
        Load action chunk (future gripper deltas) for the given timestep.
        Returns shape (action_chunk_size,) with future deltas.
        """
        gripper_dataset = np.array(self._resolve_dataset(trajectory, self.gripper_key))
        
        # Get future deltas starting from current timestep
        remaining_steps = gripper_dataset.shape[0] - timestep
        if remaining_steps <= 0:
            # No future data, return zeros
            return torch.zeros(self.action_chunk_size, dtype=torch.float32)
        
        # Extract future deltas (up to action_chunk_size steps)
        future_deltas = gripper_dataset[timestep:timestep + self.action_chunk_size]
        
        # Reshape to (action_chunk_size,) - handle both (T, 1) and (T,) shapes
        if future_deltas.ndim == 2:
            future_deltas = future_deltas[:, -1]  # Take last column if (T, 1)
        elif future_deltas.ndim == 1:
            pass  # Already 1D
        else:
            raise ValueError(f"Unexpected gripper delta shape: {future_deltas.shape}")
        
        # Pad with zeros if we don't have enough future steps
        if len(future_deltas) < self.action_chunk_size:
            padding = np.zeros(self.action_chunk_size - len(future_deltas), dtype=future_deltas.dtype)
            future_deltas = np.concatenate([future_deltas, padding])
        
        # Take only action_chunk_size steps
        future_deltas = future_deltas[:self.action_chunk_size]
        
        # Apply normalization if enabled
        if self.normalize_gripper:
            if self.gripper_norm_type == "zscore":
                future_deltas = (future_deltas - self.gripper_mean) / self.gripper_std
            elif self.gripper_norm_type == "minmax":
                # Normalize to [-1, 1]
                future_deltas = 2 * (future_deltas - self.gripper_min) / (self.gripper_max - self.gripper_min) - 1
            elif self.gripper_norm_type == "symmetric":
                future_deltas = future_deltas / self.gripper_max
        
        return torch.from_numpy(future_deltas).float()

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns (image_left, image_right, tactile, delta) to match model.py forward signature:
        model(images_left, images_right, tactile)
        """
        try:
            import h5py  # type: ignore
        except ImportError as exc:  # pragma: no cover - should already be installed
            raise RuntimeError(
                "h5py is required to read Robomimic datasets. Install it via `pip install h5py`."
            ) from exc

        episode_key, timestep = self._indices[index]
        with h5py.File(self.hdf5_path, 'r') as handle:
            trajectory = handle['data'][episode_key]
            image_left = self._load_image(trajectory, timestep, self.image_key)
            image_right = self._load_image(trajectory, timestep, self.image_key_right)
            tactile = self._load_tactile(trajectory, timestep)
            delta = self._load_gripper_delta(trajectory, timestep)
        return image_left, image_right, tactile, delta

    def __len__(self) -> int:
        return len(self._indices)


class RegressionMetricAccumulator:
    """Running accumulator for scalar regression metrics."""

    def __init__(self) -> None:
        self.count = 0
        self.abs_error = 0.0
        self.sq_error = 0.0
        self.sum_pred = 0.0
        self.sum_target = 0.0
        self.sum_pred_sq = 0.0
        self.sum_target_sq = 0.0
        self.sum_prod = 0.0

    # what prediction and target,. what torch.Tensor do? 
    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        pred_flat = prediction.detach().reshape(-1) # what does detach and reshape do? 
        target_flat = target.detach().reshape(-1)
        diff = pred_flat - target_flat

        self.count += target_flat.numel()
        self.abs_error += diff.abs().sum().item()
        self.sq_error += diff.pow(2).sum().item()
        self.sum_pred += pred_flat.sum().item()
        self.sum_target += target_flat.sum().item()
        self.sum_pred_sq += pred_flat.pow(2).sum().item()
        self.sum_target_sq += target_flat.pow(2).sum().item()
        self.sum_prod += (pred_flat * target_flat).sum().item()

    def results(self) -> Dict[str, float]:
        if self.count == 0:
            return {
                "count": 0.0,
                "mse": 0.0,
                "mae": 0.0,
                "rmse": 0.0,
                "r2": 0.0,
                "pearson": 0.0,
            }

        mse = self.sq_error / self.count
        mae = self.abs_error / self.count
        rmse = math.sqrt(mse)

        pred_mean = self.sum_pred / self.count
        target_mean = self.sum_target / self.count
        pred_var = max(self.sum_pred_sq / self.count - pred_mean ** 2, 0.0)
        target_var = max(self.sum_target_sq / self.count - target_mean ** 2, 0.0)
        ss_tot = self.sum_target_sq - self.count * (target_mean ** 2)
        r2 = 0.0 if ss_tot <= 1e-12 else 1.0 - self.sq_error / ss_tot

        covariance = self.sum_prod / self.count - pred_mean * target_mean
        denom = math.sqrt(max(pred_var * target_var, 0.0))
        pearson = covariance / denom if denom > 1e-12 else 0.0
        pearson = max(min(pearson, 1.0), -1.0)

        return {
            "count": float(self.count),
            "mse": mse,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "pearson": pearson,
        }


def _grad_norm(parameters, norm_type: float = 2.0) -> float:
    """Compute gradient norm without modifying gradients."""
    valid_params = [p for p in parameters if p.grad is not None]
    if not valid_params:
        return 0.0

    if math.isinf(norm_type):
        return max(p.grad.detach().abs().max().item() for p in valid_params)

    total = 0.0
    for param in valid_params:
        param_norm = param.grad.detach().data.norm(norm_type)
        total += param_norm.item() ** norm_type
    return total ** (1.0 / norm_type)


def _ensure_tmpdir() -> Optional[Path]:
    candidates = []
    env_tmp = os.environ.get("TMPDIR")
    if env_tmp:
        candidates.append(Path(env_tmp))

    module_tmp = Path(__file__).resolve().parent / ".tmp"
    home_tmp = Path.home() / ".tmp"
    candidates.extend(
        [
            module_tmp,
            home_tmp,
            Path("/tmp"),
            Path("/var/tmp"),
            Path("/usr/tmp"),
        ]
    )

    for path in candidates:
        try:
            if path.exists():
                if path.is_dir() and os.access(str(path), os.W_OK):
                    os.environ["TMPDIR"] = str(path)
                    return path
                continue
            path.mkdir(parents=True, exist_ok=True)
            if os.access(str(path), os.W_OK):
                os.environ["TMPDIR"] = str(path)
                return path
        except (OSError, PermissionError):
            continue
    return None


def _initialize_wandb(config) -> Optional[Any]:
    if not config.get("use_wandb", True):
        return None

    _ensure_tmpdir()
    wandb_mode = config.get("wandb_mode")
    if wandb_mode:
        os.environ["WANDB_MODE"] = wandb_mode
    else:
        os.environ.setdefault("WANDB_MODE", "offline")

    try:
        import wandb  # type: ignore
    except Exception as exc:  # pragma: no cover - wandb optional
        print(f"wandb unavailable ({exc}); continuing without logging.")
        return None

    try:
        project_name = config.get("wandb_project")
        experiment_name = config.get("wandb_experiment") or config.get("run_name")
        if project_name is None:
            raise KeyError("Missing 'wandb_project' in configuration.")
        wandb.init(project=project_name, config=config, name=experiment_name)
    except Exception as exc:  # pragma: no cover - wandb optional
        print(f"Failed to initialize wandb ({exc}); continuing without logging.")
        return None
    return wandb


def load_config(path: Optional[str] = None) -> dict:
    """
    Load configuration from a YAML file.

    Args:
        path: Optional path supplied by the caller. When absent, defaults to configs/default.yaml.
    """
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - dependency expected via requirements
        raise RuntimeError(
            "PyYAML is required to load configuration files. Install it via `pip install pyyaml`."
        ) from exc

    default_path = Path(__file__).resolve().parent / "configs" / "default.yaml"
    config_path = Path(path).expanduser() if path else default_path

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file '{config_path}' not found.")

    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    if not isinstance(data, dict):
        raise TypeError(f"Configuration file '{config_path}' must define a top-level mapping.")

    float_keys = {"lr", "weight_decay", "dropout", "grad_clip_norm"}
    for key in float_keys:
        if key in data:
            try:
                data[key] = float(data[key])
            except (TypeError, ValueError):
                raise ValueError(f"Configuration value for '{key}' must be numeric, got {data[key]!r}.") from None

    return data


def _build_model_config(config_dict: dict) -> MultimodalTransformerConfig:
    """
    Extract ``MultimodalTransformerConfig`` overrides from the training config.

    Users can specify a ``model`` section in the YAML file with any subset of the
    dataclass fields (e.g. ``image_encoder_type``, ``dinov3_model_name``).
    """

    model_section = config_dict.get("model")
    if model_section is None:
        return MultimodalTransformerConfig()
    if not isinstance(model_section, dict):
        raise TypeError(
            f"'model' configuration must be a mapping of field names to values, got {type(model_section)!r}."
        )

    model_kwargs = {}
    for field in fields(MultimodalTransformerConfig):
        if field.name not in model_section:
            continue
        value = model_section[field.name]
        if value is None:
            continue
        model_kwargs[field.name] = value
    return MultimodalTransformerConfig(**model_kwargs)


def train(config):
    wandb_module = _initialize_wandb(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_config = _build_model_config(config)
    model = MultimodalForceTransformer(model_config).to(device)
    if wandb_module is not None:
        wandb_module.watch(model, log_freq=100, log="all")

    grad_clip_norm = None
    grad_clip_value = config.get("grad_clip_norm")
    if grad_clip_value not in (None, "", 0):
        try:
            grad_clip_norm = float(grad_clip_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"grad_clip_norm must be numeric, got {grad_clip_value!r}") from exc
        if grad_clip_norm <= 0:
            grad_clip_norm = None

    grad_norm_type_value = config.get("grad_norm_type", 2.0)
    try:
        grad_norm_type = float(grad_norm_type_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"grad_norm_type must be numeric, got {grad_norm_type_value!r}") from exc

    dataset_type = config.get("dataset_type", "dummy").lower()
    logged_messages: set[str] = set()

    def log_once(identifier: str, message: str) -> None:
        if identifier not in logged_messages:
            print(message)
            logged_messages.add(identifier)

    def describe_dataset(split: str, dataset: Dataset) -> None:
        try:
            length = len(dataset)
        except Exception:  # pragma: no cover - logging helper should never fail
            length = "unknown"

        if isinstance(dataset, RobomimicForceDataset):
            logger.info(
                "[train] %s split source: Robomimic hdf5=%s (samples=%s)",
                split,
                dataset.hdf5_path,
                length,
            )
        elif isinstance(dataset, DummyForceDataset):
            logger.info("[train] %s split source: DummyForceDataset (samples=%s)", split, length)
        else:
            logger.info(
                "[train] %s split source: %s (samples=%s)",
                split,
                dataset.__class__.__name__,
                length,
            )

    def build_dataset(split: str):
        if dataset_type == "robomimic":
            dataset_cfg = config.get("robomimic", {})
            path_key = "train_path" if split == "train" else "val_path"
            hdf5_path = dataset_cfg.get(path_key)
            if not hdf5_path:
                raise ValueError(f"Missing robomimic.{path_key} path in configuration.")

            image_key = dataset_cfg.get("image_key")
            image_key_right = dataset_cfg.get("image_key_right")  # Optional, falls back to image_key if not provided
            tactile_key = dataset_cfg.get("tactile_key")
            gripper_key = dataset_cfg.get("gripper_key")
            if not image_key or not tactile_key or not gripper_key:
                raise ValueError(
                    "Robomimic configuration must provide 'image_key', 'tactile_key', and 'gripper_key'."
                )

            image_size_value = dataset_cfg.get("image_size", config.get("dummy_image_size"))
            try:
                image_size = int(image_size_value) if image_size_value not in (None, "", 0) else None
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid robomimic.image_size value: {image_size_value!r}") from exc

            tactile_length_value = dataset_cfg.get("tactile_length", config.get("dummy_tactile_length"))
            try:
                tactile_length = int(tactile_length_value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid robomimic.tactile_length value: {tactile_length_value!r}") from exc

            tactile_window_value = dataset_cfg.get("tactile_window")
            if tactile_window_value in (None, "", 0):
                tactile_window = None
            else:
                try:
                    tactile_window = int(tactile_window_value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid robomimic.tactile_window value: {tactile_window_value!r}") from exc

            tactile_pad_value_value = dataset_cfg.get("tactile_pad_value", 0.0)
            try:
                tactile_pad_value = float(tactile_pad_value_value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid robomimic.tactile_pad_value value: {tactile_pad_value_value!r}") from exc

            tactile_channels_value = dataset_cfg.get("tactile_channels", 6)
            try:
                tactile_channels = int(tactile_channels_value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid robomimic.tactile_channels value: {tactile_channels_value!r}") from exc
            normalize_images = bool(dataset_cfg.get("normalize_images", True))

            # Get action_chunk_size from model config or dataset config
            model_cfg = config.get("model", {})
            action_chunk_size = dataset_cfg.get("action_chunk_size") or model_cfg.get("action_chunk_size", 10)
            try:
                action_chunk_size = int(action_chunk_size)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid action_chunk_size value: {action_chunk_size!r}") from exc

            # Gripper normalization parameters
            normalize_gripper = bool(dataset_cfg.get("normalize_gripper", False))
            gripper_norm_cfg = dataset_cfg.get("gripper_normalization", {})
            gripper_norm_type = gripper_norm_cfg.get("type", "zscore")
            
            # Check if stats should be loaded from a JSON file
            stats_file = gripper_norm_cfg.get("stats_file")
            if stats_file:
                stats_path = Path(stats_file).expanduser()
                if not stats_path.is_absolute():
                    # If relative path, resolve relative to script directory
                    script_dir = Path(__file__).resolve().parent
                    stats_path = (script_dir / stats_path).resolve()
                
                if not stats_path.exists():
                    raise FileNotFoundError(f"Normalization stats file not found: {stats_path}")
                
                with stats_path.open("r", encoding="utf-8") as f:
                    stats_data = json.load(f)
                
                # Load values from JSON based on normalization type
                if gripper_norm_type == "zscore":
                    gripper_mean = stats_data.get("mean")
                    gripper_std = stats_data.get("std")
                    gripper_min = None
                    gripper_max = None
                elif gripper_norm_type == "minmax":
                    gripper_mean = None
                    gripper_std = None
                    gripper_min = stats_data.get("min")
                    gripper_max = stats_data.get("max")
                elif gripper_norm_type == "symmetric":
                    gripper_mean = None
                    gripper_std = None
                    gripper_min = None
                    gripper_max = stats_data.get("abs_max")
                else:
                    raise ValueError(f"Unknown normalization type: {gripper_norm_type}")
            else:
                # Load from config directly (backward compatibility)
                gripper_mean = gripper_norm_cfg.get("mean")
                gripper_std = gripper_norm_cfg.get("std")
                gripper_min = gripper_norm_cfg.get("min")
                gripper_max = gripper_norm_cfg.get("max")
                
                # If using symmetric normalization, use abs_max as max
                if gripper_norm_type == "symmetric" and "abs_max" in gripper_norm_cfg:
                    gripper_max = gripper_norm_cfg.get("abs_max")

            # idle_epsilon_value = dataset_cfg.get("idle_epsilon", 0.0)
            # try:
            #     idle_epsilon = float(idle_epsilon_value)
            # except (TypeError, ValueError) as exc:
            #     raise ValueError(f"Invalid robomimic.idle_epsilon value: {idle_epsilon_value!r}") from exc

            dataset = RobomimicForceDataset(
                hdf5_path=hdf5_path,
                image_key=image_key,
                image_key_right=image_key_right,
                tactile_key=tactile_key,
                gripper_key=gripper_key,
                tactile_length=tactile_length,
                tactile_channels=tactile_channels,
                tactile_pad_value=tactile_pad_value,
                tactile_window=tactile_window,
                image_size=image_size,
                normalize_images=normalize_images,
                action_chunk_size=action_chunk_size,
                split=split,  # Pass split to filter by mask
                normalize_gripper=normalize_gripper,
                gripper_mean=gripper_mean,
                gripper_std=gripper_std,
                gripper_min=gripper_min,
                gripper_max=gripper_max,
                gripper_norm_type=gripper_norm_type,
                # idle_epsilon=idle_epsilon,  # Not needed - data already filtered offline
            )
            log_once(
                f"robomimic-{split}",
                (
                    f"[train] Using Robomimic dataset ({split}) from {dataset.hdf5_path} "
                    f"(image_left='{dataset.image_key}', image_right='{dataset.image_key_right}', "
                    f"tactile='{dataset.tactile_key}', gripper='{dataset.gripper_key}')"
                ),
            )
            return dataset

        use_dummy = (
            config.get("use_dummy_data", False)
            or ForceDataset is None
            or dataset_type == "dummy"
        )
        if not use_dummy:
            if ForceDataset is None:
                raise RuntimeError("ForceDataset is unavailable. Enable 'use_dummy_data' or provide an implementation.")
            dataset = ForceDataset(split=split)
            log_once(f"external-{split}", "[train] Using user-provided ForceDataset implementation.")
            return dataset

        length = config["dummy_train_size"] if split == "train" else config["dummy_val_size"]
        dataset = DummyForceDataset(
            split=split,
            length=length,
            image_size=config["dummy_image_size"],
            tactile_len=config["dummy_tactile_length"],
            seed=config.get("dummy_seed", 0),
        )
        log_once(
            f"dummy-{split}",
            (
                f"[train] Using dummy dataset ({split}) with length={length}, "
                f"image_size={config['dummy_image_size']}, tactile_len={config['dummy_tactile_length']}."
            ),
        )
        return dataset

    log_once(
        "model-config",
        "[train] Model config: "
        + ", ".join(f"{key}={value}" for key, value in asdict(model_config).items()),
    )
    log_once(
        "image-encoder",
        f"[train] Using image encoder {model.image_encoder.__class__.__name__} "
        f"({model_config.image_encoder_type}, source={getattr(model_config, 'dinov3_model_name', 'n/a')})",
    )

    train_dataset = build_dataset("train")
    val_dataset = build_dataset("val")
    describe_dataset("train", train_dataset)
    describe_dataset("val", val_dataset)
    
    # Warn if train and val datasets are the same file (potential data leakage)
    if isinstance(train_dataset, RobomimicForceDataset) and isinstance(val_dataset, RobomimicForceDataset):
        if train_dataset.hdf5_path == val_dataset.hdf5_path:
            print("\n" + "="*70)
            print("⚠️  WARNING: Train and validation datasets use the SAME file!")
            print(f"   File: {train_dataset.hdf5_path}")
            print("   This may cause overfitting if the train/val split is not properly configured.")
            print("   Ensure the dataset has proper train/val masks or use separate files.")
            print("="*70 + "\n")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
    )

    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    
    # Learning rate scheduling with warmup
    warmup_epochs = config.get("warmup_epochs", 0)
    if warmup_epochs > 0:
        # Use warmup + cosine annealing
        from torch.optim.lr_scheduler import LambdaLR
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs
            else:
                # Cosine annealing after warmup
                progress = (epoch - warmup_epochs) / (config["epochs"] - warmup_epochs)
                return 0.5 * (1 + math.cos(math.pi * progress))
        scheduler = LambdaLR(optimizer, lr_lambda)
        log_once("scheduler", f"[train] Using warmup scheduler: {warmup_epochs} warmup epochs")
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    
    checkpoint_path = Path(config["checkpoint_path"]).expanduser()
    best_checkpoint_path = checkpoint_path.parent / f"{checkpoint_path.stem}_best.pt"
    can_save_checkpoint = True
    try:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    except (OSError, PermissionError) as exc:
        print(f"Unable to create checkpoint directory '{checkpoint_path.parent}': {exc}. Skipping checkpoint save.")
        can_save_checkpoint = False

    # Early stopping configuration
    early_stop_patience = config.get("early_stop_patience", None)
    early_stop_min_delta = config.get("early_stop_min_delta", 0.0)
    early_stop_metric = config.get("early_stop_metric", "val_rmse")  # Options: val_rmse, val_loss, val_r2
    early_stop_mode = config.get("early_stop_mode", "min")  # "min" for loss/rmse, "max" for r2
    
    best_val_metric = float("inf") if early_stop_mode == "min" else float("-inf")
    epochs_without_improvement = 0
    
    if early_stop_patience is not None:
        log_once("early_stop", f"[train] Early stopping enabled: patience={early_stop_patience}, metric={early_stop_metric}, mode={early_stop_mode}")

    for epoch in range(config["epochs"]):
        model.train()
        train_metrics = RegressionMetricAccumulator()
        grad_norm_sum = 0.0
        grad_norm_max = 0.0
        grad_norm_count = 0
        grad_clip_events = 0

        for images_left, images_right, tactile, target in train_loader:
            images_left = images_left.to(device)
            images_right = images_right.to(device)
            tactile = tactile.to(device)
            target = target.to(device).float()  # Shape: (batch, action_chunk_size)
            optimizer.zero_grad()
            # model.py expects: forward(images_left, images_right, tactile)
            # Returns: (batch, action_chunk_size)
            pred = model(images_left, images_right, tactile)
            # Ensure shapes match: pred and target should both be (batch, action_chunk_size)
            loss = criterion(pred, target)
            loss.backward()

            grad_norm_count += 1
            if grad_clip_norm is not None:
                total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                grad_norm_value = float(total_norm)
                if grad_norm_value > grad_clip_norm:
                    grad_clip_events += 1
            else:
                grad_norm_value = _grad_norm(model.parameters(), norm_type=grad_norm_type)

            grad_norm_sum += grad_norm_value
            grad_norm_max = max(grad_norm_max, grad_norm_value)

            optimizer.step()
            train_metrics.update(pred.detach(), target.detach())

        train_results = train_metrics.results()
        val_results = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        grad_norm_mean = grad_norm_sum / grad_norm_count if grad_norm_count else 0.0
        grad_clip_rate = grad_clip_events / grad_norm_count if grad_norm_count else 0.0

        # Determine current validation metric for early stopping
        if early_stop_metric == "val_rmse":
            current_val_metric = val_results["rmse"]
        elif early_stop_metric == "val_loss":
            current_val_metric = val_results["mse"]
        elif early_stop_metric == "val_r2":
            current_val_metric = val_results["r2"]
        else:
            current_val_metric = val_results["rmse"]  # Default to RMSE
        
        # Check for improvement
        is_best = False
        if early_stop_mode == "min":
            is_improved = current_val_metric < (best_val_metric - early_stop_min_delta)
        else:  # max mode (for r2)
            is_improved = current_val_metric > (best_val_metric + early_stop_min_delta)
        
        if is_improved:
            best_val_metric = current_val_metric
            epochs_without_improvement = 0
            is_best = True
        else:
            epochs_without_improvement += 1
        
        # Save best model checkpoint
        if is_best and can_save_checkpoint:
            try:
                torch.save(model.state_dict(), best_checkpoint_path)
                if wandb_module is not None:
                    wandb_module.save(str(best_checkpoint_path))
                log_once("best_checkpoint", f"[train] Saved best model checkpoint (metric={early_stop_metric}: {best_val_metric:.6f})")
            except (OSError, RuntimeError) as exc:
                print(f"Failed to save best checkpoint: {exc}")

        if wandb_module is not None:
            log_payload = {
                "epoch": epoch,
                "train/loss": train_results["mse"],
                "train/mae": train_results["mae"],
                "train/rmse": train_results["rmse"],
                "train/r2": train_results["r2"],
                "train/pearson": train_results["pearson"],
                "val/loss": val_results["mse"],
                "val/mae": val_results["mae"],
                "val/rmse": val_results["rmse"],
                "val/r2": val_results["r2"],
                "val/pearson": val_results["pearson"],
                "lr": scheduler.get_last_lr()[0],
                "train/grad_norm_mean": grad_norm_mean,
                "train/grad_norm_max": grad_norm_max,
                "train/grad_clip_rate": grad_clip_rate,
                "early_stop/epochs_without_improvement": epochs_without_improvement,
                "early_stop/best_val_metric": best_val_metric,
            }
            if grad_clip_norm is not None:
                log_payload["train/grad_clip_threshold"] = grad_clip_norm
            wandb_module.log(log_payload)

        clip_msg = ""
        if grad_clip_norm is not None and grad_norm_count:
            clip_msg = f" | clip {grad_clip_rate * 100:.1f}%"
        
        early_stop_msg = ""
        if early_stop_patience is not None:
            early_stop_msg = f" | patience: {epochs_without_improvement}/{early_stop_patience}"
            if is_best:
                early_stop_msg += " [BEST]"
        
        print(
            (
                f"Epoch {epoch:03d}: "
                f"train mse {train_results['mse']:.4f} mae {train_results['mae']:.4f} "
                f"| val mse {val_results['mse']:.4f} mae {val_results['mae']:.4f} "
                f"| grad {grad_norm_mean:.2f}{clip_msg}{early_stop_msg}"
            )
        )
        
        # Early stopping check
        if early_stop_patience is not None and epochs_without_improvement >= early_stop_patience:
            print(f"\n[EARLY STOP] Stopping training: no improvement for {early_stop_patience} epochs")
            print(f"             Best {early_stop_metric}: {best_val_metric:.6f} at epoch {epoch - early_stop_patience}")
            break

    # Save final checkpoint
    if can_save_checkpoint:
        try:
            torch.save(model.state_dict(), checkpoint_path)
            if wandb_module is not None:
                wandb_module.save(str(checkpoint_path))
            print(f"[train] Saved final checkpoint to: {checkpoint_path}")
            if best_checkpoint_path.exists():
                print(f"[train] Best checkpoint available at: {best_checkpoint_path}")
        except (OSError, RuntimeError) as exc:
            print(f"Failed to save checkpoint to '{checkpoint_path}': {exc}")
    if wandb_module is not None:
        wandb_module.finish()


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    metrics = RegressionMetricAccumulator()
    for images_left, images_right, tactile, target in loader:
        images_left = images_left.to(device)
        images_right = images_right.to(device)
        tactile = tactile.to(device)
        target = target.to(device).float()  # Shape: (batch, action_chunk_size)
        # model.py expects: forward(images_left, images_right, tactile)
        # Returns: (batch, action_chunk_size)
        pred = model(images_left, images_right, tactile)
        _ = criterion(pred, target)  # keep parity with training for potential custom losses
        metrics.update(pred.detach(), target.detach())
    return metrics.results()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the multimodal gripper-delta prediction model.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML config file (defaults to configs/default.yaml).",
    )
    args = parser.parse_args()

    configuration = load_config(args.config)
    train(configuration)
