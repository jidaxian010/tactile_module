#!/usr/bin/env python3
"""Normalize gripper delta values in a robomimic HDF5 dataset."""

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np


def normalize_dataset(
    input_hdf5_path: str,
    output_hdf5_path: str,
    gripper_key: str = "obs/delta_gripper_position",
    norm_type: str = "zscore",
    mean: float = None,
    std: float = None,
    min_val: float = None,
    max_val: float = None,
    abs_max: float = None,
    split: str = "train",
):
    """
    Normalize gripper delta values in the dataset.
    
    Args:
        input_hdf5_path: Path to input HDF5 dataset
        output_hdf5_path: Path to save normalized dataset
        gripper_key: Key path to delta_gripper_position
        norm_type: "zscore", "minmax", or "symmetric"
        mean, std: For z-score normalization
        min_val, max_val: For min-max normalization
        abs_max: For symmetric normalization
        split: Which split to use for computing stats ("train" or None for all data)
    """
    input_path = Path(input_hdf5_path).expanduser()
    output_path = Path(output_hdf5_path).expanduser()
    
    if not input_path.exists():
        print(f"❌ Error: Input dataset not found: {input_path}")
        sys.exit(1)
    
    if output_path.exists():
        response = input(f"⚠️  Output file exists: {output_path}\n   Overwrite? (y/n): ")
        if response.lower() != 'y':
            print("Cancelled.")
            sys.exit(0)
    
    print(f"📁 Input dataset: {input_path}")
    print(f"📁 Output dataset: {output_path}")
    print(f"   Normalization type: {norm_type}")
    print()
    
    def _resolve_dataset(group, key_path: str):
        """Resolve nested dataset path."""
        node = group
        for key in key_path.split("/"):
            if not key:
                continue
            node = node[key]
        return node
    
    # Step 1: Compute statistics from training split if needed
    if norm_type == "zscore" and (mean is None or std is None):
        print("📊 Computing statistics from training split...")
        all_deltas = []
        
        with h5py.File(input_path, "r") as f:
            data_grp = f["data"]
            demo_keys = sorted(data_grp.keys(), key=lambda x: int(x.split("_")[1]) if "_" in x else 0)
            
            # Get mask if available and split is specified
            demo_mask = None
            if split is not None and "mask" in f:
                mask_grp = f["mask"]
                if split == "train":
                    demo_mask = np.array(mask_grp["train"])
                elif split == "val":
                    demo_mask = np.array(mask_grp["valid"])
            
            for i, demo_name in enumerate(demo_keys):
                if demo_mask is not None and i < len(demo_mask):
                    if not demo_mask[i]:
                        continue
                
                demo_grp = data_grp[demo_name]
                try:
                    gripper_dataset = np.array(_resolve_dataset(demo_grp, gripper_key))
                    if gripper_dataset.ndim == 2:
                        gripper_dataset = gripper_dataset.squeeze()
                    all_deltas.extend(gripper_dataset.flatten())
                except (KeyError, AttributeError):
                    continue
        
        all_deltas = np.array(all_deltas)
        mean = float(np.mean(all_deltas))
        std = float(np.std(all_deltas))
        print(f"   Computed: mean={mean:.6f}, std={std:.6f}")
        print()
    
    elif norm_type == "minmax" and (min_val is None or max_val is None):
        print("📊 Computing min/max from training split...")
        all_deltas = []
        
        with h5py.File(input_path, "r") as f:
            data_grp = f["data"]
            demo_keys = sorted(data_grp.keys(), key=lambda x: int(x.split("_")[1]) if "_" in x else 0)
            
            demo_mask = None
            if split is not None and "mask" in f:
                mask_grp = f["mask"]
                if split == "train":
                    demo_mask = np.array(mask_grp["train"])
            
            for i, demo_name in enumerate(demo_keys):
                if demo_mask is not None and i < len(demo_mask):
                    if not demo_mask[i]:
                        continue
                
                demo_grp = data_grp[demo_name]
                try:
                    gripper_dataset = np.array(_resolve_dataset(demo_grp, gripper_key))
                    if gripper_dataset.ndim == 2:
                        gripper_dataset = gripper_dataset.squeeze()
                    all_deltas.extend(gripper_dataset.flatten())
                except (KeyError, AttributeError):
                    continue
        
        all_deltas = np.array(all_deltas)
        min_val = float(np.min(all_deltas))
        max_val = float(np.max(all_deltas))
        print(f"   Computed: min={min_val:.6f}, max={max_val:.6f}")
        print()
    
    elif norm_type == "symmetric" and abs_max is None:
        print("📊 Computing abs_max from training split...")
        all_deltas = []
        
        with h5py.File(input_path, "r") as f:
            data_grp = f["data"]
            demo_keys = sorted(data_grp.keys(), key=lambda x: int(x.split("_")[1]) if "_" in x else 0)
            
            demo_mask = None
            if split is not None and "mask" in f:
                mask_grp = f["mask"]
                if split == "train":
                    demo_mask = np.array(mask_grp["train"])
            
            for i, demo_name in enumerate(demo_keys):
                if demo_mask is not None and i < len(demo_mask):
                    if not demo_mask[i]:
                        continue
                
                demo_grp = data_grp[demo_name]
                try:
                    gripper_dataset = np.array(_resolve_dataset(demo_grp, gripper_key))
                    if gripper_dataset.ndim == 2:
                        gripper_dataset = gripper_dataset.squeeze()
                    all_deltas.extend(np.abs(gripper_dataset.flatten()))
                except (KeyError, AttributeError):
                    continue
        
        abs_max = float(np.max(all_deltas))
        print(f"   Computed: abs_max={abs_max:.6f}")
        print()
    
    # Step 2: Normalize the dataset
    print("🔄 Normalizing dataset...")
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with h5py.File(input_path, "r") as f_in, h5py.File(output_path, "w") as f_out:
        # Copy attributes
        for key, value in f_in.attrs.items():
            f_out.attrs[key] = value
        
        # Copy mask if exists
        if "mask" in f_in:
            f_in.copy("mask", f_out)
        
        # Process data group
        data_grp_in = f_in["data"]
        data_grp_out = f_out.create_group("data")
        
        demo_keys = sorted(data_grp_in.keys(), key=lambda x: int(x.split("_")[1]) if "_" in x else 0)
        
        for demo_name in demo_keys:
            demo_grp_in = data_grp_in[demo_name]
            demo_grp_out = data_grp_out.create_group(demo_name)
            
            # Copy all groups/datasets except the gripper delta
            for key in demo_grp_in.keys():
                if key == "obs":
                    obs_grp_in = demo_grp_in[key]
                    obs_grp_out = demo_grp_out.create_group(key)
                    
                    for obs_key in obs_grp_in.keys():
                        if obs_key == gripper_key.split("/")[-1]:
                            # Normalize gripper delta
                            gripper_data = np.array(obs_grp_in[obs_key])
                            
                            if norm_type == "zscore":
                                normalized = (gripper_data - mean) / std
                            elif norm_type == "minmax":
                                normalized = 2 * (gripper_data - min_val) / (max_val - min_val) - 1
                            elif norm_type == "symmetric":
                                normalized = gripper_data / abs_max
                            else:
                                raise ValueError(f"Unknown normalization type: {norm_type}")
                            
                            obs_grp_out.create_dataset(
                                obs_key,
                                data=normalized.astype(np.float32),
                                compression="gzip"
                            )
                        else:
                            # Copy other observations as-is
                            obs_grp_in.copy(obs_key, obs_grp_out)
                else:
                    # Copy non-obs data as-is
                    demo_grp_in.copy(key, demo_grp_out)
        
        print(f"✅ Normalized dataset saved to: {output_path}")
        print()
        print(f"📊 Normalization parameters used:")
        if norm_type == "zscore":
            print(f"   Type: Z-score")
            print(f"   Mean: {mean:.6f}")
            print(f"   Std:  {std:.6f}")
        elif norm_type == "minmax":
            print(f"   Type: Min-Max")
            print(f"   Min:  {min_val:.6f}")
            print(f"   Max:  {max_val:.6f}")
        elif norm_type == "symmetric":
            print(f"   Type: Symmetric")
            print(f"   Abs Max: {abs_max:.6f}")


def main():
    parser = argparse.ArgumentParser(
        description="Normalize gripper delta values in a robomimic HDF5 dataset"
    )
    parser.add_argument(
        "input_hdf5",
        type=str,
        help="Path to input HDF5 dataset"
    )
    parser.add_argument(
        "output_hdf5",
        type=str,
        help="Path to save normalized dataset"
    )
    parser.add_argument(
        "--gripper-key",
        type=str,
        default="obs/delta_gripper_position",
        help="Key path to delta_gripper_position (default: obs/delta_gripper_position)"
    )
    parser.add_argument(
        "--norm-type",
        type=str,
        choices=["zscore", "minmax", "symmetric"],
        default="zscore",
        help="Normalization type (default: zscore)"
    )
    parser.add_argument(
        "--mean",
        type=float,
        default=None,
        help="Mean for z-score normalization (auto-computed if not provided)"
    )
    parser.add_argument(
        "--std",
        type=float,
        default=None,
        help="Std for z-score normalization (auto-computed if not provided)"
    )
    parser.add_argument(
        "--min",
        type=float,
        default=None,
        help="Min for min-max normalization (auto-computed if not provided)"
    )
    parser.add_argument(
        "--max",
        type=float,
        default=None,
        help="Max for min-max normalization (auto-computed if not provided)"
    )
    parser.add_argument(
        "--abs-max",
        type=float,
        default=None,
        help="Abs max for symmetric normalization (auto-computed if not provided)"
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["train", "val"],
        default="train",
        help="Split to use for computing statistics (default: train)"
    )
    
    args = parser.parse_args()
    
    normalize_dataset(
        args.input_hdf5,
        args.output_hdf5,
        args.gripper_key,
        args.norm_type,
        args.mean,
        args.std,
        args.min,
        args.max,
        args.abs_max,
        args.split,
    )


if __name__ == "__main__":
    main()
