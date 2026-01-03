#!/usr/bin/env python3
"""Compute normalization statistics for delta_gripper_position from a robomimic HDF5 dataset."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import h5py


def compute_stats(hdf5_path: str, gripper_key: str = "obs/delta_gripper_position", split: str = None):
    """
    Compute normalization statistics for delta_gripper_position.
    
    Args:
        hdf5_path: Path to the HDF5 dataset
        gripper_key: Key path to delta_gripper_position in the dataset
        split: Optional split filter ("train" or "val")
    
    Returns:
        Dictionary with normalization statistics
    """
    all_deltas = []
    
    with h5py.File(hdf5_path, "r") as f:
        if "data" not in f:
            raise ValueError("No 'data' group found in the dataset")
        
        data_grp = f["data"]
        demos = sorted(data_grp.keys(), key=lambda x: int(x.split("_")[1]))
        
        # Get mask if available and split is specified
        demo_mask = None
        if split is not None and "mask" in f:
            mask_grp = f["mask"]
            if split == "train":
                demo_mask = np.array(mask_grp["train"])
            elif split == "val":
                demo_mask = np.array(mask_grp["valid"])
        
        def _resolve_dataset(group, key_path: str):
            node = group
            for key in key_path.split("/"):
                if not key:
                    continue
                node = node[key]
            return node
        
        for i, demo_name in enumerate(demos):
            # Filter by mask if available
            if demo_mask is not None and i < len(demo_mask):
                if not demo_mask[i]:
                    continue
            
            demo_grp = data_grp[demo_name]
            try:
                gripper_dataset = np.array(_resolve_dataset(demo_grp, gripper_key))
                
                # Handle different shapes: (T, 1) or (T,) or scalar
                if isinstance(gripper_dataset, np.ndarray):
                    if gripper_dataset.ndim == 2:
                        gripper_dataset = gripper_dataset.squeeze()
                    if gripper_dataset.ndim == 0:  # scalar
                        gripper_dataset = np.array([gripper_dataset])
                    delta_list = gripper_dataset.tolist()
                else:
                    delta_list = [float(gripper_dataset)]
                
                all_deltas.extend(delta_list)
            except KeyError:
                print(f"[warn] {demo_name}: missing '{gripper_key}', skipping")
                continue
    
    if not all_deltas:
        raise ValueError(f"No delta_gripper_position data found with key '{gripper_key}'")
    
    all_deltas = np.array(all_deltas)
    
    stats = {
        "min": float(np.min(all_deltas)),
        "max": float(np.max(all_deltas)),
        "mean": float(np.mean(all_deltas)),
        "std": float(np.std(all_deltas)),
        "median": float(np.median(all_deltas)),
        "abs_max": float(np.max(np.abs(all_deltas))),
        "count": int(len(all_deltas)),
    }
    
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Compute normalization statistics for delta_gripper_position"
    )
    parser.add_argument("hdf5_path", type=str, help="Path to the HDF5 dataset")
    parser.add_argument(
        "--gripper-key",
        type=str,
        default="obs/delta_gripper_position",
        help="Key path to delta_gripper_position (default: obs/delta_gripper_position)",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["train", "val"],
        default=None,
        help="Compute stats for specific split only (default: all data)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file path (default: print to stdout)",
    )
    
    args = parser.parse_args()
    
    try:
        stats = compute_stats(args.hdf5_path, args.gripper_key, args.split)
        
        output_text = json.dumps(stats, indent=2)
        
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(output_text)
            print(f"[✓] Normalization statistics saved to: {output_path}")
            print("\nStatistics:")
            print(output_text)
        else:
            print(output_text)
        
        # Print recommendations
        print("\n" + "="*70)
        print("NORMALIZATION RECOMMENDATIONS")
        print("="*70)
        print(f"\nZ-Score Normalization:")
        print(f"  normalized = (x - {stats['mean']:.6f}) / {stats['std']:.6f}")
        print(f"\nMin-Max to [-1, 1]:")
        print(f"  normalized = 2 * (x - {stats['min']:.6f}) / ({stats['max']:.6f} - {stats['min']:.6f}) - 1")
        print(f"\nSymmetric Scaling:")
        print(f"  normalized = x / {stats['abs_max']:.6f}")
        
    except Exception as e:
        print(f"[error] {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
