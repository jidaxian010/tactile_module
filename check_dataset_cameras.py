#!/usr/bin/env python3
"""Check if the dataset contains both left and right wrist camera images."""

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np


def check_cameras(hdf5_path: str, image_key_left: str, image_key_right: str):
    """
    Check if the dataset contains both camera streams.
    
    Args:
        hdf5_path: Path to the HDF5 dataset
        image_key_left: Key path for left camera (e.g., "obs/wrist_image_left_rgb")
        image_key_right: Key path for right camera (e.g., "obs/wrist_image_right_rgb")
    """
    hdf5_path = Path(hdf5_path).expanduser()
    
    if not hdf5_path.exists():
        print(f"❌ Error: Dataset file not found: {hdf5_path}")
        sys.exit(1)
    
    print(f"📁 Checking dataset: {hdf5_path}")
    print(f"   Left camera key:  {image_key_left}")
    print(f"   Right camera key: {image_key_right}")
    print()
    
    def _resolve_dataset(group, key_path: str):
        """Resolve nested dataset path."""
        node = group
        for key in key_path.split("/"):
            if not key:
                continue
            node = node[key]
        return node
    
    left_missing = []
    right_missing = []
    both_present = []
    demos_checked = 0
    
    with h5py.File(hdf5_path, "r") as f:
        if "data" not in f:
            print("❌ Error: No 'data' group found in the dataset")
            sys.exit(1)
        
        data_grp = f["data"]
        demo_keys = sorted(data_grp.keys(), key=lambda x: int(x.split("_")[1]) if "_" in x else 0)
        
        print(f"📊 Found {len(demo_keys)} demonstrations")
        print()
        
        for demo_name in demo_keys:
            demos_checked += 1
            demo_grp = data_grp[demo_name]
            
            # Check left camera
            has_left = False
            has_right = False
            
            try:
                left_dataset = _resolve_dataset(demo_grp, image_key_left)
                left_shape = np.array(left_dataset).shape
                has_left = True
            except (KeyError, AttributeError):
                left_missing.append(demo_name)
            
            # Check right camera
            try:
                right_dataset = _resolve_dataset(demo_grp, image_key_right)
                right_shape = np.array(right_dataset).shape
                has_right = True
            except (KeyError, AttributeError):
                right_missing.append(demo_name)
            
            if has_left and has_right:
                both_present.append(demo_name)
                # Print shape info for first demo with both cameras
                if len(both_present) == 1:
                    print(f"✅ Example demo '{demo_name}' has both cameras:")
                    print(f"   Left camera shape:  {left_shape}")
                    print(f"   Right camera shape: {right_shape}")
                    print()
        
        # Summary
        print("=" * 70)
        print("SUMMARY")
        print("=" * 70)
        print(f"Total demonstrations checked: {demos_checked}")
        print(f"✅ Demos with BOTH cameras:    {len(both_present)}")
        print(f"❌ Demos missing LEFT camera:  {len(left_missing)}")
        print(f"❌ Demos missing RIGHT camera: {len(right_missing)}")
        print()
        
        if left_missing:
            print(f"⚠️  Demos missing LEFT camera ({image_key_left}):")
            for demo in left_missing[:10]:  # Show first 10
                print(f"   - {demo}")
            if len(left_missing) > 10:
                print(f"   ... and {len(left_missing) - 10} more")
            print()
        
        if right_missing:
            print(f"⚠️  Demos missing RIGHT camera ({image_key_right}):")
            for demo in right_missing[:10]:  # Show first 10
                print(f"   - {demo}")
            if len(right_missing) > 10:
                print(f"   ... and {len(right_missing) - 10} more")
            print()
        
        # Final verdict
        if len(both_present) == demos_checked:
            print("✅ SUCCESS: All demonstrations have both camera streams!")
            return 0
        elif len(both_present) > 0:
            print(f"⚠️  WARNING: Only {len(both_present)}/{demos_checked} demos have both cameras.")
            print("   Training will fail for demos missing camera streams.")
            return 1
        else:
            print("❌ ERROR: No demonstrations have both camera streams!")
            print("   Cannot train with this dataset.")
            return 2


def main():
    parser = argparse.ArgumentParser(
        description="Check if dataset contains both left and right wrist camera images"
    )
    parser.add_argument(
        "hdf5_path",
        type=str,
        help="Path to the HDF5 dataset file"
    )
    parser.add_argument(
        "--image-key-left",
        type=str,
        default="obs/wrist_image_left_rgb",
        help="Key path for left camera (default: obs/wrist_image_left_rgb)"
    )
    parser.add_argument(
        "--image-key-right",
        type=str,
        default="obs/wrist_image_right_rgb",
        help="Key path for right camera (default: obs/wrist_image_right_rgb)"
    )
    
    args = parser.parse_args()
    
    exit_code = check_cameras(
        args.hdf5_path,
        args.image_key_left,
        args.image_key_right
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
