#!/usr/bin/env python3
"""Inspect raw camera data to check if left and right views are available."""

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image


def inspect_raw_data(episode_path: str, camera_id: str):
    """
    Inspect raw episode data to see what camera views are available.
    
    Args:
        episode_path: Path to a single episode directory
        camera_id: Camera ID to check (e.g., "17225336")
    """
    episode_path = Path(episode_path).expanduser()
    h5_filepath = episode_path / "trajectory.h5"
    
    if not h5_filepath.exists():
        print(f"❌ Error: trajectory.h5 not found: {h5_filepath}")
        sys.exit(1)
    
    print(f"📁 Inspecting episode: {episode_path}")
    print(f"   Camera ID: {camera_id}")
    print()
    
    with h5py.File(h5_filepath, "r") as f:
        # Load trajectory data
        # Note: This assumes the data structure matches what load_trajectory expects
        # We'll need to check the actual structure
        
        # Try to find observation data
        if "data" in f:
            data_grp = f["data"]
            print(f"Found 'data' group with keys: {list(data_grp.keys())[:10]}")
            
            # Check first timestep
            if len(data_grp) > 0:
                first_key = sorted(data_grp.keys())[0]
                first_step = data_grp[first_key]
                
                if "observation" in first_step:
                    obs = first_step["observation"]
                    if "image" in obs:
                        images = obs["image"]
                        print(f"\n📸 Available image keys in first timestep:")
                        for key in sorted(images.keys()):
                            if camera_id in key:
                                img_data = images[key]
                                if isinstance(img_data, h5py.Dataset):
                                    shape = img_data.shape
                                    print(f"   ✅ {key}: shape={shape}")
                                else:
                                    print(f"   ✅ {key}: {type(img_data)}")
        
        # Also check if there's a direct structure
        print(f"\n🔍 Checking HDF5 structure...")
        def print_structure(name, obj):
            if isinstance(obj, h5py.Group):
                print(f"  Group: {name}")
            elif isinstance(obj, h5py.Dataset):
                print(f"  Dataset: {name}, shape={obj.shape}, dtype={obj.dtype}")
        
        print("\nTop-level groups/datasets:")
        f.visititems(print_structure)
    
    # Also check MP4 recordings
    rec_dir = episode_path / "recordings" / "MP4"
    if rec_dir.exists():
        print(f"\n📹 MP4 recordings in: {rec_dir}")
        mp4_files = list(rec_dir.glob("*.mp4"))
        camera_mp4s = [f for f in mp4_files if camera_id in f.name]
        print(f"   Found {len(camera_mp4s)} MP4 files for camera {camera_id}:")
        for f in camera_mp4s[:5]:
            print(f"     - {f.name}")
        if len(camera_mp4s) > 5:
            print(f"     ... and {len(camera_mp4s) - 5} more")


def main():
    parser = argparse.ArgumentParser(
        description="Inspect raw camera data to check available views"
    )
    parser.add_argument(
        "episode_path",
        type=str,
        help="Path to a single episode directory"
    )
    parser.add_argument(
        "--camera-id",
        type=str,
        default="17225336",
        help="Camera ID to check (default: 17225336)"
    )
    
    args = parser.parse_args()
    
    inspect_raw_data(args.episode_path, args.camera_id)


if __name__ == "__main__":
    main()
