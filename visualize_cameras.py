#!/usr/bin/env python3
"""Visualize left and right wrist camera images from the dataset to verify they are wrist cameras."""

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image


def visualize_cameras(
    hdf5_path: str,
    image_key_left: str,
    image_key_right: str,
    output_dir: str = "camera_samples",
    num_samples: int = 5,
    timestep: int = None,
):
    """
    Extract and save sample images from both cameras for visual inspection.
    
    Args:
        hdf5_path: Path to the HDF5 dataset
        image_key_left: Key path for left camera
        image_key_right: Key path for right camera
        output_dir: Directory to save sample images
        num_samples: Number of demos to sample from
        timestep: Specific timestep to use (if None, uses middle timestep)
    """
    hdf5_path = Path(hdf5_path).expanduser()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not hdf5_path.exists():
        print(f"❌ Error: Dataset file not found: {hdf5_path}")
        sys.exit(1)
    
    print(f"📁 Loading dataset: {hdf5_path}")
    print(f"   Left camera key:  {image_key_left}")
    print(f"   Right camera key: {image_key_right}")
    print(f"   Output directory: {output_dir}")
    print()
    
    def _resolve_dataset(group, key_path: str):
        """Resolve nested dataset path."""
        node = group
        for key in key_path.split("/"):
            if not key:
                continue
            node = node[key]
        return node
    
    samples_saved = 0
    
    with h5py.File(hdf5_path, "r") as f:
        if "data" not in f:
            print("❌ Error: No 'data' group found in the dataset")
            sys.exit(1)
        
        data_grp = f["data"]
        demo_keys = sorted(data_grp.keys(), key=lambda x: int(x.split("_")[1]) if "_" in x else 0)
        
        print(f"📊 Found {len(demo_keys)} demonstrations")
        print(f"   Sampling {min(num_samples, len(demo_keys))} demos")
        print()
        
        for i, demo_name in enumerate(demo_keys[:num_samples]):
            try:
                demo_grp = data_grp[demo_name]
                
                # Load left camera
                left_dataset = _resolve_dataset(demo_grp, image_key_left)
                left_images = np.array(left_dataset)
                
                # Load right camera
                right_dataset = _resolve_dataset(demo_grp, image_key_right)
                right_images = np.array(right_dataset)
                
                # Determine timestep
                num_frames = min(left_images.shape[0], right_images.shape[0])
                if num_frames == 0:
                    print(f"⚠️  Skipping {demo_name}: no frames")
                    continue
                
                if timestep is not None:
                    t = min(timestep, num_frames - 1)
                else:
                    t = num_frames // 2  # Use middle frame
                
                # Extract images
                left_img = left_images[t]
                right_img = right_images[t]
                
                # Handle different image formats
                # Expected: (H, W, 3) or (3, H, W)
                if left_img.ndim == 3:
                    if left_img.shape[0] == 3:
                        # (3, H, W) -> (H, W, 3)
                        left_img = np.transpose(left_img, (1, 2, 0))
                        right_img = np.transpose(right_img, (1, 2, 0))
                else:
                    print(f"⚠️  Unexpected image shape for {demo_name}: {left_img.shape}")
                    continue
                
                # Normalize to [0, 255] if needed
                if left_img.max() <= 1.0:
                    left_img = (left_img * 255).astype(np.uint8)
                    right_img = (right_img * 255).astype(np.uint8)
                else:
                    left_img = left_img.astype(np.uint8)
                    right_img = right_img.astype(np.uint8)
                
                # Ensure uint8
                left_img = np.clip(left_img, 0, 255).astype(np.uint8)
                right_img = np.clip(right_img, 0, 255).astype(np.uint8)
                
                # Create side-by-side comparison
                combined = np.hstack([left_img, right_img])
                
                # Save individual images
                left_path = output_dir / f"{demo_name}_left_t{t:03d}.png"
                right_path = output_dir / f"{demo_name}_right_t{t:03d}.png"
                combined_path = output_dir / f"{demo_name}_both_t{t:03d}.png"
                
                Image.fromarray(left_img).save(left_path)
                Image.fromarray(right_img).save(right_path)
                Image.fromarray(combined).save(combined_path)
                
                samples_saved += 1
                print(f"✅ Saved samples from {demo_name} (timestep {t}/{num_frames-1}):")
                print(f"   - Left:  {left_path.name}")
                print(f"   - Right: {right_path.name}")
                print(f"   - Both:  {combined_path.name}")
                print(f"   - Image shape: {left_img.shape}")
                print()
                
            except Exception as e:
                print(f"⚠️  Error processing {demo_name}: {e}")
                continue
        
        print("=" * 70)
        print(f"✅ Saved {samples_saved} sample(s) to: {output_dir.absolute()}")
        print()
        print("💡 Tips for verification:")
        print("   - Wrist cameras should show close-up views of objects/gripper")
        print("   - Left and right cameras should show slightly different angles")
        print("   - Images should be from the robot's perspective (not overhead)")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Visualize wrist camera images from dataset"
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
    parser.add_argument(
        "--output-dir",
        type=str,
        default="camera_samples",
        help="Output directory for saved images (default: camera_samples)"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=5,
        help="Number of demos to sample (default: 5)"
    )
    parser.add_argument(
        "--timestep",
        type=int,
        default=None,
        help="Specific timestep to use (default: middle timestep)"
    )
    
    args = parser.parse_args()
    
    visualize_cameras(
        args.hdf5_path,
        args.image_key_left,
        args.image_key_right,
        args.output_dir,
        args.num_samples,
        args.timestep,
    )


if __name__ == "__main__":
    main()
