#!/usr/bin/env python3
"""Compare left and right camera images to check if they are actually different."""

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image


def compare_cameras(
    hdf5_path: str,
    image_key_left: str,
    image_key_right: str,
    num_samples: int = 5,
):
    """
    Compare left and right camera images to verify they are different.
    
    Args:
        hdf5_path: Path to the HDF5 dataset
        image_key_left: Key path for left camera
        image_key_right: Key path for right camera
        num_samples: Number of demos to check
    """
    hdf5_path = Path(hdf5_path).expanduser()
    
    if not hdf5_path.exists():
        print(f"❌ Error: Dataset file not found: {hdf5_path}")
        sys.exit(1)
    
    print(f"📁 Comparing cameras in dataset: {hdf5_path}")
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
    
    identical_count = 0
    different_count = 0
    total_compared = 0
    
    with h5py.File(hdf5_path, "r") as f:
        if "data" not in f:
            print("❌ Error: No 'data' group found in the dataset")
            sys.exit(1)
        
        data_grp = f["data"]
        demo_keys = sorted(data_grp.keys(), key=lambda x: int(x.split("_")[1]) if "_" in x else 0)
        
        print(f"📊 Checking {min(num_samples, len(demo_keys))} demonstrations")
        print()
        
        for demo_name in demo_keys[:num_samples]:
            try:
                demo_grp = data_grp[demo_name]
                
                # Load cameras
                left_dataset = _resolve_dataset(demo_grp, image_key_left)
                right_dataset = _resolve_dataset(demo_grp, image_key_right)
                
                left_images = np.array(left_dataset)
                right_images = np.array(right_dataset)
                
                num_frames = min(left_images.shape[0], right_images.shape[0])
                
                if num_frames == 0:
                    print(f"⚠️  {demo_name}: No frames")
                    continue
                
                # Check middle frame
                t = num_frames // 2
                left_img = left_images[t]
                right_img = right_images[t]
                
                # Handle different shapes
                if left_img.ndim == 3:
                    if left_img.shape[0] == 3:
                        left_img = np.transpose(left_img, (1, 2, 0))
                        right_img = np.transpose(right_img, (1, 2, 0))
                
                # Compare images
                if left_img.shape != right_img.shape:
                    print(f"⚠️  {demo_name}: Shape mismatch - Left: {left_img.shape}, Right: {right_img.shape}")
                    continue
                
                # Check if identical
                are_identical = np.array_equal(left_img, right_img)
                
                # Calculate difference metrics
                diff = np.abs(left_img.astype(np.float32) - right_img.astype(np.float32))
                mean_diff = np.mean(diff)
                max_diff = np.max(diff)
                diff_percentage = (np.sum(diff > 0) / diff.size) * 100
                
                total_compared += 1
                
                if are_identical:
                    identical_count += 1
                    print(f"❌ {demo_name} (frame {t}/{num_frames-1}): IDENTICAL")
                    print(f"   Mean diff: {mean_diff:.6f}, Max diff: {max_diff:.6f}, Different pixels: {diff_percentage:.2f}%")
                else:
                    different_count += 1
                    print(f"✅ {demo_name} (frame {t}/{num_frames-1}): DIFFERENT")
                    print(f"   Mean diff: {mean_diff:.6f}, Max diff: {max_diff:.6f}, Different pixels: {diff_percentage:.2f}%")
                    
                    # Save comparison image for first different one
                    if different_count == 1:
                        # Create side-by-side comparison
                        combined = np.hstack([left_img, right_img])
                        # Add a vertical line separator
                        separator = np.zeros((combined.shape[0], 5, 3), dtype=combined.dtype)
                        combined = np.hstack([left_img, separator, right_img])
                        
                        # Normalize for saving
                        if combined.max() <= 1.0:
                            combined = (combined * 255).astype(np.uint8)
                        else:
                            combined = combined.astype(np.uint8)
                        
                        output_path = Path(f"camera_comparison_{demo_name}_t{t:03d}.png")
                        Image.fromarray(combined).save(output_path)
                        print(f"   💾 Saved comparison to: {output_path}")
                
                print()
                
            except Exception as e:
                print(f"⚠️  Error processing {demo_name}: {e}")
                continue
        
        # Summary
        print("=" * 70)
        print("SUMMARY")
        print("=" * 70)
        print(f"Total comparisons: {total_compared}")
        print(f"✅ Different images: {different_count}")
        print(f"❌ Identical images:  {identical_count}")
        print()
        
        if identical_count > 0:
            print("⚠️  WARNING: Some demos have identical left/right camera images!")
            print("   This suggests:")
            print("   1. The dataset may only have one camera, duplicated to both keys")
            print("   2. Or the data collection/processing copied the same camera to both")
            print()
        
        if different_count == 0:
            print("❌ ERROR: All checked images are identical!")
            print("   The dataset does not have distinct left/right wrist cameras.")
            return 1
        elif identical_count > 0:
            print("⚠️  Some images are identical. Check your data collection pipeline.")
            return 2
        else:
            print("✅ All checked images are different - cameras are working correctly!")
            return 0


def main():
    parser = argparse.ArgumentParser(
        description="Compare left and right camera images to verify they are different"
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
        "--num-samples",
        type=int,
        default=10,
        help="Number of demos to check (default: 10)"
    )
    
    args = parser.parse_args()
    
    exit_code = compare_cameras(
        args.hdf5_path,
        args.image_key_left,
        args.image_key_right,
        args.num_samples,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
