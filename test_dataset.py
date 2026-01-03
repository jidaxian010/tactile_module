#!/usr/bin/env python3
"""Quick test to verify the filtered dataset loads correctly and visualize camera images."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from train_tactile_gripper import RobomimicForceDataset


def main():
    parser = argparse.ArgumentParser(description="Test dataset loading and visualize camera images")
    parser.add_argument(
        "--hdf5-path",
        type=str,
        default="~/multi-modal/data/robomimic/redbull_delta_gripper_filtered_2025_11_21_delta.hdf5",
        help="Path to HDF5 dataset file"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Visualize camera images (requires matplotlib)"
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="Index of sample to visualize (default: 0)"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1,
        help="Number of samples to visualize (default: 1)"
    )
    
    args = parser.parse_args()
    
    hdf5_path = Path(args.hdf5_path).expanduser()
    
    print("Creating dataset...")
    dataset = RobomimicForceDataset(
        hdf5_path=hdf5_path,
        image_key="obs/wrist_image_left_rgb",
        image_key_right="obs/wrist_image_right_rgb",
        tactile_key="obs/tactile_values",
        gripper_key="obs/delta_gripper_position",
        tactile_length=50,
        tactile_channels=6,
        action_chunk_size=10,
        tactile_pad_value=0.0,
        tactile_window=50,
        image_size=224,
        normalize_images=True,
    )

    print(f"\n✅ Dataset loaded successfully!")
    print(f"  Total samples: {len(dataset)}")

    # Test loading samples
    for i in range(min(args.num_samples, len(dataset))):
        idx = args.sample_index + i
        if idx >= len(dataset):
            print(f"⚠️  Index {idx} out of range, skipping")
            continue
            
        print(f"\nTesting sample {idx}...")
        image_left, image_right, tactile, action_chunk = dataset[idx]
        print(f"  Image left shape: {image_left.shape}")
        print(f"  Image right shape: {image_right.shape}")
        print(f"  Tactile shape: {tactile.shape}")
        print(f"  Action chunk shape: {action_chunk.shape}")
        print(f"  Action chunk values: {action_chunk.numpy()}")
        
        if args.visualize:
            try:
                import matplotlib.pyplot as plt
                
                # Convert tensors to numpy for visualization
                img_left_np = image_left.numpy().transpose(1, 2, 0)  # (H, W, 3)
                img_right_np = image_right.numpy().transpose(1, 2, 0)
                
                # Normalize if needed
                if img_left_np.max() <= 1.0:
                    img_left_np = np.clip(img_left_np, 0, 1)
                else:
                    img_left_np = img_left_np / 255.0
                    
                if img_right_np.max() <= 1.0:
                    img_right_np = np.clip(img_right_np, 0, 1)
                else:
                    img_right_np = img_right_np / 255.0
                
                # Create visualization
                fig, axes = plt.subplots(1, 2, figsize=(12, 5))
                
                axes[0].imshow(img_left_np)
                axes[0].set_title(f"Left Wrist Camera (Sample {idx})")
                axes[0].axis("off")
                
                axes[1].imshow(img_right_np)
                axes[1].set_title(f"Right Wrist Camera (Sample {idx})")
                axes[1].axis("off")
                
                plt.suptitle("Wrist Camera Images from Dataset", fontsize=14)
                plt.tight_layout()
                
                # Save figure
                output_path = Path(f"sample_{idx}_cameras.png")
                plt.savefig(output_path, dpi=150, bbox_inches='tight')
                print(f"✅ Visualization saved to {output_path}")
                
                # Also save individual images
                from PIL import Image
                left_path = Path(f"sample_{idx}_left.png")
                right_path = Path(f"sample_{idx}_right.png")
                Image.fromarray((img_left_np * 255).astype(np.uint8)).save(left_path)
                Image.fromarray((img_right_np * 255).astype(np.uint8)).save(right_path)
                print(f"   Left camera:  {left_path}")
                print(f"   Right camera: {right_path}")
                
                plt.show()
                
            except ImportError:
                print("⚠️  matplotlib not available. Install with: pip install matplotlib")
            except Exception as e:
                print(f"⚠️  Error during visualization: {e}")

    print(f"\n✅ All tests passed!")


if __name__ == "__main__":
    main()
