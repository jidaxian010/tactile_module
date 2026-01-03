#!/usr/bin/env python3
"""
Example script showing how to use the tactile gripper model for robot inference.

This demonstrates:
1. Loading the model from checkpoints/delta_gripper.pt
2. Using TactileGripperAdapter for real-time inference
3. Integrating with robot control loop
"""

import sys
from pathlib import Path
# Add the current directory to path so we can import the module
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
from robot_inference_adapter import TactileGripperAdapter


def test_model_loading():
    """Test that the model loads correctly."""
    print("=" * 60)
    print("Step 1: Testing model loading")
    print("=" * 60)
    
    checkpoint_path = "/home/pi0/multi-modal/tactile_module/checkpoints/delta_gripper.pt"
    config_path = "/home/pi0/multi-modal/tactile_module/configs/default.yaml"
    
    adapter = TactileGripperAdapter(
        checkpoint_path=checkpoint_path,
        config_path=config_path,
    )
    
    print(f"✅ Model loaded successfully from {checkpoint_path}")
    print(f"   Device: {adapter.device}")
    print(f"   Model in eval mode: {adapter.model.training == False}")
    return adapter


def test_inference_with_dummy_data(adapter):
    """Test inference with dummy data (simulating robot inputs)."""
    print("\n" + "=" * 60)
    print("Step 2: Testing inference with dummy data")
    print("=" * 60)
    
    # Simulate robot observations:
    # - Left wrist camera image: H×W×3, uint8 [0, 255] or float [0, 1]
    image_left = (np.random.rand(224, 224, 3) * 255).astype("uint8")
    
    # - Right wrist camera image: H×W×3, uint8 [0, 255] or float [0, 1]
    image_right = (np.random.rand(224, 224, 3) * 255).astype("uint8")
    
    # - Tactile history: (T, 6) array from ring buffer (last 50 timesteps)
    tactile_history = np.random.randn(50, 6).astype("float32")
    
    # Option 1: Get single gripper delta (for immediate use)
    delta = adapter.predict_delta(
        image_left=image_left,
        image_right=image_right,
        tactile_history=tactile_history,
        step_index=0  # Use first step from action chunk
    )
    print(f"✅ Single gripper delta prediction: {delta:.6f}")
    
    # Option 2: Get full action chunk (predicts multiple future steps)
    action_chunk = adapter.predict_action_chunk(
        image_left=image_left,
        image_right=image_right,
        tactile_history=tactile_history
    )
    print(f"✅ Action chunk prediction (shape: {action_chunk.shape}):")
    print(f"   {action_chunk}")
    
    return delta, action_chunk


def test_gripper_override(adapter):
    """Test overriding gripper in pi0 action."""
    print("\n" + "=" * 60)
    print("Step 3: Testing gripper override (simulating robot control)")
    print("=" * 60)
    
    # Simulate pi0 action (8 dimensions: 7 arm joints + 1 gripper)
    pi0_action = np.array([0.1, 0.2, -0.1, 0.05, 0.0, 0.0, 0.0, 0.5], dtype=np.float32)
    
    # Simulate robot observations
    image_left = (np.random.rand(480, 640, 3) * 255).astype("uint8")  # Can be any size
    image_right = (np.random.rand(480, 640, 3) * 255).astype("uint8")
    tactile_history = np.random.randn(30, 6).astype("float32")  # Can be shorter than 50
    current_gripper_position = 0.3  # Current gripper state
    
    # Override gripper using tactile model
    merged_action, tactile_delta = adapter.override_gripper(
        pi0_action=pi0_action,
        image_left=image_left,
        image_right=image_right,
        tactile_history=tactile_history,
        current_gripper_position=current_gripper_position,
        pi0_gate=0.2,  # Only override when pi0 moves gripper significantly
        absolute_clip=(-1.0, 1.0),  # Clip to robot's expected range
        step_index=0,  # Use first step from action chunk
    )
    
    print(f"✅ Original pi0 action: {pi0_action}")
    print(f"   Original gripper command: {pi0_action[-1]:.4f}")
    print(f"   Tactile model delta: {tactile_delta:.6f}")
    print(f"   Merged action: {merged_action}")
    print(f"   New gripper command: {merged_action[-1]:.4f}")
    print(f"   Target gripper position: {current_gripper_position + tactile_delta:.4f}")
    
    return merged_action, tactile_delta


def example_robot_control_loop():
    """Example of how to integrate into a robot control loop."""
    print("\n" + "=" * 60)
    print("Step 4: Example robot control loop integration")
    print("=" * 60)
    
    print("""
# ============================================================
# Integration example for droid-multi-modal/scripts/1-pi0.py
# ============================================================

# 1. Import and initialize adapter (do this once at startup):
import sys
sys.path.append("/home/pi0/multi-modal/tactile_module")
from tactile_module.robot_inference_adapter import TactileGripperAdapter

tactile_adapter = TactileGripperAdapter(
    checkpoint_path="/home/pi0/multi-modal/tactile_module/checkpoints/delta_gripper.pt",
    config_path="/home/pi0/multi-modal/tactile_module/configs/default.yaml",
)

# 2. Inside your control loop (where you have curr_obs and action):
while True:
    # Get observations from robot
    wrist_rgb_left = curr_obs["wrist_image_left"]      # H×W×3 numpy array
    wrist_rgb_right = curr_obs["wrist_image_right"]    # H×W×3 numpy array
    tactile_history = tactile_reader.read_values()      # (T, 6) from ring buffer
    pi0_action = pred_action_chunk[actions_from_chunk_completed]  # Your policy's action
    current_gripper = float(curr_obs["gripper_position"][0])
    
    # Override gripper with tactile model
    merged_action, tactile_delta = tactile_adapter.override_gripper(
        pi0_action=pi0_action,
        image_left=wrist_rgb_left,
        image_right=wrist_rgb_right,
        tactile_history=tactile_history,
        current_gripper_position=current_gripper,
        pi0_gate=0.2,              # Only override when pi0 actively moves gripper
        absolute_clip=(-1.0, 1.0), # RobotEnv expects [-1, 1] range
        step_index=0,              # Use first step from action chunk
    )
    
    # Execute merged action (arm joints from pi0, gripper from tactile model)
    env.step(merged_action)
    
    # Optional: Log tactile delta for debugging
    # print(f"Tactile delta: {tactile_delta:.4f}")

# ============================================================
# Key points:
# - The adapter handles all preprocessing (resize, normalize, pad)
# - pi0_gate prevents overriding when pi0 is idle/opening
# - absolute_clip ensures gripper stays in valid range
# - Only the gripper dimension (last element) is modified
# ============================================================
""")


def main():
    """Run all examples."""
    try:
        # Step 1: Load model
        adapter = test_model_loading()
        
        # Step 2: Test inference
        delta, action_chunk = test_inference_with_dummy_data(adapter)
        
        # Step 3: Test gripper override
        merged_action, tactile_delta = test_gripper_override(adapter)
        
        # Step 4: Show integration example
        example_robot_control_loop()
        
        print("\n" + "=" * 60)
        print("✅ All tests passed! Model is ready for robot inference.")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
