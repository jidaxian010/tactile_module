# Quick Start: Robot Inference with Tactile Module

This guide shows you how to use the trained tactile gripper model (`checkpoints/delta_gripper.pt`) for robot inference.

## Overview

The model takes:
- **Left wrist camera image** (H×W×3, uint8 or float)
- **Right wrist camera image** (H×W×3, uint8 or float)  
- **Tactile history** (T×6 array, last 50 timesteps)

And outputs:
- **Delta gripper** - a gripper position change (delta) or action chunk of future deltas

## Quick Test

Test that your model loads correctly:

```bash
cd /home/pi0/multi-modal/tactile_module
python robot_inference_example.py
```

This will:
1. Load the model from `checkpoints/delta_gripper.pt`
2. Test inference with dummy data
3. Test gripper override functionality
4. Show integration examples

## Basic Usage

### Option 1: Get Single Gripper Delta

```python
from robot_inference_adapter import TactileGripperAdapter

adapter = TactileGripperAdapter(
    checkpoint_path="/home/pi0/multi-modal/tactile_module/checkpoints/delta_gripper.pt",
    config_path="/home/pi0/multi-modal/tactile_module/configs/default.yaml",
)

# Get single delta for immediate use
delta = adapter.predict_delta(
    image_left=wrist_rgb_left,      # H×W×3 numpy array
    image_right=wrist_rgb_right,   # H×W×3 numpy array
    tactile_history=tactile_history, # (T, 6) array
    step_index=0                    # Use first step from action chunk
)
```

### Option 2: Get Full Action Chunk

```python
# Get full action chunk (predicts multiple future steps)
action_chunk = adapter.predict_action_chunk(
    image_left=wrist_rgb_left,
    image_right=wrist_rgb_right,
    tactile_history=tactile_history
)
# Returns: (action_chunk_size,) array, default size is 10
```

### Option 3: Override Gripper in pi0 Action (Recommended)

```python
# Merge tactile model's gripper prediction with pi0's arm action
merged_action, tactile_delta = adapter.override_gripper(
    pi0_action=action,                    # shape (..., 8) - pi0's full action
    image_left=wrist_rgb_left,
    image_right=wrist_rgb_right,
    tactile_history=tactile_history,
    current_gripper_position=current_gripper,  # Current gripper state
    pi0_gate=0.2,                         # Only override when pi0 moves gripper
    absolute_clip=(-1.0, 1.0),           # Clip to robot's expected range
    step_index=0,                         # Use first step from action chunk
)

# Execute merged action (arm from pi0, gripper from tactile model)
env.step(merged_action)
```

## Integration into Robot Control Loop

Add this to your DROID control script (e.g., `droid-multi-modal/scripts/1-pi0.py`):

```python
# At the top of your script:
import sys
sys.path.append("/home/pi0/multi-modal/tactile_module")
from robot_inference_adapter import TactileGripperAdapter

# Initialize once (after creating env/tactile_reader):
tactile_adapter = TactileGripperAdapter(
    checkpoint_path="/home/pi0/multi-modal/tactile_module/checkpoints/delta_gripper.pt",
    config_path="/home/pi0/multi-modal/tactile_module/configs/default.yaml",
)

# Inside your control loop:
while True:
    # Get observations
    wrist_rgb_left = curr_obs["wrist_image_left"]
    wrist_rgb_right = curr_obs["wrist_image_right"]
    tactile_history = tactile_reader.read_values()  # (T, 6) from ring buffer
    pi0_action = pred_action_chunk[actions_from_chunk_completed]
    current_gripper = float(curr_obs["gripper_position"][0])
    
    # Override gripper with tactile model
    merged_action, tactile_delta = tactile_adapter.override_gripper(
        pi0_action=pi0_action,
        image_left=wrist_rgb_left,
        image_right=wrist_rgb_right,
        tactile_history=tactile_history,
        current_gripper_position=current_gripper,
        pi0_gate=0.2,
        absolute_clip=(-1.0, 1.0),
        step_index=0,
    )
    
    # Execute action
    env.step(merged_action)
```

## Key Parameters

- **`pi0_gate`** (default: 0.2): Only override gripper when pi0's gripper command exceeds this threshold. Prevents overriding when pi0 is idle/opening.
- **`absolute_clip`** (default: (-1.0, 1.0)): Clips final gripper command to this range. Set to `None` to disable.
- **`step_index`** (default: 0): Which step from the action chunk to use. 0 = immediate next step.

## Input Format

The adapter automatically handles preprocessing:

- **Images**: Automatically resized to 224×224 and normalized to [0,1] if needed
- **Tactile**: Automatically padded/trimmed to last 50 timesteps × 6 channels
- **Images can be**: uint8 [0,255] or float [0,1], any size (will be resized)
- **Tactile can be**: (T, 6) array or flat array of length T×6

## Troubleshooting

1. **Model not loading?** Check that `checkpoints/delta_gripper.pt` exists
2. **Shape errors?** Print `tactile_history.shape` - must be (T, 6) or flat multiple of 6
3. **Import errors?** Make sure you've added the module to `sys.path`
4. **CUDA errors?** The adapter automatically uses CPU if CUDA is unavailable

## Files

- `robot_inference_example.py` - Complete working example with tests
- `robot_inference_adapter.py` - The adapter class implementation
- `scripts/tactile_robot_inference.md` - Detailed integration guide

## See Also

- `README.md` - Full project documentation
- `inference_example.py` - Basic model inference examples
