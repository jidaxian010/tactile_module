# Integrating Tactile Module into jaelyn_demo.py

This guide shows how to integrate the tactile module's `delta_gripper` output into `/home/pi0/multi-modal/droid-multi-modal/scripts/jaelyn_demo.py`.

## Overview

The tactile module outputs **delta_gripper** (gripper position changes). To use it in `jaelyn_demo.py`, you need to:

1. Load the tactile model adapter
2. Get wrist camera images and tactile history from observations
3. Use the model's delta to override the gripper dimension of human actions
4. Execute the merged action

## Key Integration Points

### 1. Action Structure in jaelyn_demo.py

`jaelyn_demo.py` uses `HITLPolicy` which outputs actions with 8 dimensions:
- Dimensions 0-6: Joint velocities (7 joints)
- Dimension 7 (index -1): Gripper position

The action space is `"joint_velocity"`, so actions are:
```python
action = [joint_vel_0, joint_vel_1, ..., joint_vel_6, gripper_pos]
```

### 2. Observation Structure

From `jaelyn_demo.py`, the `RobotEnv` provides observations including:
- `wrist_image_left` or `wrist_image` - wrist camera image
- `tactile_values` - tactile sensor readings (from `babyFORTEReader`)
- `gripper_position` - current gripper position

### 3. Integration Code

Here's how to modify `jaelyn_demo.py` to use the tactile model:

```python
# Add imports at the top
import sys
from pathlib import Path

# Add tactile module to path
repo_root = Path("/home/pi0/multi-modal")
tactile_module_dir = repo_root / "tactile_module"
if tactile_module_dir.exists():
    sys.path.insert(0, str(tactile_module_dir))
    sys.path.insert(0, str(repo_root))

from robot_inference_adapter import TactileGripperAdapter

# In main(), after creating tactile_reader and env:
# Initialize tactile adapter
tactile_adapter = TactileGripperAdapter(
    checkpoint_path="/home/pi0/multi-modal/tactile_module/checkpoints/delta_gripper.pt",
    config_path="/home/pi0/multi-modal/tactile_module/configs/default.yaml",
)

# Inside the control loop (where controller.get_action() is called):
# Get current observation
curr_obs = env.get_observation()

# Get human action from HITLPolicy
human_action = controller.get_action(curr_obs)  # Shape: (8,)

# Get inputs for tactile model
wrist_rgb_left = curr_obs.get("wrist_image_left") or curr_obs.get("wrist_image")
wrist_rgb_right = curr_obs.get("wrist_image_right") or curr_obs.get("wrist_image")  # Use same if only one camera
tactile_history = tactile_reader.read_values()  # From babyFORTEReader
current_gripper = float(curr_obs["gripper_position"][0])

# Override gripper with tactile model
merged_action, tactile_delta = tactile_adapter.override_gripper(
    pi0_action=human_action,  # Human's action (8 dims)
    image_left=wrist_rgb_left,
    image_right=wrist_rgb_right,
    tactile_history=tactile_history,
    current_gripper_position=current_gripper,
    pi0_gate=0.1,  # Override when human moves gripper significantly
    absolute_clip=(-1.0, 1.0),  # Clip to robot's expected range
    step_index=0,
)

# Execute merged action (arm from human, gripper from tactile model)
env.step(merged_action)
```

## Complete Modified Version

See `jaelyn_demo_with_tactile.py` for a complete working example that:
- Keeps human control for arm (via SpaceMouse/Keyboard)
- Uses tactile model for gripper control
- Maintains all original functionality (data collection, GUI, etc.)

## Usage

1. **For data collection with tactile-assisted gripper:**
   ```bash
   cd /home/pi0/multi-modal/droid-multi-modal/scripts
   python jaelyn_demo_with_tactile.py
   ```

2. **The tactile model will:**
   - Take wrist camera images (left/right)
   - Take tactile sensor history (last 50 timesteps × 6 channels)
   - Predict gripper delta
   - Override the gripper dimension of human actions
   - Keep all arm joint commands from human input

## Key Parameters

- **`pi0_gate`**: Threshold for when to override gripper. Lower = more aggressive override.
- **`absolute_clip`**: Clips final gripper command to this range. Set to `None` to disable.
- **`step_index`**: Which step from action chunk to use (default: 0).

## Notes

- The tactile model outputs **deltas** (changes), not absolute positions
- The adapter converts delta to absolute position: `target = current_gripper + delta`
- Human still controls arm joints; only gripper is overridden
- If you only have one wrist camera, use the same image for both `image_left` and `image_right`
