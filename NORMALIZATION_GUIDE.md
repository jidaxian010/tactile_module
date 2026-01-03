# Delta Gripper Position Normalization Guide

This guide explains how to normalize `delta_gripper_position` values for ML training.

## Quick Start

### Step 1: Compute Normalization Statistics

First, compute the statistics from your training dataset:

```bash
python compute_normalization_stats.py \
    /home/pi0/multi-modal/data/robomimic/redbull_delta_gripper_filtered_2025_11_21_delta.hdf5 \
    --gripper-key obs/delta_gripper_position \
    --split train \
    --output gripper_norm_stats.json
```

This will create a JSON file with statistics:
```json
{
  "min": -0.039648,
  "max": 0.096916,
  "mean": 0.015420,
  "std": 0.021421,
  "median": 0.013216,
  "abs_max": 0.096916,
  "count": 1197
}
```

### Step 2: Configure Normalization in YAML Config

Add normalization parameters to your config file:

```yaml
robomimic:
  # ... other settings ...
  
  # Enable gripper normalization
  normalize_gripper: true
  gripper_normalization:
    type: zscore  # Options: "zscore", "minmax", or "symmetric"
    
    # For z-score normalization (RECOMMENDED):
    mean: 0.015420342396412576
    std: 0.02142051162104263
    
    # For min-max normalization (alternative):
    # min: -0.03964751958847046
    # max: 0.09691628813743591
    
    # For symmetric normalization (alternative):
    # abs_max: 0.09691628813743591
```

### Step 3: Train with Normalization

Run training as usual:

```bash
python train_tactile_gripper.py --config configs/example_with_normalization.yaml
```

## Normalization Methods

### 1. Z-Score Normalization (Recommended)

**Formula**: `normalized = (x - mean) / std`

**Pros**:
- Centers data at zero (mean = 0)
- Standardizes variance (std = 1)
- Works well with neural networks
- Handles outliers better than min-max

**Config**:
```yaml
gripper_normalization:
  type: zscore
  mean: 0.015420
  std: 0.021421
```

**Result**: Values approximately in range [-2.58, 3.80]

### 2. Min-Max Normalization to [-1, 1]

**Formula**: `normalized = 2 * (x - min) / (max - min) - 1`

**Pros**:
- Guaranteed [-1, 1] range
- Simple and interpretable
- Preserves relative relationships

**Config**:
```yaml
gripper_normalization:
  type: minmax
  min: -0.039648
  max: 0.096916
```

**Result**: Values in range [-1.0, 1.0]

### 3. Symmetric Scaling

**Formula**: `normalized = x / abs_max`

**Pros**:
- Symmetric around zero
- Values mostly in [-1, 1] range
- Simple scaling
- Works well with tanh/sigmoid activations

**Config**:
```yaml
gripper_normalization:
  type: symmetric
  abs_max: 0.096916
```

**Result**: Values approximately in range [-0.41, 1.0]

## Important Notes

1. **Use Training Split Statistics**: Always compute statistics from the **training split only** to avoid data leakage.

2. **Save Statistics**: Save the normalization parameters (mean, std, min, max) - you'll need them for inference.

3. **Consistent Normalization**: Use the **same normalization parameters** during inference/prediction as during training.

4. **Denormalization**: If you need to convert predictions back to original scale:
   - **Z-score**: `original = normalized * std + mean`
   - **Min-max**: `original = (normalized + 1) / 2 * (max - min) + min`
   - **Symmetric**: `original = normalized * abs_max`

## Example: Complete Workflow

```bash
# 1. Compute stats from training data
python compute_normalization_stats.py \
    /path/to/dataset.hdf5 \
    --gripper-key obs/delta_gripper_position \
    --split train \
    --output norm_stats.json

# 2. Update your config.yaml with the stats
# (Edit config file manually or use a script)

# 3. Train with normalization
python train_tactile_gripper.py --config configs/your_config.yaml
```

## Why Normalize?

Even though your delta_gripper_position values are in a reasonable range ([-0.04, 0.10]), normalization is still recommended because:

1. **Gradient Stability**: Normalized inputs help neural networks train more stably
2. **Faster Convergence**: Optimization algorithms work better with normalized features
3. **Consistency**: If other inputs (images, tactile) are normalized, keeping gripper deltas in a different scale can cause issues
4. **Future-Proofing**: Ensures consistency if you add more data with different ranges

## Troubleshooting

**Error: "gripper_mean and gripper_std must be provided for z-score normalization"**
- Make sure you've set both `mean` and `std` in the config when using `type: zscore`

**Error: "gripper_max must be greater than gripper_min"**
- Check that your min/max values are correct (min should be less than max)

**Normalization not working?**
- Check that `normalize_gripper: true` is set in your config
- Verify the normalization parameters match the statistics from your dataset
- Make sure you're using the same parameters for train and val splits
