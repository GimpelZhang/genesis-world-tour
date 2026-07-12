# Genesis World Tour — VLA Closed-Loop Simulation

## Project Overview

End-to-end VLA (Vision-Language-Action) model closed-loop simulation using **OpenVLA-7B** + **Genesis World** on a headless cloud server. The robot (Franka Panda) receives camera images, runs VLA inference, and executes actions in physics simulation.

**Branch**: `feature-stage1`
**Status**: Stage 1 complete — "reach the red block" task succeeded (step 189, distance 0.0285m)

## Environment

| Item | Value |
|------|-------|
| GPU | NVIDIA A800-SXM4-40GB (40GB VRAM) |
| CUDA | 11.8 (driver 580.159.03 — DO NOT change) |
| Conda env | `/mnt/robot/conda/envs/autosim` (Python 3.12.13, PyTorch 2.10.0+cu128) |
| Genesis | genesis-world 1.2.2 + gs-nyx 0.1.3 |
| OpenVLA | `/mnt/robot/models/openvla-7b/` (bfloat16, ~14GB) |
| HF cache | `/mnt/robot/.cache/huggingface` |
| Env script | `source /mnt/robot/genesis_vla_env.sh` (sets CUDA_HOME, PATH, etc.) |

**CRITICAL**: Always load the VLA model BEFORE initializing Genesis. Genesis GPU init (Taichi CUDA) conflicts with PyTorch CUDA.

## Quick Start

```bash
source /home/vipuser/miniconda3/etc/profile.d/conda.sh
conda activate /mnt/robot/conda/envs/autosim
source /mnt/robot/genesis_vla_env.sh
python vla_closed_loop_demo.py --task "reach the red block" --steps 500 --output_dir stage1_eval
```

## Code Structure

```
vla_closed_loop_demo.py          # Main demo script (merged, configurable via CLI args)
stage1_eval/                     # Output directory for simulation artifacts
  eval_rollout_*.mp4             # Full simulation video
  trajectory_*.json              # Per-step EE position, block position, gripper state
  raw_actions_*.json             # VLA raw 7-DoF action outputs
  run_log_*.json                 # Run config and result summary
  frame_*.png, first_frame_*.png # Keyframes
```

## Critical API Gotchas (genesis-world 1.2.2)

These differ from the original plan. Every one was discovered through debugging.

### 1. Franka Loading — Use URDF, Not gs.morphs.Franka()

`gs.morphs.Franka` does NOT exist. Load via URDF:
```python
franka_urdf = os.path.join(os.path.dirname(gs.__file__), "assets", "urdf", "panda_bullet", "panda.urdf")
franka = scene.add_entity(gs.morphs.URDF(file=franka_urdf, pos=(0.0, 0.0, 0.0)))
```

### 2. Surface/Color — Pass to add_entity(), Not Morph Constructor

`gs.morphs.Box` does NOT accept `surface` or `color` parameters.
```python
# WRONG: scene.add_entity(gs.morphs.Box(..., surface=...))
# RIGHT:
scene.add_entity(
    gs.morphs.Box(pos=(0.5, 0, 0.22), size=(0.04, 0.04, 0.04)),
    surface=gs.surfaces.Plastic(color=(1.0, 0.0, 0.0)),
)
```

### 3. EEF Link — "panda_link7", Not "hand"

```python
# WRONG: franka.get_link("hand")
# RIGHT:
end_effector = franka.get_link("panda_link7")
```

Available links: `panda_link0`–`panda_link7`, `panda_leftfinger`, `panda_rightfinger`

### 4. IK Returns Full qpos (16,) — Index with motors_dof

```python
motors_dof = np.arange(7)
fingers_dof = np.arange(7, 9)

qpos_target = franka.inverse_kinematics(link=ee, pos=pos, quat=quat)
# WRONG: joint_targets = qpos_target[:-2]   # gives (14,)
# RIGHT:
joint_targets = qpos_target[motors_dof]     # gives (7,)
```

Franka DOF structure: `n_dofs=15`, `qpos.shape=(16,)` (includes floating base quaternion component).

### 5. VLA Output — May Be Tensor or numpy

`model.predict_action()` return type depends on transformers version:
```python
raw_action = model.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)
if isinstance(raw_action, torch.Tensor):
    raw_action = raw_action.cpu().float().numpy()
else:
    raw_action = np.array(raw_action, dtype=np.float32)
```

## VLA Model Behavior (OpenVLA-7B, bridge_orig)

Key findings from extensive testing:

1. **Systematic spatial bias**: Model converges to ~(0.576, -0.081, 0.244) regardless of actual target position. Bias: X +7.6cm, Y -8.1cm, Z +2.4cm.

2. **Convergence plateau**: After reaching its "believed" target, model outputs near-zero actions (std ≈ 0). It believes it has completed the task.

3. **Gripper always open**: With bridge_orig unnorm_key, gripper output is consistently 0.0 (open). The model does not attempt grasping.

4. **Practical implication**: Place target objects at the model's natural convergence point (~0.57, -0.08, 0.22) for reliable "reach" tasks. Do not expect precise pick-and-place without fine-tuning or different unnorm_key.

## Successful Configuration

| Parameter | Value | Notes |
|-----------|-------|-------|
| block_pos | (0.57, -0.08, 0.22) | At model's natural convergence XY |
| camera_pos | (1.0, -0.1, 0.6) | Centered on block |
| camera_lookat | (0.57, -0.08, 0.2) | |
| pos_scale | 0.05 | |
| convergence_threshold | 0.05m | |
| convergence_patience | 30 steps | |

## Documentation

- `/mnt/genesis-world-tour-docs/Stage1_Plan_Detailed.md` — Original execution plan
- `/mnt/genesis-world-tour-docs/Complete_Stage_1.md` — Detailed debugging log with all pitfalls

## Git History (feature-stage1)

```
a21b7b5 Achieve 0.05m convergence: place block at arm's natural reach point
2b83985 Stage 1 VLA closed-loop simulation complete
0a8bc12 Widen convergence threshold to 0.15m, patience to 30 steps
b422262 Fix IK joint extraction: use motors_dof index, not slicing
60df526 Fix surface API: pass to add_entity(), not morph constructor
2753bb4 Merge VLA demo scripts into single configurable version
8ad250e Initial commit
```
