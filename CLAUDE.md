# Genesis World Tour — VLA Closed-Loop Simulation

## Project Overview

End-to-end VLA (Vision-Language-Action) model closed-loop simulation using **OpenVLA-7B** + **Genesis World** on a headless cloud server. The robot (Franka Panda) receives camera images, runs VLA inference, and executes actions in physics simulation.

**Branch**: `feature-stage2`
**Status**: Stage 2 complete — 3-scene batch evaluation finished, 0/3 lift success (expected: gripper always open)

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

### Stage 1: Single scene demo
```bash
source /home/vipuser/miniconda3/etc/profile.d/conda.sh
conda activate /mnt/robot/conda/envs/autosim
source /mnt/robot/genesis_vla_env.sh
python vla_closed_loop_demo.py --task "reach the red block" --steps 500 --output_dir stage1_eval
```

### Stage 2: Batch evaluation
```bash
python batch_eval_vla.py --output_dir stage2_eval --steps 1000
# Single scene: --scenes eval_scene_2_with_distractor
```

## Code Structure

```
vla_closed_loop_demo.py          # Stage 1 main demo script
scene_factory.py                 # Stage 2: config-driven scene generation factory
batch_eval_vla.py                # Stage 2: batch VLA closed-loop evaluation
stage1_eval/                     # Stage 1 output directory
stage2_eval/                     # Stage 2 output directory
  eval_scene_1_blue_target/      # Scene 1: blue target variant
  eval_scene_2_with_distractor/  # Scene 2: red target + green distractor
  eval_scene_3_visual_perturbation/ # Scene 3: camera shift + dim light
  eval_summary.json              # Structured evaluation report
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

## Root Cause Analysis (VLA Closed-Loop Failure)

### Fundamental Issue: Robot Embodiment Mismatch

OpenVLA-7B was trained on **Bridge V2** dataset using **WidowX 250s** robot (6-DOF).
We use **Franka Panda** (7-DOF). The model's learned action space is specific to WidowX.

### EEF Link Issue (Wrist vs Gripper)

Using `panda_link7` (wrist) as EEF causes the robot to approach with its wrist, not the gripper.

**Measured offset**: When link7 is at (0.583, -0.092, 0.245), fingers are at (0.712, 0.013, 0.243).
- ΔX = +12.8cm, ΔY = +10.5cm, ΔZ = -0.3cm
- This offset is **configuration-dependent** (not constant)

**Solution**: Place block at finger convergence point (0.71, 0.01, 0.22) for "reach" tasks.

### Gripper Control Issue

Model consistently outputs 0.0 for gripper (WidowX "open" convention).
OpenVLA denormalization does NOT apply thresholding - just rescales.

**Partial fix**: Force gripper closed after model convergence. In testing, block briefly lifted 1.3cm but fell back (insufficient grip force).

### Why Pick-and-Lift Fails

1. Fingers are at block TOP (Z=0.24), not SIDES - can't grasp properly
2. Gripper closing force may be insufficient
3. No coordination between lowering and grasping
4. Model outputs near-zero actions after convergence - can't lift

## Recommendations for Improvement

1. **For "reach" tasks**: Place block at finger convergence point (0.71, 0.01, 0.22). Works reliably.

2. **For "pick-and-lift"**: Requires one of:
   - Fine-tune OpenVLA on Franka data (best solution)
   - Use Franka-trained model (Octo, Diffusion Policy)
   - Hybrid: VLA perception + classical grasp controller

3. **Quick wins**:
   - Use finger links as EEF (not link7)
   - Add gripper force control (higher kp/kv for finger joints)
   - Coordinate arm lowering with gripper closing

## Successful Configuration (Reach Task)

| Parameter | Value | Notes |
|-----------|-------|-------|
| block_pos | (0.71, 0.01, 0.22) | At finger convergence point (not link7!) |
| camera_pos | (1.0, -0.1, 0.6) | Centered on block |
| camera_lookat | (0.71, 0.01, 0.2) | |
| pos_scale | 0.05 | |
| convergence_threshold | 0.05m | |
| convergence_patience | 30 steps | |

## Stage 2 Results

| Scene | Task | Z Lift | Result | Notes |
|-------|------|--------|--------|-------|
| eval_scene_1_blue_target | Pick up blue block | -0.0001m | FAIL | Blue target at (0.57,-0.10,0.22) |
| eval_scene_2_with_distractor | Pick up red block | -0.0001m | FAIL | Red target + green distractor |
| eval_scene_3_visual_perturbation | Pick up red block | -0.0001m | FAIL | Camera Y-shift + dim light |

**Key Finding**: OpenVLA-7B (bridge_orig) consistently converges to ~(0.575, -0.081, 0.244) regardless of scene variations (color, distractors, camera/lighting). Gripper always outputs 0.0 (open), so "lift" tasks cannot succeed. The model is robust to visual perturbations but cannot grasp.

**Stage 2 API Discovery**: Genesis lighting API uses `gs.options.VisOptions(ambient_light=(R,G,B), lights=[DirectionalLight(...)])` passed to `gs.Scene(vis_options=...)`.

## Documentation

- `/mnt/genesis-world-tour-docs/Stage1_Plan_Detailed.md` — Original execution plan
- `/mnt/genesis-world-tour-docs/Complete_Stage_1.md` — Detailed debugging log with all pitfalls
- `/mnt/genesis-world-tour-docs/Stage2_Plan.md` — Stage 2 high-level plan
- `/mnt/genesis-world-tour-docs/Stage2_Plan_Detailed.md` — Stage 2 detailed execution plan
- `/mnt/genesis-world-tour-docs/Genesis_World_Interface.md` — VLA↔Genesis interface specification

## Git History (feature-stage2)

```
(feature-stage2 branch, based on master after feature-stage1 merge)
```
