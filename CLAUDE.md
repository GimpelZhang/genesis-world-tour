# Genesis World Tour — VLA Closed-Loop Simulation

## Project Overview

End-to-end VLA (Vision-Language-Action) model closed-loop simulation using **OpenVLA-mcx-card** (Franka fine-tuned) + **Genesis World** on a headless cloud server. The robot (Franka Panda) receives camera images, runs VLA inference, and executes actions in physics simulation.

**Branch**: `feature-stage3` (Stage 3 = `a6c2b88`; Stage 1/2 merged earlier)
**Status**:
- Stage 1 (single-scene reach demo) - functional; dual-camera render (VLA input cam unchanged + wide 640×480 human-view cam for the saved MP4).
- Stage 2 (8-scene VLA batch eval, dual-camera) - complete, 0/8 success (spatial bias: camera perturbation brings arm closer 14.9-27.7cm vs ~35cm baseline; target off convergence point diverges 267cm). Dual-camera render (VLA input cam unchanged + wide 640×480 human-view cam for the saved MP4). verify_stage2.py exit 0.
- Stage 3 (Go2 PPO, 2048 envs × 100 iters) - complete. Reward −0.179 -> +13.24; epoch 0/50/100 MP4s delivered.
- Stage 4 (Franka rigid-deformable + rigid-fluid) - complete, THREE demos:
  - **Cloth** (PBD.Cloth, 2D): red cloth flat on raised table; 4-phase interaction (approach -> press -> sweep-fold -> poke-drag) buckles/folds it. cloth Z-range 0 -> 14.45 cm (folds), 0 penetration.
  - **Sponge** (PBD.Elastic, 3D volumetric): yellow sponge (tetrahedralized box) in a 4-wall tray on the table; 3-phase (approach -> press -> slow shallow release) squeeze, 180 steps = 6s video. Height 5.52 -> ~3 cm (press, ≈2.3 cm compression) -> ~6 cm (release recovery); max pure particle deformation ≈14-16 cm, RMS ≈6 cm, 5 mm table penetration (within 8 mm tolerance), 0 finger penetration. FEM.Solid needs IPC (unreachable) so PBD.Elastic is the only volumetric path.
  - **Glass+Water** (SPH rigid-fluid): transparent glass (URDF, 5 box collision, 20cm tall, 3 kg) holds half-cup SPH water (gs.materials.SPH.Liquid); Franka bumps the -X rim -> glass tips +X -> water spills. Rigid-SPH coupling (LegacyCouplerOptions rigid_sph=True, on by default). dt=4e-4 (SPH stable), particle_size=0.015, stiffness=5000/mu=0.01 (calm water). Push = Jacobian-based kinematic (delta_q=pinv(J[:3][:,motors])@delta_ee) -- fresh IK is inconsistent/penetrating, PD gravity-sags and won't track; 3 kg glass + immediate retract keep the tip from launching the glass off the table; transparent backstop contains it. 3-phase (descent -> knockover push+retract -> spill), 180 frames = 6s. tilt≈175° (knocked over) + spill≈71% + sanity (glass on table z≈0.45, water 99pct<1.5m). verify_stage4.py --demo glass exit 0.
  - All three: verify_stage4.py exit 0 (MP4 + JSON + demo-specific hard gates).

> Stage 3 is a separate RL track (Unitree Go2 quadruped, no VLA). It lives entirely under `stage3/` and must NOT affect Stage 1/2.
> Stage 4 (rigid-deformable coupling) lives under `stage4/` and must NOT affect Stage 1/2/3.

## Environment

| Item | Value |
|------|-------|
| GPU | NVIDIA A800-SXM4-40GB (40GB VRAM) |
| CUDA | 11.8 (driver 580.159.03 — DO NOT change) |
| Conda env | `/mnt/robot/conda/envs/autosim` (Python 3.12.13, PyTorch 2.10.0+cu128) |
| Genesis | genesis-world 1.2.2 + gs-nyx 0.1.3 |
| OpenVLA | `/mnt/robot/models/openvla-mcx-card/` (Franka fine-tuned, bfloat16, ~15GB) |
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
Saves two MP4s: `eval_rollout_*.mp4` (wide 640×480 human-view, pulled back to show the full robot body + table + block) and `eval_rollout_vlaview_*.mp4` (224×224, the unchanged VLA input image). The VLA camera is NOT modified (camera shifts alter model convergence -- see Stage 2); the wide camera is render-only.

### Stage 2: Batch evaluation (8 scenes, dual-camera)
```bash
python batch_eval_vla.py --output_dir stage2_eval_8scene --steps 1000   # 8 scenes x 1000 steps; dual MP4 per scene
# Single scene: --scenes eval_scene_7_camera_elevation
python verify_stage2.py --output_dir stage2_eval_8scene                 # no-image gate (ffprobe + JSON + pixel; exit 0 = pass)
```
Each scene saves `eval_rollout.mp4` (wide 640×480 human-view, pulled back to show robot+table+block) + `eval_rollout_vlaview.mp4` (224×224, the unchanged VLA input image) + trajectory/run_log JSON. 8 scenes: blue_target / with_distractor / visual_perturbation / target_shift / multi_distractor / bright_light / camera_elevation / compound.

### Stage 3: Go2 quadruped PPO training (RL, no VLA)
```bash
cd stage3
python verify_stage3.py          # verification gate (checks MP4s + TB reward)
python run_orchestrator.py       # 5-phase pipeline (0->50->100 train + 3 eval MP4s)
python run_orchestrator.py --dry-run   # print commands only
# Background conda wrapper (background bash tasks don't inherit profile):
bash run_in_env.sh <script> [args]
# VRAM scaling probe before changing num_envs:
bash gradient_test.sh
```

### Stage 4: Franka soft-body + rigid-fluid demos (cloth + sponge + glass)
```bash
cd stage4
# Cloth (PBD.Cloth, 2D): red cloth fold/wrinkle
python cloth_grasp_demo.py --steps 200 --output_dir diagnostics   # 4-phase deformation (approach/press/sweep/poke) + 4 MP4s + JSON + report
# Sponge (PBD.Elastic, 3D volumetric): yellow sponge squeeze
python sponge_squeeze_demo.py --steps 180 --output_dir diagnostics_sponge  # 3-phase (approach/press/release) + 4 MP4s (6s) + JSON + report
# Glass+Water (SPH rigid-fluid): transparent glass of water knocked over
python glass_water_demo.py --frames 180 --output_dir diagnostics_glass  # 3-phase (descent/knockover/spill) + 4 MP4s (6s) + JSON + report
python verify_stage4.py                  # no-image objective gate for ALL THREE demos (exit 0 = pass)
python verify_stage4.py --demo glass     # glass only
python verify_stage4.py --demo sponge    # sponge only
python verify_stage4.py --demo cloth     # cloth only
```

## Code Structure

```
vla_closed_loop_demo.py          # Stage 1 main demo script (dual-camera: VLA input cam + wide human-view cam)
scene_factory.py                 # Stage 2: config-driven scene factory (8 scenes + dual-camera: VLA cam + wide human-view cam)
batch_eval_vla.py                # Stage 2: batch VLA closed-loop eval (dual-MP4 per scene: wide 640x480 + vla-view 224x224)
verify_stage2.py                 # Stage 2: no-image verification gate (ffprobe + JSON + pixel; exit 0 = pass)
stage1_eval/                     # Stage 1 output (wide-view + vla-view MP4s + trajectory JSON)
stage2_eval_8scene/              # Stage 2 output (8 scenes, dual-camera; gitignored)
  eval_scene_1_blue_target/      # Scene 1: blue target, baseline
  eval_scene_2_with_distractor/  # Scene 2: + green distractor
  eval_scene_3_visual_perturbation/ # Scene 3: VLA cam Y-shift + dim light
  eval_scene_4_target_shift/     # Scene 4: target off convergence point
  eval_scene_5_multi_distractor/ # Scene 5: 2 distractors (green + yellow)
  eval_scene_6_bright_light/     # Scene 6: bright ambient + strong directional
  eval_scene_7_camera_elevation/ # Scene 7: VLA cam elevated
  eval_scene_8_compound/         # Scene 8: distractor + VLA cam Y-shift
  eval_summary.json              # Structured evaluation report
stage3/                          # Stage 3: Go2 PPO (RL track, isolated from VLA code)
  go2_env.py                     # Vendored Go2Env + camera_cfg support (pre-build camera)
  go2_train.py                   # get_cfgs()/get_train_cfg() (vendored, unmodified)
  train_subprocess.py            # PPO trainer w/ resume + canonical save (absolute --max_iterations)
  eval_subprocess.py             # Headless MP4 recorder (Nyx camera)
  run_orchestrator.py            # 5-phase scheduler (epoch 0/50/100)
  verify_stage3.py               # Verification gate (ffprobe + TensorBoard reward)
  run_in_env.sh                  # conda+genesis wrapper for background bash tasks
  gradient_test.sh               # VRAM scaling probe (256/512/1024/2048 envs)
  logs/go2-walking/              # CHECKPOINTS + cfgs.pkl + TB events (gitignored)
  rl_visualizations/             # epoch 0/50/100 MP4s (gitignored)
stage4/                          # Stage 4: Franka + PBD soft-body (cloth 2D + sponge 3D) + SPH rigid-fluid (glass) (isolated)
  cloth_grasp_demo.py            # Cloth demo (PBD.Cloth, 2D): IPC->PBD fallback, incremental IK, cdist metric
  sponge_squeeze_demo.py         # Sponge demo (PBD.Elastic, 3D volumetric): tetrahedralized box, 4-wall tray, squeeze
  glass_water_demo.py            # Glass+water demo (SPH.Liquid rigid-fluid): URDF glass, Jacobian kinematic push, knockover+spill
  glass_cup.urdf                 # Procedural transparent glass (5 box collision: bottom+4 walls, 20cm tall, 3 kg)
  verify_stage4.py               # No-image verification gate for ALL THREE demos (ffprobe + JSON + demo-specific gates)
  meshes/cloth.obj               # Procedural 16x16 cloth (256 verts, committed)
  diagnostics/                   # Cloth MP4s + penetration JSON + report.md (gitignored)
  diagnostics_sponge/            # Sponge MP4s + deform JSON + report.md (gitignored)
  diagnostics_glass/             # Glass MP4s + spill/knockover JSON + report.md (gitignored)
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

### 6. Stage 3 / Go2 RL Gotchas (rsl-rl-lib 5.0.1 + genesis 1.2.2)

Verified during Stage 3 execution. See `Complete_Stage_3.md` §3-§9 for full pitfall log.

- **rsl-rl uses 0-BASED iteration indexing**: `runner.learn(num_learning_iterations=N)` runs `for it in range(start_it, start_it+N)` -> final autosave is `model_{start_it+N-1}.pt`, NOT `model_{start_it+N}.pt`. To get a canonical `model_100.pt`, set `runner.current_learning_iteration = max_iterations` then `runner.save(path)` explicitly after `learn()`.
- **`OnPolicyRunner.load(path)` returns `loaded_dict["infos"]`** (None), NOT the model dict. Read `iter` directly: `d = torch.load(ckpt, weights_only=False, map_location=device); loaded_iter = int(d.get("iter",0))`.
- **Resume uses ABSOLUTE target**: `--max_iterations 100 --resume` computes `delta = max_iterations - loaded_iter` internally. Do NOT pass delta.
- **Camera must be added BEFORE `scene.build()`**: `Scene.add_camera` is `@gs.assert_unbuilt`. `Go2Env.__init__` calls `scene.build()` internally, so pass `camera_cfg=...` into the constructor (added in `go2_env.py`); `env.scene.add_camera()` post-build raises "Scene is already built".
- **`Camera.render(rgb=True)` returns a 4-tuple `(rgb, depth, seg, normal)`**, not an ndarray. Unpack: `frame = cam.render(rgb=True); frame = frame[0] if isinstance(frame, tuple) else frame`.
- **Inference policy wants the FULL TensorDict**: `action = policy(obs)`, NOT `policy(obs["policy"])` (`MLPModel.get_latent` indexes obs by group name itself).
- **ffprobe reports `mp4v` fourcc as `mpeg4`**: codec whitelist must include both `mp4v` and `mpeg4`.
- **Background bash tasks don't inherit conda/profile**: source conda + genesis env inline, or use `run_in_env.sh`.

### 7. Stage 4 / SPH rigid-fluid Gotchas (genesis 1.2.2)

Verified during Stage 4 glass+water execution. See `Complete_Stage_4.md` §14 for the full pitfall log.

- **Rigid-SPH coupling is ON by default**: `gs.options.LegacyCouplerOptions(rigid_sph=True)` (no need to enable). `gs.materials.SPH.Liquid(rho, stiffness, exponent, mu, gamma, sampler)` is the fluid; `gs.morphs.Box` + material -> SPHEntity (particles sampled on a regular grid). A rigid glass (URDF) holds the SPH water; knock it over -> water spills.
- **SPH stable timestep <= 4e-4**: at dt=2e-3 the water EXPLODES (particles hit the domain bounds). Use `SimOptions(dt=4e-4)`. For a 6s video at 30 fps, render every K sim steps (`STEPS_PER_FRAME=28` -> ~2s sim over 180 frames).
- **`set_dofs_position` (kinematic) per-step does NOT freeze other rigid bodies** (the glass still simulates -- it settles to rest on the table) BUT a kinematic push is INFINITELY STIFF and launches the glass off the table. `control_dofs_position` (PD) is compliant (no launch) but does NOT track a Jacobian +X target (gravity-sags, the finger drifts -X). -> The push uses a Jacobian-based KINEMATIC step (`delta_q = pinv(J[:3][:, motors]) @ delta_ee`) which tracks +X; a 3 kg glass + an immediate retract keep the tip from launching the glass off the table; a transparent backstop contains it.
- **`inverse_kinematics(target, quat)` is INCONSISTENT across runs** (a larger +X push target sometimes yields a config whose finger never reaches the glass) and, without `init_qpos=`, returns a DIFFERENT joint solution whose forearm (link4) penetrates the glass and launches it. -> Use the Jacobian, not fresh IK, for the push.
- **`get_jacobian(link)` is `(6, n_dofs)`** with rows 0:3 = LINEAR, 3:6 = angular. It is `(6, 15)` for the Franka but only the 7 arm columns (`J[:3][:, motors]`) must be pseudo-inverted -- inverting all 15 then dropping the 8 non-motor deltas moves the finger the WRONG way. Requires `morph.requires_jac_and_IK=True` on the URDF.
- **The Franka wrist (link7) is bulky and inherently penetrates a 20cm glass when the finger reaches the rim** -- "碰倒" (knock over) is realized as a bump. Keep the arm HIGH (wrist clear of the glass) during the pre-roll so the water settles with the glass upright; the descent + push happen in the recorded PD/kinematic phases.
- **SPH water explodes if the water box overlaps the glass bottom plate on spawn** (box z-min must be > plate top z) OR if the arm descends kinematically too fast (sudden motion perturbs SPH). Use a calm PD descent. `mu` (viscosity) REDUCES the stable dt -- keep mu=0.01; calm the water via low `stiffness` (5000) instead.
- **Knockover metric**: `cup tilt = acos(1 - 2*(qx^2+qy^2))` from `glass.get_quat()`. **Spill metric**: `water_table_fraction` = particles with `z < table_top + 5mm`. Use the 99th-percentile water z (not max) for the sanity check -- a knockover legitimately splashes a few particles high.
- **SPH water renders as PARTICLE BALLS by default** (`surface.vis_mode="particle"`) -- each particle a small sphere. For a smooth continuous water surface, set `vis_mode="recon"` on the water surface (`gs.surfaces.Plastic(color=..., vis_mode="recon")`). The recon backend is `pysplashsurf` (NOT `splashsurf`/`openvdb`; `openvdb` is Py3.9-only) -- already installed, numpy 1.26.4-safe (no pyuipc-style breakage). It runs inline per frame (`pysplashsurf.reconstruction_pipeline` + `malloc_trim`, no subprocess fork -> CUDA-safe). Render-only: physics/metrics unchanged. Verified by pixel connectedness (recon = few large blobs; particle = hundreds of small dots).

## VLA Model Behavior

### OpenVLA-7B (bridge_orig)

Key findings from extensive testing:

1. **Systematic spatial bias**: Model converges to ~(0.576, -0.081, 0.244) regardless of actual target position. Bias: X +7.6cm, Y -8.1cm, Z +2.4cm.

2. **Convergence plateau**: After reaching its "believed" target, model outputs near-zero actions (std ≈ 0). It believes it has completed the task.

3. **Gripper always open**: With bridge_orig unnorm_key, gripper output is consistently 0.0 (open). The model does not attempt grasping.

4. **Practical implication**: Place target objects at the model's natural convergence point (~0.57, -0.08, 0.22) for reliable "reach" tasks. Do not expect precise pick-and-place without fine-tuning or different unnorm_key.

### OpenVLA-mcx-card (Franka fine-tuned, bridge_orig)

Stage 2 batch evaluation (2026-07-19):

1. **Approach-then-diverge**: Model approaches block to ~12-15cm around step 160-180, then diverges away to 27-35cm. The fine-tuning improved approach accuracy but did NOT fix the spatial bias.

2. **Different convergence points**: Scenes 1&2 converge to finger ~(0.25, 0.01, 0.07), scene 3 (camera shift) converges to ~(0.37, 0.07, 0.29). The convergence point is sensitive to camera parameters.

3. **Gripper always open**: Model outputs gripper=1.0 (bridge_orig "open" convention). Same issue as openvla-7b.

4. **Brief block contact in scene 3**: At step 320, block Z lifted 0.44cm briefly — the only observed physical interaction across all scenes. Suggests camera shift may help the model get closer.

5. **Fundamental limitation**: Both models share the same core issue — they were trained on WidowX 250s (6-DOF) and transfer poorly to Franka Panda (7-DOF). The action space mapping is fundamentally incorrect.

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

## Stage 2 Results (openvla-mcx-card, bridge_orig) - 8-scene dual-camera re-execution (2026-07-25)

| Scene | Axis | Final Touch Dist | Z Lift | Result |
|-------|------|------------------|--------|--------|
| eval_scene_1_blue_target | baseline | 35.6cm | -0.01cm | FAIL |
| eval_scene_2_with_distractor | single distractor | 34.9cm | -0.01cm | FAIL |
| eval_scene_3_visual_perturbation | VLA cam Y-shift + dim | 27.7cm | -0.11cm | FAIL |
| eval_scene_4_target_shift | target off convergence pt | 267.4cm | -0.01cm | FAIL |
| eval_scene_5_multi_distractor | 2 distractors (clutter) | 34.7cm | -0.01cm | FAIL |
| eval_scene_6_bright_light | bright ambient + dir | 34.6cm | -0.01cm | FAIL |
| eval_scene_7_camera_elevation | VLA cam elevated | 14.9cm | -0.02cm | FAIL |
| eval_scene_8_compound | distractor + cam Y-shift | 18.6cm | -0.02cm | FAIL |

(Original 3-scene run 2026-07-19 reproduced: scenes 1/2/3 touch dist 35.0/35.5/27.3cm -> 35.6/34.9/27.7cm. Approach-then-diverge at step ~160-180, unchanged.)

**Key Findings (mcx-card model, 8-scene)**:
1. **Approach-then-diverge pattern**: Model approaches the block (step 160-180) then diverges and plateaus. All 8 scenes FAIL pick-and-lift (z_lift ≈ 0, gripper never closes).
2. **Camera perturbation brings the arm CLOSER** (NEW): scenes with a shifted/elevated VLA cam end up much closer to the block — scene 7 (elevation) 14.9cm, scene 8 (compound, Y-shift) 18.6cm, scene 3 (Y-shift+dim) 27.7cm — vs ~35cm for the unperturbed baseline (scenes 1/2/5/6). Camera shifts alter the model's convergence point (toward the block here), reproducing the scene-3 effect at 8-scene scale.
3. **Target off the convergence point diverges wildly** (NEW): scene 4 (target moved to (0.65,0.05), off the model's natural (0.57,-0.08) convergence point) diverges to 267cm — the model wanders far when the target is not at its biased convergence location.
4. **Distractors/clutter/lighting have little effect**: scenes 2/5 (distractors) and 6 (bright light) match the baseline ~35cm — the model ignores visual clutter and lighting, converging to the same biased point.
5. **Spatial bias unchanged**: mcx-card fine-tuning did NOT fix the fundamental spatial bias; the model converges to its biased location regardless of the actual target.
6. **Gripper always open**: Model outputs gripper=1.0 (bridge_orig "open"). GripperController keeps gripper open during APPROACH since the finger never gets within grasp_dist (6cm).
7. **Dual-camera verified (no image viewing)**: verify_stage2.py exit 0 — 8 wide MP4s (640×480) + 8 vla-view MP4s (224×224), 1000 frames each; wide keyframe blue-block detected in all 8 (block 81x smaller in wide than vla = pulled back); VLA inference uses ONLY the 224×224 cam (wide cam render-only, model input unchanged).

**Stage 2 API Discovery**: Genesis lighting API uses `gs.options.VisOptions(ambient_light=(R,G,B), lights=[DirectionalLight(...)])` passed to `gs.Scene(vis_options=...)`.

## Stage 3 Results (Go2 PPO, 2048 envs × 100 iters)

| Metric | Value |
|--------|-------|
| num_envs / iters | 2048 × 100 (massively-parallel PPO) |
| Throughput | 151,839 steps/sec @ 2048 envs (no OOM on 40GB A800) |
| mean_reward | −0.179 (epoch 0) -> +13.24 (epoch 100) |
| episode_length | 19 (epoch 0) -> 997 (epoch 100) |
| Checkpoints | `model_0.pt`, `model_50.pt`, `model_100.pt` (canonical) |
| MP4s | `eval_epoch_0_untrained.mp4`, `eval_epoch_50_mid.mp4`, `eval_epoch_100_final.mp4` (640×480, 400 frames, 8s, mpeg4) |
| Verify gate | `verify_stage3.py` exit 0 (ffprobe + TB reward-improvement check) |

**Key findings (Stage 3)**:
1. **2048 envs fit 40GB A800** without fallback - verified via `gradient_test.sh` (256/512/1024/2048 all OK, VRAM steady ~40437 MiB).
2. **Process isolation architecture**: each subprocess (`train_subprocess.py`/`eval_subprocess.py`) calls `gs.init(backend=gs.gpu)` independently for separate CUDA contexts; orchestrator drives them via `subprocess.run(cwd=stage3/, check=True)`.
3. **5 real pitfalls in the plan's reference code** (off-by-one checkpoint naming, `load()` return type, camera-before-build, render tuple, inference obs) - all caught by smoke tests BEFORE the full run. Documented in `Complete_Stage_3.md`.
4. **Stage 1/2 isolation**: Stage 3 source lives entirely under `stage3/`; Stage 1/2 scripts untouched and still compile.

## Stage 4 Results — Cloth (PBD.Cloth, 2D deformation, 200 steps)

| Metric | Value |
|--------|-------|
| Physics | PBD cloth (IPC unreachable; try/except falls back to PBD) |
| Cloth | procedural 16x16 obj -> 965 particles, RED surface, flat on raised table (top Z=0.40) |
| Interaction | 4-phase deterministic (approach 30 -> press 40 -> sweep-fold 80 -> poke-drag 50) via incremental IK + Stage-1 PD gains |
| Deformation metric | cloth particle Z std/range per frame -> cloth_penetration_log.json |
| cloth Z-range (fold amplitude) | 0 cm (flat) -> 14.45 cm (folded); max 41.57 cm |
| cloth Z-std | 0 mm (flat) -> 26.7 mm (folded) |
| max_penetration_depth | 0.000 mm (PASS, 0 penetrating frames; PBD non-IPC) |
| MP4s | 4 x 640x480 @mpeg4 (approach/press+sweep/lift/... full, 8.3s full sequence) |
| Verify gate | verify_stage4.py exit 0 (MP4 structure + JSON + penetration hard gate + deformation Z-range>=3cm hard gate) |

**Key findings (Stage 4)**:
1. **IPC unreachable, PBD is the only cloth path** (import uipc ModuleNotFoundError; installing pyuipc pulls numpy 2.5.1 -> numba ImportError -> genesis breaks). PBD gs.materials.PBD.Cloth has NO thickness field (that's FEM.Cloth); penetration tolerance is an empirical constant.
2. **get_contacts(with_entity=cloth) FAILS for PBD cloth** (AttributeError: 'PBD2DEntity' object has no attribute 'geom_start'). Use torch.cdist(link.get_verts(), cloth.get_particles_pos()) instead (verified).
3. **IK on panda_bullet URDF diverges on large jumps / fixed quats**: qpos0 link7 is at Z=1.03 "pointing up"; IK to a desk-level target with a fixed quat sends the EEF to [5,-250,-140]. Only the **evolving quat** (current_quat=ee.get_quat() re-read each step, Stage-1 style) converges, within Z~0.4-0.7 -> cloth placed on a **raised table** to enter the reachable workspace.
4. **panda_bullet gripper closes with a forward+down sweep, not a parallel clamp** (13 probes): pinching a flat cloth from above pushes it DOWN, so grasp-and-lift is kinematically infeasible. **Pivot**: the demo goal is now cloth **deformation** (fold/wrinkle), not lift -- pressing+sweeping open fingers across the cloth buckles it (verified: flat cloth Z-range 0 -> 14.45 cm). This directly demonstrates Genesis PBD soft-body capability.
5. **Deformation is visible in render** (pixel-sampled, no image viewing): red-pixel coverage drops 36.6% -> 14.8% from flat to folded phase as the cloth buckles into 3D folds.
6. **Stage 1/2/3 isolation**: Stage 4 source lives under stage4/; Stage 1/2/3 scripts untouched and still compile; no pyuipc installed (numpy stays 1.26.4).

## Stage 4 Results — Sponge (PBD.Elastic, 3D volumetric squeeze, 80 steps)

| Metric | Value |
|--------|-------|
| Physics | PBD.Elastic (PBD3DEntity); FEM.Solid needs IPC (unreachable) so PBD is the only volumetric path |
| Sponge | `gs.morphs.Box(10x10x7cm)` + `gs.materials.PBD.Elastic` -> tetgen tetrahedralizes to ~806 particles; YELLOW surface; in a 4-wall fixed tray on the raised table |
| Interaction | 3-phase deterministic (approach 80 -> press 50 -> slow shallow release 50), 180 steps = 6s video, via incremental IK + Stage-1 PD gains |
| Deformation metric | particle displacement from rest (max + RMS, raw + bulk-subtracted "pure") per frame -> sponge_deform_log.json |
| sponge height (press / recovery) | 5.52 cm (rest) -> ~3 cm (press, ≈2.3 cm compression) -> ~6 cm (slow release recovery); max pure deformation ≈14-16 cm, RMS ≈6 cm |
| max_penetration_depth | 5.00 mm table (0 mm finger); tolerance 8 mm (PBD3D soft contact, non-IPC) -> PASS |
| MP4s | 4 x 640x480 @mpeg4 (approach / press / release / full, 6.00s full sequence); transparent tray walls (opacity=0.12) + side camera on +Y keep the sponge visible throughout (>=611 yellow px) so the compression is visible |
| Verify gate | verify_stage4.py --demo sponge exit 0 (MP4 + JSON + penetration<=8mm + pure deformation>=1.5cm) |

**Key findings (Stage 4 sponge)**:
1. **FEM.Solid CANNOT do rigid-deformable coupling without IPC** (`fem_solver.py` L975: without `IPCCoupler`, the FEM solver only integrates internal forces -- no rigid contact; the finger passes through). IPC is unreachable (pyuipc breaks env). -> `gs.materials.PBD.Elastic` (PBD3DEntity) is the ONLY working volumetric deformable path; PBD-rigid coupling works (same solver family as the cloth).
2. **Volumetric PBD.Elastic via `gs.morphs.Box` + TetGenMixin**: Genesis tetrahedralizes the box internally (no external mesh needed); ~806 particles from a 10x10x7cm box with `maxvolume=1e-6`.
3. **PBD3D sponge is SOFT**: under its own weight it self-collapses (7cm -> 5.5cm at rest with rho=200, dt=5e-3, moderate compliance); pressed too deep it penetrates the rigid table / explodes (PBD contact softness). Press depth is bounded (~z=0.508) and an 8mm penetration tolerance is used honestly.
4. **panda_bullet fingertip press has a lateral force component** (same forward+down kinematic quirk as the cloth) that launches an unconstrained sponge across the table. -> sponge sits in a **4-wall fixed tray** that absorbs lateral force so the press goes into deformation, not sliding.
5. **Hold escapes; a fast/full release escapes; a SLOW SHALLOW release recovers cleanly**: sustaining pressure extrudes the sponge UP and over the 8cm walls; a fast/full release lets stored elastic energy bounce the asymmetrically-compressed sponge out. But a slow + shallow release (lift ~2cm over 50 steps, ~0.4mm/step) relaxes the sponge quasi-statically -- it recovers to near rest (final_h ~6cm vs rest 5.52cm) without escaping. -> demo is 3-phase (approach -> press -> slow release), 180 steps = 6s video.
6. **Transparent tray walls + side camera solve occlusion**: the bulky Franka arm/gripper-hand occludes the sponge from side angles, and the opaque 8cm tray walls block the side profile. Fix: make the 4 walls transparent (`gs.surfaces.Plastic(color=..., opacity=0.12)` -- the `Surface` base class has an `opacity` shortcut) and place the camera on +Y (the arm approaches from +X/-Y, behind the sponge from this view, so it doesn't occlude the near face). The sponge stays visible throughout (>=611 yellow px) and the height compression is visible on the near face. (Earlier top-down camera kept the sponge visible but didn't show the compression profile.)
7. **Deformation is visible in render** (pixel-sampled, no image viewing): yellow-pixel coverage stays >=208 px throughout the press (2500 at rest) as the sponge compresses/bulges under the fingertips.
8. **Stage 1/2/3 + cloth isolation**: sponge source is a NEW file `sponge_squeeze_demo.py`; `cloth_grasp_demo.py` is UNCHANGED; Stage 1/2/3 scripts untouched and still compile; no pyuipc installed.

## Documentation

- `/mnt/genesis-world-tour-docs/Stage1_Plan_Detailed.md` — Original execution plan
- `/mnt/genesis-world-tour-docs/Complete_Stage_1.md` — Detailed debugging log with all pitfalls
- `/mnt/genesis-world-tour-docs/Stage2_Plan.md` — Stage 2 high-level plan
- `/mnt/genesis-world-tour-docs/Stage2_Plan_Detailed.md` — Stage 2 detailed execution plan
- `/mnt/genesis-world-tour-docs/Genesis_World_Interface.md` — VLA↔Genesis interface specification

- `/mnt/genesis-world-tour-docs/Stage4_Plan.md` - Stage 4 high-level plan
- `/mnt/genesis-world-tour-docs/Stage4_Plan_Detailed.md` - Stage 4 detailed execution plan (Lead-reviewed, verified against genesis 1.2.2)

## Git History

```
feature-stage1-output branch (Stage 1: wide human-view camera ef889b1; Stage 2: 8-scene dual-cam 441b6c0; branched from feature-stage4)
  441b6c0 Stage 2: 8-scene dual-camera batch eval (wide human-view + VLA-view MP4s)
  ef889b1 Stage 1: add wide human-view camera for saved MP4 (VLA input cam unchanged)

feature-stage4 branch (Stage 4: cloth a9807eb, sponge ad4cfcc, glass a1c310f + recon 457b450)
  457b450 Stage 4 glass: render SPH water as smooth surface (vis_mode=recon) instead of particle balls
  a1c310f Stage 4: add transparent glass+water SPH rigid-fluid knockover demo
  30c22ec Stage 4 sponge: lengthen squeeze video to 6s (3-phase 180-step + slow release)
  3cdd5cb Stage 4 sponge: transparent tray walls + side camera for visible compression
  afc06d2 docs: add sponge commit to CLAUDE.md git history
  ad4cfcc Stage 4: add yellow PBD.Elastic sponge squeeze demo (3D volumetric soft-body)
  4c9adc1 Stage 4: pivot demo goal to cloth deformation (fold/wrinkle) for soft-body showcase
  1908ca0 Stage 4: give the cloth an explicit red surface for visual identifiability
  a9807eb Stage 4: Franka rigid-deformable PBD cloth grasp demo + verification gate
  49e2763 docs: update CLAUDE.md with Stage 3 completion
  a6c2b88 Stage 3: massively-parallel Go2 PPO (2048 envs x 100 iters) + epoch 0/50/100 MP4
  579e43e Merge feature-stage2: Stage 2 batch evaluation (openvla-mcx-card)
  26d7289 Stage 2: rewrite scene_factory + batch_eval for openvla-mcx-card
  (Stage 1 work merged earlier on master)
```
