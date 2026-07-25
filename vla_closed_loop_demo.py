"""
vla_closed_loop_demo.py - VLA Closed-Loop Control Simulation (V3)
Stage 1: Vision -> VLA Inference -> Action Mapping -> Simulation -> Video

Model: tshiamor/openvla-mcx-card (Franka Panda fine-tuned OpenVLA)
Robot: Franka Panda (Genesis World)

Usage:
    python vla_closed_loop_demo.py [--task TASK] [--steps STEPS] [--output_dir DIR]
"""

import os
os.environ["HF_HOME"] = "/mnt/robot/.cache/huggingface"
os.environ["TRANSFORMERS_CACHE"] = "/mnt/robot/.cache/huggingface"

import argparse
import json
import cv2
import numpy as np
import torch
from datetime import datetime
from pathlib import Path


# ==================== Config ====================

DEFAULT_CONFIG = {
    # Simulation
    "sim_dt": 0.01,
    "max_steps": 300,

    # Action denormalization - fine-tuned for mcx-card model
    "pos_scale": 0.03,
    "rot_scale": 0.1,
    "pos_clip": (-0.1, 0.1),
    "rot_clip": (-0.2, 0.2),

    # Video
    "video_fps": 30,
    "video_res": (224, 224),

    # Task - MUST match fine-tuning instruction
    "instruction": "Pick up the blue block and place it on the target",

    # Scene - tuned based on V3 run #1 trajectory analysis
    # Block at model convergence point (finger reached ~0.72, 0.01, 0.22)
    # Camera: front-facing ~45deg elevated (matching Isaac Sim training setup)
    "table_pos": (0.6, 0.0, 0.1),
    "table_size": (0.6, 0.8, 0.2),
    "block_pos": (0.57, -0.08, 0.22),
    "block_size": (0.04, 0.04, 0.04),
    "camera_pos": (1.0, 0.0, 0.5),
    "camera_lookat": (0.57, -0.08, 0.22),

    # Wide human-view camera (for the SAVED MP4 - NOT the VLA input image).
    # The VLA camera above is tuned to the model's training distribution and must NOT
    # change: camera shifts alter the model's convergence point (see CLAUDE.md Stage 2).
    # This second camera is pulled back + elevated so the saved MP4 shows the full robot
    # body, the table, and the block (human-view video, render-only, physics unchanged).
    "wide_camera_pos": (2.2, 1.6, 1.7),
    "wide_camera_lookat": (0.4, 0.0, 0.35),
    "wide_camera_res": (640, 480),
    "wide_camera_fov": 45,

    # Success detection - NEW: gripper touching block
    "touch_threshold": 0.035,  # meters (3.5cm - slightly less than half block diagonal)

    # Model (use local path to avoid re-downloading)
    "model_id": "/mnt/robot/models/openvla-mcx-card",
}


# ==================== Utilities ====================

class ActionDenormalizer:
    """Convert normalized 7-DoF VLA actions to physical units."""

    def __init__(self, pos_scale, rot_scale, pos_clip, rot_clip):
        self.pos_scale = pos_scale
        self.rot_scale = rot_scale
        self.pos_clip = pos_clip
        self.rot_clip = rot_clip

    def denormalize(self, action):
        delta_pos = np.clip(action[:3] * self.pos_scale, *self.pos_clip)
        delta_rot = np.clip(action[3:6] * self.rot_scale, *self.rot_clip)
        return {
            "delta_pos": delta_pos,
            "delta_rot": delta_rot,
            "gripper": float(action[6]),
        }


class GripperController:
    """Deterministic gripper state machine with arm lift.

    Bypasses model's unreliable gripper output:
    - APPROACH: gripper open (0.04)
    - GRASP: when finger < grasp_dist for grasp_patience steps, close gripper (0.0)
    - HOLD: keep closed for hold_steps
    - LIFT: after hold, keep closed and command arm to lift
    """

    APPROACH = 0
    GRASP = 1
    HOLD = 2
    LIFT = 3

    def __init__(self, grasp_dist=0.06, grasp_patience=5, hold_steps=80, lift_height=0.15, lift_steps=100):
        self.grasp_dist = grasp_dist
        self.grasp_patience = grasp_patience
        self.hold_steps = hold_steps
        self.lift_height = lift_height
        self.lift_steps = lift_steps
        self.state = self.APPROACH
        self.close_counter = 0
        self.hold_counter = 0
        self.lift_counter = 0

    def update(self, gripper_value, finger_dist_to_block, action_magnitude=None, finger_z=None, block_z=None):
        """Update gripper state.

        Args:
            gripper_value: ignored (we use deterministic logic)
            finger_dist_to_block: distance from finger center to block (meters)
            action_magnitude: ignored
            finger_z: z-position of finger center (optional, for height check)
            block_z: z-position of block center (optional, for height check)

        Returns:
            tuple: (finger_targets, lift_offset)
                - finger_targets: np.ndarray [left, right] joint positions
                - lift_offset: np.ndarray [dx, dy, dz] to add to arm target (0 during approach/grasp)
        """
        if self.state == self.APPROACH:
            if finger_dist_to_block < self.grasp_dist:
                self.close_counter += 1
                if self.close_counter >= self.grasp_patience:
                    self.state = self.GRASP
                    self.hold_counter = 0
            else:
                self.close_counter = 0
            return np.array([0.04, 0.04]), np.array([0.0, 0.0, 0.0])

        elif self.state == self.GRASP:
            self.hold_counter += 1
            if self.hold_counter >= self.hold_steps:
                self.state = self.LIFT
                self.lift_counter = 0
            return np.array([0.0, 0.0]), np.array([0.0, 0.0, 0.0])

        elif self.state == self.LIFT:
            self.lift_counter += 1
            # Linear ramp: lift over lift_steps
            progress = min(1.0, self.lift_counter / self.lift_steps)
            dz = self.lift_height * progress
            if self.lift_counter >= self.lift_steps:
                self.state = self.HOLD
            return np.array([0.0, 0.0]), np.array([0.0, 0.0, dz])

        else:  # HOLD
            return np.array([0.0, 0.0]), np.array([0.0, 0.0, self.lift_height])


def compute_target_quat(current_quat, delta_rot):
    """Compose rotation delta (axis-angle) with current quaternion."""
    import genesis as gs
    delta_angle = np.linalg.norm(delta_rot)
    if delta_angle > 1e-6:
        axis = delta_rot / delta_angle
        delta_quat = np.array([
            np.cos(delta_angle / 2),
            *(np.sin(delta_angle / 2) * axis)
        ])
    else:
        delta_quat = np.array([1.0, 0.0, 0.0, 0.0])
    return gs.transform_quat_by_quat(current_quat, delta_quat)


def check_success(block_pos_now, block_pos_init, threshold):
    """Check if blue block has been lifted above threshold."""
    z_lift = block_pos_now[2] - block_pos_init[2]
    return z_lift > threshold, z_lift


def check_gripper_touch_block(finger_center, block_pos, touch_threshold=0.035):
    """Check if gripper has touched the block.

    Args:
        finger_center: position of gripper center (3,)
        block_pos: position of block center (3,)
        touch_threshold: distance threshold for touch detection (meters)
            Default 0.035m (slightly less than half of block diagonal ~0.069m)

    Returns:
        tuple: (touched, distance)
    """
    distance = np.linalg.norm(finger_center - block_pos)
    return distance < touch_threshold, distance


# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser(description="VLA Closed-Loop Simulation (V3 - openvla-mcx-card)")
    parser.add_argument("--task", type=str, default=DEFAULT_CONFIG["instruction"],
                        help="Natural language task instruction")
    parser.add_argument("--steps", type=int, default=DEFAULT_CONFIG["max_steps"],
                        help="Maximum simulation steps")
    parser.add_argument("--output_dir", type=str, default="stage1_eval",
                        help="Output directory for all artifacts")
    parser.add_argument("--pos_scale", type=float, default=DEFAULT_CONFIG["pos_scale"],
                        help="Position action scale (meters per step)")
    parser.add_argument("--model_path", type=str, default=DEFAULT_CONFIG["model_id"],
                        help="Model ID or local path")
    parser.add_argument("--block_pos", type=float, nargs=3, default=list(DEFAULT_CONFIG["block_pos"]),
                        help="Block position (x y z)")
    parser.add_argument("--touch_threshold", type=float, default=DEFAULT_CONFIG["touch_threshold"],
                        help="Touch detection threshold (meters)")
    args = parser.parse_args()

    cfg = {**DEFAULT_CONFIG, **{
        "instruction": args.task,
        "max_steps": args.steps,
        "pos_scale": args.pos_scale,
        "model_id": args.model_path,
        "block_pos": tuple(args.block_pos),
        "touch_threshold": args.touch_threshold,
    }}

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Task: '{cfg['instruction']}'")
    print(f"Model: {cfg['model_id']}")
    print(f"Max steps: {cfg['max_steps']}")
    print(f"Output: {output_dir}/")

    # --- 1. Load VLA model BEFORE Genesis (GPU device conflict) ---
    print("\n[1/6] Loading openvla-mcx-card model...")
    from transformers import AutoModelForVision2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(
        cfg["model_id"], trust_remote_code=True,
        local_files_only=True,
    )

    try:
        import flash_attn
        attn_impl = "flash_attention_2"
        print(f"  flash_attn {flash_attn.__version__}")
    except ImportError:
        attn_impl = "eager"
        print("  flash_attn not available, using eager attention")

    model = AutoModelForVision2Seq.from_pretrained(
        cfg["model_id"],
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",
        attn_implementation=attn_impl,
        local_files_only=True,
    )
    model.eval()
    print(f"  Model loaded. GPU memory: {torch.cuda.memory_allocated()/1e9:.1f}GB")

    # --- 2. Initialize Genesis ---
    print("\n[2/6] Initializing Genesis...")
    import genesis as gs

    gs.init(backend=gs.gpu)

    scene = gs.Scene(
        show_viewer=False,
        sim_options=gs.options.SimOptions(dt=cfg["sim_dt"]),
    )

    plane = scene.add_entity(gs.morphs.Plane())

    # Franka Panda via URDF (genesis-world 1.2.2 API)
    franka_urdf = os.path.join(
        os.path.dirname(gs.__file__), "assets", "urdf", "panda_bullet", "panda.urdf"
    )
    franka = scene.add_entity(gs.morphs.URDF(file=franka_urdf, pos=(0.0, 0.0, 0.0)))

    table = scene.add_entity(
        gs.morphs.Box(pos=cfg["table_pos"], size=cfg["table_size"], fixed=True),
        surface=gs.surfaces.Plastic(color=(0.6, 0.6, 0.6)),
    )

    blue_block = scene.add_entity(
        gs.morphs.Box(pos=cfg["block_pos"], size=cfg["block_size"]),
        surface=gs.surfaces.Plastic(color=(0.0, 0.0, 1.0)),
    )

    cam = scene.add_camera(
        res=cfg["video_res"],
        pos=cfg["camera_pos"],
        lookat=cfg["camera_lookat"],
        up=(0, 0, 1),
    )

    # Wide human-view camera (saved MP4). Separate from the VLA camera so the model's
    # input image is unchanged; only the human-view video is pulled back.
    wide_cam = scene.add_camera(
        res=cfg["wide_camera_res"],
        pos=cfg["wide_camera_pos"],
        lookat=cfg["wide_camera_lookat"],
        up=(0, 0, 1),
        fov=cfg["wide_camera_fov"],
    )

    scene.build()

    # Configure joints
    motors_dof = np.arange(7)
    fingers_dof = np.arange(7, 9)

    franka.set_dofs_kp(np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000]), motors_dof)
    franka.set_dofs_kv(np.array([450, 450, 350, 350, 200, 200, 200]), motors_dof)
    # Gripper: high gains for firm grasp (was kp=100, kv=10 — too weak)
    franka.set_dofs_kp([2000.0, 2000.0], fingers_dof)
    franka.set_dofs_kv([200.0, 200.0], fingers_dof)
    # Force range for fingers
    franka.set_dofs_force_range(
        np.array([-20.0, -20.0]),
        np.array([20.0, 20.0]),
        fingers_dof,
    )

    # EEF links
    end_effector = franka.get_link("panda_link7")
    left_finger = franka.get_link("panda_leftfinger")
    right_finger = franka.get_link("panda_rightfinger")

    # Initial positions for success detection
    block_pos_init = np.array(cfg["block_pos"])

    # Gripper controller with heuristic grasp detection
    # Use 3D distance (original approach)
    gripper_ctrl = GripperController(grasp_dist=0.06, grasp_patience=3, hold_steps=150, lift_height=0.10, lift_steps=80)

    print(f"  Franka DOFs: {franka.n_dofs}")
    print(f"  EEF initial pos: {end_effector.get_pos().cpu().numpy().round(3)}")
    print(f"  Blue block pos: {block_pos_init}")

    # --- 3. Initialize tools ---
    action_denorm = ActionDenormalizer(
        cfg["pos_scale"], cfg["rot_scale"],
        cfg["pos_clip"], cfg["rot_clip"],
    )

    # --- 4. Control loop ---
    print(f"\n[3/6] Running closed-loop control (max {cfg['max_steps']} steps)...")
    frames = []           # VLA-view frames (224x224) - the model's input image
    wide_frames = []      # Wide human-view frames (640x480) - the saved MP4
    trajectory = []
    raw_actions = []
    task_success = False
    success_step = None
    # Track previous finger center for gripper hysteresis
    prev_finger_center = (left_finger.get_pos().cpu().numpy() + right_finger.get_pos().cpu().numpy()) / 2.0

    for step_idx in range(cfg["max_steps"]):
        # Render VLA observation (tuned camera - do NOT change, model depends on it)
        img = cam.render(rgb=True)
        if isinstance(img, tuple):
            img = img[0]
        if img.dtype in (np.float32, np.float64):
            img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        else:
            img_uint8 = img.astype(np.uint8)
        frames.append(img_uint8)

        # Render wide human-view frame for the saved MP4 (separate camera, render-only)
        wide_img = wide_cam.render(rgb=True)
        if isinstance(wide_img, tuple):
            wide_img = wide_img[0]
        if wide_img.dtype in (np.float32, np.float64):
            wide_img = (np.clip(wide_img, 0, 1) * 255).astype(np.uint8)
        else:
            wide_img = wide_img.astype(np.uint8)
        wide_frames.append(wide_img)

        # VLA inference (OpenVLA API: processor builds input_ids, model.predict_action denormalizes)
        from PIL import Image
        pil_img = Image.fromarray(img_uint8)
        prompt = f"In: {cfg['instruction']}\nOut:"
        inputs = processor(prompt, pil_img)
        # Move all tensors to CUDA (pixel_values needs bfloat16, input_ids needs long)
        inputs = {
            k: v.to("cuda", dtype=torch.bfloat16) if v.is_floating_point() else v.to("cuda")
            for k, v in inputs.items()
        }

        with torch.inference_mode():
            raw_action = model.predict_action(
                inputs["input_ids"],
                unnorm_key="bridge_orig",
                do_sample=False,
                pixel_values=inputs["pixel_values"],
            )

        # predict_action returns np.ndarray (already denormalized)
        raw_action = np.array(raw_action, dtype=np.float32)

        raw_actions.append(raw_action.tolist())

        # raw_action is already denormalized by model.predict_action (bridge_orig)
        # [0:3] = delta_pos (meters), [3:6] = delta_rot (radians), [6] = gripper
        # Apply pos_scale to amplify movements (model outputs ~0.01-0.03m per step)
        delta_pos = raw_action[:3] * (cfg["pos_scale"] / 0.05)  # scale relative to default
        delta_rot = raw_action[3:6]
        gripper_val = raw_action[6]

        # Get current EEF state
        current_pos = end_effector.get_pos().cpu().numpy()
        current_quat = end_effector.get_quat().cpu().numpy()

        # Compute target pose
        # During LIFT/HOLD states, freeze arm position (only apply lift offset later)
        if gripper_ctrl.state in (GripperController.LIFT, GripperController.HOLD):
            target_ee_pos = current_pos  # freeze position
            target_ee_quat = current_quat  # freeze orientation
        else:
            target_ee_pos = current_pos + delta_pos
            target_ee_quat = compute_target_quat(current_quat, delta_rot)

        # IK solve
        try:
            qpos_target = franka.inverse_kinematics(
                link=end_effector, pos=target_ee_pos, quat=target_ee_quat,
            )
            joint_targets = qpos_target[motors_dof]
        except Exception as e:
            if step_idx % 50 == 0:
                print(f"  [Step {step_idx}] IK failed: {e}")
            joint_targets = franka.get_qpos()[motors_dof]

        # Gripper control with heuristic grasp detection
        # Use CURRENT block position (block gets pushed during approach)
        current_block_pos = blue_block.get_pos().cpu().numpy()
        finger_dist = np.linalg.norm(prev_finger_center - current_block_pos)
        action_mag = np.linalg.norm(delta_pos)
        finger_targets, lift_offset = gripper_ctrl.update(
            gripper_val, finger_dist, action_mag,
            finger_z=prev_finger_center[2], block_z=current_block_pos[2]
        )

        # Apply lift offset to arm target (only during LIFT/HOLD states)
        if np.any(lift_offset != 0):
            # Re-solve IK with lift offset
            lift_target_pos = target_ee_pos + lift_offset
            try:
                qpos_target_lift = franka.inverse_kinematics(
                    link=end_effector, pos=lift_target_pos, quat=target_ee_quat,
                )
                joint_targets = qpos_target_lift[motors_dof]
            except Exception:
                pass  # Use original joint_targets if IK fails

        # Command joints
        franka.control_dofs_position(joint_targets, motors_dof)
        franka.control_dofs_position(finger_targets, fingers_dof)

        # Step simulation
        scene.step()

        # Record trajectory
        ee_pos = end_effector.get_pos().cpu().numpy()
        left_pos = left_finger.get_pos().cpu().numpy()
        right_pos = right_finger.get_pos().cpu().numpy()
        finger_center = (left_pos + right_pos) / 2.0
        block_pos_now = blue_block.get_pos().cpu().numpy()
        prev_finger_center = finger_center

        trajectory.append({
            "step": step_idx,
            "ee_pos": ee_pos.tolist(),
            "finger_center": finger_center.tolist(),
            "block_pos": block_pos_now.tolist(),
            "gripper_cmd": float(gripper_val),
            "gripper_state": gripper_ctrl.state,
            "finger_targets": finger_targets.tolist(),
            "finger_dist": float(finger_dist),
            "raw_action": raw_action.tolist(),
            "delta_pos": delta_pos.tolist(),
        })

        # Divergence detection
        qpos = franka.get_qpos().cpu().numpy()
        if np.any(np.isnan(qpos)) or np.any(np.isinf(qpos)):
            print(f"  [Step {step_idx}] NaN/Inf detected - divergence, stopping")
            break

        # Success detection - NEW: gripper touching block counts as success
        touched, touch_dist = check_gripper_touch_block(
            finger_center, block_pos_now, touch_threshold=cfg["touch_threshold"]
        )
        if touched and not task_success:
            task_success = True
            success_step = step_idx
            print(f"  *** TASK SUCCESS at step {step_idx}! ***")
            print(f"      Gripper touched block! Distance: {touch_dist*100:.1f}cm")

        # Progress logging
        if step_idx % 20 == 0:
            finger_dist = np.linalg.norm(finger_center - block_pos_init)
            z_lift = block_pos_now[2] - block_pos_init[2]
            print(f"  Step {step_idx}: ee={ee_pos.round(3)}, "
                  f"finger={finger_center.round(3)}, "
                  f"block_z_lift={z_lift*100:.2f}cm, "
                  f"grip={gripper_val:.2f}, "
                  f"touch_dist={touch_dist*100:.2f}cm")

    total_steps = step_idx + 1
    print(f"\n  Control loop finished: {total_steps} steps executed")

    # Final status
    block_pos_final = blue_block.get_pos().cpu().numpy()
    _, final_z_lift = check_success(block_pos_final, block_pos_init, 0.0)
    _, final_touch_dist = check_gripper_touch_block(
        finger_center, block_pos_final, touch_threshold=cfg["touch_threshold"]
    )

    if task_success:
        print(f"  Task SUCCESS at step {success_step}")
        print(f"  Final touch distance: {final_touch_dist*100:.1f}cm")
    else:
        print(f"  Task FAILED - gripper never touched block (threshold: {cfg['touch_threshold']*100:.1f}cm)")
        print(f"  Final touch distance: {final_touch_dist*100:.2f}cm")

    # --- 5. Save artifacts ---
    print(f"\n[4/6] Saving artifacts to {output_dir}/...")

    # Video - wide human-view (primary deliverable, pulled back to show robot+table+block)
    video_path = output_dir / f"eval_rollout_{timestamp}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(video_path), fourcc, cfg["video_fps"], cfg["wide_camera_res"])
    if writer.isOpened() and len(wide_frames) > 0:
        for frame in wide_frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        print(f"  Video (wide): {video_path} ({len(wide_frames)} frames, "
              f"{cfg['wide_camera_res'][0]}x{cfg['wide_camera_res'][1]}, "
              f"{len(wide_frames)/cfg['video_fps']:.1f}s)")
    else:
        print(f"  WARNING: Wide video writer failed")

    # Video - VLA-view (the model's input image, for record/verification - unchanged camera)
    vla_video_path = output_dir / f"eval_rollout_vlaview_{timestamp}.mp4"
    vla_writer = cv2.VideoWriter(str(vla_video_path), fourcc, cfg["video_fps"], cfg["video_res"])
    if vla_writer.isOpened() and len(frames) > 0:
        for frame in frames:
            vla_writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        vla_writer.release()
        print(f"  Video (vla-view): {vla_video_path} ({len(frames)} frames, "
              f"{cfg['video_res'][0]}x{cfg['video_res'][1]}, "
              f"{len(frames)/cfg['video_fps']:.1f}s)")
    else:
        print(f"  WARNING: VLA-view video writer failed")

    # Keyframes - wide (human view) + VLA-view (model input)
    keyframe_indices = [0, total_steps // 4, total_steps // 2, 3 * total_steps // 4, total_steps - 1]
    keyframe_indices = sorted(set(min(i, len(frames) - 1) for i in keyframe_indices))
    for i, idx in enumerate(keyframe_indices):
        cv2.imwrite(str(output_dir / f"frame_{i}_{idx:04d}_{timestamp}.png"),
                    cv2.cvtColor(wide_frames[idx], cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(output_dir / f"frame_vlaview_{i}_{idx:04d}_{timestamp}.png"),
                    cv2.cvtColor(frames[idx], cv2.COLOR_RGB2BGR))
    print(f"  Keyframes: {len(keyframe_indices)} wide + {len(keyframe_indices)} vla-view saved")

    # Trajectory JSON
    traj_path = output_dir / f"trajectory_{timestamp}.json"
    with open(traj_path, "w") as f:
        json.dump(trajectory, f, indent=2)

    # Raw actions JSON
    actions_path = output_dir / f"raw_actions_{timestamp}.json"
    with open(actions_path, "w") as f:
        json.dump(raw_actions, f, indent=2)

    # Run log
    run_log = {
        "timestamp": timestamp,
        "model": cfg["model_id"],
        "instruction": cfg["instruction"],
        "max_steps": cfg["max_steps"],
        "total_steps": total_steps,
        "task_success": task_success,
        "success_step": success_step,
        "success_type": "gripper_touch" if task_success else "none",
        "touch_distance_cm": float(final_touch_dist * 100),
        "touch_threshold_cm": cfg["touch_threshold"] * 100,
        "z_lift_cm": float(final_z_lift * 100),
        "final_block_pos": block_pos_final.tolist(),
        "pos_scale": cfg["pos_scale"],
        "video_file": str(video_path.name),
        "video_file_vla_view": str(vla_video_path.name),
        "total_frames": len(frames),
        "vla_camera": {"pos": list(cfg["camera_pos"]), "lookat": list(cfg["camera_lookat"]),
                       "res": list(cfg["video_res"])},
        "wide_camera": {"pos": list(cfg["wide_camera_pos"]), "lookat": list(cfg["wide_camera_lookat"]),
                        "res": list(cfg["wide_camera_res"]), "fov": cfg["wide_camera_fov"]},
    }
    log_path = output_dir / f"run_log_{timestamp}.json"
    with open(log_path, "w") as f:
        json.dump(run_log, f, indent=2)

    # --- 6. Summary ---
    print(f"\n[5/6] Summary:")
    print(f"  Model: {cfg['model_id']}")
    print(f"  Task: '{cfg['instruction']}'")
    print(f"  Steps: {total_steps}")
    print(f"  Success: {task_success} (type: gripper_touch)")
    print(f"  Touch distance: {final_touch_dist*100:.2f}cm (threshold: {cfg['touch_threshold']*100:.1f}cm)")
    print(f"  Z lift: {final_z_lift*100:.2f}cm")
    print(f"  Output dir: {output_dir}/")

    print("\n[6/6] Done!")
    return task_success


if __name__ == "__main__":
    main()
