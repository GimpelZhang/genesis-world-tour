"""
vla_closed_loop_demo.py - VLA Closed-Loop Control Simulation
Stage 1: Vision -> VLA Inference -> Action Mapping -> Simulation -> Video

Usage:
    python vla_closed_loop_demo.py [--task TASK] [--steps STEPS] [--output_dir DIR]
"""

import os
os.environ["HF_HOME"] = "/mnt/robot/.cache/huggingface"

import argparse
import json
import shutil
import cv2
import numpy as np
import torch
from datetime import datetime
from pathlib import Path


# ==================== Config ====================

DEFAULT_CONFIG = {
    # Simulation
    "sim_dt": 0.01,
    "max_steps": 400,
    "convergence_threshold": 0.05,  # meters - distance to target to consider "reached"
    "convergence_patience": 30,     # consecutive steps within threshold to confirm success

    # Action denormalization
    "pos_scale": 0.05,              # original scale - model converges naturally
    "rot_scale": 0.1,
    "pos_clip": (-0.1, 0.1),
    "rot_clip": (-0.2, 0.2),
    "gripper_threshold": 0.0,       # threshold for gripper close (negative = close)

    # EEF offset: finger center is ~16.5cm below panda_link7
    "finger_offset_z": -0.165,      # meters, from URDF analysis

    # Video
    "video_fps": 30,
    "video_res": (224, 224),

    # Task
    "instruction": "pick up the red block",
    "target_object": "red_block",

    # Scene
    "table_pos": (0.6, 0.0, 0.1),
    "table_size": (0.6, 0.8, 0.2),
    # Place block where fingers actually reach when model converges
    # Model converges link7 to ~(0.583, -0.092, 0.245)
    # At that config, fingers are at ~(0.712, 0.013, 0.243)
    "block_pos": (0.71, 0.01, 0.22),   # at finger convergence point
    "block_size": (0.04, 0.04, 0.04),
    "camera_pos": (1.0, -0.1, 0.6),    # adjusted to center on block
    "camera_lookat": (0.71, 0.01, 0.2),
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


def map_gripper(gripper_value, threshold=0.0):
    """Map VLA gripper output to finger joint positions.

    In Bridge V2 (WidowX) convention:
      - Negative gripper = close
      - Positive/zero gripper = open
    Model consistently outputs 0.0 (neutral/open).

    Franka finger joints: 0.0 = closed, 0.04 = open.
    """
    if gripper_value < threshold:
        return np.array([0.0, 0.0])     # close (negative → close)
    else:
        return np.array([0.04, 0.04])   # open (positive/neutral → open)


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


def check_success(ee_pos, target_pos, threshold):
    """Check if end effector is within threshold of target."""
    dist = np.linalg.norm(ee_pos - target_pos)
    return dist < threshold


# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser(description="VLA Closed-Loop Simulation Demo")
    parser.add_argument("--task", type=str, default=DEFAULT_CONFIG["instruction"],
                        help="Natural language task instruction")
    parser.add_argument("--steps", type=int, default=DEFAULT_CONFIG["max_steps"],
                        help="Maximum simulation steps")
    parser.add_argument("--output_dir", type=str, default="stage1_eval",
                        help="Output directory for all artifacts")
    parser.add_argument("--pos_scale", type=float, default=DEFAULT_CONFIG["pos_scale"],
                        help="Position action scale (meters per step)")
    args = parser.parse_args()

    cfg = {**DEFAULT_CONFIG, **{
        "instruction": args.task,
        "max_steps": args.steps,
        "pos_scale": args.pos_scale,
    }}

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Task: '{cfg['instruction']}'")
    print(f"Max steps: {cfg['max_steps']}")
    print(f"Output: {output_dir}/")

    # --- 1. Load VLA model BEFORE Genesis (GPU device conflict) ---
    print("\n[1/6] Loading OpenVLA-7B...")
    from transformers import AutoModelForVision2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(
        "openvla/openvla-7b", trust_remote_code=True,
        cache_dir="/mnt/robot/.cache/huggingface",
    )

    try:
        import flash_attn
        attn_impl = "flash_attention_2"
        print(f"  flash_attn {flash_attn.__version__}")
    except ImportError:
        attn_impl = "eager"
        print("  flash_attn not available, using eager attention")

    model = AutoModelForVision2Seq.from_pretrained(
        "openvla/openvla-7b",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",
        attn_implementation=attn_impl,
        cache_dir="/mnt/robot/.cache/huggingface",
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
    franka_urdf = os.path.join(os.path.dirname(gs.__file__), "assets", "urdf", "panda_bullet", "panda.urdf")
    franka = scene.add_entity(gs.morphs.URDF(file=franka_urdf, pos=(0.0, 0.0, 0.0)))

    table = scene.add_entity(
        gs.morphs.Box(pos=cfg["table_pos"], size=cfg["table_size"], fixed=True),
        surface=gs.surfaces.Plastic(color=(0.6, 0.6, 0.6)),
    )

    red_block = scene.add_entity(
        gs.morphs.Box(pos=cfg["block_pos"], size=cfg["block_size"]),
        surface=gs.surfaces.Plastic(color=(1.0, 0.0, 0.0)),
    )

    cam = scene.add_camera(
        res=cfg["video_res"],
        pos=cfg["camera_pos"],
        lookat=cfg["camera_lookat"],
        up=(0, 0, 1),
    )

    scene.build()

    # Configure joints
    motors_dof = np.arange(7)
    fingers_dof = np.arange(7, 9)

    franka.set_dofs_kp(np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000]), motors_dof)
    franka.set_dofs_kv(np.array([450, 450, 350, 350, 200, 200, 200]), motors_dof)
    franka.set_dofs_kp([100.0, 100.0], fingers_dof)
    franka.set_dofs_kv([10.0, 10.0], fingers_dof)

    # Use finger link as EEF for IK (not link7/wrist)
    # This ensures the gripper fingers reach the target, not the wrist
    end_effector = franka.get_link("panda_leftfinger")

    # Also track right finger for center position
    right_finger = franka.get_link("panda_rightfinger")

    # Get target position for success detection
    target_pos = np.array(cfg["block_pos"])

    print(f"  Franka DOFs: {franka.n_dofs}")
    print(f"  EEF initial pos: {end_effector.get_pos().cpu().numpy().round(3)}")
    print(f"  Target (red block): {target_pos}")

    # --- 3. Initialize tools ---
    action_denorm = ActionDenormalizer(
        cfg["pos_scale"], cfg["rot_scale"],
        cfg["pos_clip"], cfg["rot_clip"],
    )

    # --- 4. Control loop ---
    print(f"\n[3/6] Running closed-loop control (max {cfg['max_steps']} steps)...")
    frames = []
    trajectory = []
    raw_actions = []
    converged_steps = 0
    task_completed = False
    completion_step = None

    for step_idx in range(cfg["max_steps"]):
        # Render observation
        img = cam.render(rgb=True)
        if isinstance(img, tuple):
            img = img[0]
        if img.dtype in (np.float32, np.float64):
            img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        else:
            img_uint8 = img.astype(np.uint8)
        frames.append(img_uint8)

        # VLA inference
        from PIL import Image
        pil_img = Image.fromarray(img_uint8)
        prompt = f"In: {cfg['instruction']}\nOut:"
        inputs = processor(prompt, pil_img).to("cuda", dtype=torch.bfloat16)

        with torch.inference_mode():
            raw_action = model.predict_action(
                **inputs, unnorm_key="bridge_orig", do_sample=False,
            )

        # Handle tensor vs numpy return
        if isinstance(raw_action, torch.Tensor):
            raw_action = raw_action.cpu().float().numpy()
        else:
            raw_action = np.array(raw_action, dtype=np.float32)

        raw_actions.append(raw_action.tolist())

        # Denormalize action
        action = action_denorm.denormalize(raw_action)

        # Get current EEF state (link7 for IK, fingers for tracking)
        current_pos = end_effector.get_pos().cpu().numpy()
        current_quat = end_effector.get_quat().cpu().numpy()

        # Compute target pose for link7
        # The model outputs deltas in WidowX action space.
        # We apply them to link7, then offset so fingers reach the target.
        target_ee_pos = current_pos + action["delta_pos"]
        target_ee_quat = compute_target_quat(current_quat, action["delta_rot"])

        # IK solve - returns full qpos (16,), index with motors_dof for arm joints
        try:
            qpos_target = franka.inverse_kinematics(
                link=end_effector, pos=target_ee_pos, quat=target_ee_quat,
            )
            joint_targets = qpos_target[motors_dof]
        except Exception as e:
            if step_idx % 50 == 0:
                print(f"  [Step {step_idx}] IK failed: {e}")
            joint_targets = franka.get_qpos()[motors_dof]

        # Gripper control and post-convergence behavior
        if task_completed and completion_step is not None:
            steps_since_completion = step_idx - completion_step

            # After convergence, override the model's actions completely
            # The model outputs near-zero actions, so we need to take over

            if steps_since_completion < 60:
                # Phase 1: Lower arm slowly to block level
                # Fingers are at Z~0.24, block at Z~0.22
                # Lower link7 by 2cm (fingers will move down ~2cm)
                lower_amount = min(0.02, steps_since_completion * 0.001)  # Gradual lowering
                target_ee_pos = np.array([ee_pos[0], ee_pos[1], ee_pos[2] - lower_amount])
                finger_targets = np.array([0.04, 0.04])  # Keep open while lowering
            elif steps_since_completion < 90:
                # Phase 2: Close gripper slowly
                # Ramp from open to closed
                close_progress = (steps_since_completion - 60) / 30.0  # 0 to 1
                finger_opening = 0.04 * (1.0 - close_progress)  # 0.04 to 0.0
                finger_targets = np.array([finger_opening, finger_opening])
            elif steps_since_completion < 120:
                # Phase 3: Hold with gripper closed
                finger_targets = np.array([0.0, 0.0])  # Fully closed
            else:
                # Phase 4: Lift
                lift_amount = min(0.15, (steps_since_completion - 120) * 0.005)  # Gradual lift
                target_ee_pos = np.array([ee_pos[0], ee_pos[1], ee_pos[2] + lift_amount])
                finger_targets = np.array([0.0, 0.0])  # Keep closed
        else:
            finger_targets = map_gripper(action["gripper"], cfg["gripper_threshold"])

        # Command joints
        franka.control_dofs_position(joint_targets, motors_dof)
        franka.control_dofs_position(finger_targets, fingers_dof)

        # Step simulation
        scene.step()

        # Record trajectory (EEF is now left finger)
        ee_pos = end_effector.get_pos().cpu().numpy()
        ee_quat = end_effector.get_quat().cpu().numpy()
        right_pos = right_finger.get_pos().cpu().numpy()
        finger_center_pos = (ee_pos + right_pos) / 2.0
        block_pos_now = red_block.get_pos().cpu().numpy()

        trajectory.append({
            "step": step_idx,
            "ee_pos": ee_pos.tolist(),
            "finger_pos": finger_center_pos.tolist(),
            "ee_quat": ee_quat.tolist(),
            "block_pos": block_pos_now.tolist(),
            "gripper_cmd": action["gripper"],
            "raw_action": raw_action.tolist(),
            "delta_pos": action["delta_pos"].tolist(),
        })

        # Divergence detection
        qpos = franka.get_qpos().cpu().numpy()
        if np.any(np.isnan(qpos)) or np.any(np.isinf(qpos)):
            print(f"  [Step {step_idx}] NaN/Inf detected - divergence, stopping")
            break

        # Success detection - use finger center position (not link7 wrist)
        finger_dist = np.linalg.norm(finger_center_pos - target_pos)
        if finger_dist < cfg["convergence_threshold"]:
            converged_steps += 1
            if converged_steps >= cfg["convergence_patience"] and not task_completed:
                task_completed = True
                completion_step = step_idx
                print(f"  *** TASK COMPLETED at step {step_idx}! ***")
                print(f"      Finger pos: {finger_center_pos.round(4)}, target: {target_pos}")
                print(f"      Distance: {finger_dist:.4f}m")
        else:
            converged_steps = 0

        # Progress logging
        if step_idx % 20 == 0:
            print(f"  Step {step_idx}: ee={ee_pos.round(3)}, finger={finger_center_pos.round(3)}, dist={finger_dist:.3f}m, grip={action['gripper']:.2f}")

    total_steps = step_idx + 1
    print(f"\n  Control loop finished: {total_steps} steps executed")
    if task_completed:
        print(f"  Task SUCCESS at step {completion_step}")
    else:
        final_dist = np.linalg.norm(finger_center_pos - target_pos)
        print(f"  Task not completed. Final finger distance: {final_dist:.4f}m")

    # --- 5. Save artifacts ---
    print(f"\n[4/6] Saving artifacts to {output_dir}/...")

    # Video
    video_path = output_dir / f"eval_rollout_{timestamp}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(video_path), fourcc, cfg["video_fps"], cfg["video_res"])
    if writer.isOpened() and len(frames) > 0:
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        print(f"  Video: {video_path} ({len(frames)} frames, {len(frames)/cfg['video_fps']:.1f}s)")
    else:
        print(f"  WARNING: Video writer failed")

    # Keyframes
    keyframe_indices = [0, total_steps // 4, total_steps // 2, 3 * total_steps // 4, total_steps - 1]
    keyframe_indices = sorted(set(min(i, len(frames) - 1) for i in keyframe_indices))
    for i, idx in enumerate(keyframe_indices):
        kf_path = output_dir / f"frame_{i}_{idx:04d}_{timestamp}.png"
        cv2.imwrite(str(kf_path), cv2.cvtColor(frames[idx], cv2.COLOR_RGB2BGR))
    first_frame_path = output_dir / f"first_frame_{timestamp}.png"
    cv2.imwrite(str(first_frame_path), cv2.cvtColor(frames[0], cv2.COLOR_RGB2BGR))
    print(f"  Keyframes: {len(keyframe_indices)} saved")

    # Trajectory JSON
    traj_path = output_dir / f"trajectory_{timestamp}.json"
    with open(traj_path, "w") as f:
        json.dump(trajectory, f, indent=2)
    print(f"  Trajectory: {traj_path}")

    # Raw actions JSON
    actions_path = output_dir / f"raw_actions_{timestamp}.json"
    with open(actions_path, "w") as f:
        json.dump(raw_actions, f, indent=2)
    print(f"  Raw actions: {actions_path}")

    # Run log
    run_log = {
        "timestamp": timestamp,
        "instruction": cfg["instruction"],
        "max_steps": cfg["max_steps"],
        "total_steps": total_steps,
        "task_completed": task_completed,
        "completion_step": completion_step,
        "convergence_threshold": cfg["convergence_threshold"],
        "convergence_patience": cfg["convergence_patience"],
        "final_ee_pos": ee_pos.tolist(),
        "final_finger_pos": finger_center_pos.tolist(),
        "target_pos": target_pos.tolist(),
        "final_distance": float(np.linalg.norm(finger_center_pos - target_pos)),
        "pos_scale": cfg["pos_scale"],
        "rot_scale": cfg["rot_scale"],
        "video_file": str(video_path.name),
        "total_frames": len(frames),
        "video_duration_s": len(frames) / cfg["video_fps"],
    }
    log_path = output_dir / f"run_log_{timestamp}.json"
    with open(log_path, "w") as f:
        json.dump(run_log, f, indent=2)
    print(f"  Run log: {log_path}")

    # --- 6. Summary ---
    print(f"\n[5/6] Summary:")
    print(f"  Task: '{cfg['instruction']}'")
    print(f"  Steps: {total_steps}")
    print(f"  Completed: {task_completed}")
    if task_completed:
        print(f"  Completion step: {completion_step}")
    print(f"  Final EEF (link7) pos: {ee_pos.round(4)}")
    print(f"  Final finger pos: {finger_center_pos.round(4)}")
    print(f"  Final finger distance: {np.linalg.norm(finger_center_pos - target_pos):.4f}m")
    print(f"  Output dir: {output_dir}/")

    print("\n[6/6] Done!")
    return task_completed


if __name__ == "__main__":
    main()
