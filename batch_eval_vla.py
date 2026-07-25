"""
batch_eval_vla.py - Stage 2 批量 VLA 闭环评估
在多个程序化生成的场景上运行 OpenVLA-mcx-card 闭环测试

Based on Stage 1 V3 (vla_closed_loop_demo.py):
  - Model: tshiamor/openvla-mcx-card (Franka fine-tuned)
  - GripperController: deterministic state machine (APPROACH→GRASP→HOLD→LIFT)
  - Touch-based success detection
  - High finger PD gains (kp=2000, kv=200)

Usage:
    python batch_eval_vla.py [--output_dir DIR] [--steps STEPS] [--scenes NAME ...]
"""

import os
os.environ["HF_HOME"] = "/mnt/robot/.cache/huggingface"
os.environ["TRANSFORMERS_CACHE"] = "/mnt/robot/.cache/huggingface"

import json
import argparse
import numpy as np
import torch
import cv2
from datetime import datetime
from pathlib import Path
from PIL import Image

from scene_factory import build_scene_from_config, get_all_scene_configs, WIDE_CAMERA_DEFAULT


# ==================== Utilities (from vla_closed_loop_demo.py V3) ====================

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

        Returns:
            tuple: (finger_targets, lift_offset)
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
            *(np.sin(delta_angle / 2) * axis),
        ])
    else:
        delta_quat = np.array([1.0, 0.0, 0.0, 0.0])
    return gs.transform_quat_by_quat(current_quat, delta_quat)


def check_gripper_touch_block(finger_center, block_pos, touch_threshold=0.035):
    """Check if gripper has touched the block.

    Args:
        finger_center: position of gripper center (3,)
        block_pos: position of block center (3,)
        touch_threshold: distance threshold for touch detection (meters)

    Returns:
        tuple: (touched, distance)
    """
    distance = np.linalg.norm(finger_center - block_pos)
    return distance < touch_threshold, distance


# ==================== Single Scene Evaluation ====================

def run_single_scene(model, processor, config, output_dir, max_steps=1000):
    """
    在单个场景配置上运行 VLA 闭环评估。

    Args:
        model: 已加载的 OpenVLA-mcx-card 模型
        processor: 已加载的 processor
        config: 场景配置字典
        output_dir: 输出目录路径
        max_steps: 最大仿真步数

    Returns:
        dict with scene_name, success, success_step, final_target_z, z_lift,
        total_steps, video_path, trajectory_path
    """
    import genesis as gs

    scene_name = config["name"]
    instruction = config["task_instruction"]
    touch_threshold = config.get("touch_threshold", 0.035)

    print(f"\n{'='*60}")
    print(f"Scene: {scene_name}")
    print(f"Task: '{instruction}'")
    print(f"Touch threshold: {touch_threshold*100:.1f}cm")
    print(f"{'='*60}")

    # --- 1. 创建场景 ---
    env = build_scene_from_config(config)
    scene = env["scene"]
    franka = env["franka"]
    end_effector = env["end_effector"]
    left_finger = env["left_finger"]
    right_finger = env["right_finger"]
    target_entity = env["target_entity"]
    cam = env["cam"]
    wide_cam = env["wide_cam"]
    wide_cam_opt = env["wide_camera"]
    target_pos = env["target_pos"]
    target_z_init = env["target_z_init"]
    motors_dof = env["motors_dof"]
    fingers_dof = env["fingers_dof"]

    block_pos_init = np.array(config["target"]["pos"])

    # --- 2. 初始化控制器 ---
    # Stage 1 V3 settings
    pos_scale = config.get("pos_scale", 0.03)
    action_denorm = ActionDenormalizer(
        pos_scale=pos_scale, rot_scale=0.1,
        pos_clip=(-0.1, 0.1), rot_clip=(-0.2, 0.2),
    )

    gripper_ctrl = GripperController(
        grasp_dist=0.06, grasp_patience=3,
        hold_steps=150, lift_height=0.10, lift_steps=80,
    )

    # --- 3. 闭环控制循环 ---
    frames = []           # VLA-view frames (224x224) - the model's input image
    wide_frames = []      # Wide human-view frames (640x480) - the saved MP4
    trajectory = []
    task_success = False
    success_step = None
    success_type = "none"   # "gripper_touch" | "z_lift" | "none" (which success trigger fired)
    lift_threshold = 0.08  # Z-lift threshold for pick-and-lift success
    step_idx = -1           # guard: defined if loop body never runs (--steps 0 edge case)

    # Track finger center for gripper touch detection
    prev_finger_center = (left_finger.get_pos().cpu().numpy() + right_finger.get_pos().cpu().numpy()) / 2.0
    finger_center = prev_finger_center.copy()  # init: defined if loop never runs (--steps 0 edge case)

    for step_idx in range(max_steps):
        # Render observation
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

        # VLA inference (Stage 1 V3 input handling)
        pil_img = Image.fromarray(img_uint8)
        prompt = f"In: {instruction}\nOut:"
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

        # Handle tensor/numpy return
        if isinstance(raw_action, torch.Tensor):
            raw_action = raw_action.cpu().float().numpy()
        else:
            raw_action = np.array(raw_action, dtype=np.float32)

        # raw_action is already denormalized by model.predict_action (bridge_orig)
        # [0:3] = delta_pos (meters), [3:6] = delta_rot (radians), [6] = gripper
        # Apply pos_scale to amplify movements
        delta_pos = raw_action[:3] * (pos_scale / 0.05)  # scale relative to default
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

        # IK solve - returns qpos (16,), must index with motors_dof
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
        current_block_pos = target_entity.get_pos().cpu().numpy()
        finger_dist = np.linalg.norm(prev_finger_center - current_block_pos)
        action_mag = np.linalg.norm(delta_pos)
        finger_targets, lift_offset = gripper_ctrl.update(
            gripper_val, finger_dist, action_mag,
            finger_z=prev_finger_center[2], block_z=current_block_pos[2]
        )

        # Apply lift offset to arm target (only during LIFT/HOLD states)
        if np.any(lift_offset != 0):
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
        block_pos_now = target_entity.get_pos().cpu().numpy()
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
            print(f"  [Step {step_idx}] NaN/Inf detected - stopping")
            break

        # Success detection: touch-based (primary) + Z-lift (secondary)
        touched, touch_dist = check_gripper_touch_block(
            finger_center, block_pos_now, touch_threshold=touch_threshold
        )
        z_lift = block_pos_now[2] - block_pos_init[2]

        if touched and not task_success:
            task_success = True
            success_step = step_idx
            success_type = "gripper_touch"
            print(f"  *** TASK SUCCESS (touch) at step {step_idx}! ***")
            print(f"      Gripper touched block! Distance: {touch_dist*100:.1f}cm")
            print(f"      Z lift: {z_lift*100:.2f}cm")

        # Also check Z-lift (for when gripper actually grasps)
        if z_lift > lift_threshold and not task_success:
            task_success = True
            success_step = step_idx
            success_type = "z_lift"
            print(f"  *** TASK SUCCESS (lift) at step {step_idx}! ***")
            print(f"      Z lift: {z_lift*100:.2f}cm > {lift_threshold*100:.0f}cm threshold")

        # Progress logging
        if step_idx % 20 == 0:
            print(f"  Step {step_idx}: ee={ee_pos.round(3)}, "
                  f"finger={finger_center.round(3)}, "
                  f"block_z={block_pos_now[2]:.4f}, "
                  f"z_lift={z_lift*100:.2f}cm, "
                  f"grip={gripper_val:.2f}, "
                  f"touch_dist={touch_dist*100:.2f}cm, "
                  f"state={gripper_ctrl.state}")

    total_steps = step_idx + 1

    # --- 4. Final status ---
    block_pos_final = target_entity.get_pos().cpu().numpy()
    final_z_lift = block_pos_final[2] - block_pos_init[2]
    _, final_touch_dist = check_gripper_touch_block(
        finger_center, block_pos_final, touch_threshold=touch_threshold
    )

    if task_success:
        print(f"\n  Result: SUCCESS at step {success_step}")
        print(f"  Final touch distance: {final_touch_dist*100:.1f}cm")
        print(f"  Final Z lift: {final_z_lift*100:.2f}cm")
    else:
        print(f"\n  Result: FAILED")
        print(f"  Final touch distance: {final_touch_dist*100:.2f}cm (threshold: {touch_threshold*100:.1f}cm)")
        print(f"  Final Z lift: {final_z_lift*100:.2f}cm (threshold: {lift_threshold*100:.0f}cm)")

    # --- 5. 保存产物 ---
    out = Path(output_dir) / scene_name
    out.mkdir(parents=True, exist_ok=True)

    # Video - wide human-view (primary deliverable: robot + table + block in frame)
    fps = 30
    wide_res = wide_cam_opt.get("res", WIDE_CAMERA_DEFAULT["res"])
    vla_res = (224, 224)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    video_path = out / "eval_rollout.mp4"
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, wide_res)
    if writer.isOpened() and len(wide_frames) > 0:
        for frame in wide_frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        print(f"  Video (wide): {video_path} ({len(wide_frames)} frames, "
              f"{wide_res[0]}x{wide_res[1]})")
    else:
        if writer.isOpened():
            writer.release()  # opened but no frames - release handle to avoid FD leak
        print(f"  WARNING: Wide video writer failed (frames={len(wide_frames)})")
        video_path = None

    # Video - VLA-view (the model's 224x224 input image, for record/verification)
    vla_video_path = out / "eval_rollout_vlaview.mp4"
    vla_writer = cv2.VideoWriter(str(vla_video_path), fourcc, fps, vla_res)
    if vla_writer.isOpened() and len(frames) > 0:
        for frame in frames:
            vla_writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        vla_writer.release()
        print(f"  Video (vla-view): {vla_video_path} ({len(frames)} frames, 224x224)")
    else:
        if vla_writer.isOpened():
            vla_writer.release()  # opened but no frames - release handle to avoid FD leak
        print(f"  WARNING: VLA-view video writer failed (frames={len(frames)})")
        vla_video_path = None

    # Keyframes - wide + vla-view (pixel-verifiable without viewing images)
    # Guard: only generate if the loop actually produced frames (--steps 0 edge case)
    if total_steps > 0 and len(frames) > 0 and len(wide_frames) > 0:
        keyframe_indices = [0, total_steps // 4, total_steps // 2, 3 * total_steps // 4, total_steps - 1]
        keyframe_indices = sorted(set(min(i, len(frames) - 1) for i in keyframe_indices))
        for i, idx in enumerate(keyframe_indices):
            cv2.imwrite(str(out / f"frame_{i}_{idx:04d}.png"),
                        cv2.cvtColor(wide_frames[idx], cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(out / f"frame_vlaview_{i}_{idx:04d}.png"),
                        cv2.cvtColor(frames[idx], cv2.COLOR_RGB2BGR))
    else:
        print(f"  WARNING: no frames captured (total_steps={total_steps}) - skipping keyframes")

    # Trajectory
    traj_path = out / "trajectory.json"
    with open(traj_path, "w") as f:
        json.dump(trajectory, f, indent=2)

    # Run log
    run_log = {
        "scene_name": scene_name,
        "instruction": instruction,
        "model": "/mnt/robot/models/openvla-mcx-card",
        "unnorm_key": "bridge_orig",
        "pos_scale": pos_scale,
        "touch_threshold": touch_threshold,
        "total_steps": total_steps,
        "task_success": task_success,
        "success_step": success_step,
        "success_type": success_type,
        "target_z_init": target_z_init,
        "final_target_z": float(block_pos_final[2]),
        "z_lift": float(final_z_lift),
        "final_touch_dist_cm": float(final_touch_dist * 100),
        "final_gripper_state": gripper_ctrl.state,
        "video_file": str(video_path) if video_path else None,
        "video_file_vla_view": str(vla_video_path) if vla_video_path else None,
        "total_frames": len(frames),
        "trajectory_file": str(traj_path),
        "vla_camera": {"res": [224, 224]},
        "wide_camera": {"pos": list(wide_cam_opt.get("pos", WIDE_CAMERA_DEFAULT["pos"])),
                        "lookat": list(wide_cam_opt.get("lookat", WIDE_CAMERA_DEFAULT["lookat"])),
                        "res": list(wide_cam_opt.get("res", WIDE_CAMERA_DEFAULT["res"])),
                        "fov": wide_cam_opt.get("fov", WIDE_CAMERA_DEFAULT["fov"])},
    }
    log_path = out / "run_log.json"
    with open(log_path, "w") as f:
        json.dump(run_log, f, indent=2)

    # --- 6. 返回结果 ---
    return {
        "scene_name": scene_name,
        "success": task_success,
        "success_step": success_step,
        "final_target_z": float(block_pos_final[2]),
        "z_lift": float(final_z_lift),
        "final_touch_dist_cm": float(final_touch_dist * 100),
        "total_steps": total_steps,
        "video_path": str(video_path) if video_path else None,
        "video_path_vla_view": str(vla_video_path) if vla_video_path else None,
        "trajectory_path": str(traj_path),
    }


# ==================== Main Entry ====================

def main():
    parser = argparse.ArgumentParser(description="Stage 2 Batch VLA Evaluation")
    parser.add_argument("--output_dir", type=str, default="stage2_eval")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--scenes", type=str, nargs="*", default=None,
                        help="Scene names to run (default: all 8)")
    parser.add_argument("--pos_scale", type=float, default=0.03,
                        help="Position action scale (default: 0.03 from Stage 1 V3)")
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # --- 1. 加载 VLA 模型（一次性）---
    # CRITICAL: 必须在 Genesis 初始化之前加载
    model_path = "/mnt/robot/models/openvla-mcx-card"
    print(f"[1/4] Loading VLA model: {model_path}")
    from transformers import AutoModelForVision2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(
        model_path, trust_remote_code=True,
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
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",
        attn_implementation=attn_impl,
        local_files_only=True,
    )
    model.eval()
    print(f"  Model loaded. GPU memory: {torch.cuda.memory_allocated()/1e9:.1f}GB")

    # --- 2. 加载场景配置 ---
    print("[2/4] Preparing scene configurations...")
    all_configs = get_all_scene_configs()
    # Inject pos_scale into each config
    for cfg in all_configs:
        cfg["pos_scale"] = args.pos_scale
    if args.scenes:
        all_configs = [c for c in all_configs if c["name"] in args.scenes]
    print(f"  {len(all_configs)} scenes to evaluate")
    for cfg in all_configs:
        print(f"    - {cfg['name']}: '{cfg['task_instruction']}'")

    # --- 3. 逐场景运行 ---
    print("[3/4] Running evaluations...")
    import genesis as gs

    # CRITICAL: gs.init() must be called once, before all scenes
    gs.init(backend=gs.gpu)

    results = []
    for i, config in enumerate(all_configs):
        print(f"\n--- Scene {i+1}/{len(all_configs)} ---")

        result = run_single_scene(
            model=model,
            processor=processor,
            config=config,
            output_dir=args.output_dir,
            max_steps=args.steps,
        )
        results.append(result)

        # Scene object goes out of scope, GC reclaims resources
        # Genesis has no explicit scene.destroy() method

    # --- 4. 输出汇总报告 ---
    print("\n[4/4] Generating evaluation summary...")

    summary = {
        "evaluation_date": datetime.now().isoformat(),
        "timestamp": timestamp,
        "model": model_path,
        "unnorm_key": "bridge_orig",
        "pos_scale": args.pos_scale,
        "max_steps_per_scene": args.steps,
        "touch_threshold_m": 0.035,
        "lift_threshold_m": 0.08,
        "scenes": results,
        "overall_success_rate": sum(1 for r in results if r["success"]) / len(results) if results else 0,
    }

    summary_path = Path(args.output_dir) / "eval_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # 打印汇总
    print(f"\n{'='*60}")
    print(f"EVALUATION SUMMARY")
    print(f"{'='*60}")
    for r in results:
        status = "PASS" if r["success"] else "FAIL"
        print(f"  [{status}] {r['scene_name']}:")
        print(f"    Z lift: {r['z_lift']*100:.2f}cm, "
              f"touch dist: {r['final_touch_dist_cm']:.1f}cm, "
              f"steps: {r['total_steps']}")
    n_pass = sum(1 for r in results if r["success"])
    print(f"\n  Overall: {n_pass}/{len(results)} ({summary['overall_success_rate']*100:.0f}%)")
    print(f"  Report: {summary_path}")
    print(f"\nDone!")


if __name__ == "__main__":
    main()
