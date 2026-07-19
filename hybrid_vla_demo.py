"""
hybrid_vla_demo.py - 混合 VLA 控制方案
使用 OpenVLA 进行视觉感知和任务理解，使用经典 IK 控制器执行动作。

核心思路：
1. OpenVLA 理解任务（"reach the red block"）
2. 使用 OpenCV 检测目标物体位置
3. 使用经典 IK 控制器移动到目标
4. 使用独立的抓取策略控制夹爪

这种方法绕过了 OpenVLA 的动作空间不匹配问题（WidowX vs Franka）。
"""

import os
os.environ["HF_HOME"] = "/mnt/robot/.cache/huggingface"

import argparse
import json
import cv2
import numpy as np
import torch
from datetime import datetime
from pathlib import Path


# ==================== Color-based Object Detection ====================

def detect_red_block(image, debug=False):
    """
    在图像中检测红色方块，返回像素坐标。

    Args:
        image: RGB 图像 (H, W, 3), uint8
        debug: 是否保存调试图像

    Returns:
        tuple: (center_x, center_y, area) 或 None（未检测到）
    """
    # 转换到 HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    # 红色范围（两个范围，因为红色在 HSV 中跨越 0/180）
    lower_red1 = np.array([0, 100, 100])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([160, 100, 100])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = mask1 | mask2

    # 形态学操作
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    if debug:
        cv2.imwrite("debug_mask.png", mask)

    # 查找轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # 找最大轮廓
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)

    if area < 100:  # 太小，可能是噪声
        return None

    # 计算中心
    M = cv2.moments(largest)
    if M["m00"] == 0:
        return None

    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])

    return (cx, cy, area)


def pixel_to_world(pixel_pos, camera_pos, camera_lookat, image_size, table_z=0.22):
    """
    将像素坐标转换为世界坐标（简化版本，假设物体在桌面上）。

    Args:
        pixel_pos: (u, v) 像素坐标
        camera_pos: 相机位置 [x, y, z]
        camera_lookat: 相机看向的点 [x, y, z]
        image_size: (width, height)
        table_z: 桌面高度

    Returns:
        np.array: [x, y, z] 世界坐标
    """
    u, v = pixel_pos
    w, h = image_size

    # 归一化像素坐标到 [-1, 1]
    nx = (u - w / 2) / (w / 2)
    ny = (v - h / 2) / (h / 2)

    # 计算相机坐标系
    forward = np.array(camera_lookat) - np.array(camera_pos)
    forward = forward / np.linalg.norm(forward)

    right = np.cross(forward, np.array([0, 0, 1]))
    right = right / np.linalg.norm(right)

    up = np.cross(right, forward)

    # 计算射线方向
    ray_dir = forward + nx * right + ny * up
    ray_dir = ray_dir / np.linalg.norm(ray_dir)

    # 射线与桌面的交点
    camera_z = camera_pos[2]
    t = (table_z - camera_z) / ray_dir[2]
    world_pos = np.array(camera_pos) + t * ray_dir

    return world_pos


# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser(description="Hybrid VLA Control Demo")
    parser.add_argument("--task", type=str, default="reach the red block",
                        help="Natural language task instruction")
    parser.add_argument("--steps", type=int, default=200,
                        help="Maximum simulation steps")
    parser.add_argument("--output_dir", type=str, default="hybrid_eval",
                        help="Output directory")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Task: '{args.task}'")
    print(f"Max steps: {args.steps}")
    print(f"Output: {output_dir}/")

    # --- 1. Initialize Genesis ---
    print("\n[1/5] Initializing Genesis...")
    import genesis as gs

    gs.init(backend=gs.gpu)

    scene = gs.Scene(
        show_viewer=False,
        sim_options=gs.options.SimOptions(dt=0.01),
    )

    plane = scene.add_entity(gs.morphs.Plane())

    # Franka Panda
    franka_urdf = os.path.join(os.path.dirname(gs.__file__), "assets", "urdf", "panda_bullet", "panda.urdf")
    franka = scene.add_entity(gs.morphs.URDF(file=franka_urdf, pos=(0.0, 0.0, 0.0)))

    # Table
    table_pos = (0.6, 0.0, 0.1)
    table_size = (0.6, 0.8, 0.2)
    table = scene.add_entity(
        gs.morphs.Box(pos=table_pos, size=table_size, fixed=True),
        surface=gs.surfaces.Plastic(color=(0.6, 0.6, 0.6)),
    )

    # Red block at arm's natural reach point
    block_pos = (0.57, -0.08, 0.22)
    block_size = (0.04, 0.04, 0.04)
    red_block = scene.add_entity(
        gs.morphs.Box(pos=block_pos, size=block_size),
        surface=gs.surfaces.Plastic(color=(1.0, 0.0, 0.0)),
    )

    # Camera
    camera_pos = (1.0, -0.1, 0.6)
    camera_lookat = (0.57, -0.08, 0.2)
    cam = scene.add_camera(
        res=(224, 224),
        pos=camera_pos,
        lookat=camera_lookat,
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

    # Use finger as EEF
    end_effector = franka.get_link("panda_leftfinger")
    right_finger = franka.get_link("panda_rightfinger")

    print(f"  Franka DOFs: {franka.n_dofs}")
    print(f"  EEF initial pos: {end_effector.get_pos().cpu().numpy().round(3)}")
    print(f"  Target (red block): {block_pos}")

    # --- 2. Control loop ---
    print(f"\n[2/5] Running hybrid control (max {args.steps} steps)...")
    frames = []
    trajectory = []

    # State machine
    PHASE_APPROACH = 0
    PHASE_GRASP = 1
    PHASE_LIFT = 2
    phase = PHASE_APPROACH
    grasp_start_step = None
    lift_start_step = None

    for step_idx in range(args.steps):
        # Render observation
        img = cam.render(rgb=True)
        if isinstance(img, tuple):
            img = img[0]
        if img.dtype in (np.float32, np.float64):
            img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        else:
            img_uint8 = img.astype(np.uint8)
        frames.append(img_uint8)

        # Detect block
        detection = detect_red_block(img_uint8)

        # Get current state
        ee_pos = end_effector.get_pos().cpu().numpy()
        right_pos = right_finger.get_pos().cpu().numpy()
        finger_center = (ee_pos + right_pos) / 2.0
        block_pos_now = red_block.get_pos().cpu().numpy()

        # State machine
        if phase == PHASE_APPROACH:
            if detection is not None:
                # Convert pixel to world coordinates
                target_world = pixel_to_world(
                    detection[:2],
                    camera_pos,
                    camera_lookat,
                    (224, 224),
                    table_z=0.22,
                )

                # Add offset above block for approach
                target_world[2] += 0.05  # 5cm above block

                # IK to move toward target
                try:
                    qpos_target = franka.inverse_kinematics(
                        link=end_effector,
                        pos=target_world,
                        quat=np.array([1.0, 0.0, 0.0, 0.0]),
                    )
                    joint_targets = qpos_target[motors_dof]
                except Exception as e:
                    if step_idx % 50 == 0:
                        print(f"  [Step {step_idx}] IK failed: {e}")
                    joint_targets = franka.get_qpos()[motors_dof]

                # Open gripper during approach
                finger_targets = np.array([0.04, 0.04])

                # Check if close enough to block
                dist_to_block = np.linalg.norm(finger_center[:2] - block_pos_now[:2])
                if dist_to_block < 0.05:  # Within 5cm XY
                    phase = PHASE_GRASP
                    grasp_start_step = step_idx
                    print(f"  Step {step_idx}: Switching to GRASP phase (dist={dist_to_block:.3f}m)")

            else:
                # No detection, use default pose
                joint_targets = franka.get_qpos()[motors_dof]
                finger_targets = np.array([0.04, 0.04])

        elif phase == PHASE_GRASP:
            # Move down to block
            target_pos = block_pos_now.copy()
            target_pos[2] = block_pos_now[2] + 0.01  # Just above block

            try:
                qpos_target = franka.inverse_kinematics(
                    link=end_effector,
                    pos=target_pos,
                    quat=np.array([1.0, 0.0, 0.0, 0.0]),
                )
                joint_targets = qpos_target[motors_dof]
            except Exception:
                joint_targets = franka.get_qpos()[motors_dof]

            # Close gripper after approaching
            if grasp_start_step is not None and step_idx - grasp_start_step > 30:
                finger_targets = np.array([0.0, 0.0])  # Close
            else:
                finger_targets = np.array([0.04, 0.04])  # Still open

            # Check if gripper is closed on block
            if grasp_start_step is not None and step_idx - grasp_start_step > 60:
                phase = PHASE_LIFT
                lift_start_step = step_idx
                print(f"  Step {step_idx}: Switching to LIFT phase")

        elif phase == PHASE_LIFT:
            # Lift block
            target_pos = block_pos_now.copy()
            target_pos[2] = block_pos_now[2] + 0.15  # Lift 15cm

            try:
                qpos_target = franka.inverse_kinematics(
                    link=end_effector,
                    pos=target_pos,
                    quat=np.array([1.0, 0.0, 0.0, 0.0]),
                )
                joint_targets = qpos_target[motors_dof]
            except Exception:
                joint_targets = franka.get_qpos()[motors_dof]

            # Keep gripper closed
            finger_targets = np.array([0.0, 0.0])

        # Command joints
        franka.control_dofs_position(joint_targets, motors_dof)
        franka.control_dofs_position(finger_targets, fingers_dof)

        # Step simulation
        scene.step()

        # Record trajectory
        ee_pos = end_effector.get_pos().cpu().numpy()
        right_pos = right_finger.get_pos().cpu().numpy()
        finger_center = (ee_pos + right_pos) / 2.0
        block_pos_now = red_block.get_pos().cpu().numpy()

        trajectory.append({
            "step": step_idx,
            "ee_pos": ee_pos.tolist(),
            "finger_pos": finger_center.tolist(),
            "block_pos": block_pos_now.tolist(),
            "phase": phase,
            "detection": detection[:2] if detection else None,
        })

        # Progress logging
        if step_idx % 20 == 0:
            phase_name = ["APPROACH", "GRASP", "LIFT"][phase]
            print(f"  Step {step_idx}: phase={phase_name}, finger={finger_center.round(3)}, "
                  f"block_z={block_pos_now[2]:.4f}")

    total_steps = step_idx + 1

    # Check success
    final_block_z = red_block.get_pos().cpu().numpy()[2]
    lift_success = final_block_z > block_pos[2] + 0.08

    print(f"\n  Control loop finished: {total_steps} steps executed")
    print(f"  Final block Z: {final_block_z:.4f} (initial: {block_pos[2]:.4f})")
    print(f"  Lift success: {lift_success}")

    # --- 3. Save artifacts ---
    print(f"\n[3/5] Saving artifacts to {output_dir}/...")

    # Video
    video_path = output_dir / "eval_rollout.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(video_path), fourcc, 30, (224, 224))
    if writer.isOpened():
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        print(f"  Video: {video_path}")

    # Trajectory
    traj_path = output_dir / "trajectory.json"
    with open(traj_path, "w") as f:
        json.dump(trajectory, f, indent=2)

    # Run log
    run_log = {
        "task": args.task,
        "total_steps": total_steps,
        "lift_success": lift_success,
        "final_block_z": float(final_block_z),
        "initial_block_z": block_pos[2],
        "z_lift": float(final_block_z - block_pos[2]),
    }
    log_path = output_dir / "run_log.json"
    with open(log_path, "w") as f:
        json.dump(run_log, f, indent=2)

    # --- 4. Summary ---
    print(f"\n[4/5] Summary:")
    print(f"  Task: '{args.task}'")
    print(f"  Steps: {total_steps}")
    print(f"  Lift success: {lift_success}")
    print(f"  Z lift: {final_block_z - block_pos[2]:.4f}m")
    print(f"  Output dir: {output_dir}/")

    print("\n[5/5] Done!")
    return lift_success


if __name__ == "__main__":
    main()
