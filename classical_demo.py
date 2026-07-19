"""
classical_demo.py - 纯经典控制方案（不使用 VLA）
使用颜色检测定位方块，使用经典 IK 控制器执行 pick-and-lift。

这是为了验证：在没有 VLA 的情况下，Franka 是否能完成 pick-and-lift 任务。
如果可以，说明问题确实在 VLA 模型的本体不匹配。
"""

import os
os.environ["HF_HOME"] = "/mnt/robot/.cache/huggingface"

import argparse
import json
import cv2
import numpy as np
from datetime import datetime
from pathlib import Path


# ==================== Color Detection ====================

def detect_red_block(image):
    """Detect red block in image, return pixel center or None."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    # Red ranges in HSV
    mask1 = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([160, 100, 100]), np.array([180, 255, 255]))
    mask = mask1 | mask2

    # Morphology
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 100:
        return None

    M = cv2.moments(largest)
    if M["m00"] == 0:
        return None

    return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))


def pixel_to_world_offset(pixel_pos, image_size):
    """
    Estimate world offset from image center based on pixel position.
    Returns (dx, dy) offset in world frame (rough approximation).
    """
    u, v = pixel_pos
    w, h = image_size

    # Normalized coordinates
    nx = (u - w / 2) / (w / 2)
    ny = (v - h / 2) / (h / 2)

    # Rough scaling: assume camera FOV maps to ~0.5m at table distance
    scale = 0.3  # meters per normalized unit
    return np.array([nx * scale, ny * scale])


# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser(description="Classical Control Demo (no VLA)")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--output_dir", type=str, default="classical_eval")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Classical Pick-and-Lift Demo (no VLA)")
    print(f"Max steps: {args.steps}")
    print(f"Output: {output_dir}/")

    # --- 1. Init Genesis ---
    print("\n[1/5] Initializing Genesis...")
    import genesis as gs

    gs.init(backend=gs.gpu)

    scene = gs.Scene(
        show_viewer=False,
        sim_options=gs.options.SimOptions(dt=0.01),
    )

    plane = scene.add_entity(gs.morphs.Plane())

    franka_urdf = os.path.join(os.path.dirname(gs.__file__), "assets", "urdf", "panda_bullet", "panda.urdf")
    franka = scene.add_entity(gs.morphs.URDF(file=franka_urdf, pos=(0.0, 0.0, 0.0)))

    table = scene.add_entity(
        gs.morphs.Box(pos=(0.6, 0.0, 0.1), size=(0.6, 0.8, 0.2), fixed=True),
        surface=gs.surfaces.Plastic(color=(0.6, 0.6, 0.6)),
    )

    # Block at arm's natural reach point
    block_pos = (0.57, -0.08, 0.22)
    block = scene.add_entity(
        gs.morphs.Box(pos=block_pos, size=(0.04, 0.04, 0.04)),
        surface=gs.surfaces.Plastic(color=(1.0, 0.0, 0.0)),
    )

    cam = scene.add_camera(
        res=(224, 224),
        pos=(1.0, -0.1, 0.6),
        lookat=(0.57, -0.08, 0.2),
        up=(0, 0, 1),
    )

    scene.build()

    motors_dof = np.arange(7)
    fingers_dof = np.arange(7, 9)

    franka.set_dofs_kp(np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000]), motors_dof)
    franka.set_dofs_kv(np.array([450, 450, 350, 350, 200, 200, 200]), motors_dof)
    franka.set_dofs_kp([100.0, 100.0], fingers_dof)
    franka.set_dofs_kv([10.0, 10.0], fingers_dof)

    # Use link7 as EEF (with known offset to fingers)
    end_effector = franka.get_link("panda_link7")
    left_finger = franka.get_link("panda_leftfinger")
    right_finger = franka.get_link("panda_rightfinger")

    # Step size for gradual motion (meters per step)
    STEP_SIZE = 0.02  # 2cm per step - gradual approach to avoid oscillation

    print(f"  Franka DOFs: {franka.n_dofs}")
    print(f"  Block at: {block_pos}")

    # --- 2. Control phases ---
    print(f"\n[2/5] Running classical control...")

    PHASE_DETECT = 0
    PHASE_APPROACH = 1
    PHASE_LOWER = 2
    PHASE_GRASP = 3
    PHASE_LIFT = 4
    phase = PHASE_DETECT
    phase_start = 0

    frames = []
    trajectory = []
    target_block_pos = np.array(block_pos)

    for step_idx in range(args.steps):
        # Render
        img = cam.render(rgb=True)
        if isinstance(img, tuple):
            img = img[0]
        if img.dtype in (np.float32, np.float64):
            img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        else:
            img_uint8 = img.astype(np.uint8)
        frames.append(img_uint8)

        # Get current state
        ee_pos = end_effector.get_pos().cpu().numpy()
        lf_pos = left_finger.get_pos().cpu().numpy()
        rf_pos = right_finger.get_pos().cpu().numpy()
        finger_center = (lf_pos + rf_pos) / 2.0
        block_pos_now = block.get_pos().cpu().numpy()

        # State machine
        if phase == PHASE_DETECT:
            # Detect block position from camera
            det = detect_red_block(img_uint8)
            if det is not None:
                offset = pixel_to_world_offset(det, (224, 224))
                # Adjust block target based on detection
                target_block_pos = np.array(block_pos) + np.array([offset[0], offset[1], 0])
                print(f"  Step {step_idx}: Detected block at pixel {det}, offset {offset.round(3)}")
            else:
                print(f"  Step {step_idx}: No detection, using default block pos")

            phase = PHASE_APPROACH
            phase_start = step_idx

            # Keep current pose during detection
            joint_targets = franka.get_qpos()[motors_dof]
            finger_targets = np.array([0.04, 0.04])

        elif phase == PHASE_APPROACH:
            # Move link7 gradually toward position above block
            # Use proportional control: move STEP_SIZE toward target each step
            target_link7 = np.array([
                target_block_pos[0],
                target_block_pos[1],
                target_block_pos[2] + 0.10,  # 10cm above block
            ])

            # Compute direction and clamp step size
            direction = target_link7 - ee_pos
            dist = np.linalg.norm(direction)
            if dist > STEP_SIZE:
                direction = direction / dist * STEP_SIZE
            next_pos = ee_pos + direction

            try:
                qpos = franka.inverse_kinematics(
                    link=end_effector,
                    pos=next_pos,
                    quat=np.array([1.0, 0.0, 0.0, 0.0]),
                )
                joint_targets = qpos[motors_dof]
            except Exception:
                joint_targets = franka.get_qpos()[motors_dof]

            finger_targets = np.array([0.04, 0.04])  # Open

            # Check if close enough
            if dist < 0.05 or (step_idx - phase_start) > 80:
                phase = PHASE_LOWER
                phase_start = step_idx
                print(f"  Step {step_idx}: Switching to LOWER (dist={dist:.3f}m)")

        elif phase == PHASE_LOWER:
            # Lower to block level gradually
            target_link7 = np.array([
                target_block_pos[0],
                target_block_pos[1],
                target_block_pos[2] + 0.02,  # Just above block
            ])

            # Gradual motion
            direction = target_link7 - ee_pos
            dist = np.linalg.norm(direction)
            if dist > STEP_SIZE:
                direction = direction / dist * STEP_SIZE
            next_pos = ee_pos + direction

            try:
                qpos = franka.inverse_kinematics(
                    link=end_effector,
                    pos=next_pos,
                    quat=np.array([1.0, 0.0, 0.0, 0.0]),
                )
                joint_targets = qpos[motors_dof]
            except Exception:
                joint_targets = franka.get_qpos()[motors_dof]

            finger_targets = np.array([0.04, 0.04])  # Still open

            if (step_idx - phase_start) > 50:
                phase = PHASE_GRASP
                phase_start = step_idx
                print(f"  Step {step_idx}: Switching to GRASP")

        elif phase == PHASE_GRASP:
            # Hold position and close gripper
            target_link7 = np.array([
                target_block_pos[0],
                target_block_pos[1],
                target_block_pos[2] + 0.02,
            ])

            # Gradual motion to hold position
            direction = target_link7 - ee_pos
            dist = np.linalg.norm(direction)
            if dist > STEP_SIZE:
                direction = direction / dist * STEP_SIZE
            next_pos = ee_pos + direction

            try:
                qpos = franka.inverse_kinematics(
                    link=end_effector,
                    pos=next_pos,
                    quat=np.array([1.0, 0.0, 0.0, 0.0]),
                )
                joint_targets = qpos[motors_dof]
            except Exception:
                joint_targets = franka.get_qpos()[motors_dof]

            finger_targets = np.array([0.0, 0.0])  # Close

            if (step_idx - phase_start) > 30:
                phase = PHASE_LIFT
                phase_start = step_idx
                print(f"  Step {step_idx}: Switching to LIFT")

        elif phase == PHASE_LIFT:
            # Lift block gradually
            target_link7 = np.array([
                target_block_pos[0],
                target_block_pos[1],
                target_block_pos[2] + 0.20,  # Lift high
            ])

            # Gradual motion
            direction = target_link7 - ee_pos
            dist = np.linalg.norm(direction)
            if dist > STEP_SIZE:
                direction = direction / dist * STEP_SIZE
            next_pos = ee_pos + direction

            try:
                qpos = franka.inverse_kinematics(
                    link=end_effector,
                    pos=next_pos,
                    quat=np.array([1.0, 0.0, 0.0, 0.0]),
                )
                joint_targets = qpos[motors_dof]
            except Exception:
                joint_targets = franka.get_qpos()[motors_dof]

            finger_targets = np.array([0.0, 0.0])  # Keep closed

        # Command
        franka.control_dofs_position(joint_targets, motors_dof)
        franka.control_dofs_position(finger_targets, fingers_dof)
        scene.step()

        # Record
        ee_pos = end_effector.get_pos().cpu().numpy()
        lf_pos = left_finger.get_pos().cpu().numpy()
        rf_pos = right_finger.get_pos().cpu().numpy()
        finger_center = (lf_pos + rf_pos) / 2.0
        block_pos_now = block.get_pos().cpu().numpy()

        trajectory.append({
            "step": step_idx,
            "ee_pos": ee_pos.tolist(),
            "finger_pos": finger_center.tolist(),
            "block_pos": block_pos_now.tolist(),
            "phase": phase,
        })

        if step_idx % 20 == 0:
            phase_name = ["DETECT", "APPROACH", "LOWER", "GRASP", "LIFT"][phase]
            print(f"  Step {step_idx}: phase={phase_name}, finger={finger_center.round(3)}, "
                  f"block_z={block_pos_now[2]:.4f}")

    total_steps = step_idx + 1

    # Check success
    final_block_z = block.get_pos().cpu().numpy()[2]
    lift_success = final_block_z > block_pos[2] + 0.08

    print(f"\n  Finished: {total_steps} steps")
    print(f"  Block Z: {final_block_z:.4f} (initial: {block_pos[2]:.4f})")
    print(f"  Lift success: {lift_success}")

    # --- 3. Save ---
    print(f"\n[3/5] Saving...")

    video_path = output_dir / "eval_rollout.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(video_path), fourcc, 30, (224, 224))
    if writer.isOpened():
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()

    with open(output_dir / "trajectory.json", "w") as f:
        json.dump(trajectory, f, indent=2)

    with open(output_dir / "run_log.json", "w") as f:
        json.dump({
            "total_steps": int(total_steps),
            "lift_success": bool(lift_success),
            "final_block_z": float(final_block_z),
            "initial_block_z": float(block_pos[2]),
            "z_lift": float(final_block_z - block_pos[2]),
        }, f, indent=2)

    print(f"\n[4/5] Summary:")
    print(f"  Steps: {total_steps}")
    print(f"  Lift success: {lift_success}")
    print(f"  Z lift: {final_block_z - block_pos[2]:.4f}m")

    print("\n[5/5] Done!")


if __name__ == "__main__":
    main()
