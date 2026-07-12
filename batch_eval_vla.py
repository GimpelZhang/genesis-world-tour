"""
batch_eval_vla.py - Stage 2 批量 VLA 闭环评估
在多个程序化生成的场景上运行 OpenVLA-7B 闭环测试

Usage:
    python batch_eval_vla.py [--output_dir DIR] [--steps STEPS] [--scenes NAME ...]
"""

import os
os.environ["HF_HOME"] = "/mnt/robot/.cache/huggingface"

import json
import argparse
import numpy as np
import torch
import cv2
from datetime import datetime
from pathlib import Path
from PIL import Image

from scene_factory import build_scene_from_config, get_all_scene_configs


# ==================== Utilities (from vla_closed_loop_demo.py) ====================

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
            *(np.sin(delta_angle / 2) * axis),
        ])
    else:
        delta_quat = np.array([1.0, 0.0, 0.0, 0.0])
    return gs.transform_quat_by_quat(current_quat, delta_quat)


# ==================== Single Scene Evaluation ====================

def run_single_scene(model, processor, config, output_dir, max_steps=1000):
    """
    在单个场景配置上运行 VLA 闭环评估。

    Args:
        model: 已加载的 OpenVLA 模型
        processor: 已加载的 processor
        config: 场景配置字典
        output_dir: 输出目录路径
        max_steps: 最大仿真步数

    Returns:
        dict: {
            "scene_name": str,
            "success": bool,
            "success_step": int or None,
            "final_target_z": float,
            "z_lift": float,
            "total_steps": int,
            "video_path": str,
            "trajectory_path": str,
        }
    """
    import genesis as gs

    scene_name = config["name"]
    instruction = config["task_instruction"]
    print(f"\n{'='*60}")
    print(f"Scene: {scene_name}")
    print(f"Task: '{instruction}'")
    print(f"{'='*60}")

    # --- 1. 创建场景 ---
    env = build_scene_from_config(config)
    scene = env["scene"]
    franka = env["franka"]
    end_effector = env["end_effector"]
    target_entity = env["target_entity"]
    cam = env["cam"]
    target_pos = env["target_pos"]
    target_z_init = env["target_z_init"]
    motors_dof = env["motors_dof"]
    fingers_dof = env["fingers_dof"]

    # Finger links for gripper tip position tracking
    left_finger = franka.get_link("panda_leftfinger")
    right_finger = franka.get_link("panda_rightfinger")

    # --- 2. 初始化动作反归一化器 ---
    action_denorm = ActionDenormalizer(
        pos_scale=0.05, rot_scale=0.1,
        pos_clip=(-0.1, 0.1), rot_clip=(-0.2, 0.2),
    )

    # --- 3. 闭环控制循环 ---
    frames = []
    trajectory = []
    converged_steps = 0
    task_completed = False
    completion_step = None
    lift_threshold = 0.08  # 目标物体需抬起 8cm

    for step_idx in range(max_steps):
        # 渲染观测
        img = cam.render(rgb=True)
        if isinstance(img, tuple):
            img = img[0]
        if img.dtype in (np.float32, np.float64):
            img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        else:
            img_uint8 = img.astype(np.uint8)
        frames.append(img_uint8)

        # VLA 推理
        pil_img = Image.fromarray(img_uint8)
        prompt = f"In: {instruction}\nOut:"
        inputs = processor(prompt, pil_img).to("cuda", dtype=torch.bfloat16)

        with torch.inference_mode():
            raw_action = model.predict_action(
                **inputs, unnorm_key="bridge_orig", do_sample=False,
            )

        # 处理 tensor/numpy 返回值
        if isinstance(raw_action, torch.Tensor):
            raw_action = raw_action.cpu().float().numpy()
        else:
            raw_action = np.array(raw_action, dtype=np.float32)

        # 反归一化
        action = action_denorm.denormalize(raw_action)

        # 获取当前 EEF 状态
        current_pos = end_effector.get_pos().cpu().numpy()
        current_quat = end_effector.get_quat().cpu().numpy()

        # 计算目标位姿
        target_ee_pos = current_pos + action["delta_pos"]
        target_ee_quat = compute_target_quat(current_quat, action["delta_rot"])

        # IK 求解 - 返回 qpos (16,)，必须用 motors_dof 索引
        try:
            qpos_target = franka.inverse_kinematics(
                link=end_effector, pos=target_ee_pos, quat=target_ee_quat,
            )
            joint_targets = qpos_target[motors_dof]
        except Exception as e:
            if step_idx % 50 == 0:
                print(f"  [Step {step_idx}] IK failed: {e}")
            joint_targets = franka.get_qpos()[motors_dof]

        # 夹爪控制
        finger_targets = map_gripper(action["gripper"])

        # 发送关节指令
        franka.control_dofs_position(joint_targets, motors_dof)
        franka.control_dofs_position(finger_targets, fingers_dof)

        # 物理仿真步进
        scene.step()

        # 记录轨迹 (use finger center for accurate position tracking)
        ee_pos = end_effector.get_pos().cpu().numpy()
        left_pos = left_finger.get_pos().cpu().numpy()
        right_pos = right_finger.get_pos().cpu().numpy()
        finger_center_pos = (left_pos + right_pos) / 2.0
        block_pos_now = target_entity.get_pos().cpu().numpy()

        trajectory.append({
            "step": step_idx,
            "ee_pos": ee_pos.tolist(),
            "finger_pos": finger_center_pos.tolist(),
            "block_pos": block_pos_now.tolist(),
            "gripper_cmd": action["gripper"],
        })

        # 发散检测
        qpos = franka.get_qpos().cpu().numpy()
        if np.any(np.isnan(qpos)) or np.any(np.isinf(qpos)):
            print(f"  [Step {step_idx}] NaN/Inf detected - stopping")
            break

        # 成功判定：根据任务类型选择标准
        finger_dist = np.linalg.norm(finger_center_pos - block_pos_now)

        if "reach" in instruction.lower():
            # Reach task: finger within 5cm of block
            if finger_dist < 0.05:
                converged_steps += 1
                if converged_steps >= 30 and not task_completed:
                    task_completed = True
                    completion_step = step_idx
                    print(f"  *** TASK COMPLETED at step {step_idx}! ***")
                    print(f"      Finger dist: {finger_dist:.4f}m < 0.05m")
            else:
                converged_steps = 0
        else:
            # Pick-and-lift task: Z height > initial + 0.08m
            current_target_z = block_pos_now[2]
            if current_target_z > target_z_init + lift_threshold:
                converged_steps += 1
                if converged_steps >= 5 and not task_completed:
                    task_completed = True
                    completion_step = step_idx
                    print(f"  *** TASK COMPLETED at step {step_idx}! ***")
                    print(f"      Target Z: {current_target_z:.4f} > {target_z_init + lift_threshold:.4f}")
            else:
                converged_steps = 0

        # 进度日志
        if step_idx % 50 == 0:
            print(f"  Step {step_idx}: target_z={block_pos_now[2]:.4f}, "
                  f"finger={finger_center_pos.round(3)}, grip={action['gripper']:.2f}")

    total_steps = step_idx + 1

    # --- 4. 保存产物 ---
    out = Path(output_dir) / scene_name
    out.mkdir(parents=True, exist_ok=True)

    # 视频
    video_path = out / "eval_rollout.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(video_path), fourcc, 30, (224, 224))
    if writer.isOpened():
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()

    # 轨迹
    traj_path = out / "trajectory.json"
    with open(traj_path, "w") as f:
        json.dump(trajectory, f, indent=2)

    # 运行日志
    final_target_z = target_entity.get_pos().cpu().numpy()[2]
    run_log = {
        "scene_name": scene_name,
        "instruction": instruction,
        "total_steps": total_steps,
        "task_completed": task_completed,
        "completion_step": completion_step,
        "target_z_init": target_z_init,
        "final_target_z": float(final_target_z),
        "z_lift": float(final_target_z - target_z_init),
        "lift_threshold": lift_threshold,
        "video_file": str(video_path),
        "trajectory_file": str(traj_path),
    }
    log_path = out / "run_log.json"
    with open(log_path, "w") as f:
        json.dump(run_log, f, indent=2)

    print(f"\n  Result: {'SUCCESS' if task_completed else 'FAILED'}")
    print(f"  Z lift: {final_target_z - target_z_init:.4f}m (threshold: {lift_threshold}m)")
    print(f"  Video: {video_path}")

    # --- 5. 返回结果 ---
    return {
        "scene_name": scene_name,
        "success": task_completed,
        "success_step": completion_step,
        "final_target_z": float(final_target_z),
        "z_lift": float(final_target_z - target_z_init),
        "total_steps": total_steps,
        "video_path": str(video_path),
        "trajectory_path": str(traj_path),
    }


# ==================== Main Entry ====================

def main():
    parser = argparse.ArgumentParser(description="Stage 2 Batch VLA Evaluation")
    parser.add_argument("--output_dir", type=str, default="stage2_eval")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--scenes", type=str, nargs="*", default=None,
                        help="Scene names to run (default: all 3)")
    args = parser.parse_args()

    # --- 1. 加载 VLA 模型（一次性）---
    # CRITICAL: 必须在 Genesis 初始化之前加载
    print("[1/4] Loading OpenVLA-7B...")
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

    # --- 2. 加载场景配置 ---
    print("[2/4] Preparing scene configurations...")
    all_configs = get_all_scene_configs()
    if args.scenes:
        all_configs = [c for c in all_configs if c["name"] in args.scenes]
    print(f"  {len(all_configs)} scenes to evaluate")

    # --- 3. 逐场景运行 ---
    print("[3/4] Running evaluations...")
    import genesis as gs

    # CRITICAL: gs.init() 在进程中只能调用一次，必须在循环外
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

        # 场景结束后，scene 对象离开作用域，由 GC 回收
        # 注意：Genesis 没有显式的 scene.destroy() 方法

    # --- 4. 输出汇总报告 ---
    print("\n[4/4] Generating evaluation summary...")

    summary = {
        "evaluation_date": datetime.now().isoformat(),
        "model": "openvla-7b",
        "unnorm_key": "bridge_orig",
        "max_steps_per_scene": args.steps,
        "lift_threshold_m": 0.08,
        "scenes": results,
        "overall_success_rate": sum(1 for r in results if r["success"]) / len(results),
    }

    summary_path = Path(args.output_dir) / "eval_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # 打印汇总
    print(f"\n{'='*60}")
    print(f"EVALUATION SUMMARY")
    print(f"{'='*60}")
    for r in results:
        status = "PASS" if r["success"] else "FAIL"
        print(f"  [{status}] {r['scene_name']}: z_lift={r['z_lift']:.4f}m, steps={r['total_steps']}")
    print(f"\n  Overall: {summary['overall_success_rate']*100:.0f}% ({sum(1 for r in results if r['success'])}/{len(results)})")
    print(f"  Report: {summary_path}")


if __name__ == "__main__":
    main()
