"""Headless Go2 policy evaluation + MP4 recorder (Stage 3 subprocess).

Each invocation runs in its own process and calls gs.init() independently,
so it owns its own CUDA context (isolated from the training subprocess).
Records a tracking-camera MP4 of the Go2 policy for ``num_steps`` steps.

Reference: Stage3_Plan_Detailed.md chapter 3.
"""
import argparse
import os
import pickle

import cv2
import torch

import genesis as gs
from rsl_rl.runners import OnPolicyRunner

from go2_env import Go2Env


def parse_args():
    parser = argparse.ArgumentParser(description="Headless Go2 policy evaluation + MP4 recorder")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to a PPO checkpoint (.pt). If missing/None, uses zero actions.")
    parser.add_argument("--output", type=str, required=True,
                        help="Output MP4 file path.")
    parser.add_argument("--num_steps", type=int, default=400,
                        help="Number of simulation steps to record (~8s at dt=0.02s).")
    parser.add_argument("--res", type=str, default="640,480",
                        help="Output resolution as W,H.")
    parser.add_argument("--fps", type=int, default=50,
                        help="Output video FPS.")
    parser.add_argument("--log_dir", type=str, default="logs/go2-walking",
                        help="Directory containing cfgs.pkl (env + train configs).")
    return parser.parse_args()


def main():
    args = parse_args()

    W, H = map(int, args.res.split(","))
    if W <= 0 or H <= 0:
        raise ValueError(f"Invalid resolution: {args.res}")

    # 1. One gs.init per subprocess (independent CUDA context).
    gs.init(backend=gs.gpu, precision="32", logging_level="warning")

    # 2. Load cfgs. Official script dumps [env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg].
    #    If cfgs.pkl is missing (epoch-0 eval runs BEFORE training writes it), fall back to
    #    building cfgs in-process from the vendored go2_train module so phase 1 is self-sufficient.
    cfg_path = os.path.join(args.log_dir, "cfgs.pkl")
    if os.path.exists(cfg_path):
        with open(cfg_path, "rb") as f:
            env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(f)
        print(f"[Eval] Loaded cfgs from {cfg_path}")
    else:
        print(f"[Eval] {cfg_path} not found; building cfgs in-process from go2_train (epoch-0 safe path)")
        from go2_train import get_cfgs, get_train_cfg
        env_cfg, obs_cfg, reward_cfg, command_cfg = get_cfgs()
        train_cfg = get_train_cfg("go2-walking")
        train_cfg["save_interval"] = 50  # keep consistent with train_subprocess

    # 3. Build single env with a tracking camera added BEFORE scene.build()
    #    (add_camera is @assert_unbuilt, so it must happen inside Go2Env.__init__).
    #    Go2Env declares rendered_envs_idx=[0] -> this single env is the rendered one.
    camera_cfg = dict(
        model="pinhole",
        res=(W, H),
        pos=(2.5, 2.5, 1.5),
        lookat=(0.0, 0.0, 0.4),
        up=(0, 0, 1),
        fov=30,
    )
    env = Go2Env(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=False,
        camera_cfg=camera_cfg,
    )
    cam = env.cam

    # 5. Build runner + inference policy if checkpoint provided.
    policy = None
    if args.checkpoint:
        if os.path.exists(args.checkpoint):
            print(f"[Eval] Loading checkpoint: {args.checkpoint}")
            runner = OnPolicyRunner(env, train_cfg, args.log_dir, device=gs.device)
            runner.load(args.checkpoint)
            policy = runner.get_inference_policy(device=gs.device)
        else:
            print(f"[Eval] Warning: checkpoint not found ({args.checkpoint}); using zero actions.")

    # 6. Reset. Go2Env.reset() -> get_observations() -> TensorDict{"policy": ...}.
    obs = env.reset()

    # 7. Recording loop.
    frames = []
    for step in range(args.num_steps):
        if policy is not None:
            with torch.no_grad():
                # rsl-rl 5.0.1 MLPModel indexes obs by obs_group name internally
                # (obs["policy"]), so pass the full TensorDict `obs`, NOT obs["policy"].
                action = policy(obs)
        else:
            action = torch.zeros((1, env.num_actions), device=gs.device)

        # Go2Env.step returns 4-tuple, NOT 5-tuple.
        obs, rew, reset_buf, extras = env.step(action)

        # Track robot base with camera.
        robot_pos = env.robot.get_pos()[0].cpu().numpy()
        cam.set_pose(
            pos=(robot_pos[0] + 1.5, robot_pos[1] + 1.5, robot_pos[2] + 0.8),
            lookat=(robot_pos[0], robot_pos[1], robot_pos[2] + 0.3),
        )

        frame = cam.render(rgb=True)
        # cam.render returns a 4-tuple (rgb, depth, seg, normal); take the rgb array.
        if isinstance(frame, tuple):
            frame = frame[0]
        frame_uint8 = (frame * 255).astype("uint8")
        frames.append(cv2.cvtColor(frame_uint8, cv2.COLOR_RGB2BGR))

        if (step + 1) % 100 == 0:
            print(f"[Eval] recorded {step + 1}/{args.num_steps} frames")

    # 8. Write MP4 via cv2.VideoWriter.
    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.output, fourcc, args.fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError(
            f"[Eval] cv2.VideoWriter failed to open for {args.output}. "
            "Check ffmpeg/opencv codec support."
        )
    for f in frames:
        writer.write(f)
    writer.release()

    print(f"[Eval] Saved {len(frames)} frames to {args.output}")


if __name__ == "__main__":
    main()
