"""Massively-parallel PPO trainer for Go2 (Stage 3 subprocess).

A customized fork of the official go2_train.py. Single responsibility: train
the Go2 gait policy on one GPU, no rendering, no video. Supports both
train-from-scratch (0->100) and resume from a checkpoint (50->100).

Contract: --max_iterations is the ABSOLUTE target iteration count, not a
delta. Internally computes delta = max_iterations - loaded_iter.

Reference: Stage3_Plan_Detailed.md chapter 4.
"""
import argparse
import glob
import os
import pickle
import re
import shutil
from importlib import metadata

import torch

try:
    if int(metadata.version("rsl-rl-lib").split(".")[0]) < 5:
        raise ImportError
except (metadata.PackageNotFoundError, ImportError) as e:
    raise ImportError("Please install 'rsl-rl-lib>=5.0.0'.") from e

from rsl_rl.runners import OnPolicyRunner

import genesis as gs

from go2_env import Go2Env


def get_train_cfg(exp_name):
    train_cfg_dict = {
        "algorithm": {
            "class_name": "PPO",
            "clip_param": 0.2,
            "desired_kl": 0.01,
            "entropy_coef": 0.01,
            "gamma": 0.99,
            "lam": 0.95,
            "learning_rate": 0.001,
            "max_grad_norm": 1.0,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "schedule": "adaptive",
            "use_clipped_value_loss": True,
            "value_loss_coef": 1.0,
        },
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
        },
        "obs_groups": {
            "actor": ["policy"],
            "critic": ["policy"],
        },
        "num_steps_per_env": 24,
        "save_interval": 50,  # CHANGED from 100 to 50 -> produce both model_50.pt and model_100.pt
        "run_name": exp_name,
        "logger": "tensorboard",
    }
    return train_cfg_dict


def get_cfgs():
    env_cfg = {
        "num_actions": 12,
        "default_joint_angles": {
            "FL_hip_joint": 0.0,
            "FR_hip_joint": 0.0,
            "RL_hip_joint": 0.0,
            "RR_hip_joint": 0.0,
            "FL_thigh_joint": 0.8,
            "FR_thigh_joint": 0.8,
            "RL_thigh_joint": 1.0,
            "RR_thigh_joint": 1.0,
            "FL_calf_joint": -1.5,
            "FR_calf_joint": -1.5,
            "RL_calf_joint": -1.5,
            "RR_calf_joint": -1.5,
        },
        "joint_names": [
            "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
            "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
            "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
            "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
        ],
        "kp": 20.0,
        "kd": 0.5,
        "termination_if_roll_greater_than": 10,
        "termination_if_pitch_greater_than": 10,
        "base_init_pos": [0.0, 0.0, 0.42],
        "base_init_quat": [1.0, 0.0, 0.0, 0.0],
        "episode_length_s": 20.0,
        "resampling_time_s": 4.0,
        "action_scale": 0.25,
        "simulate_action_latency": True,
        "clip_actions": 100.0,
    }
    obs_cfg = {
        "obs_scales": {
            "lin_vel": 2.0,
            "ang_vel": 0.25,
            "dof_pos": 1.0,
            "dof_vel": 0.05,
        },
    }
    reward_cfg = {
        "tracking_sigma": 0.25,
        "base_height_target": 0.3,
        "feet_height_target": 0.075,
        "reward_scales": {
            "tracking_lin_vel": 1.0,
            "tracking_ang_vel": 0.2,
            "lin_vel_z": -1.0,
            "base_height": -50.0,
            "action_rate": -0.005,
            "similar_to_default": -0.1,
        },
    }
    command_cfg = {
        "num_commands": 3,
        "lin_vel_x_range": [0.5, 0.5],
        "lin_vel_y_range": [0, 0],
        "ang_vel_range": [0, 0],
    }
    return env_cfg, obs_cfg, reward_cfg, command_cfg


def find_latest_checkpoint(log_dir):
    """Find the model_*.pt with the highest iteration number in log_dir."""
    files = glob.glob(os.path.join(log_dir, "model_*.pt"))
    best = None
    best_iter = -1
    for f in files:
        m = re.search(r"model_(\d+)\.pt$", os.path.basename(f))
        if m:
            it = int(m.group(1))
            if it > best_iter:
                best_iter = it
                best = f
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="go2-walking")
    parser.add_argument("-B", "--num_envs", type=int, default=2048)
    parser.add_argument("--max_iterations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--resume_checkpoint", type=str, default=None)
    args = parser.parse_args()

    log_dir = f"logs/{args.exp_name}"
    env_cfg, obs_cfg, reward_cfg, command_cfg = get_cfgs()
    train_cfg = get_train_cfg(args.exp_name)
    train_cfg["save_interval"] = 50  # ensure both model_50.pt and model_100.pt are produced

    # ---- Conditional log_dir handling ----
    # Official go2_train.py unconditionally rmtree(log_dir), which would delete model_50.pt
    # during the resume phase. Only wipe when NOT resuming.
    if args.resume:
        if args.resume_checkpoint:
            checkpoint = args.resume_checkpoint
            if not os.path.exists(checkpoint):
                raise FileNotFoundError(f"explicit resume checkpoint not found: {checkpoint}")
        else:
            checkpoint = find_latest_checkpoint(log_dir)
            if checkpoint is None:
                raise FileNotFoundError(f"no model_*.pt found in {log_dir}, cannot resume")
        print(f"[Resume] will resume from checkpoint: {checkpoint}")
        os.makedirs(log_dir, exist_ok=True)  # preserve existing logs + tensorboard events
    else:
        if os.path.exists(log_dir):
            shutil.rmtree(log_dir)
        os.makedirs(log_dir, exist_ok=True)
        checkpoint = None

    # Write cfgs.pkl (overwrite; config identical across phases, keeps eval consistent).
    with open(f"{log_dir}/cfgs.pkl", "wb") as f:
        pickle.dump([env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg], f)

    gs.init(
        backend=gs.gpu,
        precision="32",
        logging_level="warning",
        seed=args.seed,
        performance_mode=True,
    )

    env = Go2Env(
        num_envs=args.num_envs,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
    )

    runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)

    if checkpoint is not None:
        # rsl-rl 5.0.1 OnPolicyRunner.load() returns loaded_dict["infos"] (not the dict),
        # and sets self.current_learning_iteration = loaded_dict["iter"] internally.
        # Read the iter directly from the checkpoint file for an unambiguous value.
        loaded_dict = torch.load(checkpoint, weights_only=False, map_location=gs.device)
        runner.load(checkpoint)
        loaded_iter = int(loaded_dict.get("iter", 0))
        print(f"[Resume] loaded iteration loaded_iter = {loaded_iter}")
    else:
        loaded_iter = 0

    # ---- Absolute-target contract: max_iterations is the ABSOLUTE target iteration ----
    # runner.learn(N) ADDS N to current_learning_iteration (loaded from checkpoint "iter").
    delta = args.max_iterations - loaded_iter
    if delta <= 0:
        raise ValueError(
            f"--max_iterations ({args.max_iterations}) must be > loaded iteration ({loaded_iter})"
        )
    print(f"[Train] will learn {delta} iterations to reach absolute target {args.max_iterations}")
    runner.learn(num_learning_iterations=delta, init_at_random_ep_len=True)

    # ---- Canonical checkpoint save ----
    # rsl-rl 5.0.1 uses 0-based iteration indexing: learn(50) runs iters 0..49 and the
    # final auto-save is model_{current_learning_iteration} = model_49.pt (NOT model_50.pt).
    # The orchestrator and eval contract on model_50.pt / model_100.pt. We normalize the
    # iteration counter to the absolute target and explicitly save a canonically-named
    # checkpoint so both the filename AND its stored "iter" field equal max_iterations.
    # This keeps phase-2 resume arithmetic exact (delta = 100 - 50 = 50, no off-by-one).
    runner.current_learning_iteration = args.max_iterations
    canonical_path = os.path.join(log_dir, f"model_{args.max_iterations}.pt")
    runner.save(canonical_path)
    print(f"[Train] saved canonical checkpoint: {canonical_path} (iter={runner.current_learning_iteration})")
    print(f"[Train] done, reached absolute target {args.max_iterations}")


if __name__ == "__main__":
    main()
