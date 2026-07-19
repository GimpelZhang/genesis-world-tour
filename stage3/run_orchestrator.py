"""Stage 3 master scheduler (5-phase pipeline).

Sequentially calls eval_subprocess.py and train_subprocess.py via subprocess.run
for process isolation (each subprocess owns its own gs.init / CUDA context).

Phase sequence:
  1. Epoch 0 untrained video   (eval, no checkpoint)
  2. Train phase 1 (0 -> 50)   (train, no resume)
  3. Epoch 50 mid video         (eval, model_50.pt)
  4. Train phase 2 (50 -> 100)  (train, --resume, absolute target 100)
  5. Epoch 100 final video      (eval, model_100.pt)

Reference: Stage3_Plan_Detailed.md chapter 5.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

STAGE3_DIR = Path(__file__).resolve().parent


def run_command(cmd, phase_name):
    print(f"\n[Orchestrator] ===== Phase: {phase_name} =====")
    print(f"[Orchestrator] Command: {' '.join(cmd)}")
    print(f"[Orchestrator] CWD: {STAGE3_DIR}")
    start = time.time()
    try:
        subprocess.run(cmd, cwd=STAGE3_DIR, check=True, capture_output=False, text=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Phase {phase_name} failed, returncode {e.returncode}") from e
    elapsed = time.time() - start
    print(f"[Orchestrator] Phase {phase_name} done in {elapsed:.1f}s")


def assert_file(relative_path, phase_name):
    full = STAGE3_DIR / relative_path
    if not full.exists():
        raise FileNotFoundError(f"Phase {phase_name} requires file that does not exist: {full}")


def preflight():
    # Check required source files.
    required_files = ["train_subprocess.py", "eval_subprocess.py", "go2_env.py", "go2_train.py"]
    for f in required_files:
        assert_file(f, "pre-flight")

    # Ensure output directories can be created.
    os.makedirs(STAGE3_DIR / "rl_visualizations", exist_ok=True)
    os.makedirs(STAGE3_DIR / "logs", exist_ok=True)

    # Confirm interpreter is from autosim env.
    exe = Path(sys.executable).resolve()
    if "autosim" not in str(exe):
        print(f"[Orchestrator] WARNING: interpreter {exe} does not appear to be in autosim env; "
              "ensure `conda activate /mnt/robot/conda/envs/autosim` was run.")

    # Optional GPU availability check.
    if shutil.which("nvidia-smi"):
        try:
            subprocess.run(["nvidia-smi", "--query-gpu=name,memory.free",
                            "--format=csv,noheader"], check=True,
                           capture_output=False, text=True)
        except subprocess.CalledProcessError:
            print("[Orchestrator] WARNING: nvidia-smi query failed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Only print the 5-phase commands, do not execute.")
    args = parser.parse_args()

    phases = [
        (
            "Epoch 0 untrained video",
            [
                "python", "eval_subprocess.py",
                "--output", "rl_visualizations/eval_epoch_0_untrained.mp4",
                "--num_steps", "400",
            ],
            None,
        ),
        (
            "Train phase 1 (0->50)",
            [
                "python", "train_subprocess.py",
                "--num_envs", "2048",
                "--max_iterations", "50",
                "--exp_name", "go2-walking",
            ],
            None,
        ),
        (
            "Epoch 50 mid video",
            [
                "python", "eval_subprocess.py",
                "--checkpoint", "logs/go2-walking/model_50.pt",
                "--output", "rl_visualizations/eval_epoch_50_mid.mp4",
                "--num_steps", "400",
            ],
            "logs/go2-walking/model_50.pt",
        ),
        (
            "Train phase 2 (50->100)",
            [
                "python", "train_subprocess.py",
                "--num_envs", "2048",
                "--max_iterations", "100",  # ABSOLUTE target! internal delta = 50
                "--exp_name", "go2-walking",
                "--resume",
            ],
            "logs/go2-walking/model_50.pt",
        ),
        (
            "Epoch 100 final video",
            [
                "python", "eval_subprocess.py",
                "--checkpoint", "logs/go2-walking/model_100.pt",
                "--output", "rl_visualizations/eval_epoch_100_final.mp4",
                "--num_steps", "400",
            ],
            "logs/go2-walking/model_100.pt",
        ),
    ]

    if args.dry_run:
        print("[Orchestrator] --dry-run mode, only printing commands:")
        for phase_name, cmd, _ in phases:
            print(f"  [{phase_name}] {' '.join(cmd)}")
        return

    preflight()

    for phase_name, cmd, checkpoint in phases:
        if checkpoint is not None:
            assert_file(checkpoint, phase_name)
        run_command(cmd, phase_name)

    print("\n[Orchestrator] All phases complete. Deliverables:")
    for mp4 in [
        "rl_visualizations/eval_epoch_0_untrained.mp4",
        "rl_visualizations/eval_epoch_50_mid.mp4",
        "rl_visualizations/eval_epoch_100_final.mp4",
    ]:
        print(f"  - {STAGE3_DIR / mp4}")
    print(f"  - {STAGE3_DIR / 'logs/go2-walking/model_50.pt'}")
    print(f"  - {STAGE3_DIR / 'logs/go2-walking/model_100.pt'}")


if __name__ == "__main__":
    main()
