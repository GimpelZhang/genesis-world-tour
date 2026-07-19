#!/usr/bin/env python3
"""Stage 3 automated verification gate. No image viewing required.

Validates:
  1. MP4 structural integrity (ffprobe: resolution, codec, duration, frames, size).
  2. Checkpoint existence (cfgs.pkl, model_50.pt, model_100.pt).
  3. Training-curve improvement (tensorboard Train/mean_reward last > first).

Exit 0 = all pass, 1 = any fail.

Reference: Stage3_Plan_Detailed.md chapter 6.
"""
import json
import os
import subprocess
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

LOG_DIR = "logs/go2-walking"
VIS_DIR = "rl_visualizations"
MP4_FILES = [
    "eval_epoch_0_untrained.mp4",
    "eval_epoch_50_mid.mp4",
    "eval_epoch_100_final.mp4",
]
REWARD_TAG = "Train/mean_reward"
FRAME_TARGET = 400
FRAME_TOLERANCE = 20
MIN_SIZE_BYTES = 50 * 1024


def ffprobe(path):
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "stream=width,height,nb_frames,duration,codec_name",
        "-of", "json", path,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return False, f"ffprobe failed: {r.stderr.strip()}"
    try:
        streams = json.loads(r.stdout).get("streams", [])
        if not streams:
            return False, "no video stream"
        s = streams[0]
        return True, {
            "width": int(s.get("width", 0)),
            "height": int(s.get("height", 0)),
            "codec": s.get("codec_name", ""),
            "duration": float(s.get("duration", 0.0)),
            "nb_frames": s.get("nb_frames"),
        }
    except Exception as e:
        return False, f"parse error: {e}"


def verify_mp4s():
    print("=== MP4 structural validation ===")
    ok = True
    for name in MP4_FILES:
        path = os.path.join(VIS_DIR, name)
        if not os.path.exists(path):
            print(f"FAIL {name}: file not found")
            ok = False
            continue
        size = os.path.getsize(path)
        if size < MIN_SIZE_BYTES:
            print(f"FAIL {name}: size {size}B < {MIN_SIZE_BYTES}B")
            ok = False
            continue
        valid, info = ffprobe(path)
        if not valid:
            print(f"FAIL {name}: {info}")
            ok = False
            continue
        if info["width"] != 640 or info["height"] != 480:
            print(f"FAIL {name}: resolution {info['width']}x{info['height']}")
            ok = False
            continue
        if info["codec"] not in ("h264", "mp4v", "mpeg4"):
            print(f"FAIL {name}: codec {info['codec']}")
            ok = False
            continue
        if info["duration"] <= 0:
            print(f"FAIL {name}: duration {info['duration']}s")
            ok = False
            continue
        nf = info["nb_frames"]
        if nf not in (None, "N/A"):
            try:
                n = int(nf)
                if abs(n - FRAME_TARGET) > FRAME_TOLERANCE:
                    print(f"WARN {name}: nb_frames={n}, target={FRAME_TARGET}")
            except ValueError:
                pass
        print(f"PASS {name}: {info['width']}x{info['height']} "
              f"@{info['codec']} dur={info['duration']:.2f}s size={size}B")
    return ok


def verify_checkpoints():
    print("\n=== Checkpoint existence validation ===")
    files = ["cfgs.pkl", "model_50.pt", "model_100.pt"]
    ok = True
    for name in files:
        path = os.path.join(LOG_DIR, name)
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            print(f"FAIL {path}")
            ok = False
        else:
            print(f"PASS {path}: {os.path.getsize(path)}B")
    return ok


def verify_tensorboard():
    print(f"\n=== Training-curve validation ({REWARD_TAG}) ===")
    if not os.path.isdir(LOG_DIR):
        print(f"FAIL {LOG_DIR} not found")
        return False
    ea = EventAccumulator(LOG_DIR)
    ea.Reload()
    scalars = ea.Tags().get("scalars", [])
    if REWARD_TAG not in scalars:
        print(f"FAIL tag {REWARD_TAG} not found; available: {scalars[:20]}")
        return False
    events = ea.Scalars(REWARD_TAG)
    if len(events) < 2:
        print(f"FAIL only {len(events)} reward samples")
        return False
    first, last = events[0].value, events[-1].value
    print(f"first reward (step {events[0].step}) = {first:.4f}")
    print(f"last  reward (step {events[-1].step}) = {last:.4f}")
    if last <= first:
        print(f"FAIL reward did not improve ({last:.4f} <= {first:.4f})")
        return False
    print(f"PASS reward improved {first:.4f} -> {last:.4f}")
    return True


def main():
    results = {
        "mp4s": verify_mp4s(),
        "checkpoints": verify_checkpoints(),
        "tensorboard": verify_tensorboard(),
    }
    print("\n=== Summary ===")
    for k, v in results.items():
        print(f"{k}: {'PASS' if v else 'FAIL'}")
    if all(results.values()):
        print("\nSTAGE 3 VERIFICATION PASSED")
        return 0
    print("\nSTAGE 3 VERIFICATION FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
