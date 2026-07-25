"""
verify_stage2.py - No-image verification gate for Stage 2 batch VLA eval.

Checks the 8-scene dual-camera output:
  - 8 scene dirs exist, each with wide MP4 (640x480) + vla-view MP4 (224x224)
  - ffprobe confirms dimensions/codec/frame count
  - run_log.json has dual video fields + trajectory.json exists
  - eval_summary.json has 8 scenes + overall_success_rate
  - pixel analysis (numpy/cv2, NO image viewing): each scene's wide keyframe shows the
    blue block (blue px > 0) and the wide cam is pulled back (block smaller than in vla view)

Usage:
    python verify_stage2.py [--output_dir stage2_eval_8scene]
Exit 0 = all hard gates pass.
"""

import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np

EXPECTED_SCENES = [
    "eval_scene_1_blue_target",
    "eval_scene_2_with_distractor",
    "eval_scene_3_visual_perturbation",
    "eval_scene_4_target_shift",
    "eval_scene_5_multi_distractor",
    "eval_scene_6_bright_light",
    "eval_scene_7_camera_elevation",
    "eval_scene_8_compound",
]


def ffprobe_video(path):
    """Return (width, height, nb_frames, codec) or None on failure."""
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height,nb_frames,codec_name",
             "-of", "default=noprint_wrappers=1", path],
            stderr=subprocess.STDOUT, text=True,
        )
        d = {}
        for line in out.strip().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                d[k] = v

        def _int(v):
            try:
                return int(v)
            except (TypeError, ValueError):
                return 0  # nb_frames can be "N/A" on some MP4/FFmpeg builds

        return _int(d.get("width", 0)), _int(d.get("height", 0)), _int(d.get("nb_frames", 0)), d.get("codec_name", "")
    except Exception as e:
        return None


def blue_mask_px(bgr_img):
    """Count blue-block pixels in a BGR image."""
    B, G, R = bgr_img[:, :, 0].astype(int), bgr_img[:, :, 1].astype(int), bgr_img[:, :, 2].astype(int)
    return int(((B > 110) & (B > R + 40) & (B > G + 15)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="stage2_eval_8scene")
    args = ap.parse_args()

    out = args.output_dir
    failures = []
    passed = []

    print(f"=== Stage 2 verification: {out} ===\n")

    # --- 1. eval_summary.json ---
    summary_path = os.path.join(out, "eval_summary.json")
    if not os.path.isfile(summary_path):
        failures.append(f"MISSING eval_summary.json at {summary_path}")
    else:
        with open(summary_path) as f:
            summary = json.load(f)
        scenes = summary.get("scenes", [])
        if len(scenes) != 8:
            failures.append(f"eval_summary has {len(scenes)} scenes, expected 8")
        else:
            passed.append("eval_summary.json has 8 scenes")
        print(f"  overall_success_rate: {summary.get('overall_success_rate')}")
        for s in scenes:
            tag = "PASS" if s.get("success") else "FAIL"
            print(f"    [{tag}] {s['scene_name']}: z_lift={s.get('z_lift',0)*100:.2f}cm "
                  f"touch={s.get('final_touch_dist_cm',0):.1f}cm steps={s.get('total_steps')}")

    # --- 2. per-scene checks ---
    print()
    for scene in EXPECTED_SCENES:
        sdir = os.path.join(out, scene)
        if not os.path.isdir(sdir):
            failures.append(f"MISSING scene dir: {sdir}")
            continue

        wide_mp4 = os.path.join(sdir, "eval_rollout.mp4")
        vla_mp4 = os.path.join(sdir, "eval_rollout_vlaview.mp4")
        log_path = os.path.join(sdir, "run_log.json")
        traj_path = os.path.join(sdir, "trajectory.json")

        # files exist
        for p, label in [(wide_mp4, "wide mp4"), (vla_mp4, "vla mp4"),
                         (log_path, "run_log.json"), (traj_path, "trajectory.json")]:
            if not os.path.isfile(p):
                failures.append(f"{scene}: missing {label} ({p})")

        # ffprobe dimensions
        wi = ffprobe_video(wide_mp4)
        vi = ffprobe_video(vla_mp4)
        if wi is None or wi[0] != 640 or wi[1] != 480:
            failures.append(f"{scene}: wide mp4 not 640x480 (got {wi})")
        else:
            passed.append(f"{scene}: wide {wi[0]}x{wi[1]} {wi[3]} {wi[2]}f")
        if vi is None or vi[0] != 224 or vi[1] != 224:
            failures.append(f"{scene}: vla mp4 not 224x224 (got {vi})")
        else:
            passed.append(f"{scene}: vla {vi[0]}x{vi[1]} {vi[3]} {vi[2]}f")

        # run_log dual-video fields
        if os.path.isfile(log_path):
            with open(log_path) as f:
                rl = json.load(f)
            if not rl.get("video_file"):
                failures.append(f"{scene}: run_log missing video_file")
            if not rl.get("video_file_vla_view"):
                failures.append(f"{scene}: run_log missing video_file_vla_view")
            if "wide_camera" not in rl:
                failures.append(f"{scene}: run_log missing wide_camera dict")
            else:
                passed.append(f"{scene}: run_log has dual video fields + wide_camera")

        # pixel analysis: step-0 keyframe (arm at home, block unobstructed) - cleanest baseline
        # for the wide-vs-vla block-fraction comparison. Mid-rollout the diverged arm can
        # occlude the block in the close VLA view (expected VLA behavior, not a capture fault).
        wide_kf = os.path.join(sdir, "frame_0_*.png")
        vla_kf = os.path.join(sdir, "frame_vlaview_0_*.png")
        import glob
        wk = sorted(glob.glob(wide_kf))
        vk = sorted(glob.glob(vla_kf))
        if not wk or not vk:
            failures.append(f"{scene}: missing step-0 keyframes (frame_0_*/frame_vlaview_0_*)")
        else:
            w_img = cv2.imread(wk[0])
            v_img = cv2.imread(vk[0])
            if w_img is None or w_img.shape[:2] != (480, 640):
                failures.append(f"{scene}: wide keyframe not 480x640 (got {None if w_img is None else w_img.shape})")
            else:
                w_blue = blue_mask_px(w_img)
                if w_blue == 0:
                    failures.append(f"{scene}: wide keyframe has 0 blue-block px (block not visible)")
                else:
                    passed.append(f"{scene}: wide keyframe blue block = {w_blue}px")
            if v_img is None or v_img.shape[:2] != (224, 224):
                failures.append(f"{scene}: vla keyframe not 224x224 (got {None if v_img is None else v_img.shape})")
            elif w_img is not None and w_blue > 0:
                v_blue = blue_mask_px(v_img)
                # wide cam is pulled back -> block should be SMALLER fraction in wide than vla
                w_frac = w_blue / (640 * 480)
                v_frac = v_blue / (224 * 224)
                if v_frac <= w_frac:
                    failures.append(f"{scene}: wide block fraction ({w_frac:.4f}) >= vla ({v_frac:.4f}) "
                                    f"- wide cam not pulled back as expected")
                else:
                    passed.append(f"{scene}: wide pulled back (block {w_frac:.4f} < vla {v_frac:.4f})")

    # --- summary ---
    print(f"\n=== PASSED ({len(passed)}) ===")
    for p in passed:
        print(f"  [OK] {p}")
    if failures:
        print(f"\n=== FAILED ({len(failures)}) ===")
        for f in failures:
            print(f"  [FAIL] {f}")
        print(f"\nVERDICT: FAIL ({len(failures)} hard-gate failures)")
        sys.exit(1)
    else:
        print(f"\nVERDICT: PASS - all hard gates passed ({len(passed)} checks)")
        sys.exit(0)


if __name__ == "__main__":
    main()
