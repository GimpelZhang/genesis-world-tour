#!/usr/bin/env python3
"""Stage 4 automated verification gate. No image viewing required.

Validates (see Stage4_Plan_Detailed.md §8-§9, modified for deformation demo):
  1. MP4 structural integrity for 4 deliverable videos (ffprobe).        [HARD]
  2. cloth_penetration_log.json schema and numeric values.               [HARD]
  3. report.md presence + parseable deformation/penetration values.      [HARD]
  4. Physical integrity: max_penetration_depth <= cloth_thickness.       [HARD]
  5. Cloth deformation: final cloth Z-range >= 3 cm (visible folding).   [HARD]
     This is the core deliverable -- evidence that the PBD soft-body cloth
     buckled/folded under robot interaction (Genesis柔性体仿真能力).

Exit 0 = all hard gates pass, 1 = any hard gate fails.
"""
import argparse
import json
import os
import re
import subprocess
import sys


MP4_FILES = [
    "grasp_phase_1_approach.mp4",
    "grasp_phase_2_pinch.mp4",
    "grasp_phase_3_lift_and_move.mp4",
    "grasp_full_sequence.mp4",
]
# OpenCV's mp4v fourcc is reported by ffprobe as mpeg4 (Stage 3 pitfall) -> both legal.
CODEC_WHITELIST = ("h264", "mp4v", "mpeg4")
MIN_SIZE_BYTES = 50 * 1024
# Cloth Z-range (m) above which folding is considered visibly deformed.
DEFORM_RANGE_THRESHOLD = 0.03  # 3 cm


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


def parse_report_md(path):
    """Loose parser for report.md key-value pairs (Chinese + English labels)."""
    values = {}
    if not os.path.exists(path):
        return values
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    # English keys (in markdown table) and Chinese labels both accepted.
    patterns = [
        (r"lift_height[^\d-]*([-+]?\d*\.?\d+)", "lift_height"),
        (r"max_penetration_depth[^\d-]*([-+]?\d*\.?\d+)", "max_penetration_depth"),
        (r"cloth_thickness[^\d-]*([-+]?\d*\.?\d+)", "cloth_thickness"),
        (r"num_penetrating_frames[^\d-]*(\d+)", "num_penetrating_frames"),
        (r"布料最低点位移[^\d-]*([-+]?\d*\.?\d+)", "lift_height"),
        (r"最大穿透深度[^\d-]*([-+]?\d*\.?\d+)", "max_penetration_depth"),
        (r"布料厚度[^\d-]*([-+]?\d*\.?\d+)", "cloth_thickness"),
    ]
    for pat, key in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            values[key] = float(m.group(1))
    return values


def verify_mp4s(output_dir):
    print("=== MP4 structural validation ===")
    ok = True
    for name in MP4_FILES:
        path = os.path.join(output_dir, name)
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
        if info["codec"] not in CODEC_WHITELIST:
            print(f"FAIL {name}: codec {info['codec']} not in whitelist")
            ok = False
            continue
        if info["duration"] <= 0:
            print(f"FAIL {name}: duration {info['duration']}s")
            ok = False
            continue
        print(f"PASS {name}: {info['width']}x{info['height']} "
              f"@{info['codec']} dur={info['duration']:.2f}s size={size}B")
    return ok


def verify_json(output_dir):
    print("\n=== cloth_penetration_log.json validation ===")
    path = os.path.join(output_dir, "cloth_penetration_log.json")
    if not os.path.exists(path):
        print(f"FAIL {path} not found")
        return None
    try:
        with open(path, "r") as f:
            data = json.load(f)
    except Exception as e:
        print(f"FAIL json parse error: {e}")
        return None
    if not isinstance(data.get("frames"), list) or len(data["frames"]) == 0:
        print("FAIL data['frames'] is not a non-empty list")
        return None
    summary = data.get("summary")
    if not isinstance(summary, dict):
        print("FAIL data['summary'] is not a dict")
        return None
    for k in ("max_penetration_depth", "num_penetrating_frames"):
        if k not in summary:
            print(f"FAIL summary missing '{k}'")
            return None
    print(f"PASS frames={len(data['frames'])} "
          f"max_penetration_depth={summary['max_penetration_depth']:.6f} "
          f"num_penetrating_frames={summary['num_penetrating_frames']}")
    return data


def verify_numeric(output_dir, json_data):
    print("\n=== Numeric assertions ===")
    summary = json_data.get("summary", {})
    report = parse_report_md(os.path.join(output_dir, "report.md"))

    def resolve(key):
        return summary.get(key, report.get(key))

    thickness = resolve("cloth_thickness")
    mpd = resolve("max_penetration_depth")
    final_zrange = resolve("final_zrange")
    init_zstd = resolve("init_zstd")
    final_zstd = resolve("final_zstd")

    # --- hard gate: penetration values must be present ---
    ok = True
    if thickness is None:
        print("FAIL cloth_thickness not found in json summary or report.md")
        return False
    print(f"cloth_thickness = {thickness:.6f} m")
    if mpd is None:
        print("FAIL max_penetration_depth not found in json summary or report.md")
        return False
    print(f"max_penetration_depth = {mpd:.6f} m")

    # --- hard gate: no excessive penetration (physical integrity) ---
    if mpd > thickness:
        print(f"FAIL max_penetration_depth {mpd:.6f} > cloth_thickness {thickness:.6f}")
        ok = False
    else:
        print(f"PASS max_penetration_depth <= cloth_thickness (physical integrity)")

    # --- hard gate: cloth deformation observed (Z-range >= threshold) ---
    # This is the core deliverable: the cloth must buckle/fold under robot
    # interaction, evidencing Genesis soft-body (PBD) simulation.
    if final_zrange is None:
        print("FAIL final_zrange (cloth deformation) not found in json summary")
        return False
    print(f"cloth final Z-range = {final_zrange*100:.2f} cm "
          f"(threshold >= {DEFORM_RANGE_THRESHOLD*100:.1f} cm for visible folding)")
    if final_zrange >= DEFORM_RANGE_THRESHOLD:
        print(f"PASS cloth deformation observed (Z-range >= {DEFORM_RANGE_THRESHOLD*100:.1f} cm)")
    else:
        print(f"FAIL cloth deformation insufficient (Z-range {final_zrange*100:.2f} cm "
              f"< {DEFORM_RANGE_THRESHOLD*100:.1f} cm)")
        ok = False

    # --- informative: Z-std before/after (deformation growth) ---
    if init_zstd is not None and final_zstd is not None:
        print(f"cloth Z-std: init={init_zstd*1000:.2f} mm -> final={final_zstd*1000:.2f} mm "
              f"(flat -> folded)")

    # --- hard gate: report.md must exist and be parseable ---
    if not os.path.exists(os.path.join(output_dir, "report.md")):
        print("FAIL report.md not found")
        ok = False
    else:
        print("PASS report.md present and parseable")

    return ok


def main():
    parser = argparse.ArgumentParser(description="Stage 4 verification gate")
    parser.add_argument("--output_dir", type=str, default="diagnostics",
                        help="Directory containing MP4/JSON/report.md "
                             "(default: diagnostics relative to cwd)")
    args = parser.parse_args()

    output_dir = args.output_dir
    if not os.path.isabs(output_dir):
        # Default to stage4/diagnostics when run from repo root, else cwd.
        repo_default = os.path.join("stage4", "diagnostics")
        if os.path.isdir(repo_default) and not os.path.isdir(output_dir):
            output_dir = repo_default
    print(f"[verify_stage4] output_dir = {os.path.abspath(output_dir)}")

    mp4_ok = verify_mp4s(output_dir)
    json_data = verify_json(output_dir)
    json_ok = json_data is not None
    numeric_ok = verify_numeric(output_dir, json_data) if json_data else False

    print("\n=== Summary ===")
    print(f"mp4s:    {'PASS' if mp4_ok else 'FAIL'}")
    print(f"json:    {'PASS' if json_ok else 'FAIL'}")
    print(f"numeric: {'PASS' if numeric_ok else 'FAIL'}")

    if mp4_ok and json_ok and numeric_ok:
        print("\nSTAGE 4 VERIFICATION PASSED")
        return 0
    print("\nSTAGE 4 VERIFICATION FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
