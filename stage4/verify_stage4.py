#!/usr/bin/env python3
"""Stage 4 automated verification gate. No image viewing required.

Validates ALL THREE Stage 4 demos:
  (A) Red PBD cloth deformation demo        -> diagnostics/
  (B) Yellow PBD.Elastic sponge squeeze demo -> diagnostics_sponge/
  (C) Transparent glass + SPH water knockover -> diagnostics_glass/

For each demo, hard gates:
  1. MP4 structural integrity (ffprobe: codec in whitelist, duration>0, size>50KB).
  2. JSON log schema (frames[] non-empty, summary{} with required keys).
  3. Demo-specific numeric gates:
       - cloth : max_penetration <= tolerance; final Z-range >= 3 cm (visible folding)
       - sponge: max_penetration <= tolerance; max pure deformation >= 1.5 cm (squeeze)
       - glass : water_table_fraction_end >= 20% (spill); cup_tilt_max >= 70 deg (knockover);
                 physically_valid (glass not launched, water not exploded)
  4. report.md present.

Exit 0 = ALL hard gates pass for the selected demo(s), 1 = any hard gate fails.

Run:
  python stage4/verify_stage4.py                 # verifies all three
  python stage4/verify_stage4.py --demo glass    # glass only
  python stage4/verify_stage4.py --demo sponge   # sponge only
  python stage4/verify_stage4.py --demo cloth    # cloth only
"""
import argparse
import json
import os
import re
import subprocess
import sys


# OpenCV's mp4v fourcc is reported by ffprobe as mpeg4 (Stage 3 pitfall) -> both legal.
CODEC_WHITELIST = ("h264", "mp4v", "mpeg4")
MIN_SIZE_BYTES = 50 * 1024

CLOTH_MP4_FILES = [
    "grasp_phase_1_approach.mp4",
    "grasp_phase_2_pinch.mp4",
    "grasp_phase_3_lift_and_move.mp4",
    "grasp_full_sequence.mp4",
]
SPONGE_MP4_FILES = [
    "squeeze_phase_1_approach.mp4",
    "squeeze_phase_2_press.mp4",
    "squeeze_phase_3_release.mp4",
    "squeeze_full_sequence.mp4",
]
GLASS_MP4_FILES = [
    "glass_phase_1_approach.mp4",
    "glass_phase_2_knockover.mp4",
    "glass_phase_3_spill.mp4",
    "glass_full_sequence.mp4",
]

# Per-demo configuration. Each demo writes a complete JSON summary, so all numeric
# gates read from the summary (report.md is a presence gate + best-effort fallback).
DEMOS = {
    "cloth": {
        "output_dir": "diagnostics",
        "mp4_files": CLOTH_MP4_FILES,
        "json_name": "cloth_penetration_log.json",
        "json_keys": ("max_penetration_depth", "num_penetrating_frames"),
        "pen_key": "max_penetration_depth",
        "pen_tol_key": "cloth_thickness",
        "deform_key": "final_zrange",
        "deform_threshold": 0.03,   # 3 cm cloth folding
        "deform_label": "cloth final Z-range (folding)",
    },
    "sponge": {
        "output_dir": "diagnostics_sponge",
        "mp4_files": SPONGE_MP4_FILES,
        "json_name": "sponge_deform_log.json",
        "json_keys": ("max_penetration_depth_m", "max_pure_deformation_m"),
        "pen_key": "max_penetration_depth_m",
        "pen_tol_key": "penetration_tolerance_m",
        "deform_key": "max_pure_deformation_m",
        "deform_threshold": 0.015,  # 1.5 cm sponge squeeze
        "deform_label": "sponge max pure deformation (squeeze)",
    },
    "glass": {
        "output_dir": "diagnostics_glass",
        "mp4_files": GLASS_MP4_FILES,
        "json_name": "glass_water_log.json",
        "json_keys": ("water_table_fraction_end", "cup_tilt_max_deg", "physically_valid"),
        # glass uses spill + knockover + sanity gates (NOT penetration/deformation):
        "spill_key": "water_table_fraction_end",
        "spill_threshold": 0.20,        # >=20% of water on the table
        "tilt_key": "cup_tilt_max_deg",
        "tilt_threshold_deg": 70.0,     # glass tipped >= 70 deg
        "sanity_key": "physically_valid",
    },
}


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
    """Best-effort extraction of key->float from report.md (Chinese + English)."""
    values = {}
    if not os.path.exists(path):
        return values
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    patterns = [
        (r"max_penetration_depth_m[^\d-]*([-+]?\d*\.?\d+)", "max_penetration_depth_m"),
        (r"max_pure_deformation_m[^\d-]*([-+]?\d*\.?\d+)", "max_pure_deformation_m"),
        (r"penetration_tolerance_m[^\d-]*([-+]?\d*\.?\d+)", "penetration_tolerance_m"),
        (r"max_penetration_depth[^\d-]*([-+]?\d*\.?\d+)", "max_penetration_depth"),
        (r"cloth_thickness[^\d-]*([-+]?\d*\.?\d+)", "cloth_thickness"),
        (r"final_zrange[^\d-]*([-+]?\d*\.?\d+)", "final_zrange"),
        (r"init_zstd[^\d-]*([-+]?\d*\.?\d+)", "init_zstd"),
        (r"final_zstd[^\d-]*([-+]?\d*\.?\d+)", "final_zstd"),
        (r"num_penetrating_frames[^\d-]*(\d+)", "num_penetrating_frames"),
        (r"最大穿透深度[^\d-]*([-+]?\d*\.?\d+)", "max_penetration_depth"),
        (r"布料厚度[^\d-]*([-+]?\d*\.?\d+)", "cloth_thickness"),
        (r"最大纯形变位移[^\d-]*([-+]?\d*\.?\d+)", "max_pure_deformation_m"),
        (r"穿透容差[^\d-]*([-+]?\d*\.?\d+)", "penetration_tolerance_m"),
    ]
    for pat, key in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            values[key] = float(m.group(1))
    return values


def verify_mp4s(output_dir, mp4_files, demo_name):
    print(f"=== [{demo_name}] MP4 structural validation ===")
    ok = True
    for name in mp4_files:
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


def verify_json(output_dir, json_name, json_keys, demo_name):
    print(f"\n=== [{demo_name}] {json_name} validation ===")
    path = os.path.join(output_dir, json_name)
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
    for k in json_keys:
        if k not in summary:
            print(f"FAIL summary missing '{k}'")
            return None
    print(f"PASS frames={len(data['frames'])} summary keys present: {', '.join(json_keys)}")
    return data


def verify_numeric(output_dir, json_data, cfg, demo_name):
    print(f"\n=== [{demo_name}] Numeric assertions ===")
    summary = json_data.get("summary", {})
    report = parse_report_md(os.path.join(output_dir, "report.md"))

    def resolve(key):
        return summary.get(key, report.get(key))

    # --- glass demo: spill + knockover + sanity gates (no penetration/deformation) ---
    if demo_name == "glass":
        ok = True
        spill = resolve(cfg["spill_key"])
        tilt = resolve(cfg["tilt_key"])
        sanity = resolve(cfg["sanity_key"])
        if spill is None:
            print(f"FAIL {cfg['spill_key']} not found"); return False
        if tilt is None:
            print(f"FAIL {cfg['tilt_key']} not found"); return False
        if sanity is None:
            print(f"FAIL {cfg['sanity_key']} not found"); return False
        print(f"water_table_fraction_end = {spill*100:.1f}%  "
              f"(threshold >= {cfg['spill_threshold']*100:.0f}%)")
        if spill >= cfg["spill_threshold"]:
            print("PASS water spilled out of the glass")
        else:
            print("FAIL water did not spill enough"); ok = False
        print(f"cup_tilt_max = {tilt:.1f} deg  (threshold >= {cfg['tilt_threshold_deg']:.0f} deg)")
        if tilt >= cfg["tilt_threshold_deg"]:
            print("PASS glass knocked over")
        else:
            print("FAIL glass not knocked over enough"); ok = False
        print(f"physically_valid = {sanity}")
        if bool(sanity):
            print("PASS physically valid (glass not launched, water not exploded)")
        else:
            print("FAIL physical sanity (glass launched or water exploded)"); ok = False
        # report.md presence gate
        if not os.path.exists(os.path.join(output_dir, "report.md")):
            print("FAIL report.md not found"); ok = False
        else:
            print("PASS report.md present")
        return ok

    ok = True

    # --- hard gate: penetration within tolerance (physical integrity) ---
    pen = resolve(cfg["pen_key"])
    pen_tol = resolve(cfg["pen_tol_key"])
    if pen is None:
        print(f"FAIL {cfg['pen_key']} not found in json summary or report.md")
        return False
    if pen_tol is None:
        print(f"FAIL {cfg['pen_tol_key']} (penetration tolerance) not found")
        return False
    print(f"max_penetration = {pen*1000:.3f} mm  (tolerance {pen_tol*1000:.1f} mm)")
    if pen > pen_tol:
        print(f"FAIL max_penetration {pen:.6f} > tolerance {pen_tol:.6f}")
        ok = False
    else:
        print(f"PASS max_penetration <= tolerance (physical integrity)")

    # --- hard gate: deformation observed (demo-specific metric >= threshold) ---
    deform = resolve(cfg["deform_key"])
    if deform is None:
        print(f"FAIL {cfg['deform_key']} (deformation) not found in json summary")
        return False
    thr = cfg["deform_threshold"]
    print(f"{cfg['deform_label']} = {deform*100:.2f} cm "
          f"(threshold >= {thr*100:.1f} cm)")
    if deform >= thr:
        print(f"PASS deformation observed (>= {thr*100:.1f} cm)")
    else:
        print(f"FAIL deformation insufficient ({deform*100:.2f} cm < {thr*100:.1f} cm)")
        ok = False

    # --- hard gate: report.md must exist ---
    if not os.path.exists(os.path.join(output_dir, "report.md")):
        print("FAIL report.md not found")
        ok = False
    else:
        print("PASS report.md present")

    return ok


def resolve_output_dir(cfg, override=None):
    """Resolve a demo's output_dir: explicit override > stage4/<dir> > <dir>."""
    if override and os.path.isabs(override):
        return override
    rel = override or cfg["output_dir"]
    # When run from repo root, prefer stage4/<dir>; when run from stage4/, use <dir>.
    staged = os.path.join("stage4", rel)
    if os.path.isdir(staged) and not os.path.isdir(rel):
        return staged
    return rel


def verify_one(demo_name, output_override=None):
    cfg = DEMOS[demo_name]
    output_dir = resolve_output_dir(cfg, output_override)
    print(f"\n{'='*60}\n[verify_stage4] demo={demo_name} output_dir={os.path.abspath(output_dir)}\n{'='*60}")
    mp4_ok = verify_mp4s(output_dir, cfg["mp4_files"], demo_name)
    json_data = verify_json(output_dir, cfg["json_name"], cfg["json_keys"], demo_name)
    json_ok = json_data is not None
    numeric_ok = verify_numeric(output_dir, json_data, cfg, demo_name) if json_data else False

    print(f"\n--- [{demo_name}] summary ---")
    print(f"mp4s:    {'PASS' if mp4_ok else 'FAIL'}")
    print(f"json:    {'PASS' if json_ok else 'FAIL'}")
    print(f"numeric: {'PASS' if numeric_ok else 'FAIL'}")
    return mp4_ok and json_ok and numeric_ok


def main():
    parser = argparse.ArgumentParser(description="Stage 4 verification gate (cloth + sponge + glass)")
    parser.add_argument("--demo", choices=["cloth", "sponge", "glass", "all"], default="all",
                        help="Which demo to verify (default: all)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Override output dir for the selected demo")
    args = parser.parse_args()

    demos = ["cloth", "sponge", "glass"] if args.demo == "all" else [args.demo]
    results = {}
    for d in demos:
        # --output_dir only applies when a single demo is selected
        ov = args.output_dir if args.demo != "all" else None
        results[d] = verify_one(d, ov)

    print(f"\n{'='*60}\n=== OVERALL ===")
    for d, ok in results.items():
        print(f"  {d:7s}: {'PASS' if ok else 'FAIL'}")

    if all(results.values()):
        print("\nSTAGE 4 VERIFICATION PASSED")
        return 0
    print("\nSTAGE 4 VERIFICATION FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
