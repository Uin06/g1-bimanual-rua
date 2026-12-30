#!/usr/bin/env python3
"""Dataset quality auditor for Dual-G1 / Exo VLA teleop episodes (teleop_ep_*).

Validates per-episode integrity:
  - manifest.json, summary.json, events.jsonl exist and parse cleanly
  - duration_s in [2.0, 300.0], steps >= 30, avg_hz >= 10.0
  - 3-view camera counts (front / left_wrist / right_wrist > 0 and balanced >= 0.85)
  - Lightweight events.jsonl scan for NaN/Inf arm joints and force-sensor range sanity
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_RUNS_DIR = Path(r"d:\Antigravity\g1_auto_grasp\runs")


def _has_nonfinite(values) -> bool:
    if not isinstance(values, list):
        return False
    for v in values:
        try:
            if not math.isfinite(float(v)):
                return True
        except Exception:
            return True
    return False


def audit_episode(ep_dir: Path) -> Dict:
    """Audit a single teleop_ep_* directory and return a structured report."""
    ep = Path(ep_dir)
    issues: List[str] = []
    warns: List[str] = []
    manifest_p = ep / "manifest.json"
    summary_p = ep / "summary.json"
    events_p = ep / "events.jsonl"

    for req_name, req_p in (("manifest.json", manifest_p), ("summary.json", summary_p), ("events.jsonl", events_p)):
        if not req_p.is_file():
            issues.append(f"missing_{req_name}")

    if issues:
        return {
            "episode": ep.name,
            "path": str(ep),
            "status": "FAIL",
            "duration_s": None,
            "steps": None,
            "avg_hz": None,
            "camera_counts": {},
            "outcome": "unknown",
            "notes": "; ".join(issues),
        }

    try:
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            issues.append("invalid_manifest")
            manifest = {}
    except Exception as exc:
        issues.append(f"manifest_parse({type(exc).__name__})")
        manifest = {}

    try:
        summary = json.loads(summary_p.read_text(encoding="utf-8"))
        if not isinstance(summary, dict):
            issues.append("invalid_summary")
            summary = {}
    except Exception as exc:
        issues.append(f"summary_parse({type(exc).__name__})")
        summary = {}

    dur = summary.get("duration_s")
    steps = summary.get("steps")
    avg_hz = summary.get("avg_hz")
    outcome = str(summary.get("outcome", "unlabeled"))
    cam_counts = summary.get("camera_counts") or {}
    if not isinstance(cam_counts, dict):
        cam_counts = {}

    if isinstance(dur, (int, float)):
        if dur < 2.0 or dur > 300.0:
            warns.append(f"duration_out_of_range({dur:.1f}s)")
    else:
        issues.append("missing_duration_s")

    if isinstance(steps, int):
        if steps < 30:
            issues.append(f"too_few_steps({steps})")
    else:
        issues.append("missing_steps")

    if isinstance(avg_hz, (int, float)):
        if avg_hz < 10.0:
            warns.append(f"low_hz({avg_hz:.1f})")
    else:
        warns.append("missing_avg_hz")

    c_front = int(cam_counts.get("front", summary.get("rgb_frames", 0)) or 0)
    c_left = int(cam_counts.get("left_wrist", summary.get("left_wrist_frames", 0)) or 0)
    c_right = int(cam_counts.get("right_wrist", summary.get("right_wrist_frames", 0)) or 0)
    counts = {"front": c_front, "left_wrist": c_left, "right_wrist": c_right}
    if min(c_front, c_left, c_right) <= 0:
        issues.append(f"missing_cam_frames(F={c_front},L={c_left},R={c_right})")
    else:
        ratio = min(c_front, c_left, c_right) / float(max(c_front, c_left, c_right))
        if ratio < 0.85:
            warns.append(f"cam_imbalance({ratio:.2f})")

    # Lightweight events.jsonl scan
    n_lines = 0
    bad_json = 0
    nan_rows = 0
    frc_rows = 0
    frc_abs_max = 0
    with events_p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            n_lines += 1
            try:
                rec = json.loads(line)
            except Exception:
                bad_json += 1
                continue
            if not isinstance(rec, dict):
                bad_json += 1
                continue
            for key in ("arm_q", "obs_arm_q", "action_arm_q", "action", "cmd_arm_q"):
                if key in rec and _has_nonfinite(rec[key]):
                    nan_rows += 1
                    break
            frc = rec.get("hand_frc_raw")
            if isinstance(frc, dict):
                has_any = False
                for side in ("left", "right"):
                    arr = frc.get(side)
                    if isinstance(arr, list) and arr:
                        has_any = True
                        for v in arr:
                            if isinstance(v, (int, float)):
                                av = abs(int(v))
                                if av > frc_abs_max:
                                    frc_abs_max = av
                if has_any:
                    frc_rows += 1

    if n_lines == 0:
        issues.append("empty_events_jsonl")
    if bad_json > 0:
        issues.append(f"bad_jsonl_lines({bad_json})")
    if nan_rows > 0:
        issues.append(f"nonfinite_arm_q({nan_rows})")
    if frc_rows == 0:
        warns.append("no_hand_frc_raw")
    elif frc_abs_max > 5000:
        warns.append(f"frc_outlier_max({frc_abs_max})")

    status = "FAIL" if issues else ("WARN" if warns else "PASS")
    notes = "; ".join(issues + warns) if (issues or warns) else "ok"
    return {
        "episode": ep.name,
        "path": str(ep),
        "status": status,
        "duration_s": dur,
        "steps": steps,
        "avg_hz": avg_hz,
        "camera_counts": counts,
        "outcome": outcome,
        "event_lines": n_lines,
        "frc_rows": frc_rows,
        "frc_abs_max": frc_abs_max,
        "notes": notes,
    }


def audit_runs_dir(runs_dir: Path = DEFAULT_RUNS_DIR) -> Dict:
    rd = Path(runs_dir)
    if not rd.is_dir():
        return {"runs_dir": str(rd), "episodes": [], "summary": {"total": 0, "pass": 0, "warn": 0, "fail": 0}}
    ep_dirs = sorted(p for p in rd.iterdir() if p.is_dir() and p.name.startswith("teleop_ep_"))
    results = [audit_episode(p) for p in ep_dirs]
    return {
        "runs_dir": str(rd),
        "episodes": results,
        "summary": {
            "total": len(results),
            "pass": sum(1 for r in results if r["status"] == "PASS"),
            "warn": sum(1 for r in results if r["status"] == "WARN"),
            "fail": sum(1 for r in results if r["status"] == "FAIL"),
        },
    }


def _print_table(report: Dict) -> None:
    print(f"=== Teleop Episode Audit: {report['runs_dir']} ===")
    if not report["episodes"]:
        print("  (no teleop_ep_* directories found)")
        return
    hdr = f"{'EPISODE':26s} | {'DUR':>6s} | {'STEPS':>5s} | {'HZ':>5s} | {'CAM(F/L/R)':>15s} | {'OUTCOME':>9s} | {'STAT':>4s} | NOTES"
    print(hdr)
    print("-" * len(hdr))
    for r in report["episodes"]:
        dur_s = f"{r['duration_s']:.1f}s" if isinstance(r.get("duration_s"), (int, float)) else "-"
        steps_s = str(r["steps"]) if isinstance(r.get("steps"), int) else "-"
        hz_s = f"{r['avg_hz']:.1f}" if isinstance(r.get("avg_hz"), (int, float)) else "-"
        cc = r.get("camera_counts") or {}
        cam_s = f"{cc.get('front', 0)}/{cc.get('left_wrist', 0)}/{cc.get('right_wrist', 0)}" if cc else "-"
        print(f"{r['episode']:26s} | {dur_s:>6s} | {steps_s:>5s} | {hz_s:>5s} | {cam_s:>15s} | {str(r['outcome']):>9s} | {r['status']:>4s} | {r['notes']}")
    sm = report["summary"]
    print(f"Summary: TOTAL={sm['total']} PASS={sm['pass']} WARN={sm['warn']} FAIL={sm['fail']}")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    p.add_argument("--json-out", default=None)
    args = p.parse_args(argv)

    rep = audit_runs_dir(Path(args.runs_dir))
    _print_table(rep)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[audit-data] Saved JSON report -> {out_p}")
    return 0 if rep["summary"]["fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
