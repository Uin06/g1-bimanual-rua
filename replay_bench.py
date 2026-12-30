"""Stage 0 offline replay benchmark over recorded G1 USB-A insertion episodes.

Replays teleop_ep_20261229_231739 (clean success), teleop_ep_20261230_001440
(success + accidental pullback), and teleop_ep_20261229_235256 (slip + jam)
through RightWristTracker, HeadD435Aligner, and DualForceObserver.
"""

import json
from pathlib import Path
import sys
from typing import Dict, List, Optional

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from g1_rua.force_observer import DualForceObserver
from g1_rua.paths import BENCHMARK_EPISODES, RUNS_DIR, STAGE0_OUT_DIR
from g1_rua.vision_align import HeadD435Aligner, ROI_WIDE, RightWristTracker


def _load_events(ep_dir: Path) -> List[dict]:
    lines = (ep_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(l) for l in lines if l.strip()]


def _make_contact_strip(tiles: List[np.ndarray], out_path: Path, cols: int = 3) -> None:
    if not tiles:
        return
    h, w = tiles[0].shape[:2]
    norm_tiles = [cv2.resize(t, (w, h)) if t.shape[:2] != (h, w) else t for t in tiles]
    rows = int(np.ceil(len(norm_tiles) / float(cols)))
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for idx, t in enumerate(norm_tiles):
        r = idx // cols
        c = idx % cols
        canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = t
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def replay_episode(
    ep_name: str,
    runs_dir: Path = RUNS_DIR,
    out_dir: Path = STAGE0_OUT_DIR,
    stride_vision: int = 2,
    save_strip: bool = True,
) -> dict:
    ep_dir = runs_dir / ep_name
    events = _load_events(ep_dir)
    if not events:
        raise RuntimeError(f"No events in {ep_dir}")

    # Calibrate force observer on the first 5 stationary frames
    init_slice = events[:5]
    force_obs = DualForceObserver()
    force_obs.calibrate_baseline(
        [d["arm_q"] for d in init_slice],
        [d["arm_tau"] for d in init_slice],
        init_slice[0]["hand_ang_raw"],
        init_slice[0]["hand_frc_raw"],
    )
    rw_tracker = RightWristTracker(roi=ROI_WIDE)
    head_aligner = HeadD435Aligner()

    last_rw_frame_name: Optional[str] = None
    last_vis_obs = None
    last_head_ok = False
    state_counts: Dict[str, int] = {}
    phase_counts: Dict[str, int] = {}
    first_state_t: Dict[str, float] = {}
    vis_ok_count = 0
    vis_total = 0
    vis_active_started = False
    vis_active_ok = 0
    vis_active_total = 0
    bottom_crop_count = 0
    seated_flush_seen = False
    head_ok_count = 0
    head_total = 0
    top_crop_count = 0

    # Sample 6 evenly spaced interesting frames for contact strip (guaranteed unique indices)
    pk_step = max(range(len(events)), key=lambda i: events[i]["hand_frc_raw"]["right"][3])
    t_pk = events[pk_step]["t_rel_s"]
    strip_targets = [
        max(0.5, t_pk - 9.0),
        max(0.5, t_pk - 5.0),
        max(0.5, t_pk - 2.0),
        t_pk,
        min(events[-1]["t_rel_s"], t_pk + 1.5),
        min(events[-1]["t_rel_s"], t_pk + 4.5),
    ]
    # Snap each target to a unique right_wrist_frame
    strip_indices: Dict[int, float] = {}
    used_rw = set()
    for ts in strip_targets:
        cands = sorted(range(len(events)), key=lambda i: abs(events[i]["t_rel_s"] - ts))
        for ci in cands:
            rwn = events[ci].get("right_wrist_frame")
            if rwn and rwn not in used_rw:
                used_rw.add(rwn)
                strip_indices[ci] = float(events[ci]["t_rel_s"])
                break
    strip_tiles: List[np.ndarray] = []

    peak_r_idx = -1.0
    peak_f_push = -1e9
    max_adv_mm = -1e9

    for idx, d in enumerate(events):
        t_s = float(d["t_rel_s"])
        rw_rel = d.get("right_wrist_frame")
        if rw_rel and (rw_rel != last_rw_frame_name) and (idx % stride_vision == 0 or idx in strip_indices):
            img_path = ep_dir / rw_rel
            bgr = cv2.imread(str(img_path))
            if bgr is not None:
                last_rw_frame_name = rw_rel
                last_vis_obs = rw_tracker.detect(bgr)
                vis_total += 1
                if last_vis_obs.ok:
                    vis_ok_count += 1
                    vis_active_started = True
                if vis_active_started:
                    vis_active_total += 1
                    if last_vis_obs.ok:
                        vis_active_ok += 1
                if last_vis_obs.bottom_crop_risk:
                    bottom_crop_count += 1
                ph = last_vis_obs.visual_phase
                phase_counts[ph] = phase_counts.get(ph, 0) + 1
                if ph == "SEATED_FLUSH":
                    seated_flush_seen = True

                if idx in strip_indices and save_strip:
                    tile = rw_tracker.draw_overlay(bgr, last_vis_obs, crop_to_roi=True)
                    # Add timestamp + force caption on second line (inside dark pill drawn by draw_overlay)
                    cap = (
                        f"t={t_s:.2f}s Ridx={d['hand_frc_raw']['right'][3]} "
                        f"Rthb={d['hand_frc_raw']['right'][4]} "
                        f"ok={last_vis_obs.ok}"
                    )
                    cv2.putText(tile, cap, (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 0), 2, cv2.LINE_AA)
                    strip_tiles.append(tile)

        # Sample head D435i sparsely (every 20 steps) to check framing & detection rate
        rgb_rel = d.get("rgb_frame")
        if rgb_rel and idx % 20 == 0:
            hbgr = cv2.imread(str(ep_dir / rgb_rel))
            if hbgr is not None:
                hobs = head_aligner.detect(hbgr)
                head_total += 1
                last_head_ok = hobs.ok
                if hobs.ok:
                    head_ok_count += 1
                if hobs.top_crop_risk:
                    top_crop_count += 1

        fobs = force_obs.update(
            t_s=t_s,
            arm_q_14=d["arm_q"],
            arm_tau_14=d["arm_tau"],
            hand_ang_raw=d["hand_ang_raw"],
            hand_frc_raw=d["hand_frc_raw"],
            arm_cmd_14=d.get("arm_cmd"),
            visual_phase=None if last_vis_obs is None else last_vis_obs.visual_phase,
        )
        state_counts[fobs.state] = state_counts.get(fobs.state, 0) + 1
        if fobs.state not in first_state_t:
            first_state_t[fobs.state] = round(t_s, 2)
        if fobs.r_idx_g > peak_r_idx:
            peak_r_idx = fobs.r_idx_g
        if fobs.f_push_R_n > peak_f_push:
            peak_f_push = fobs.f_push_R_n
        if fobs.axial_advance_mm > max_adv_mm:
            max_adv_mm = fobs.axial_advance_mm

    strip_path = out_dir / f"{ep_name}_strip.jpg"
    if save_strip and strip_tiles:
        _make_contact_strip(strip_tiles, strip_path, cols=3)

    vis_det_rate = (vis_ok_count / float(vis_total)) if vis_total else 0.0
    vis_active_det_rate = (vis_active_ok / float(vis_active_total)) if vis_active_total else 0.0
    head_det_rate = (head_ok_count / float(head_total)) if head_total else 0.0

    return {
        "episode": ep_name,
        "steps": len(events),
        "duration_s": round(float(events[-1]["t_rel_s"]), 2),
        "peak_r_idx_g": round(peak_r_idx, 1),
        "peak_f_push_R_n": round(peak_f_push, 2),
        "max_axial_advance_mm": round(max_adv_mm, 2),
        "vis_total_frames": vis_total,
        "vis_ok_frames": vis_ok_count,
        "vis_det_rate": round(vis_det_rate, 4),
        "vis_active_total_frames": vis_active_total,
        "vis_active_ok_frames": vis_active_ok,
        "vis_active_det_rate": round(vis_active_det_rate, 4),
        "bottom_crop_frames": bottom_crop_count,
        "seated_flush_seen": seated_flush_seen,
        "head_det_rate": round(head_det_rate, 4),
        "head_top_crop_frames": top_crop_count,
        "visual_phase_counts": phase_counts,
        "force_state_counts": state_counts,
        "first_state_t_s": first_state_t,
        "strip_path": str(strip_path) if save_strip else None,
    }


def evaluate_stage0_gates(results: Dict[str, dict]) -> Dict[str, bool]:
    ep_ok = results["teleop_ep_20261229_231739"]
    ep_pull = results["teleop_ep_20261230_001440"]
    ep_jam = results["teleop_ep_20261229_235256"]

    gates = {
        "231739_vis_active_det_ge_95pct": ep_ok["vis_active_det_rate"] >= 0.95,
        "001440_vis_active_det_ge_95pct": ep_pull["vis_active_det_rate"] >= 0.95,
        "231739_seated_detected": "SEATED" in ep_ok["force_state_counts"],
        "231739_no_false_pullout": "PULLOUT_WARNING" not in ep_ok["force_state_counts"],
        "001440_seated_detected": "SEATED" in ep_pull["force_state_counts"],
        "001440_pullout_detected": "PULLOUT_WARNING" in ep_pull["force_state_counts"],
        "235256_slip_detected": "SLIP_WARNING" in ep_jam["force_state_counts"],
        "235256_jam_detected": "JAM_HARD_CONTACT" in ep_jam["force_state_counts"],
        "235256_no_false_seated": "SEATED" not in ep_jam["force_state_counts"],
    }
    return gates


def run_benchmark(out_dir: Path = STAGE0_OUT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, dict] = {}
    for ep in BENCHMARK_EPISODES:
        res = replay_episode(ep, out_dir=out_dir)
        results[ep] = res
        print(
            f"[{ep}] dur={res['duration_s']}s | vis_all={res['vis_det_rate']*100:.1f}% "
            f"vis_act={res['vis_active_det_rate']*100:.1f}% ({res['vis_active_ok_frames']}/{res['vis_active_total_frames']}) "
            f"seated_vis={res['seated_flush_seen']} bot_crop={res['bottom_crop_frames']} | head_ok={res['head_det_rate']*100:.1f}%"
        )
        print(f"  first_states={res['first_state_t_s']}")
        print(f"  force_counts={res['force_state_counts']}")
        print(f"  phase_counts={res['visual_phase_counts']}")

    gates = evaluate_stage0_gates(results)
    all_pass = all(gates.values())
    report = {
        "all_gates_passed": all_pass,
        "gates": gates,
        "episodes": results,
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== STAGE 0 GATES ===")
    for k, v in gates.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print(f"Saved report to {report_path}")
    return report


if __name__ == "__main__":
    rep = run_benchmark()
    sys.exit(0 if rep["all_gates_passed"] else 1)
