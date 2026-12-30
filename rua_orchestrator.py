"""System-2 RUA orchestrator CLI for Unitree G1-29 bimanual USB-A insertion.

Subcommands:
  offline-bench : Stage 0 replay verification over recorded episodes (zero hardware)
  check-hw      : Stage 1 read-only check of gateway, wrist cameras, and grip precheck
  hover-align   : Stage 2 standoff visual alignment (no insertion contact)
  run-insert    : Stage 3 full pipeline (precheck -> coarse -> probe -> IBVS -> insert)
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Optional

import cv2

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from g1_rua.bimanual_skills import (
    coarse_approach,
    compliant_insert,
    probe_image_jacobian,
    wrist_ibvs_align,
)
from g1_rua.force_observer import DualForceObserver
from g1_rua.paths import LIVE_RUNS_DIR
from g1_rua.replay_bench import run_benchmark
from g1_rua.safety_bridge import SafeRobotBridge, evaluate_grip_precheck
from g1_rua.vision_align import HeadD435Aligner, OllamaVisualVerifier, ROI_WIDE, RightWristTracker


def _make_run_dir(tag: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    d = LIVE_RUNS_DIR / f"{tag}_{ts}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save_snapshot(run_dir: Path, name: str, bgr) -> Optional[str]:
    if bgr is None:
        return None
    p = run_dir / f"{name}.jpg"
    cv2.imwrite(str(p), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return str(p)


def cmd_check_hw(args) -> int:
    run_dir = _make_run_dir("check_hw")
    with SafeRobotBridge(host=args.host, port=args.port, enable_wrist_cameras=True) as bridge:
        health = bridge.health()
        state = bridge.state()
        precheck = evaluate_grip_precheck(state)
        rw = bridge.latest_wrist_bgr("right_wrist")
        lw = bridge.latest_wrist_bgr("left_wrist")
        tracker = RightWristTracker(roi=ROI_WIDE)
        obs = tracker.detect(rw) if rw is not None else None
        if rw is not None and obs is not None:
            _save_snapshot(run_dir, "right_wrist_overlay", tracker.draw_overlay(rw, obs))
        _save_snapshot(run_dir, "left_wrist", lw)
        summary = {
            "health": health,
            "motion_enabled": state.get("motion_enabled"),
            "lowstate_valid": state.get("lowstate_valid"),
            "precheck": precheck.__dict__,
            "right_wrist_ok": None if obs is None else obs.ok,
            "right_wrist_phase": None if obs is None else obs.visual_phase,
            "run_dir": str(run_dir),
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0 if precheck.ok else 2


def cmd_hover_align(args) -> int:
    run_dir = _make_run_dir("hover_align")
    with SafeRobotBridge(host=args.host, port=args.port, enable_wrist_cameras=True) as bridge:
        st = bridge.state()
        precheck = evaluate_grip_precheck(st)
        print("PRECHECK:", precheck)
        if not precheck.ok and not args.dry_run:
            return 2
        head = HeadD435Aligner()
        rw_tracker = RightWristTracker(roi=ROI_WIDE)
        if args.dry_run:
            print("DRY-RUN: skipping live motion commands.")
            return 0
        c_res = coarse_approach(bridge, head)
        print("COARSE:", c_res)
        if not c_res.ok:
            return 1
        J_inv, p_res = probe_image_jacobian(bridge, rw_tracker)
        print("PROBE:", p_res)
        if not p_res.ok or J_inv is None:
            return 1
        a_res = wrist_ibvs_align(bridge, rw_tracker, J_inv)
        print("IBVS:", a_res)
        (run_dir / "summary.json").write_text(
            json.dumps({"coarse": c_res.__dict__, "probe": p_res.__dict__, "ibvs": a_res.__dict__}, indent=2),
            encoding="utf-8",
        )
        return 0 if a_res.ok else 1


def cmd_run_insert(args) -> int:
    run_dir = _make_run_dir("run_insert")
    with SafeRobotBridge(host=args.host, port=args.port, enable_wrist_cameras=True) as bridge:
        st = bridge.state()
        precheck = evaluate_grip_precheck(st)
        print("PRECHECK:", precheck)
        if not precheck.ok and not args.dry_run:
            return 2
        if args.dry_run:
            print("DRY-RUN: validated bridge & precheck; skipping live motion commands.")
            return 0

        head = HeadD435Aligner()
        rw_tracker = RightWristTracker(roi=ROI_WIDE)
        force_obs = DualForceObserver()
        verifier = OllamaVisualVerifier() if args.use_ollama else None

        c_res = coarse_approach(bridge, head)
        print("COARSE:", c_res)
        if not c_res.ok:
            return 1
        J_inv, p_res = probe_image_jacobian(bridge, rw_tracker)
        print("PROBE:", p_res)
        if not p_res.ok or J_inv is None:
            return 1
        a_res = wrist_ibvs_align(bridge, rw_tracker, J_inv)
        print("IBVS:", a_res)
        if not a_res.ok:
            return 1

        if verifier is not None:
            rw = bridge.latest_wrist_bgr("right_wrist")
            if rw is not None:
                _save_snapshot(run_dir, "pre_insert", rw)
                print("OLLAMA_PRE:", verifier.verify_state(rw, stage_hint="pre_insert"))

        i_res = compliant_insert(bridge, rw_tracker, force_obs)
        print("INSERT:", i_res)

        rw_after = bridge.latest_wrist_bgr("right_wrist")
        if rw_after is not None:
            _save_snapshot(run_dir, "post_insert", rw_after)
            if verifier is not None:
                print("OLLAMA_POST:", verifier.verify_state(rw_after, stage_hint="post_insert"))

        (run_dir / "summary.json").write_text(
            json.dumps(
                {
                    "precheck": precheck.__dict__,
                    "coarse": c_res.__dict__,
                    "probe": p_res.__dict__,
                    "ibvs": a_res.__dict__,
                    "insert": i_res.__dict__,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return 0 if i_res.ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Unitree G1-29 RUA USB-A insertion orchestrator")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("offline-bench", help="Run Stage 0 offline replay benchmark")

    for name, fn_desc in (
        ("check-hw", "Stage 1 read-only hardware check"),
        ("hover-align", "Stage 2 standoff visual servo alignment"),
        ("run-insert", "Stage 3 full compliant insertion pipeline"),
    ):
        sp = sub.add_parser(name, help=fn_desc)
        sp.add_argument("--host", default="192.168.123.164")
        sp.add_argument("--port", type=int, default=18556)
        if name in ("hover-align", "run-insert"):
            sp.add_argument("--dry-run", action="store_true")
        if name == "run-insert":
            sp.add_argument("--use-ollama", action="store_true")
    return p


def main() -> int:
    args = build_parser().parse_args()
    if args.cmd == "offline-bench":
        return 0 if run_benchmark()["all_gates_passed"] else 1
    if args.cmd == "check-hw":
        return cmd_check_hw(args)
    if args.cmd == "hover-align":
        return cmd_hover_align(args)
    if args.cmd == "run-insert":
        return cmd_run_insert(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
