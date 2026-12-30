#!/usr/bin/env python3
"""Read-only 6-point pre-collection readiness checker for Dual-G1 VLA data collection.

Checks:
  1. Follower G1 gateway (/health & /state, grip force if holding objects)
  2. Leader G1 gateway (/health & /state from leader_g1.json)
  3. Local USB wrist cameras (PersistentWristPool auto-bind, skipped with --skip-cam)
  4. Local Ollama model (qwen3-vl:4b-instruct installed for --mode qwen)
  5. Required config & calibration JSON files
  6. Available disk space on workspace drive

Strictly read-only: never sends /arm/move, /arm/release, or /hand/cmd.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Dict, List, Optional

import requests

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from g1_rua.paths import ensure_auto_grasp_on_path

ensure_auto_grasp_on_path()

DEFAULT_FOLLOWER_HOST = "192.168.123.164"
DEFAULT_FOLLOWER_PORT = 18556
DEFAULT_LEADER_CFG = ROOT_DIR / "g1_auto_grasp" / "leader_g1.json"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/api/tags"
DEFAULT_QWEN_MODEL = "qwen3-vl:4b-instruct"
REQUIRED_CONFIGS = [
    ROOT_DIR / "g1_auto_grasp" / "env_map.json",
    ROOT_DIR / "g1_auto_grasp" / "hand_grasp_profile.json",
    ROOT_DIR / "g1_auto_grasp" / "leader_g1.json",
    SCRIPT_DIR / "outputs" / "prealign_anchor.json",
]


def _item(name: str, status: str, detail: str, hint: str = "") -> Dict:
    return {"name": name, "status": status, "detail": detail, "hint": hint}


def check_configs(paths: Optional[List[Path]] = None) -> Dict:
    """Verify required JSON config and calibration files exist and parse cleanly."""
    targets = list(REQUIRED_CONFIGS if paths is None else paths)
    missing: List[str] = []
    invalid: List[str] = []
    ok_names: List[str] = []
    for p in targets:
        pp = Path(p)
        if not pp.is_file():
            missing.append(pp.name)
            continue
        try:
            data = json.loads(pp.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                invalid.append(f"{pp.name}(not_dict)")
            else:
                ok_names.append(pp.name)
        except Exception as exc:
            invalid.append(f"{pp.name}({type(exc).__name__})")
    if missing or invalid:
        parts = []
        if missing:
            parts.append(f"missing={missing}")
        if invalid:
            parts.append(f"invalid={invalid}")
        return _item(
            "config_files",
            "FAIL",
            ", ".join(parts),
            "Restore missing JSON files or re-run .\\g1.ps1 save-prealign / save-both.",
        )
    return _item("config_files", "PASS", f"{len(ok_names)}/{len(targets)} valid ({', '.join(ok_names)})")


def check_disk_space(target_dir: Path = ROOT_DIR, min_free_gb: float = 10.0) -> Dict:
    """Check free disk space on the recording drive."""
    p = Path(target_dir)
    if not p.exists():
        p = p.parent
    usage = shutil.disk_usage(str(p))
    free_gb = usage.free / (1024.0 ** 3)
    total_gb = usage.total / (1024.0 ** 3)
    if free_gb >= min_free_gb:
        return _item("disk_space", "PASS", f"{free_gb:.1f} GB free / {total_gb:.1f} GB total")
    return _item(
        "disk_space",
        "WARN",
        f"only {free_gb:.1f} GB free (< {min_free_gb:.0f} GB threshold)",
        "Clean up old episodes or large logs before long data-collection sessions.",
    )


def _check_gateway(name: str, host: str, port: int, check_camera: bool, check_grip: bool, start_hint: str) -> Dict:
    s = requests.Session()
    s.trust_env = False
    try:
        h = s.get(f"http://{host}:{port}/health", timeout=2.5).json()
        st = s.get(f"http://{host}:{port}/state", timeout=2.5).json()
    except Exception as exc:
        return _item(name, "FAIL", f"http://{host}:{port} unreachable ({type(exc).__name__})", start_hint)
    finally:
        s.close()

    ok = bool(h.get("ok"))
    motion = bool((h.get("bridge") or {}).get("motion_enabled") or st.get("motion_enabled"))
    lowstate = bool(st.get("lowstate_valid"))
    cam = bool(h.get("camera"))
    detail = f"http://{host}:{port} ok={ok} lowstate={lowstate} motion={motion}"
    if check_camera:
        detail += f" cam={cam}"

    issues = []
    if not ok:
        issues.append("health_not_ok")
    if not lowstate:
        issues.append("lowstate_invalid")
    if not motion:
        issues.append("motion_disabled")
    if check_camera and not cam:
        issues.append("head_cam_not_ready")

    if check_grip and isinstance(st.get("hand_frc_raw"), dict):
        frc = st["hand_frc_raw"]
        lf = frc.get("left") or []
        rf = frc.get("right") or []
        l_idx = lf[3] if len(lf) > 3 else None
        r_idx = rf[3] if len(rf) > 3 else None
        detail += f" grip_idx(L/R)=({l_idx},{r_idx})"
        if (l_idx is not None and l_idx < 350) or (r_idx is not None and r_idx < 500):
            return _item(
                name,
                "FAIL" if issues else "WARN",
                f"{detail} | low_grip_force",
                "Verify both test objects are gripped firmly (L_idx>=350, R_idx>=500) before starting.",
            )

    if issues:
        return _item(name, "FAIL", f"{detail} | {', '.join(issues)}", start_hint)
    return _item(name, "PASS", detail)


def check_follower(host: str = DEFAULT_FOLLOWER_HOST, port: int = DEFAULT_FOLLOWER_PORT) -> Dict:
    return _check_gateway(
        "follower_gateway",
        host,
        port,
        check_camera=True,
        check_grip=True,
        start_hint=f"Check Ethernet cable, ssh unitree@{host}, run: cd ~/g1_onboard_tools && bash start_grasp_gateway.sh --enable-motion",
    )


def check_leader(leader_cfg_path: Path = DEFAULT_LEADER_CFG) -> Dict:
    p = Path(leader_cfg_path)
    if not p.is_file():
        return _item("leader_gateway", "WARN", f"{p.name} missing", "Configure leader_g1.json for dual-G1 teleop.")
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
        lh = str(cfg.get("leader_host", "")).strip()
        lp = int(cfg.get("leader_port", 18557))
    except Exception as exc:
        return _item("leader_gateway", "FAIL", f"invalid {p.name}: {exc}", "Fix leader_g1.json JSON format.")
    if not lh:
        return _item("leader_gateway", "FAIL", "leader_host empty", "Set leader_host in leader_g1.json.")
    return _check_gateway(
        "leader_gateway",
        lh,
        lp,
        check_camera=False,
        check_grip=False,
        start_hint=f"Turn on Windows Mobile Hotspot & Leader G1 gateway at http://{lh}:{lp}.",
    )


def check_wrist_cameras(skip_cam: bool = False) -> Dict:
    if skip_cam:
        return _item("wrist_cameras", "SKIP", "skipped via --skip-cam")
    pool = None
    try:
        from wrist_camera import PersistentWristPool

        pool = PersistentWristPool(left_wrist="auto", right_wrist="auto")
        time.sleep(1.2)
        ok_views = []
        bad_views = []
        for view in ("left_wrist", "right_wrist"):
            rdr = pool.readers.get(view)
            snap = rdr.latest_jpeg() if rdr is not None else None
            data = snap[0] if isinstance(snap, tuple) else snap
            if data and len(data) > 1000:
                ok_views.append(f"{view}({len(data)//1024}KB)")
            else:
                bad_views.append(view)
        if bad_views:
            return _item(
                "wrist_cameras",
                "FAIL",
                f"ok={ok_views} missing={bad_views}",
                "Check USB connections for both wrist cameras (never occupy them with another preview window).",
            )
        return _item("wrist_cameras", "PASS", f"both OK: {', '.join(ok_views)}")
    except Exception as exc:
        return _item(
            "wrist_cameras",
            "FAIL",
            f"camera probe error ({type(exc).__name__}: {exc})",
            "Check USB wrist camera cabling and ensure no other process holds the cameras.",
        )
    finally:
        if pool is not None:
            try:
                pool.close()
            except Exception:
                pass


def check_ollama(url: str = DEFAULT_OLLAMA_URL, required_model: str = DEFAULT_QWEN_MODEL) -> Dict:
    s = requests.Session()
    s.trust_env = False
    try:
        data = s.get(url, timeout=2.5).json()
    except Exception as exc:
        return _item(
            "ollama_qwen",
            "WARN",
            f"unreachable ({type(exc).__name__})",
            f"Start Ollama if using --mode qwen (geom mode does not need Ollama).",
        )
    finally:
        s.close()
    models = [str(m.get("name", "")) for m in (data.get("models") or [])]
    if any(m == required_model or m.startswith(required_model) for m in models):
        return _item("ollama_qwen", "PASS", f"{required_model} installed ({len(models)} total models)")
    return _item(
        "ollama_qwen",
        "WARN",
        f"{required_model} not found (available: {models[:5]})",
        f"Run 'ollama pull {required_model}' if using --mode qwen (geom mode works without it).",
    )


def run_preflight(
    host: str = DEFAULT_FOLLOWER_HOST,
    port: int = DEFAULT_FOLLOWER_PORT,
    leader_cfg_path: Path = DEFAULT_LEADER_CFG,
    skip_cam: bool = False,
) -> Dict:
    checks = [
        check_follower(host, port),
        check_leader(leader_cfg_path),
        check_wrist_cameras(skip_cam=skip_cam),
        check_ollama(),
        check_configs(),
        check_disk_space(),
    ]
    n_pass = sum(1 for c in checks if c["status"] == "PASS")
    n_warn = sum(1 for c in checks if c["status"] == "WARN")
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    n_skip = sum(1 for c in checks if c["status"] == "SKIP")
    return {
        "ok": n_fail == 0,
        "summary": {"pass": n_pass, "warn": n_warn, "fail": n_fail, "skip": n_skip},
        "checks": checks,
    }


def _print_report(rep: Dict) -> None:
    print("=== G1 Data-Collection Preflight Check (Read-Only) ===")
    for c in rep["checks"]:
        print(f"  [{c['status']:4s}] {c['name']:18s} | {c['detail']}")
        if c["status"] in ("WARN", "FAIL") and c.get("hint"):
            print(f"         -> {c['hint']}")
    sm = rep["summary"]
    print(f"------------------------------------------------------")
    print(f"Summary: PASS={sm['pass']} WARN={sm['warn']} FAIL={sm['fail']} SKIP={sm['skip']} | ready={rep['ok']}")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default=DEFAULT_FOLLOWER_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_FOLLOWER_PORT)
    p.add_argument("--leader-cfg", default=str(DEFAULT_LEADER_CFG))
    p.add_argument("--skip-cam", action="store_true")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    rep = run_preflight(
        host=args.host,
        port=args.port,
        leader_cfg_path=Path(args.leader_cfg),
        skip_cam=args.skip_cam,
    )
    if args.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        _print_report(rep)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
