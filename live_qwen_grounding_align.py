"""Live Demo: Pure Qwen3-VL 2D Grounding visual alignment (ZERO contact, ZERO pushing!).

Uses ONLY Qwen3-VL's normalized [0..1000] 2D bounding boxes (slot_bbox, plug_tip_bbox)
from local Ollama (qwen3-vl:4b-instruct). Completely ignores text/boolean hallucinations.
Computes all lateral (X, Z) motion deltas deterministically via a live-calibrated 2x2
image Jacobian J_img while holding Y standoff fixed at ~25-30 mm air gap.
"""

import base64
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

ROOT = Path(r"d:\Antigravity")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from g1_rua.live_coaxial_align import OUT_DIR, get_fresh_wrist, solve_pinch_ik, wait_for_wrists
from g1_rua.paths import ensure_auto_grasp_on_path
from g1_rua.safety_bridge import HeldEnvelopeChecker, SafeRobotBridge

ensure_auto_grasp_on_path()

import g1_kinematics as gk  # noqa: E402

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "qwen3-vl:4b-instruct"
# Zoomed ROI inside 1280x720 right_wrist
ROI_Y0F, ROI_Y1F = 0.30, 0.99
ROI_X0F, ROI_X1F = 0.42, 0.99

PROMPT_BBOX_ONLY = (
    "Locate two objects in this zoomed close-up image using normalized [0..1000] coordinates:\n"
    "1. \"slot\": the dark/purple rectangular USB-A female socket opening on the white charger.\n"
    "2. \"plug_tip\": the front silver metal tip of the male USB-A plug.\n"
    "Return JSON ONLY with these exact two keys:\n"
    "{\"slot_bbox\": [x1,y1,x2,y2] or null, \"plug_tip_bbox\": [x1,y1,x2,y2] or null}"
)


def _extract_json(text: str) -> dict:
    s = text.strip()
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def _validate_bbox(raw, roi_x0: int, roi_y0: int, roi_w: int, roi_h: int, min_sz: int, max_sz: int) -> Optional[Tuple[int, int, int, int]]:
    if not isinstance(raw, list) or len(raw) != 4:
        return None
    try:
        x1n, y1n, x2n, y2n = [float(v) for v in raw]
    except Exception:
        return None
    if x2n <= x1n or y2n <= y1n:
        return None
    x1 = int(round(roi_x0 + (x1n / 1000.0) * roi_w))
    y1 = int(round(roi_y0 + (y1n / 1000.0) * roi_h))
    x2 = int(round(roi_x0 + (x2n / 1000.0) * roi_w))
    y2 = int(round(roi_y0 + (y2n / 1000.0) * roi_h))
    bw, bh = x2 - x1, y2 - y1
    if bw < min_sz or bh < min_sz or bw > max_sz or bh > max_sz:
        return None
    return (x1, y1, x2, y2)


def query_qwen_grounding(rw_bgr: np.ndarray, session: requests.Session) -> Dict:
    H, W = rw_bgr.shape[:2]
    rx0, rx1 = int(W * ROI_X0F), int(W * ROI_X1F)
    ry0, ry1 = int(H * ROI_Y0F), int(H * ROI_Y1F)
    crop = rw_bgr[ry0:ry1, rx0:rx1]
    ch, cw = crop.shape[:2]
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert ok, "JPEG encode failed"
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    t0 = time.perf_counter()
    r = session.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 140},
            "messages": [{"role": "user", "content": PROMPT_BBOX_ONLY, "images": [b64]}],
        },
        timeout=90,
    )
    dt = time.perf_counter() - t0
    raw_text = r.json().get("message", {}).get("content", "").strip()
    parsed = _extract_json(raw_text)

    slot_bbox = _validate_bbox(parsed.get("slot_bbox"), rx0, ry0, cw, ch, min_sz=15, max_sz=260)
    plug_bbox = _validate_bbox(parsed.get("plug_tip_bbox"), rx0, ry0, cw, ch, min_sz=25, max_sz=360)
    slot_xy = None if slot_bbox is None else ((slot_bbox[0] + slot_bbox[2]) * 0.5, (slot_bbox[1] + slot_bbox[3]) * 0.5)
    plug_xy = None if plug_bbox is None else ((plug_bbox[0] + plug_bbox[2]) * 0.5, (plug_bbox[1] + plug_bbox[3]) * 0.5)
    return {
        "slot_bbox": slot_bbox,
        "plug_bbox": plug_bbox,
        "slot_xy": slot_xy,
        "plug_xy": plug_xy,
        "latency_s": dt,
        "raw_text": raw_text,
    }


def draw_tile(
    rw_bgr: np.ndarray,
    det: Dict,
    target_xy: Optional[Tuple[float, float]],
    title: str,
    subtitle: str,
) -> np.ndarray:
    H, W = rw_bgr.shape[:2]
    rx0, rx1 = int(W * ROI_X0F), int(W * ROI_X1F)
    ry0, ry1 = int(H * ROI_Y0F), int(H * ROI_Y1F)
    tile = rw_bgr[ry0:ry1, rx0:rx1].copy()

    def _shift_pt(pt):
        return (int(round(pt[0] - rx0)), int(round(pt[1] - ry0)))

    if det["slot_bbox"] is not None:
        x1, y1, x2, y2 = det["slot_bbox"]
        cv2.rectangle(tile, (x1 - rx0, y1 - ry0), (x2 - rx0, y2 - ry0), (0, 255, 0), 2)
        cv2.circle(tile, _shift_pt(det["slot_xy"]), 5, (0, 255, 0), -1)
        cv2.putText(tile, "slot", (x1 - rx0, max(18, y1 - ry0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    if det["plug_bbox"] is not None:
        x1, y1, x2, y2 = det["plug_bbox"]
        cv2.rectangle(tile, (x1 - rx0, y1 - ry0), (x2 - rx0, y2 - ry0), (0, 165, 255), 2)
        cv2.circle(tile, _shift_pt(det["plug_xy"]), 5, (0, 165, 255), -1)
        cv2.putText(tile, "plug", (x1 - rx0, max(18, y1 - ry0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)

    if target_xy is not None:
        tx, ty = _shift_pt(target_xy)
        cv2.drawMarker(tile, (tx, ty), (255, 255, 0), cv2.MARKER_CROSS, 20, 2)
        if det["slot_xy"] is not None:
            sx, sy = _shift_pt(det["slot_xy"])
            cv2.arrowedLine(tile, (sx, sy), (tx, ty), (255, 255, 0), 2, tipLength=0.2)

    cv2.rectangle(tile, (0, 0), (tile.shape[1], 56), (20, 20, 20), -1)
    cv2.putText(tile, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.putText(tile, subtitle, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1)
    return tile


def save_head_and_lw(br: SafeRobotBridge, prefix: str) -> None:
    rgb, _, _, _ = br.rgbd()
    h, w = rgb.shape[:2]
    cv2.imwrite(str(OUT_DIR / f"{prefix}_head.jpg"), rgb)
    cv2.imwrite(str(OUT_DIR / f"{prefix}_head_crop.jpg"), rgb[int(h * 0.02):int(h * 0.65), int(w * 0.18):int(w * 0.88)])
    lw = get_fresh_wrist(br, "left_wrist", 0.15)
    rw = get_fresh_wrist(br, "right_wrist", 0.15)
    if lw is not None:
        cv2.imwrite(str(OUT_DIR / f"{prefix}_lw.jpg"), lw)
    if rw is not None:
        cv2.imwrite(str(OUT_DIR / f"{prefix}_rw.jpg"), rw)


def move_right_lateral(
    br: SafeRobotBridge,
    chk: HeldEnvelopeChecker,
    offR: np.ndarray,
    pR_pinch_base: np.ndarray,
    RR_fixed: np.ndarray,
    dx_mm: float,
    dz_mm: float,
    speed: float = 0.12,
) -> bool:
    st = br.state()
    q_cur = np.asarray(st["arm_q"], dtype=float)
    pR_t = pR_pinch_base + np.array([dx_mm / 1000.0, 0.0, dz_mm / 1000.0], dtype=float)
    qR_n, eRp, eRr, mR = solve_pinch_ik("right", pR_t, RR_fixed, q_cur[7:], offR)
    q14_n = np.concatenate([q_cur[:7], qR_n])
    seg = chk.check_segment_14(q_cur, q14_n, check_self_collision=True)
    if eRp >= 2.0 or eRr >= 1.5 or mR < 0.05 or (not seg.ok):
        print(f"  [MOVE BLOCKED] dXZ=({dx_mm:+.1f},{dz_mm:+.1f})mm e=({eRp:.1f}mm,{eRr:.1f}d) mR={mR:.3f} seg={seg}")
        return False
    res = br.client.arm_move(q14_n.tolist(), speed=speed, timeout_s=20.0)
    if not res.get("ok"):
        print(f"  [MOVE FAILED] {res}")
        return False
    time.sleep(0.45)
    return True


def main() -> int:
    offL = gk.wrist_to_pinch("left")
    offR = gk.wrist_to_pinch("right")
    chk = HeldEnvelopeChecker(safety_margin=0.04)
    session = requests.Session()
    session.trust_env = False

    with SafeRobotBridge(host="192.168.123.164", port=18556, enable_wrist_cameras=True) as br:
        st0 = br.state()
        assert st0.get("motion_enabled") is True
        assert st0.get("lowstate_valid") is True
        l_frc = st0["hand_frc_raw"]["left"]
        r_frc = st0["hand_frc_raw"]["right"]
        print(f"[PRE] L_frc={l_frc} R_frc={r_frc}")
        assert r_frc[3] >= 700, f"Right index grip too low: {r_frc[3]}"
        assert l_frc[3] >= 500, f"Left index grip too low: {l_frc[3]}"
        wait_for_wrists(br, timeout_s=5.0)

        # ------------------------------------------------------------------
        # Step 1: Safe backout (-30 mm Y) + L raise (+12 mm Z) — zero contact!
        # ------------------------------------------------------------------
        q0 = np.asarray(st0["arm_q"], dtype=float)
        pL0, RL0 = gk.forward_kinematics("left", q0[:7])[:2]
        pR0, RR0 = gk.forward_kinematics("right", q0[7:])[:2]
        pL_p0, pR_p0 = pL0 + RL0 @ offL, pR0 + RR0 @ offR

        pL_so = pL_p0 + np.array([0.0, 0.0, +0.012])
        pR_so = pR_p0 + np.array([0.0, -0.030, -0.005])
        qL_so, eLp, eLr, mL = solve_pinch_ik("left", pL_so, RL0, q0[:7], offL)
        qR_so, eRp, eRr, mR = solve_pinch_ik("right", pR_so, RR0, q0[7:], offR)
        q14_so = np.concatenate([qL_so, qR_so])
        print(f"[BACKOUT] L=({eLp:.2f}mm,{eLr:.2f}d,m={mL:.3f}) R=({eRp:.2f}mm,{eRr:.2f}d,m={mR:.3f})")
        d_cur = float(np.linalg.norm(pR_p0 - pL_p0)) * 1000.0
        seg_env = chk.check_segment_14(q0, q14_so, check_self_collision=(d_cur >= 145.0))
        end_ok = chk.check_dual_14(q14_so, check_self_collision=True)
        print(f"[BACKOUT] seg_env={seg_env} | end_ok={end_ok}")
        assert seg_env.ok and end_ok.ok and eLp < 2.0 and eRp < 2.0, "Backout unsafe"
        res_b = br.client.arm_move(q14_so.tolist(), speed=0.14, timeout_s=20.0)
        assert res_b.get("ok"), f"Backout failed: {res_b}"
        time.sleep(0.6)

        st_so = br.state()
        print(f"[STANDOFF] L_frc={st_so['hand_frc_raw']['left']} R_frc={st_so['hand_frc_raw']['right']}")
        save_head_and_lw(br, "qwen_start")

        q_so = np.asarray(st_so["arm_q"], dtype=float)
        pR_s0, RR_fixed = gk.forward_kinematics("right", q_so[7:])[:2]
        pR_pinch_base = pR_s0 + RR_fixed @ offR

        # ------------------------------------------------------------------
        # Step 2: Baseline Qwen3-VL 2D Grounding
        # ------------------------------------------------------------------
        rw0 = get_fresh_wrist(br, "right_wrist", 0.25)
        det0 = query_qwen_grounding(rw0, session)
        print(f"[QWEN base] lat={det0['latency_s']:.2f}s slot={det0['slot_bbox']} plug={det0['plug_bbox']} raw={det0['raw_text']}")
        if det0["slot_xy"] is None:
            print("[ABORT] Qwen returned slot_bbox=null at baseline standoff; holding safely.")
            tile0 = draw_tile(rw0, det0, None, "BASE: slot=NULL", f"lat={det0['latency_s']:.2f}s")
            cv2.imwrite(str(OUT_DIR / "qwen_iter_0.jpg"), tile0)
            cv2.imwrite(str(OUT_DIR / "qwen_grounding_strip.jpg"), tile0)
            br.safe_arm_hold()
            return 2

        plug_ref = det0["plug_xy"]
        if plug_ref is None:
            # Fallback to calibrated plug tip position in 1280x720 right_wrist
            plug_ref = (1010.0, 580.0)
            print(f"[WARN] plug_bbox null at base; using fallback plug_ref={plug_ref}")
        target_xy = (plug_ref[0] - 25.0, plug_ref[1] - 15.0)
        slot0 = np.asarray(det0["slot_xy"], dtype=float)

        # ------------------------------------------------------------------
        # Step 3: Live 2-point Jacobian Calibration (pure Qwen boxes!)
        # ------------------------------------------------------------------
        J_fallback = np.array([[-5.0, 0.0], [0.0, +5.5]], dtype=float)
        J_src = "fallback"
        J_img = J_fallback.copy()

        moved_x = move_right_lateral(br, chk, offR, pR_pinch_base, RR_fixed, +8.0, 0.0)
        det_x = query_qwen_grounding(get_fresh_wrist(br, "right_wrist", 0.25), session) if moved_x else {"slot_xy": None, "latency_s": 0.0}
        print(f"[JAC +8X] lat={det_x['latency_s']:.2f}s slot_xy={det_x['slot_xy']}")

        moved_z = move_right_lateral(br, chk, offR, pR_pinch_base, RR_fixed, 0.0, +8.0)
        det_z = query_qwen_grounding(get_fresh_wrist(br, "right_wrist", 0.25), session) if moved_z else {"slot_xy": None, "latency_s": 0.0}
        print(f"[JAC +8Z] lat={det_z['latency_s']:.2f}s slot_xy={det_z['slot_xy']}")

        move_right_lateral(br, chk, offR, pR_pinch_base, RR_fixed, 0.0, 0.0)

        if det_x["slot_xy"] is not None and det_z["slot_xy"] is not None:
            jx = (np.asarray(det_x["slot_xy"], dtype=float) - slot0) / 8.0
            jz = (np.asarray(det_z["slot_xy"], dtype=float) - slot0) / 8.0
            J_cand = np.column_stack([jx, jz])
            detJ = float(np.linalg.det(J_cand))
            print(f"[JAC] J_cand=\n{np.round(J_cand, 2)} | det={detJ:.2f}")
            if abs(detJ) > 1.0:
                J_img = J_cand
                J_src = "live_qwen_2pt"
            else:
                print(f"[JAC] WARN: noisy/singular det={detJ:.2f}, using fallback J")
        else:
            print("[JAC] WARN: missing Qwen box during probe, using fallback J")

        # ------------------------------------------------------------------
        # Step 4: Closed-loop lateral (X, Z) servoing (up to 4 moves, k=0..4)
        # ------------------------------------------------------------------
        cur_dx_mm, cur_dz_mm = 0.0, 0.0
        tiles: List[np.ndarray] = []
        iter_log: List[Dict] = []
        status = "MAX_ITERS"

        for k in range(5):
            rw_k = get_fresh_wrist(br, "right_wrist", 0.25)
            det_k = query_qwen_grounding(rw_k, session)
            if det_k["slot_xy"] is None:
                print(f"[ITER {k}] slot_bbox=null (lat={det_k['latency_s']:.2f}s) -> stopping cleanly.")
                t_img = draw_tile(rw_k, det_k, target_xy, f"ITER {k}: slot=NULL", f"lat={det_k['latency_s']:.2f}s")
                cv2.imwrite(str(OUT_DIR / f"qwen_iter_{k}.jpg"), t_img)
                tiles.append(t_img)
                iter_log.append({"iter": k, "ok": False, "latency_s": det_k["latency_s"], "raw": det_k["raw_text"]})
                status = "SLOT_LOST"
                break

            sxy = np.asarray(det_k["slot_xy"], dtype=float)
            e_px = np.asarray(target_xy, dtype=float) - sxy
            err_norm = float(np.linalg.norm(e_px))

            cmd_dx, cmd_dz = 0.0, 0.0
            if err_norm <= 18.0:
                status = "ALIGNED"
                sub = f"lat={det_k['latency_s']:.2f}s err={err_norm:.1f}px ALIGNED | dXZ=({cur_dx_mm:+.1f},{cur_dz_mm:+.1f})mm"
                t_img = draw_tile(rw_k, det_k, target_xy, f"ITER {k} [ALIGNED]", sub)
                cv2.imwrite(str(OUT_DIR / f"qwen_iter_{k}.jpg"), t_img)
                tiles.append(t_img)
                iter_log.append({"iter": k, "ok": True, "slot_bbox": det_k["slot_bbox"], "plug_bbox": det_k["plug_bbox"], "err_px": err_norm, "e_xy": e_px.tolist(), "latency_s": det_k["latency_s"], "cmd_step_mm": [0.0, 0.0], "cum_dxz_mm": [cur_dx_mm, cur_dz_mm]})
                print(f"[ITER {k}] ALIGNED! err={err_norm:.1f}px lat={det_k['latency_s']:.2f}s")
                break

            if k < 4:
                step_xz = 0.65 * np.linalg.solve(J_img, e_px)
                cmd_dx = float(np.clip(step_xz[0], -10.0, 10.0))
                cmd_dz = float(np.clip(step_xz[1], -10.0, 10.0))
            sub = f"lat={det_k['latency_s']:.2f}s err={err_norm:.1f}px step=({cmd_dx:+.1f},{cmd_dz:+.1f})mm cum=({cur_dx_mm:+.1f},{cur_dz_mm:+.1f})mm"
            t_img = draw_tile(rw_k, det_k, target_xy, f"ITER {k} (Qwen 2D Box)", sub)
            cv2.imwrite(str(OUT_DIR / f"qwen_iter_{k}.jpg"), t_img)
            tiles.append(t_img)
            iter_log.append({
                "iter": k,
                "ok": True,
                "slot_bbox": det_k["slot_bbox"],
                "plug_bbox": det_k["plug_bbox"],
                "err_px": err_norm,
                "e_xy": e_px.tolist(),
                "latency_s": det_k["latency_s"],
                "cmd_step_mm": [cmd_dx, cmd_dz],
                "cum_dxz_mm": [cur_dx_mm, cur_dz_mm],
            })
            print(f"[ITER {k}] err={err_norm:.1f}px e=({e_px[0]:+.0f},{e_px[1]:+.0f}) lat={det_k['latency_s']:.2f}s -> step=({cmd_dx:+.1f},{cmd_dz:+.1f})mm")

            if k < 4:
                if not move_right_lateral(br, chk, offR, pR_pinch_base, RR_fixed, cur_dx_mm + cmd_dx, cur_dz_mm + cmd_dz):
                    status = "BLOCKED"
                    break
                cur_dx_mm += cmd_dx
                cur_dz_mm += cmd_dz

        # Save strip + final 3 views + report
        if tiles:
            strip = cv2.hconcat(tiles)
            cv2.imwrite(str(OUT_DIR / "qwen_grounding_strip.jpg"), strip)
        save_head_and_lw(br, "qwen_final")
        st_f = br.state()
        report = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model": MODEL_NAME,
            "status": status,
            "j_src": J_src,
            "j_img_px_per_mm": J_img.tolist(),
            "target_xy": list(target_xy),
            "cum_dxz_mm": [cur_dx_mm, cur_dz_mm],
            "iterations": iter_log,
            "hand_frc_raw": st_f["hand_frc_raw"],
            "arm_q": list(st_f["arm_q"]),
        }
        (OUT_DIR / "qwen_grounding_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[DONE] status={status} | J_src={J_src} | cum=({cur_dx_mm:+.1f},{cur_dz_mm:+.1f})mm | L_frc={st_f['hand_frc_raw']['left']} R_frc={st_f['hand_frc_raw']['right']}")
        br.safe_arm_hold()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
