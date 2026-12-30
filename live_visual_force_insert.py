"""Step 3: Visual-force fused bimanual USB-A insertion.

Improvements over live_face_home_insert.py:
  1. Level push axis u_push (clamps Z component to [-0.025, +0.025]) so advancing 30 mm
     never climbs over the top bezel edge.
  2. Visual blue-to-white pixel gap gate (blue_gap_px = blue_x_p2 - white_x_p98 in
     head_rgb) directly measures exposed ~12 mm silver plug metal (~24-28 px outside,
     <= 6 px seated), preventing false PD-torque early jams.
  3. 19-point +-7.5 mm spiral search with +-0.8 mm lateral chamfer micro-wiggle and
     per-offset collision clearance pre-check.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(r"d:\Antigravity")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from g1_rua.bimanual_skills import seat_and_lock
from g1_rua.force_observer import DualForceObserver, EE_MATING_OFFSET
from g1_rua.live_face_home_insert import ik_right_ee, save_all_views, step_to_coords, tare
from g1_rua.live_coaxial_align import OUT_DIR, wait_for_wrists
from g1_rua.paths import ensure_auto_grasp_on_path
from g1_rua.safety_bridge import SafeRobotBridge
from g1_rua.vla_prealign_reset import measure_coaxiality_3d

ensure_auto_grasp_on_path()

import g1_kinematics as gk  # noqa: E402

SPIRAL_19_MM: List[Tuple[float, float]] = [
    (0.0, -2.5),
    (0.0, -4.5),
    (-2.0, -2.5),
    (+2.0, -2.5),
    (0.0, 0.0),
    (-2.0, -4.5),
    (+2.0, -4.5),
    (-2.0, 0.0),
    (+2.0, 0.0),
    (0.0, -6.5),
    (-4.0, -2.5),
    (+4.0, -2.5),
    (-4.0, -4.5),
    (+4.0, -4.5),
    (0.0, +2.0),
]


def measure_blue_gap_px(br: SafeRobotBridge) -> Optional[float]:
    """Measure horizontal pixel gap between white charger right edge and blue U-disk left edge."""
    rgb, _, _, _ = br.rgbd()
    H, W = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)

    y0, y1 = 5, min(H, 280)
    x0, x1 = 100, min(W, 600)
    b_raw = np.zeros((H, W), np.uint8)
    b_raw[y0:y1, x0:x1] = (
        (hsv[y0:y1, x0:x1, 0] >= 95)
        & (hsv[y0:y1, x0:x1, 0] <= 135)
        & (hsv[y0:y1, x0:x1, 1] > 105)
        & (hsv[y0:y1, x0:x1, 2] > 45)
    ).astype(np.uint8) * 255
    nb, lb, sb, _ = cv2.connectedComponentsWithStats(b_raw, connectivity=8)
    if nb <= 1:
        return None
    best_b = 1 + int(np.argmax(sb[1:, cv2.CC_STAT_AREA]))
    if int(sb[best_b, cv2.CC_STAT_AREA]) < 350:
        return None
    yb, xb = np.where(lb == best_b)
    blue_x_p2 = float(np.percentile(xb, 2))
    by_min = max(0, int(np.percentile(yb, 2)) - 10)
    by_max = min(H, int(np.percentile(yb, 98)) + 15)

    # White charger right edge inside the vertical band of the blue U-disk
    wx_hi = max(140, min(W, int(blue_x_p2 + 8)))
    wx_lo = max(120, wx_hi - 220)
    w_band = (hsv[by_min:by_max, wx_lo:wx_hi, 1] < 38) & (hsv[by_min:by_max, wx_lo:wx_hi, 2] > 190)
    w_clean = cv2.morphologyEx(w_band.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, xw = np.where(w_clean > 0)
    if len(xw) < 200:
        return None
    white_x_p98 = float(np.percentile(xw + wx_lo, 98))
    return blue_x_p2 - white_x_p98


def read_metrics(obs: DualForceObserver, st: dict, t_s: float, blm: float, bri: float, brt: float, pR_cmd_ee: np.ndarray):
    q = np.asarray(st["arm_q"], dtype=float)
    tau = np.asarray(st["arm_tau"], dtype=float)
    fo = obs.update(t_s, q, tau, st["hand_ang_raw"], st["hand_frc_raw"])
    pR_act, _, _ = gk.forward_kinematics("right", q[7:], EE_MATING_OFFSET)
    lag_mm = float(np.linalg.norm(pR_cmd_ee - pR_act)) * 1000.0
    r_idx = float(st["hand_frc_raw"]["right"][3])
    r_thb = float(st["hand_frc_raw"]["right"][4])
    l_mid = float(st["hand_frc_raw"]["left"][2])
    l_idx = float(st["hand_frc_raw"]["left"][3])
    return {
        "r_idx": r_idx,
        "r_thb": r_thb,
        "l_mid": l_mid,
        "l_idx": l_idx,
        "dR_idx": r_idx - bri,
        "dR_thb": r_thb - brt,
        "dL_mid": l_mid - blm,
        "f_obs": float(fo.f_push_R_n),
        "lag_mm": lag_mm,
        "obs_state": fo.state,
    }


def hard_abort_check(m: Dict) -> Optional[str]:
    if m["r_idx"] > 2350:
        return f"R_idx_high({m['r_idx']:.0f})"
    if m["r_idx"] < 500:
        return f"R_idx_drop({m['r_idx']:.0f})"
    if m["l_idx"] < 400:
        return f"L_idx_drop({m['l_idx']:.0f})"
    if m["l_mid"] > 1400:
        return f"L_mid_high({m['l_mid']:.0f})"
    if m["f_obs"] > 24.0:
        return f"f_obs_high({m['f_obs']:.1f}N)"
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-probe-mm", type=float, default=42.0)
    parser.add_argument("--use-usb-axis", action="store_true", help="Push along live blue U-disk barrel axis v_usb (immune to PCB occlusion of charger)")
    args = parser.parse_args()

    offR = gk.wrist_to_pinch("right")
    T_to = gk.torso_from_d435_optical()
    R_to = gk.rpy_to_rot(0.0, np.radians(11.0), 0.0) @ T_to[:3, :3]
    obs = DualForceObserver()

    with SafeRobotBridge(host="192.168.123.164", port=18556, enable_wrist_cameras=True) as br:
        st0 = br.state()
        assert st0.get("motion_enabled") is True
        assert st0.get("lowstate_valid") is True
        r_frc0 = st0["hand_frc_raw"]["right"]
        l_frc0 = st0["hand_frc_raw"]["left"]
        print(f"[PRE] L_frc={l_frc0} R_frc={r_frc0}")
        assert r_frc0[3] >= 700, f"Right index grip too low: {r_frc0[3]}"
        assert l_frc0[3] >= 500, f"Left index grip too low: {l_frc0[3]}"
        wait_for_wrists(br, timeout_s=5.0)

        # Build level push axis u_push from live D435i measurement
        coax = measure_coaxiality_3d(br.client, R_to, seed=17)
        if coax.get("ok"):
            u_ins = coax["u_ins_torso"]
            v_usb = coax["v_usb_torso"]
            if args.use_usb_axis:
                u_push = np.array([v_usb[0], v_usb[1], float(np.clip(v_usb[2], -0.015, 0.015))], dtype=float)
                u_push /= float(np.linalg.norm(u_push))
                print(
                    f"[AXIS USB] live coax={coax['ang_coax_deg']:.2f}d gap~{coax['gap_est_mm']:.1f}mm "
                    f"v_usb={np.round(v_usb,3)} (ignoring charger u_ins={np.round(u_ins,3)}) -> u_push={np.round(u_push,4)}"
                )
            else:
                u_push = np.array([u_ins[0], u_ins[1], float(np.clip(v_usb[2], -0.025, 0.025))], dtype=float)
                u_push /= float(np.linalg.norm(u_push))
                print(
                    f"[AXIS] live coax={coax['ang_coax_deg']:.2f}d gap~{coax['gap_est_mm']:.1f}mm "
                    f"u_ins={np.round(u_ins,3)} v_usb={np.round(v_usb,3)} -> u_push={np.round(u_push,4)}"
                )
        else:
            u_push = np.array([-0.189, 0.982, 0.0], dtype=float) if args.use_usb_axis else np.array([-0.080, 0.9968, 0.0], dtype=float)
            print(f"[AXIS] fallback u_push={np.round(u_push,4)} ({coax.get('error')})")

        u_up = np.array([0.0, 0.0, 1.0]) - float(np.dot([0.0, 0.0, 1.0], u_push)) * u_push
        u_up /= float(np.linalg.norm(u_up))
        u_front = np.cross(u_up, u_push)
        u_front /= float(np.linalg.norm(u_front))
        print(f"[BASIS] u_push={np.round(u_push,3)} u_front={np.round(u_front,3)} u_up={np.round(u_up,3)}")

        q_cur = np.asarray(st0["arm_q"], dtype=float)
        w0 = np.asarray(st0.get("waist_q", [0.0, 0.0, 0.0]), dtype=float)
        qL_fixed = q_cur[:7].copy()
        qR_cmd = q_cur[7:].copy()
        pR0, RR_fixed = gk.forward_kinematics("right", qR_cmd)[:2]
        pR_p0 = pR0 + RR_fixed @ offR

        # Sync _last_cmd_arm_14 BEFORE enabling insertion_active!
        br._last_cmd_arm_14 = q_cur.copy()
        br.insertion_active = True

        t_start = time.time()
        blm0, bri0, brt0 = tare(br, obs, n_samples=6)
        gap0_px = measure_blue_gap_px(br)
        print(f"[TARE] L_mid0={blm0:.0f}g R_idx0={bri0:.0f}g R_thb0={brt0:.0f}g | blue_gap_px_0={gap0_px}")

        # ------------------------------------------------------------------
        # Substep 3A: Gentle Flat-Face Contact (s_face)
        # ------------------------------------------------------------------
        cur_s, cur_f, cur_u = 0.0, 0.0, 0.0
        s_face: Optional[float] = None
        face_reason = ""
        face_m: Dict = {}

        print(f"\n[3A] Probing along level u_push in 1.0 mm steps up to {args.max_probe_mm:.1f} mm ...")
        while cur_s + 1e-6 < args.max_probe_mm:
            nxt_s = min(args.max_probe_mm, cur_s + 1.0)
            cur_s, cur_f, cur_u, qR_cmd = step_to_coords(
                br, qL_fixed, w0, pR_p0, RR_fixed, offR, u_push, u_front, u_up,
                cur_s, cur_f, cur_u, nxt_s, 0.0, 0.0, qR_cmd,
                step_mm=0.8, vel=0.055, settle_s=0.12,
            )
            st = br.state()
            pR_cmd_ee, _, _ = gk.forward_kinematics("right", qR_cmd, EE_MATING_OFFSET)
            m = read_metrics(obs, st, time.time() - t_start, blm0, bri0, brt0, pR_cmd_ee)
            gap_str = ""
            if int(round(cur_s)) % 4 == 0:
                gp = measure_blue_gap_px(br)
                gap_str = f" bpx={gp:.1f}" if gp is not None else " bpx=None"
            print(
                f"  s={cur_s:4.1f}mm | Ridx={m['r_idx']:.0f}({m['dR_idx']:+.0f}) "
                f"Rthb={m['r_thb']:.0f}({m['dR_thb']:+.0f}) Lmid={m['l_mid']:.0f}({m['dL_mid']:+.0f}) "
                f"f={m['f_obs']:+.1f}N lag={m['lag_mm']:.1f}mm{gap_str}"
            )
            abort = hard_abort_check(m)
            if abort:
                print(f"[ABORT 3A] {abort}")
                cur_s, cur_f, cur_u, qR_cmd = step_to_coords(
                    br, qL_fixed, w0, pR_p0, RR_fixed, offR, u_push, u_front, u_up,
                    cur_s, cur_f, cur_u, max(0.0, cur_s - 3.0), cur_f, cur_u, qR_cmd,
                    step_mm=0.8, vel=0.055, settle_s=0.08,
                )
                save_all_views(br, "abort2", {"stage": "3A", "reason": abort, "s_mm": cur_s, "metrics": m})
                br.safe_arm_hold()
                return 3

            reasons = []
            if m["dR_idx"] >= 50.0:
                reasons.append(f"dR_idx={m['dR_idx']:+.0f}")
            if m["dR_thb"] >= 50.0:
                reasons.append(f"dR_thb={m['dR_thb']:+.0f}")
            if abs(m["dL_mid"]) >= 60.0:
                reasons.append(f"dL_mid={m['dL_mid']:+.0f}")
            if m["f_obs"] >= 11.5 and m["lag_mm"] >= 5.5:
                reasons.append(f"f={m['f_obs']:+.1f}N&lag={m['lag_mm']:.1f}mm")
            if m["lag_mm"] >= 7.0:
                reasons.append(f"lag={m['lag_mm']:.1f}mm")
            if reasons:
                s_face = cur_s
                face_reason = ", ".join(reasons)
                face_m = m
                break

        if s_face is None:
            print(f"[3A ANTI-SKIM] No contact by {args.max_probe_mm:.1f}mm! Retracting to s=0.")
            cur_s, cur_f, cur_u, qR_cmd = step_to_coords(
                br, qL_fixed, w0, pR_p0, RR_fixed, offR, u_push, u_front, u_up,
                cur_s, cur_f, cur_u, 0.0, 0.0, 0.0, qR_cmd,
                step_mm=0.8, vel=0.06, settle_s=0.08,
            )
            save_all_views(br, "skim2", {"reason": "no_contact_3a", "max_probe_mm": args.max_probe_mm})
            br.safe_arm_hold()
            return 2

        g1 = measure_blue_gap_px(br)
        time.sleep(0.10)
        g2 = measure_blue_gap_px(br)
        g_vals = [x for x in (g1, g2) if x is not None]
        blue_gap_px_face = float(np.mean(g_vals)) if g_vals else None
        print(f"[3A CONTACT] s_face={s_face:.1f}mm ({face_reason}) | blue_gap_px_face={blue_gap_px_face}")
        save_all_views(br, "ins2_face", {"s_face_mm": s_face, "face_reason": face_reason, "blue_gap_px_face": blue_gap_px_face, "metrics": face_m})

        if blue_gap_px_face is None or blue_gap_px_face < 10.0:
            print(f"[3A STOP] Unexpected blue_gap_px_face={blue_gap_px_face} (<10 or None); holding safely for visual check.")
            br.safe_arm_hold()
            return 5

        # ------------------------------------------------------------------
        # Substep 3B: Visual-Gated 19-Point Spiral (+-7.5 mm) + Micro-Wiggle
        # ------------------------------------------------------------------
        s_ret = max(0.0, s_face - 3.0)
        entry_gap_thresh = max(8.0, blue_gap_px_face - 8.0)
        print(f"\n[3B] Retracting to s_ret={s_ret:.1f}mm | entry_gap_thresh={entry_gap_thresh:.1f}px (face={blue_gap_px_face:.1f}px)")
        cur_s, cur_f, cur_u, qR_cmd = step_to_coords(
            br, qL_fixed, w0, pR_p0, RR_fixed, offR, u_push, u_front, u_up,
            cur_s, cur_f, cur_u, s_ret, 0.0, 0.0, qR_cmd,
            step_mm=0.8, vel=0.055, settle_s=0.08,
        )

        search_log = []
        seated = False
        s_seated = s_ret
        gap_final_px = blue_gap_px_face
        winning_offset = None
        seat_metrics: Dict = {}

        for idx, (df_mm, du_mm) in enumerate(SPIRAL_19_MM):
            # Pre-check clearance at full depth for this offset
            p_end = pR_p0 + ((s_face + 16.0) * u_push + df_mm * u_front + du_mm * u_up) / 1000.0
            qR_end = ik_right_ee(p_end, RR_fixed, qR_cmd, offR)
            chk = br.checker.check_dual_14(np.concatenate([qL_fixed, qR_end]), check_self_collision=False)
            if (not chk.ok) or chk.min_clearance_m < 0.002:
                print(f"[SPIRAL {idx+1}/19] ({df_mm:+.1f},{du_mm:+.1f})mm SKIPPED (clr={chk.min_clearance_m*1000:+.1f}mm {chk.reason})")
                search_log.append({"idx": idx, "offset_mm": [df_mm, du_mm], "outcome": "skipped_clearance", "clr_mm": chk.min_clearance_m * 1000.0})
                continue

            print(f"\n[SPIRAL {idx+1}/19] offset (front,up)=({df_mm:+.1f},{du_mm:+.1f})mm")
            cur_s, cur_f, cur_u, qR_cmd = step_to_coords(
                br, qL_fixed, w0, pR_p0, RR_fixed, offR, u_push, u_front, u_up,
                cur_s, cur_f, cur_u, s_ret, df_mm, du_mm, qR_cmd,
                step_mm=0.8, vel=0.05, settle_s=0.08,
            )
            time.sleep(0.12)
            blm, bri, brt = tare(br, obs, n_samples=4)

            in_slot = False
            wiggle_step = 0
            last_gap_px = blue_gap_px_face
            max_s = s_face + 18.0

            while cur_s + 1e-6 < max_s:
                nxt_s = min(max_s, cur_s + 1.0)
                tf, tu = df_mm, du_mm
                if (not in_slot) and (nxt_s > s_face + 1.0):
                    # Gentle +-0.8 mm alternating lateral chamfer wiggle every 2 mm
                    phase = int((nxt_s - s_face) // 2.0) % 4
                    if phase == 0:
                        tf += 0.8
                    elif phase == 1:
                        tf -= 0.8
                    elif phase == 2:
                        tu += 0.8
                    else:
                        tu -= 0.8
                cur_s, cur_f, cur_u, qR_cmd = step_to_coords(
                    br, qL_fixed, w0, pR_p0, RR_fixed, offR, u_push, u_front, u_up,
                    cur_s, cur_f, cur_u, nxt_s, tf, tu, qR_cmd,
                    step_mm=0.8, vel=(0.04 if in_slot else 0.045), settle_s=0.10,
                )
                st = br.state()
                pR_cmd_ee, _, _ = gk.forward_kinematics("right", qR_cmd, EE_MATING_OFFSET)
                m = read_metrics(obs, st, time.time() - t_start, blm, bri, brt, pR_cmd_ee)

                abort = hard_abort_check(m)
                if abort:
                    print(f"    [ABORT 3B] {abort} at s={cur_s:.1f}mm")
                    cur_s, cur_f, cur_u, qR_cmd = step_to_coords(
                        br, qL_fixed, w0, pR_p0, RR_fixed, offR, u_push, u_front, u_up,
                        cur_s, cur_f, cur_u, s_ret, df_mm, du_mm, qR_cmd,
                        step_mm=0.8, vel=0.055, settle_s=0.08,
                    )
                    save_all_views(br, "abort2", {"stage": "3B", "reason": abort, "offset_mm": [df_mm, du_mm], "s_mm": cur_s, "metrics": m})
                    br.safe_arm_hold()
                    return 3

                rel_s = cur_s - s_face
                if rel_s >= 0.0 and (wiggle_step % 2 == 0 or in_slot):
                    gp = measure_blue_gap_px(br)
                    if gp is not None:
                        last_gap_px = gp
                wiggle_step += 1

                shrink = blue_gap_px_face - last_gap_px
                print(
                    f"    s={cur_s:4.1f}(Δ={rel_s:+4.1f}) bpx={last_gap_px:4.1f}(shr={shrink:+4.1f}) | "
                    f"Ridx={m['r_idx']:.0f}({m['dR_idx']:+.0f}) Lmid={m['l_mid']:.0f}({m['dL_mid']:+.0f}) "
                    f"f={m['f_obs']:+.1f}N lag={m['lag_mm']:.1f}mm"
                )

                if not in_slot:
                    if last_gap_px <= entry_gap_thresh:
                        print(f"    *** SLOT ENTRY CONFIRMED visually! bpx={last_gap_px:.1f} <= {entry_gap_thresh:.1f} ***")
                        in_slot = True
                        # Re-center laterally (stop wiggling)
                        cur_s, cur_f, cur_u, qR_cmd = step_to_coords(
                            br, qL_fixed, w0, pR_p0, RR_fixed, offR, u_push, u_front, u_up,
                            cur_s, cur_f, cur_u, cur_s, df_mm, du_mm, qR_cmd,
                            step_mm=0.8, vel=0.04, settle_s=0.08,
                        )
                    elif (shrink < 5.0) and (
                        rel_s >= 9.0
                        or m["dR_idx"] >= 280.0
                        or abs(m["dL_mid"]) >= 280.0
                        or m["f_obs"] >= 19.0
                        or m["lag_mm"] >= 10.0
                    ):
                        print(f"    -> BEZEL HIT (bpx={last_gap_px:.1f}, shr={shrink:+.1f}px); retracting.")
                        search_log.append({"idx": idx, "offset_mm": [df_mm, du_mm], "outcome": "bezel", "rel_s_mm": rel_s, "bpx": last_gap_px, "metrics": m})
                        break
                else:
                    if last_gap_px <= 5.0 or (
                        rel_s >= 11.5 and (m["dR_idx"] >= 320.0 or m["f_obs"] >= 15.0 or rel_s >= 16.0)
                    ):
                        seated = True
                        s_seated = cur_s
                        gap_final_px = last_gap_px
                        winning_offset = [df_mm, du_mm]
                        seat_metrics = m
                        search_log.append({"idx": idx, "offset_mm": [df_mm, du_mm], "outcome": "seated", "rel_s_mm": rel_s, "bpx": last_gap_px, "metrics": m})
                        print(f"    *** SEATED! rel_s={rel_s:+.1f}mm bpx={last_gap_px:.1f}px ***")
                        break

            if seated:
                break

            # Smooth retract back to s_ret before trying next spiral point
            cur_s, cur_f, cur_u, qR_cmd = step_to_coords(
                br, qL_fixed, w0, pR_p0, RR_fixed, offR, u_push, u_front, u_up,
                cur_s, cur_f, cur_u, s_ret, df_mm, du_mm, qR_cmd,
                step_mm=0.8, vel=0.055, settle_s=0.08,
            )

        if not seated:
            print("[3B] All 19 spiral offsets exhausted without visual slot entry. Holding safely.")
            save_all_views(br, "spiral2_exhausted", {"s_face_mm": s_face, "blue_gap_px_face": blue_gap_px_face, "search_log": search_log})
            br.safe_arm_hold()
            return 4

        # Seat & lock: ZERO axial pullback!
        lock_res = seat_and_lock(br, lateral_relax_m=0.0015)
        print(f"[LOCK] seat_and_lock: {lock_res}")
        br.safe_arm_hold()
        time.sleep(0.3)

        save_all_views(
            br,
            "seated2",
            {
                "s_face_mm": s_face,
                "s_seated_mm": s_seated,
                "stroke_mm": s_seated - s_face,
                "blue_gap_px_0": gap0_px,
                "blue_gap_px_face": blue_gap_px_face,
                "blue_gap_px_final": gap_final_px,
                "winning_offset_mm": winning_offset,
                "seat_metrics": seat_metrics,
                "search_log": search_log,
            },
        )
        print(f"[DONE] SEATED! stroke={s_seated-s_face:.1f}mm bpx: {blue_gap_px_face:.1f}->{gap_final_px:.1f}px offset={winning_offset}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
