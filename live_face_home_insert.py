"""Step 2: Flat-face bezel homing + tight 2.5 mm spiral slot entry + verified seating.

Runs through SafeRobotBridge with insertion_active=True (no /hand/cmd, no /arm/release,
<= 1.5 mm Cartesian step clamping, <= 0.10 arm velocity, /arm/hold on exit/error).
Freezes LEFT arm and probes strictly along the verified coaxial basis (u_ins, u_front, u_up).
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
from g1_rua.live_coaxial_align import OUT_DIR, get_fresh_wrist, wait_for_wrists
from g1_rua.paths import ensure_auto_grasp_on_path
from g1_rua.safety_bridge import SafeRobotBridge

ensure_auto_grasp_on_path()

import g1_kinematics as gk  # noqa: E402

SPIRAL_OFFSETS_MM: List[Tuple[float, float]] = [
    (0.0, 0.0),
    (0.0, -2.5),
    (0.0, +2.5),
    (-2.5, 0.0),
    (+2.5, 0.0),
    (-2.5, -2.5),
    (+2.5, -2.5),
    (-2.5, +2.5),
    (+2.5, +2.5),
    (0.0, -5.0),
    (0.0, +5.0),
    (-5.0, 0.0),
    (+5.0, 0.0),
]


def save_all_views(br: SafeRobotBridge, prefix: str, state_extra: Optional[Dict] = None) -> None:
    rgb, depth, _, _ = br.rgbd()
    cv2.imwrite(str(OUT_DIR / f"{prefix}_head.jpg"), rgb)
    h, w = rgb.shape[:2]
    cv2.imwrite(str(OUT_DIR / f"{prefix}_head_crop.jpg"), rgb[int(h * 0.02):int(h * 0.65), int(w * 0.18):int(w * 0.88)])
    lw = get_fresh_wrist(br, "left_wrist", 0.12)
    rw = get_fresh_wrist(br, "right_wrist", 0.12)
    if lw is not None:
        cv2.imwrite(str(OUT_DIR / f"{prefix}_lw.jpg"), lw)
    if rw is not None:
        cv2.imwrite(str(OUT_DIR / f"{prefix}_rw.jpg"), rw)
        rh, rw_w = rw.shape[:2]
        cv2.imwrite(str(OUT_DIR / f"{prefix}_rw_crop.jpg"), rw[int(rh * 0.25):int(rh * 0.99), int(rw_w * 0.45):int(rw_w * 0.98)])
    if state_extra is not None:
        st = br.state()
        payload = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "q14": list(st["arm_q"]),
            "waist_q": list(st.get("waist_q", [0.0, 0.0, 0.0])),
            "hand_frc_raw": st["hand_frc_raw"],
            "hand_ang_raw": st["hand_ang_raw"],
        }
        payload.update(state_extra)
        (OUT_DIR / f"{prefix}_state.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def ik_right_ee(p_pinch_t: np.ndarray, R_fixed: np.ndarray, qR_init: np.ndarray, offR: np.ndarray) -> np.ndarray:
    p_wrist_t = p_pinch_t - R_fixed @ offR
    qR_n, _ = gk.solve_ik("right", p_wrist_t, R_fixed, q_init=qR_init)
    return qR_n


def measure_obs(obs: DualForceObserver, st: dict, t_s: float, base_l_mid: float, base_r_idx: float, base_r_thb: float, pR_cmd_ee: np.ndarray, u_ins: np.ndarray):
    q = np.asarray(st["arm_q"], dtype=float)
    tau = np.asarray(st["arm_tau"], dtype=float)
    fo = obs.update(t_s, q, tau, st["hand_ang_raw"], st["hand_frc_raw"])
    pR_act, _, _ = gk.forward_kinematics("right", q[7:], EE_MATING_OFFSET)
    lag_mm = float(np.linalg.norm(pR_cmd_ee - pR_act)) * 1000.0
    # Axial push force projected along u_ins (resisting force is along -u_ins, push along +u_ins)
    f_axial = float(np.dot(-fo.w_ext_R[:3], u_ins))
    # Also take max with DualForceObserver's inter-hand f_push_R_n for robustness
    f_eff = max(f_axial, float(fo.f_push_R_n))
    r_idx = float(st["hand_frc_raw"]["right"][3])
    r_thb = float(st["hand_frc_raw"]["right"][4])
    l_mid = float(st["hand_frc_raw"]["left"][2])
    l_idx = float(st["hand_frc_raw"]["left"][3])
    return {
        "r_idx": r_idx,
        "r_thb": r_thb,
        "l_mid": l_mid,
        "l_idx": l_idx,
        "dR_idx": r_idx - base_r_idx,
        "dR_thb": r_thb - base_r_thb,
        "dL_mid": l_mid - base_l_mid,
        "f_axial": f_eff,
        "f_proj": f_axial,
        "f_obs": float(fo.f_push_R_n),
        "lag_mm": lag_mm,
        "obs_state": fo.state,
    }


def step_to_coords(
    br: SafeRobotBridge,
    qL_fixed: np.ndarray,
    w0: np.ndarray,
    pR_p0: np.ndarray,
    RR_fixed: np.ndarray,
    offR: np.ndarray,
    u_ins: np.ndarray,
    u_front: np.ndarray,
    u_up: np.ndarray,
    cur_s_mm: float,
    cur_f_mm: float,
    cur_u_mm: float,
    tgt_s_mm: float,
    tgt_f_mm: float,
    tgt_u_mm: float,
    qR_cmd: np.ndarray,
    step_mm: float = 0.8,
    vel: float = 0.055,
    settle_s: float = 0.10,
) -> Tuple[float, float, float, np.ndarray]:
    ds = tgt_s_mm - cur_s_mm
    df = tgt_f_mm - cur_f_mm
    du = tgt_u_mm - cur_u_mm
    dist = math.sqrt(ds * ds + df * df + du * du)
    if dist < 1e-6:
        return cur_s_mm, cur_f_mm, cur_u_mm, qR_cmd
    # Subdivide conservatively so the 0.23m EE step check (< 1.50 mm) never trips even with IK rounding
    n = max(1, int(math.ceil(dist / min(step_mm, 0.8))))
    qR = qR_cmd.copy()
    for i in range(1, n + 1):
        t = i / float(n)
        s = cur_s_mm + t * ds
        f = cur_f_mm + t * df
        u = cur_u_mm + t * du
        p_t = pR_p0 + (s * u_ins + f * u_front + u * u_up) / 1000.0
        qR_nxt = ik_right_ee(p_t, RR_fixed, qR, offR)
        # If 0.23m EE displacement exceeds 1.30 mm, interpolate in joint space with tiny sub-steps
        p_prev_ee, _, _ = gk.forward_kinematics("right", qR, EE_MATING_OFFSET)
        p_nxt_ee, _, _ = gk.forward_kinematics("right", qR_nxt, EE_MATING_OFFSET)
        ee_mm = float(np.linalg.norm(p_nxt_ee - p_prev_ee)) * 1000.0
        if ee_mm > 1.30:
            k_sub = int(math.ceil(ee_mm / 1.15))
            for j in range(1, k_sub + 1):
                q_sub = qR + (j / float(k_sub)) * (qR_nxt - qR)
                br.safe_servo_step(
                    np.concatenate([qL_fixed, q_sub]),
                    w0,
                    hand_12=None,
                    max_arm_vel=vel,
                    allow_close_hands=True,
                    max_cart_step_m=0.0015,
                )
                time.sleep(settle_s / k_sub)
        else:
            br.safe_servo_step(
                np.concatenate([qL_fixed, qR_nxt]),
                w0,
                hand_12=None,
                max_arm_vel=vel,
                allow_close_hands=True,
                max_cart_step_m=0.0015,
            )
            time.sleep(settle_s)
        qR = qR_nxt
    return tgt_s_mm, tgt_f_mm, tgt_u_mm, qR


def tare(br: SafeRobotBridge, obs: DualForceObserver, n_samples: int = 5) -> Tuple[float, float, float]:
    qs, taus, frc_list, ang_list = [], [], [], []
    for _ in range(n_samples):
        st = br.state()
        qs.append(st["arm_q"])
        taus.append(st["arm_tau"])
        frc_list.append(st["hand_frc_raw"])
        ang_list.append(st["hand_ang_raw"])
        time.sleep(0.05)
    med_frc = {
        "left": np.median([x["left"] for x in frc_list], axis=0).tolist(),
        "right": np.median([x["right"] for x in frc_list], axis=0).tolist(),
    }
    med_ang = {
        "left": np.median([x["left"] for x in ang_list], axis=0).tolist(),
        "right": np.median([x["right"] for x in ang_list], axis=0).tolist(),
    }
    obs.reset()
    obs.calibrate_baseline(qs, taus, med_ang, med_frc)
    return float(med_frc["left"][2]), float(med_frc["right"][3]), float(med_frc["right"][4])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state-json", type=str, default=str(OUT_DIR / "standoff4_state.json"))
    parser.add_argument("--bias-front-up", type=str, default="0,0", help="Initial (bf, bu) mm bias for spiral search")
    parser.add_argument("--gap-est-mm", type=float, default=None, help="Override gap_est_mm")
    parser.add_argument("--probe-only", action="store_true", help="Stop right after Substep 2A face contact to inspect face_* views")
    args = parser.parse_args()

    meta = json.loads(Path(args.state_json).read_text(encoding="utf-8"))
    u_ins = np.asarray(meta["u_ins"], dtype=float)
    u_ins /= float(np.linalg.norm(u_ins))
    u_front = np.asarray(meta["u_front"], dtype=float)
    u_front /= float(np.linalg.norm(u_front))
    u_up = np.asarray(meta["u_up"], dtype=float)
    u_up /= float(np.linalg.norm(u_up))
    bf_mm, bu_mm = [float(x) for x in args.bias_front_up.split(",")]

    gap_est_mm = args.gap_est_mm
    if gap_est_mm is None:
        g = meta.get("gap_est_mm")
        gap_est_mm = float(g) if (g is not None and 10.0 <= float(g) <= 60.0) else 35.0
    max_probe_mm = min(58.0, gap_est_mm + 15.0)
    print(f"[CFG] gap_est={gap_est_mm:.1f}mm max_probe={max_probe_mm:.1f}mm bias=({bf_mm:+.1f},{bu_mm:+.1f})mm")
    print(f"[CFG] u_ins={np.round(u_ins,4)} u_front={np.round(u_front,4)} u_up={np.round(u_up,4)}")

    offR = gk.wrist_to_pinch("right")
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
        base_l_mid, base_r_idx, base_r_thb = tare(br, obs, n_samples=6)
        print(f"[TARE] L_mid0={base_l_mid:.0f}g R_idx0={base_r_idx:.0f}g R_thb0={base_r_thb:.0f}g")

        cur_s, cur_f, cur_u = 0.0, 0.0, 0.0
        s_face: Optional[float] = None
        face_reason = ""
        face_metrics: Dict = {}
        hard_abort = False

        # ------------------------------------------------------------------
        # Substep 2A: Confirmed Flat-Face Bezel Contact (s_face discovery)
        # ------------------------------------------------------------------
        print(f"\n[2A] Probing along u_ins in 1.2 mm steps up to {max_probe_mm:.1f} mm ...")
        step_sz = 1.2
        while cur_s + 1e-6 < max_probe_mm:
            nxt_s = min(max_probe_mm, cur_s + step_sz)
            cur_s, cur_f, cur_u, qR_cmd = step_to_coords(
                br, qL_fixed, w0, pR_p0, RR_fixed, offR, u_ins, u_front, u_up,
                cur_s, cur_f, cur_u, nxt_s, 0.0, 0.0, qR_cmd,
                step_mm=0.8, vel=0.055, settle_s=0.14,
            )
            st = br.state()
            pR_cmd_ee, _, _ = gk.forward_kinematics("right", qR_cmd, EE_MATING_OFFSET)
            m = measure_obs(obs, st, time.time() - t_start, base_l_mid, base_r_idx, base_r_thb, pR_cmd_ee, u_ins)
            print(
                f"  s={cur_s:4.1f}mm | Ridx={m['r_idx']:.0f}({m['dR_idx']:+.0f}) "
                f"Rthb={m['r_thb']:.0f}({m['dR_thb']:+.0f}) Lmid={m['l_mid']:.0f}({m['dL_mid']:+.0f}) "
                f"f={m['f_axial']:+.1f}N(p={m['f_proj']:+.1f},o={m['f_obs']:+.1f}) lag={m['lag_mm']:.1f}mm st={m['obs_state']}"
            )
            # Hard safety abort (use tactile + high torque ceiling so free-air gravity torque doesn't false-trip)
            tactile_hit = (m["dR_idx"] >= 60.0 or m["dR_thb"] >= 60.0 or abs(m["dL_mid"]) >= 80.0)
            if (
                m["r_idx"] > 2400
                or m["f_axial"] > (14.0 if tactile_hit else 22.0)
                or abs(m["dL_mid"]) > 350
                or m["r_idx"] < 450
                or m["l_idx"] < 350
            ):
                print(f"[ABORT] Hard safety guard triggered at s={cur_s:.1f}mm: {m}")
                hard_abort = True
                cur_s, cur_f, cur_u, qR_cmd = step_to_coords(
                    br, qL_fixed, w0, pR_p0, RR_fixed, offR, u_ins, u_front, u_up,
                    cur_s, cur_f, cur_u, max(0.0, cur_s - 3.0), cur_f, cur_u, qR_cmd,
                    step_mm=0.8, vel=0.055, settle_s=0.10,
                )
                save_all_views(br, "abort", {"reason": "hard_safety_2a", "s_mm": cur_s, "metrics": m})
                br.safe_arm_hold()
                return 3

            # Contact trigger: require tactile change OR large torque+lag (free-air arm PD builds ~6-8 N at 2-3 mm lag!)
            reasons = []
            if m["dR_idx"] >= 60.0:
                reasons.append(f"dR_idx={m['dR_idx']:+.0f}")
            if m["dR_thb"] >= 60.0:
                reasons.append(f"dR_thb={m['dR_thb']:+.0f}")
            if abs(m["dL_mid"]) >= 80.0:
                reasons.append(f"dL_mid={m['dL_mid']:+.0f}")
            if m["f_axial"] >= 11.5 and m["lag_mm"] >= 5.5:
                reasons.append(f"f={m['f_axial']:+.1f}N&lag={m['lag_mm']:.1f}mm")
            if m["lag_mm"] >= 7.0:
                reasons.append(f"lag={m['lag_mm']:.1f}mm")

            if reasons:
                s_face = cur_s
                face_reason = ", ".join(reasons)
                face_metrics = m
                print(f"[2A CONTACT] s_face={s_face:.1f}mm ({face_reason})")
                break

        if s_face is None:
            print(f"[2A ANTI-SKIM] No contact within {max_probe_mm:.1f}mm! Retracting to s=0 and saving skim_* views.")
            cur_s, cur_f, cur_u, qR_cmd = step_to_coords(
                br, qL_fixed, w0, pR_p0, RR_fixed, offR, u_ins, u_front, u_up,
                cur_s, cur_f, cur_u, 0.0, 0.0, 0.0, qR_cmd,
                step_mm=1.2, vel=0.06, settle_s=0.08,
            )
            save_all_views(br, "skim", {"reason": "no_contact_2a", "max_probe_mm": max_probe_mm})
            br.safe_arm_hold()
            return 2

        # Save zero-parallax face-contact photos!
        save_all_views(br, "face", {"s_face_mm": s_face, "face_reason": face_reason, "metrics": face_metrics})

        if args.probe_only:
            print("[PROBE-ONLY] Holding at face contact for visual inspection.")
            br.safe_arm_hold()
            return 0

        # Direct-entry check
        if s_face >= gap_est_mm + 8.0 and 200.0 <= face_metrics.get("dR_idx", 0.0) <= 800.0:
            print("[2A] Possible lucky direct entry detected (deep + smooth friction); saving seated_check views & holding.")
            save_all_views(br, "seated", {"mode": "possible_direct_entry", "s_face_mm": s_face, "s_seated_mm": s_face, "stroke_mm": s_face - gap_est_mm, "metrics": face_metrics})
            br.safe_arm_hold()
            return 0

        # ------------------------------------------------------------------
        # Substep 2B: Retract 3.5 mm and run 13-point 2.5 mm spiral search
        # ------------------------------------------------------------------
        s_ret = max(0.0, s_face - 3.5)
        print(f"\n[2B] Retracting to s_ret={s_ret:.1f}mm and running 13-point 2.5 mm spiral search (bias=({bf_mm:+.1f},{bu_mm:+.1f})mm) ...")
        cur_s, cur_f, cur_u, qR_cmd = step_to_coords(
            br, qL_fixed, w0, pR_p0, RR_fixed, offR, u_ins, u_front, u_up,
            cur_s, cur_f, cur_u, s_ret, 0.0, 0.0, qR_cmd,
            step_mm=1.2, vel=0.055, settle_s=0.10,
        )

        search_log = []
        seated = False
        s_seated = s_ret
        seat_reason = ""
        seat_metrics: Dict = {}
        winning_offset = None

        for idx, (df_off, du_off) in enumerate(SPIRAL_OFFSETS_MM):
            tf = bf_mm + df_off
            tu = bu_mm + du_off
            print(f"\n[SPIRAL {idx+1}/{len(SPIRAL_OFFSETS_MM)}] offset (front,up)=({tf:+.1f},{tu:+.1f})mm at s_ret={s_ret:.1f}mm")
            cur_s, cur_f, cur_u, qR_cmd = step_to_coords(
                br, qL_fixed, w0, pR_p0, RR_fixed, offR, u_ins, u_front, u_up,
                cur_s, cur_f, cur_u, s_ret, tf, tu, qR_cmd,
                step_mm=1.2, vel=0.05, settle_s=0.10,
            )
            time.sleep(0.15)
            blm, bri, brt = tare(br, obs, n_samples=4)

            hit_bezel = False
            in_slot = False
            max_s = s_face + 14.0
            peak_dR_idx = 0.0
            while cur_s + 1e-6 < max_s:
                s_step = 1.0 if in_slot else 1.2
                s_vel = 0.04 if in_slot else 0.05
                nxt_s = min(max_s, cur_s + s_step)
                cur_s, cur_f, cur_u, qR_cmd = step_to_coords(
                    br, qL_fixed, w0, pR_p0, RR_fixed, offR, u_ins, u_front, u_up,
                    cur_s, cur_f, cur_u, nxt_s, tf, tu, qR_cmd,
                    step_mm=s_step, vel=s_vel, settle_s=0.12,
                )
                st = br.state()
                pR_cmd_ee, _, _ = gk.forward_kinematics("right", qR_cmd, EE_MATING_OFFSET)
                m = measure_obs(obs, st, time.time() - t_start, blm, bri, brt, pR_cmd_ee, u_ins)
                peak_dR_idx = max(peak_dR_idx, m["dR_idx"])
                print(
                    f"    s={cur_s:4.1f} (Δ={cur_s-s_face:+4.1f}) | Ridx={m['r_idx']:.0f}({m['dR_idx']:+.0f}) "
                    f"Lmid={m['l_mid']:.0f}({m['dL_mid']:+.0f}) f={m['f_axial']:+.1f}N lag={m['lag_mm']:.1f}mm"
                )
                # Hard safety guard
                tactile_hit = (m["dR_idx"] >= 60.0 or m["dR_thb"] >= 60.0 or abs(m["dL_mid"]) >= 80.0)
                if (
                    m["r_idx"] > 2400
                    or m["f_axial"] > (14.0 if tactile_hit else 22.0)
                    or abs(m["dL_mid"]) > 350
                    or m["r_idx"] < 450
                    or m["l_idx"] < 350
                ):
                    print(f"    [ABORT] Hard safety guard at s={cur_s:.1f}mm: {m}")
                    cur_s, cur_f, cur_u, qR_cmd = step_to_coords(
                        br, qL_fixed, w0, pR_p0, RR_fixed, offR, u_ins, u_front, u_up,
                        cur_s, cur_f, cur_u, s_ret, tf, tu, qR_cmd,
                        step_mm=0.8, vel=0.055, settle_s=0.08,
                    )
                    save_all_views(br, "abort", {"reason": "hard_safety_2b", "offset": [tf, tu], "s_mm": cur_s, "metrics": m})
                    br.safe_arm_hold()
                    return 3

                rel_s = cur_s - s_face
                blocked = (
                    m["dR_idx"] >= 65.0
                    or m["dR_thb"] >= 65.0
                    or abs(m["dL_mid"]) >= 90.0
                    or (m["f_axial"] >= 11.5 and m["lag_mm"] >= 5.5)
                    or m["lag_mm"] >= 7.0
                )

                if not in_slot:
                    if rel_s <= 3.5 and blocked:
                        print(f"    -> BEZEL HIT at Δ={rel_s:+.1f}mm; retracting to s_ret.")
                        hit_bezel = True
                        search_log.append({"idx": idx, "offset_mm": [tf, tu], "outcome": "bezel", "rel_s_mm": rel_s, "metrics": m})
                        break
                    if rel_s > 4.5:
                        print(f"    -> SLOT ENTRY DETECTED at Δ={rel_s:+.1f}mm! Switching to 1.0 mm seating steps.")
                        in_slot = True
                else:
                    # Check full seating!
                    if rel_s >= 10.0 and (m["f_axial"] >= 6.0 or m["dR_idx"] >= 280.0 or rel_s >= 13.0):
                        seated = True
                        s_seated = cur_s
                        seat_reason = f"rel_s={rel_s:+.1f}mm, f={m['f_axial']:+.1f}N, dR_idx={m['dR_idx']:+.0f}g"
                        seat_metrics = m
                        winning_offset = [tf, tu]
                        search_log.append({"idx": idx, "offset_mm": [tf, tu], "outcome": "seated", "rel_s_mm": rel_s, "metrics": m})
                        print(f"    *** SEATED! {seat_reason} ***")
                        break
                    if rel_s < 10.0 and (m["f_axial"] >= 9.0 or m["dR_idx"] >= 450.0 or m["lag_mm"] >= 7.5):
                        print(f"    -> EARLY JAM inside entry at Δ={rel_s:+.1f}mm; retracting.")
                        search_log.append({"idx": idx, "offset_mm": [tf, tu], "outcome": "early_jam", "rel_s_mm": rel_s, "metrics": m})
                        break

            if seated:
                break

            # Smooth retract back to s_ret for next spiral point
            cur_s, cur_f, cur_u, qR_cmd = step_to_coords(
                br, qL_fixed, w0, pR_p0, RR_fixed, offR, u_ins, u_front, u_up,
                cur_s, cur_f, cur_u, s_ret, tf, tu, qR_cmd,
                step_mm=1.2, vel=0.055, settle_s=0.08,
            )

        if not seated:
            print("[2B] Spiral search exhausted without slot entry. Retracting to s_ret and holding.")
            save_all_views(br, "spiral_exhausted", {"s_face_mm": s_face, "search_log": search_log})
            br.safe_arm_hold()
            return 4

        # Seat & lock: ZERO axial pullback, only tiny lateral relax!
        lock_res = seat_and_lock(br, lateral_relax_m=0.0015)
        print(f"[LOCK] seat_and_lock: {lock_res}")
        br.safe_arm_hold()
        time.sleep(0.3)

        save_all_views(
            br,
            "seated",
            {
                "mode": "spiral_seated",
                "s_face_mm": s_face,
                "s_seated_mm": s_seated,
                "stroke_mm": s_seated - s_face,
                "winning_offset_mm": winning_offset,
                "seat_reason": seat_reason,
                "seat_metrics": seat_metrics,
                "search_log": search_log,
            },
        )
        print(f"[DONE] Saved seated_* views + seated_state.json | stroke={s_seated-s_face:.1f}mm | offset={winning_offset}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
