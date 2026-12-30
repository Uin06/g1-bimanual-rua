"""Recovery Step 1B: Translate L(+0,+25,+30)mm and R(+0,-20,0)mm keeping coaxial RL/RR fixed,
measure 3D coaxiality & right_wrist roll, apply bounded roll trim only if purple slot is visible,
save standoff2_* views + JSON, and lock via /arm/hold.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(r"d:\Antigravity")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from g1_rua.live_coaxial_align import (
    OUT_DIR,
    get_fresh_wrist,
    measure_coaxiality_3d,
    measure_rw_roll,
    rotvec_to_mat,
    save_views,
    solve_pinch_ik,
    wait_for_wrists,
)
from g1_rua.paths import ensure_auto_grasp_on_path
from g1_rua.safety_bridge import SafeRobotBridge

ensure_auto_grasp_on_path()

import g1_kinematics as gk  # noqa: E402

FALLBACK_U_INS = np.array([-0.0838439557425684, 0.9925981283755082, 0.08785867419257168], dtype=float)
FALLBACK_U_INS /= np.linalg.norm(FALLBACK_U_INS)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dL-mm", type=str, default="0,25,30", help="Left pinch translation dx,dy,dz mm")
    parser.add_argument("--dR-mm", type=str, default="0,-20,0", help="Right pinch translation dx,dy,dz mm")
    parser.add_argument("--prefix", type=str, default="standoff2", help="Output file prefix")
    parser.add_argument("--skip-roll", action="store_true", help="Skip wrist roll trimming")
    args = parser.parse_args()

    dL_m = np.array([float(x) for x in args.dL_mm.split(",")], dtype=float) / 1000.0
    dR_m = np.array([float(x) for x in args.dR_mm.split(",")], dtype=float) / 1000.0

    offL = gk.wrist_to_pinch("left")
    offR = gk.wrist_to_pinch("right")
    T_to = gk.torso_from_d435_optical()
    R_to = gk.rpy_to_rot(0.0, np.radians(11.0), 0.0) @ T_to[:3, :3]

    with SafeRobotBridge(host="192.168.123.164", port=18556, enable_wrist_cameras=True) as br:
        st = br.state()
        assert st.get("motion_enabled") is True, f"motion_enabled is {st.get('motion_enabled')}"
        assert st.get("lowstate_valid") is True, f"lowstate_valid is {st.get('lowstate_valid')}"
        l_frc = st["hand_frc_raw"]["left"]
        r_frc = st["hand_frc_raw"]["right"]
        print(f"[PRE] L_frc={l_frc} R_frc={r_frc}")
        assert r_frc[3] >= 700, f"Right index grip too low: {r_frc[3]}"
        assert l_frc[3] >= 500, f"Left index grip too low: {l_frc[3]}"

        lw0, rw0 = wait_for_wrists(br, timeout_s=5.0)
        print(f"[PRE] Wrist cams: left={'OK' if lw0 is not None else 'NONE'}, right={'OK' if rw0 is not None else 'NONE'}")

        q0 = np.asarray(st["arm_q"], dtype=float)
        pL0, RL0 = gk.forward_kinematics("left", q0[:7])[:2]
        pR0, RR0 = gk.forward_kinematics("right", q0[7:])[:2]
        pL_p0 = pL0 + RL0 @ offL
        pR_p0 = pR0 + RR0 @ offR

        pL_t = pL_p0 + dL_m
        pR_t = pR_p0 + dR_m
        qL_t, eLp, eLr, mL = solve_pinch_ik("left", pL_t, RL0, q0[:7], offL)
        qR_t, eRp, eRr, mR = solve_pinch_ik("right", pR_t, RR0, q0[7:], offR)
        print(f"[MOVE] dL={dL_m*1000}mm dR={dR_m*1000}mm | L_err=({eLp:.2f}mm,{eLr:.2f}d,m={mL:.3f}) R_err=({eRp:.2f}mm,{eRr:.2f}d,m={mR:.3f})")
        assert eLp < 2.0 and eRp < 2.0 and eLr < 1.5 and eRr < 1.5, "IK accuracy failed"
        assert mL > 0.05 and mR > 0.05, f"Joint margin too low: mL={mL:.3f}, mR={mR:.3f}"

        q14_t = np.concatenate([qL_t, qR_t])
        seg = br.checker.check_segment_14(q0, q14_t, check_self_collision=True)
        print(f"[MOVE] segment check: {seg}")
        assert seg.ok, f"Segment unsafe: {seg}"
        br.safe_arm_move(q14_t, speed=0.14)
        time.sleep(0.6)

        coax = measure_coaxiality_3d(br, R_to, seed=7)
        if coax.get("ok"):
            print(
                f"[COAX] ang={coax['ang_coax_deg']:.2f}d inliers={coax['inliers']} "
                f"thick={coax['thick_std_mm']:.2f}mm gap~{coax['gap_est_mm']:.1f}mm "
                f"u_ins={np.round(coax['u_ins_torso'], 3)} v_usb={np.round(coax['v_usb_torso'], 3)} "
                f"2d_usb={coax['ang2d_usb_deg']:+.1f}d 2d_chg={coax['ang2d_chg_deg']:+.1f}d"
            )
        else:
            print(f"[COAX] FAILED: {coax.get('error')}")

        if (
            coax.get("ok")
            and coax["inliers"] >= 1800
            and coax["thick_std_mm"] < 2.2
            and coax["ang_coax_deg"] < 5.0
        ):
            u_ins = coax["u_ins_torso"] / float(np.linalg.norm(coax["u_ins_torso"]))
            u_ins_src = "live_coax"
        else:
            u_ins = FALLBACK_U_INS.copy()
            u_ins_src = "fallback_coax_it3"
        print(f"[AXIS] src={u_ins_src} u_ins={np.round(u_ins, 4)}")

        # Roll trim only if dark/purple slot is clearly detected in right_wrist
        roll_sign = 1.0
        prev_abs_roll = None
        last_rw = None
        if not args.skip_roll:
            for r_it in range(3):
                rw_img = get_fresh_wrist(br, "right_wrist", 0.30)
                if rw_img is None:
                    print(f"[ROLL it={r_it}] no right_wrist frame")
                    break
                rinfo = measure_rw_roll(rw_img)
                last_rw = rinfo
                if not rinfo["ok"]:
                    print(f"[ROLL it={r_it}] FAILED: {rinfo['error']} (face_area={rinfo.get('face_area')})")
                    break
                rerr = rinfo["roll_err_deg"]
                print(
                    f"[ROLL it={r_it}] slot={rinfo['slot_ang_deg']:+.1f}d plug={rinfo['plug_ang_deg']}d "
                    f"err={rerr} pfrac={rinfo['purple_frac']:.2f} aspect={rinfo['slot_aspect']:.2f} "
                    f"slot_px=({rinfo['slot_center_px'][0]:.0f},{rinfo['slot_center_px'][1]:.0f})"
                )
                if rerr is None or abs(rerr) <= 3.5 or r_it == 2:
                    break
                if prev_abs_roll is not None and abs(rerr) > prev_abs_roll + 0.5:
                    roll_sign = -roll_sign
                    print(f"  -> roll error grew ({prev_abs_roll:.1f} -> {abs(rerr):.1f}), reversing sign")
                prev_abs_roll = abs(rerr)
                d_roll = float(np.clip(0.80 * rerr, -12.0, 12.0)) * roll_sign
                st_c = br.state()
                q_c = np.asarray(st_c["arm_q"], dtype=float)
                pR_c, RR_c = gk.forward_kinematics("right", q_c[7:])[:2]
                pR_pc = pR_c + RR_c @ offR
                RR_n = rotvec_to_mat(np.radians(d_roll) * u_ins) @ RR_c
                qR_n, eRp, eRr, mR_n = solve_pinch_ik("right", pR_pc, RR_n, q_c[7:], offR)
                q14_n = np.concatenate([q_c[:7], qR_n])
                seg_r = br.checker.check_segment_14(q_c, q14_n, check_self_collision=True)
                if eRp < 2.0 and eRr < 1.5 and mR_n >= 0.05 and seg_r.ok:
                    print(f"  -> apply roll {d_roll:+.1f}d around u_ins (mR={mR_n:.3f})")
                    br.safe_arm_move(q14_n, speed=0.10)
                    time.sleep(0.5)
                else:
                    print(f"  -> roll step skipped: err=({eRp:.1f}mm,{eRr:.1f}d) mR={mR_n:.3f} seg={seg_r}")
                    break

        rw_final = get_fresh_wrist(br, "right_wrist", 0.20)
        final_rw = measure_rw_roll(rw_final) if rw_final is not None else {"ok": False, "error": "no_frame"}
        final_coax = measure_coaxiality_3d(br, R_to, seed=19)
        save_views(br, args.prefix, coax=final_coax if final_coax.get("ok") else None, rw_info=final_rw)

        u_up = np.array([0.0, 0.0, 1.0]) - float(np.dot([0.0, 0.0, 1.0], u_ins)) * u_ins
        u_up /= float(np.linalg.norm(u_up))
        u_front = np.cross(u_up, u_ins)
        u_front /= float(np.linalg.norm(u_front))

        st_f = br.state()
        q_f = np.asarray(st_f["arm_q"], dtype=float)
        pL_f, RL_f = gk.forward_kinematics("left", q_f[:7])[:2]
        pR_f, RR_f = gk.forward_kinematics("right", q_f[7:])[:2]
        pL_pf = pL_f + RL_f @ offL
        pR_pf = pR_f + RR_f @ offR
        rel_f = pR_pf - pL_pf
        state_out = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "q14": q_f.tolist(),
            "waist_q": list(st_f.get("waist_q", [0.0, 0.0, 0.0])),
            "pL_pinch_m": pL_pf.tolist(),
            "pR_pinch_m": pR_pf.tolist(),
            "rel_pinch_mm": (rel_f * 1000.0).tolist(),
            "d_pinch_mm": float(np.linalg.norm(rel_f) * 1000.0),
            "u_ins": u_ins.tolist(),
            "u_ins_src": u_ins_src,
            "u_front": u_front.tolist(),
            "u_up": u_up.tolist(),
            "ang_coax_deg": final_coax.get("ang_coax_deg") if final_coax.get("ok") else None,
            "gap_est_mm": final_coax.get("gap_est_mm") if final_coax.get("ok") else None,
            "blue_to_face_mm": final_coax.get("blue_to_face_mm") if final_coax.get("ok") else None,
            "rw_roll": final_rw,
            "hand_frc_raw": st_f["hand_frc_raw"],
            "hand_ang_raw": st_f["hand_ang_raw"],
        }
        (OUT_DIR / f"{args.prefix}_state.json").write_text(json.dumps(state_out, indent=2), encoding="utf-8")
        print(
            f"[DONE] rel_pinch={np.round(rel_f*1000,1)}mm d_pinch={state_out['d_pinch_mm']:.1f}mm "
            f"| coax={state_out['ang_coax_deg']} gap~{state_out['gap_est_mm']} "
            f"| rw={final_rw.get('ok')} err={final_rw.get('roll_err_deg')} "
            f"| L_frc={st_f['hand_frc_raw']['left']} R_frc={st_f['hand_frc_raw']['right']}"
        )
        br.safe_arm_hold()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
