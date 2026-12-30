"""System-1 high-rate (10-18 Hz) bimanual manipulation primitives for USB-A insertion.

All primitives operate through SafeRobotBridge and DiffIKCBFController:
  1. probe_image_jacobian: two safe 3 mm probes (+X, +Z) to calibrate local 2x2 J_img.
  2. coarse_approach: bring plug tip to ~2 cm front standoff using head D435i.
  3. wrist_ibvs_align: damped 2D eye-in-hand servoing + bounded left-arm orientation trim.
  4. compliant_insert: micro-step axial push with slip abort, jam retract + spiral retry,
     and fused force+visual seating detection.
  5. seat_and_lock: read live arm_q, relax only lateral binding (zero axial pullback!), hold.
"""

from dataclasses import dataclass, field
import math
import time
from typing import Callable, List, Optional, Tuple

import numpy as np

from .force_observer import DualForceObserver, EE_MATING_OFFSET
from .paths import ensure_auto_grasp_on_path
from .safety_bridge import INSERT_MAX_ARM_VEL, SafeRobotBridge
from .vision_align import HeadD435Aligner, RightWristTracker

ensure_auto_grasp_on_path()

from diff_ik_cbf import DiffIKCBFController  # noqa: E402
from g1_kinematics import forward_kinematics, joint_limits, rot_to_rotvec, solve_ik  # noqa: E402


SPIRAL_OFFSETS_XZ_M: List[Tuple[float, float]] = [
    (0.0, 0.0020),
    (0.0, -0.0020),
    (0.0020, 0.0),
    (-0.0020, 0.0),
    (0.0020, 0.0020),
    (-0.0020, -0.0020),
]


@dataclass
class SkillResult:
    ok: bool
    status: str
    steps: int = 0
    retries: int = 0
    message: str = ""
    data: dict = field(default_factory=dict)


def _step_arm_delta(
    side: str,
    q7_cur: np.ndarray,
    delta_pos_torso: np.ndarray,
    delta_rotvec_torso: Optional[np.ndarray] = None,
    max_step_m: float = 0.0015,
    max_dq_rad: float = 0.04,
) -> np.ndarray:
    """Compute a small, damped single-arm IK increment in torso_link frame."""
    dp = np.asarray(delta_pos_torso, dtype=float)
    dn = float(np.linalg.norm(dp))
    if dn > max_step_m and dn > 1e-9:
        dp = dp * (max_step_m / dn)

    p_cur, R_cur, J = forward_kinematics(side, q7_cur, EE_MATING_OFFSET)
    if delta_rotvec_torso is None:
        Jw = J[:3, :]
        e = dp
    else:
        dr = np.asarray(delta_rotvec_torso, dtype=float)
        Jw = np.vstack([J[:3, :], 0.35 * J[3:, :]])
        e = np.concatenate([dp, 0.35 * dr])

    damping = 0.06
    A = Jw @ Jw.T + (damping * damping) * np.eye(Jw.shape[0])
    dq = Jw.T @ np.linalg.solve(A, e)
    m = float(np.max(np.abs(dq)))
    if m > max_dq_rad and m > 1e-9:
        dq *= max_dq_rad / m
    lo, hi = joint_limits(side)
    return np.clip(q7_cur + dq, lo, hi)


def probe_image_jacobian(
    bridge: SafeRobotBridge,
    tracker: RightWristTracker,
    probe_step_m: float = 0.003,
    settle_s: float = 0.15,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Tuple[Optional[np.ndarray], SkillResult]:
    """Perform two tiny (+X, +Z) torso-frame probes to calibrate local 2x2 J_img."""
    def _measure_err() -> Optional[np.ndarray]:
        img = bridge.latest_wrist_bgr("right_wrist")
        if img is None:
            return None
        obs = tracker.detect(img)
        if not obs.ok or obs.du_px is None or obs.dv_px is None:
            return None
        return np.array([obs.du_px, obs.dv_px], dtype=float)

    e0 = _measure_err()
    if e0 is None:
        return None, SkillResult(False, "NO_VISUAL_TARGET", message="Right-wrist target not visible before probe")

    st0 = bridge.state()
    q0 = np.asarray(st0["arm_q"], dtype=float)
    w0 = np.asarray(st0.get("waist_q", [0.0, 0.0, 0.0]), dtype=float)

    cols = []
    # Two small sub-steps of 1.5 mm each keep Cartesian steps strictly bounded
    p0_fk, _, _ = forward_kinematics("right", q0[7:], EE_MATING_OFFSET)
    for axis_idx in (0, 2):  # +X, +Z in torso frame
        dir_vec = np.zeros(3, dtype=float)
        dir_vec[axis_idx] = 1.0
        q_p = q0.copy()
        n_sub = max(1, int(math.ceil(probe_step_m / 0.0015)))
        sub_m = probe_step_m / n_sub
        for _ in range(n_sub):
            q_p[7:] = _step_arm_delta("right", q_p[7:], dir_vec * sub_m, max_step_m=0.0015)
            bridge.safe_servo_step(q_p, w0, hand_12=None, max_arm_vel=INSERT_MAX_ARM_VEL, allow_close_hands=True)
            sleep_fn(settle_s * 0.5)
        st_p = bridge.state()
        q_p_act = np.asarray(st_p["arm_q"], dtype=float)
        p_p_fk, _, _ = forward_kinematics("right", q_p_act[7:], EE_MATING_OFFSET)
        dp_actual = float(p_p_fk[axis_idx] - p0_fk[axis_idx])
        if abs(dp_actual) < 5e-4:
            dp_actual = float(probe_step_m)
        e_p = _measure_err()
        # Return gently to q0
        q_b = q_p.copy()
        for k in range(1, n_sub + 1):
            t = k / float(n_sub)
            q_b = (1.0 - t) * q_p + t * q0
            bridge.safe_servo_step(q_b, w0, hand_12=None, max_arm_vel=INSERT_MAX_ARM_VEL, allow_close_hands=True)
            sleep_fn(settle_s * 0.5)

        if e_p is None:
            bridge.safe_arm_hold()
            return None, SkillResult(False, "PROBE_LOST_TARGET", message=f"Lost visual target during axis {axis_idx} probe")
        de = e_p - e0
        if float(np.linalg.norm(de)) < 2.0:
            bridge.safe_arm_hold()
            return None, SkillResult(
                False,
                "PROBE_LOW_RESPONSE",
                message=f"Pixel response too small on axis {axis_idx}: {np.linalg.norm(de):.2f} px",
            )
        cols.append(de / dp_actual)

    J_img = np.column_stack(cols)
    cond = float(np.linalg.cond(J_img))
    if not np.isfinite(cond) or cond >= 30.0:
        bridge.safe_arm_hold()
        return None, SkillResult(
            False,
            "PROBE_ILL_CONDITIONED",
            message=f"Image Jacobian ill-conditioned (cond={cond:.1f} >= 30)",
            data={"J_img": J_img.tolist(), "cond": cond},
        )
    J_inv = np.linalg.inv(J_img)
    return J_inv, SkillResult(
        True,
        "OK",
        steps=2,
        message=f"Calibrated J_img (cond={cond:.2f})",
        data={"J_img": J_img.tolist(), "cond": cond},
    )


def coarse_approach(
    bridge: SafeRobotBridge,
    head_aligner: HeadD435Aligner,
    standoff_m: float = 0.020,
    max_steps: int = 35,
    dt_s: float = 0.08,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> SkillResult:
    """Coarsely bring right plug tip in front of left charger using head D435i."""
    st0 = bridge.state()
    q_cur = np.asarray(st0["arm_q"], dtype=float)
    w_cur = np.asarray(st0.get("waist_q", [0.0, 0.0, 0.0]), dtype=float)

    for step in range(max_steps):
        rgb, depth_m, intr, _meta = bridge.rgbd()
        obs = head_aligner.detect(rgb, depth_m=depth_m, intr=intr)
        if not obs.ok:
            bridge.safe_arm_hold()
            return SkillResult(False, "HEAD_TARGET_LOST", steps=step, message="Head D435i lost charger or blue USB")
        if obs.top_crop_risk:
            print(f"[coarse_approach] WARNING: {';'.join(obs.notes)} (continuing)")

        pL, _, _ = forward_kinematics("left", q_cur[:7], EE_MATING_OFFSET)
        pR, _, _ = forward_kinematics("right", q_cur[7:], EE_MATING_OFFSET)
        diff = pL - pR
        dist = float(np.linalg.norm(diff))
        # Use measured 3D vector if available, else pixel-guided height/lateral trim + axial standoff
        if obs.rel_torso_m is not None:
            rel = np.asarray(obs.rel_torso_m, dtype=float)
            err_xz = np.array([rel[0], 0.0, rel[2]], dtype=float)
            dist_y = abs(float(rel[1]))
            if dist_y <= standoff_m + 0.008 and float(np.linalg.norm(err_xz)) <= 0.010:
                bridge.safe_arm_hold()
                return SkillResult(True, "STANDOFF_REACHED", steps=step, message=f"Standoff reached (dY={dist_y*1000:.1f}mm)")
            move = np.array([rel[0] * 0.4, np.sign(rel[1]) * max(0.0, dist_y - standoff_m) * 0.35, rel[2] * 0.4])
        else:
            if abs(obs.dv_px or 0.0) <= 12.0 and dist <= standoff_m + 0.095:
                bridge.safe_arm_hold()
                return SkillResult(True, "STANDOFF_REACHED", steps=step, message="Pixel coarse standoff reached")
            move = diff / max(dist, 1e-6) * min(0.003, max(0.0, dist - 0.110))
            move[2] += -0.0002 * float(obs.dv_px or 0.0)

        q_next = q_cur.copy()
        q_next[7:] = _step_arm_delta("right", q_cur[7:], move, max_step_m=0.0035, max_dq_rad=0.04)
        bridge.safe_servo_step(q_next, w_cur, hand_12=None, max_arm_vel=0.15, allow_close_hands=True, max_cart_step_m=0.004)
        q_cur = q_next
        sleep_fn(dt_s)

    bridge.safe_arm_hold()
    return SkillResult(False, "MAX_STEPS", steps=max_steps, message="coarse_approach hit max_steps")


def wrist_ibvs_align(
    bridge: SafeRobotBridge,
    tracker: RightWristTracker,
    J_img_inv: np.ndarray,
    tol_px: float = 8.0,
    max_steps: int = 40,
    gain: float = 0.45,
    enable_left_coop: bool = True,
    max_left_trim_deg: float = 5.0,
    dt_s: float = 0.08,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> SkillResult:
    """Closed-loop 2D eye-in-hand IBVS alignment with optional left-arm orientation trim."""
    st = bridge.state()
    q_cur = np.asarray(st["arm_q"], dtype=float)
    w_cur = np.asarray(st.get("waist_q", [0.0, 0.0, 0.0]), dtype=float)
    left_trim_accum_rad = 0.0
    max_trim_rad = math.radians(max_left_trim_deg)
    prev_err = None
    worsen_count = 0

    for step in range(max_steps):
        img = bridge.latest_wrist_bgr("right_wrist")
        if img is None:
            bridge.safe_arm_hold()
            return SkillResult(False, "NO_WRIST_IMAGE", steps=step, message="Right-wrist image unavailable")
        obs = tracker.detect(img)
        if not obs.ok or obs.du_px is None or obs.dv_px is None:
            bridge.safe_arm_hold()
            return SkillResult(False, "LOST_TARGET", steps=step, message="Lost slot/plug during IBVS")
        if obs.bottom_crop_risk:
            print(f"[wrist_ibvs_align] WARNING: {';'.join(obs.notes)} (continuing)")

        err = np.array([obs.du_px, obs.dv_px], dtype=float)
        err_norm = float(np.linalg.norm(err))
        if err_norm <= tol_px:
            bridge.safe_arm_hold()
            return SkillResult(
                True,
                "ALIGNED",
                steps=step,
                message=f"IBVS converged (err={err_norm:.2f} px <= {tol_px:.1f} px)",
                data={"final_err_px": round(err_norm, 2), "slot_angle_deg": obs.slot_angle_deg},
            )

        if prev_err is not None and err_norm > prev_err + 8.0:
            worsen_count += 1
            if worsen_count >= 3:
                bridge.safe_arm_hold()
                return SkillResult(
                    False,
                    "DIVERGING",
                    steps=step,
                    message=f"IBVS error diverged ({prev_err:.1f} -> {err_norm:.1f} px); aborting",
                )
        else:
            worsen_count = 0
        prev_err = err_norm

        # Note: err = slot - plug, so moving plug toward slot takes -gain * J_inv @ err
        dxz = -gain * (J_img_inv @ err)
        dp_r = np.array([float(dxz[0]), 0.0, float(dxz[1])], dtype=float)
        q_next = q_cur.copy()
        q_next[7:] = _step_arm_delta("right", q_cur[7:], dp_r, max_step_m=0.0015, max_dq_rad=0.03)

        # Bounded left-arm cooperative orientation trim when slot face is tilted > 4 deg
        if enable_left_coop and abs(obs.slot_angle_deg) > 4.0 and abs(left_trim_accum_rad) < max_trim_rad:
            trim_step = math.radians(float(np.clip(-0.25 * obs.slot_angle_deg, -1.0, 1.0)))
            if abs(left_trim_accum_rad + trim_step) <= max_trim_rad:
                q_next[:7] = _step_arm_delta(
                    "left",
                    q_cur[:7],
                    np.zeros(3),
                    delta_rotvec_torso=np.array([trim_step, 0.0, 0.0]),
                    max_step_m=0.0015,
                    max_dq_rad=0.02,
                )
                left_trim_accum_rad += trim_step

        bridge.safe_servo_step(q_next, w_cur, hand_12=None, max_arm_vel=INSERT_MAX_ARM_VEL, allow_close_hands=True)
        q_cur = q_next
        sleep_fn(dt_s)

    bridge.safe_arm_hold()
    return SkillResult(False, "MAX_STEPS", steps=max_steps, message=f"IBVS did not converge (last_err={prev_err})")


def seat_and_lock(
    bridge: SafeRobotBridge,
    lateral_relax_m: float = 0.0015,
) -> SkillResult:
    """Lock seated USB-A without pulling back along the insertion axis!

    Reads live arm_q, removes only a tiny lateral binding component (zero axial pullback),
    and immediately calls safe_arm_hold().
    """
    st = bridge.state()
    q_act = np.asarray(st["arm_q"], dtype=float)
    w_act = np.asarray(st.get("waist_q", [0.0, 0.0, 0.0]), dtype=float)
    q_cmd = np.asarray(st.get("arm_cmd", q_act), dtype=float)

    pL, _, _ = forward_kinematics("left", q_act[:7], EE_MATING_OFFSET)
    pR, _, _ = forward_kinematics("right", q_act[7:], EE_MATING_OFFSET)
    pRc, _, _ = forward_kinematics("right", q_cmd[7:], EE_MATING_OFFSET)
    u_axis = (pL - pR) / max(float(np.linalg.norm(pL - pR)), 1e-6)

    # Decompose tracking error into axial (FORBIDDEN to pull back!) and lateral
    err_r = pRc - pR
    err_lat = err_r - float(np.dot(err_r, u_axis)) * u_axis
    lat_n = float(np.linalg.norm(err_lat))
    q_lock = q_act.copy()
    if lat_n > 1e-4 and lateral_relax_m > 0.0:
        relax = err_lat * min(1.0, lateral_relax_m / lat_n)
        # Apply relative to actual pose (never backward along u_axis!)
        q_lock[7:] = _step_arm_delta("right", q_act[7:], relax * 0.5, max_step_m=0.0015)
        bridge.insertion_active = True
        bridge.safe_servo_step(q_lock, w_act, hand_12=None, max_arm_vel=0.05, allow_close_hands=True)

    hold_res = bridge.safe_arm_hold()
    bridge.insertion_active = False
    return SkillResult(
        True,
        "SEATED_LOCKED",
        message="Locked seated arm_q with zero axial pullback",
        data={"lateral_err_mm": round(lat_n * 1000.0, 2), "hold": hold_res},
    )


def compliant_insert(
    bridge: SafeRobotBridge,
    tracker: RightWristTracker,
    force_obs: DualForceObserver,
    step_m: float = 0.0010,
    max_steps: int = 80,
    max_retries: int = 6,
    retract_m: float = 0.0035,
    dt_s: float = 0.06,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> SkillResult:
    """Low-speed force/torque + finger-load compliant insertion with slip abort & spiral retry."""
    st0 = bridge.state()
    q_cur = np.asarray(st0["arm_q"], dtype=float)
    w_cur = np.asarray(st0.get("waist_q", [0.0, 0.0, 0.0]), dtype=float)
    force_obs.reset()
    force_obs.calibrate_baseline(q_cur, st0["arm_tau"], st0["hand_ang_raw"], st0["hand_frc_raw"])

    bridge.insertion_active = True
    retries = 0
    t_sim = 0.0

    try:
        for step in range(max_steps):
            pL, _, _ = forward_kinematics("left", q_cur[:7], EE_MATING_OFFSET)
            pR, _, _ = forward_kinematics("right", q_cur[7:], EE_MATING_OFFSET)
            u_axis = (pL - pR) / max(float(np.linalg.norm(pL - pR)), 1e-6)

            q_next = q_cur.copy()
            q_next[7:] = _step_arm_delta("right", q_cur[7:], u_axis * step_m, max_step_m=0.0015)
            resp = bridge.safe_servo_step(
                q_next,
                w_cur,
                hand_12=None,
                max_arm_vel=INSERT_MAX_ARM_VEL,
                allow_close_hands=True,
            )
            sleep_fn(dt_s)
            t_sim += dt_s

            st = bridge.state()
            q_act = np.asarray(st["arm_q"], dtype=float)
            tau_act = st["arm_tau"]
            ang_raw = st.get("hand_ang_raw") or resp.get("hand_ang_raw")
            frc_raw = st.get("hand_frc_raw") or resp.get("hand_frc_raw")

            vis_phase = None
            img = bridge.latest_wrist_bgr("right_wrist")
            if img is not None:
                vis_obs = tracker.detect(img)
                vis_phase = vis_obs.visual_phase

            fobs = force_obs.update(
                t_s=t_sim,
                arm_q_14=q_act,
                arm_tau_14=tau_act,
                hand_ang_raw=ang_raw,
                hand_frc_raw=frc_raw,
                arm_cmd_14=q_next,
                visual_phase=vis_phase,
            )
            q_cur = q_next

            if fobs.state == "SLIP_WARNING":
                bridge.safe_arm_hold()
                return SkillResult(
                    False,
                    "SLIP_ABORT",
                    steps=step + 1,
                    retries=retries,
                    message=";".join(fobs.reasons),
                    data={"r_idx_g": fobs.r_idx_g, "r_thb_g": fobs.r_thb_g},
                )

            if fobs.state == "SEATED":
                lock_res = seat_and_lock(bridge)
                return SkillResult(
                    True,
                    "SEATED",
                    steps=step + 1,
                    retries=retries,
                    message=";".join(fobs.reasons),
                    data={"lock": lock_res.data, "f_push_R_n": fobs.f_push_R_n, "r_idx_g": fobs.r_idx_g},
                )

            if fobs.state == "JAM_HARD_CONTACT":
                if retries >= max_retries:
                    bridge.safe_arm_hold()
                    return SkillResult(
                        False,
                        "JAM_ABORT",
                        steps=step + 1,
                        retries=retries,
                        message=f"Exceeded max_retries ({max_retries}): {';'.join(fobs.reasons)}",
                    )
                # Retract cleanly in 1.2 mm sub-steps along -u_axis
                n_ret = max(1, int(math.ceil(retract_m / 0.0012)))
                ret_step = retract_m / n_ret
                for _ in range(n_ret):
                    q_ret = q_cur.copy()
                    q_ret[7:] = _step_arm_delta("right", q_cur[7:], -u_axis * ret_step, max_step_m=0.0015)
                    bridge.safe_servo_step(q_ret, w_cur, hand_12=None, max_arm_vel=INSERT_MAX_ARM_VEL, allow_close_hands=True)
                    q_cur = q_ret
                    sleep_fn(dt_s)

                # Apply next (X, Z) spiral/cross search offset
                ox, oz = SPIRAL_OFFSETS_XZ_M[retries % len(SPIRAL_OFFSETS_XZ_M)]
                n_off = max(1, int(math.ceil(math.hypot(ox, oz) / 0.0012)))
                for _ in range(n_off):
                    q_off = q_cur.copy()
                    q_off[7:] = _step_arm_delta(
                        "right",
                        q_cur[7:],
                        np.array([ox / n_off, 0.0, oz / n_off]),
                        max_step_m=0.0015,
                    )
                    bridge.safe_servo_step(q_off, w_cur, hand_12=None, max_arm_vel=INSERT_MAX_ARM_VEL, allow_close_hands=True)
                    q_cur = q_off
                    sleep_fn(dt_s)

                retries += 1
                # Reset force baseline slightly after retract so jam flag clears cleanly
                st_r = bridge.state()
                force_obs.reset()
                force_obs.calibrate_baseline(
                    st_r["arm_q"], st_r["arm_tau"], st_r["hand_ang_raw"], st_r["hand_frc_raw"]
                )

        bridge.safe_arm_hold()
        return SkillResult(False, "MAX_STEPS", steps=max_steps, retries=retries, message="compliant_insert hit max_steps")
    finally:
        bridge.insertion_active = False
