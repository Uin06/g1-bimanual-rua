"""Dual-channel force/torque & finger-load contact observer for USB-A insertion.

Combines:
  1. Online-zeroed joint torque wrench w_ext = pinv(J^T, rcond=0.05) @ (tau - tau0)
     projected along the live inter-hand mating axis u = (p_L - p_R) / ||p_L - p_R||.
  2. Inspire RH56DFQ leadscrew load (hand_frc_raw) and angle (hand_ang_raw),
     handling the verified self-locking behavior where R_idx RISES during insertion
     and drops moderately (does NOT return to 0) upon seating.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .paths import ensure_auto_grasp_on_path

ensure_auto_grasp_on_path()

from g1_kinematics import forward_kinematics  # noqa: E402

EE_MATING_OFFSET = np.array([0.23, 0.0, 0.0], dtype=float)


@dataclass
class ForceObserverConfig:
    jacobian_rcond: float = 0.05
    # Contact detection
    contact_r_idx_rise_g: float = 80.0
    contact_f_push_n: float = 6.0
    contact_fk_lag_mm: float = 6.0
    # Slip detection (anchored to 235256: R_idx 639->478, R_thbB 414->320)
    slip_r_idx_drop_g: float = 120.0
    slip_r_thb_drop_g: float = 80.0
    slip_ang_open_ticks: float = 25.0
    # Jam / saturation detection (anchored to 235256: R_idx=2423 saturated + stalled)
    jam_r_idx_sat_g: float = 2250.0
    jam_r_idx_high_g: float = 2000.0
    jam_f_push_n: float = 18.0
    jam_fk_lag_mm: float = 10.0
    jam_stall_window_s: float = 0.8
    jam_stall_min_advance_mm: float = 2.0
    # Seating detection (anchored to 231739 & 001440)
    seat_min_contact_advance_mm: float = 6.0
    seat_min_peak_r_idx_g: float = 1400.0
    seat_min_r_idx_drop_g: float = 120.0
    seat_min_f_push_drop_n: float = 2.5
    seat_visual_min_advance_mm: float = 6.0
    # Pullout detection (anchored to 001440 accidental pullback after seating)
    pullout_reopen_mm: float = 3.0


@dataclass
class ForceObservation:
    t_s: float
    w_ext_R: np.ndarray
    w_ext_L: np.ndarray
    f_push_R_n: float
    f_react_L_n: float
    fk_lag_mm: float
    inter_hand_dist_mm: float
    axial_advance_mm: float
    contact_advance_mm: float
    r_idx_g: float
    r_thb_g: float
    l_mid_g: float
    state: str
    reasons: List[str] = field(default_factory=list)


class DualForceObserver:
    """Stateful dual-arm insertion phase observer using arm_tau + hand_frc_raw."""

    def __init__(self, config: Optional[ForceObserverConfig] = None):
        self.cfg = config or ForceObserverConfig()
        self.reset()

    def reset(self) -> None:
        self.calibrated: bool = False
        self.tau0_14: Optional[np.ndarray] = None
        self.d0_mm: Optional[float] = None
        self.base_r_idx_g: float = 0.0
        self.base_r_thb_g: float = 0.0
        self.base_ang_r6: Optional[np.ndarray] = None

        self.in_contact: bool = False
        self.contact_start_d_mm: Optional[float] = None
        self.pre_drop_ref_r_idx: float = 0.0
        self.pre_drop_ref_r_thb: float = 0.0
        self.peak_r_idx_g: float = 0.0
        self.peak_f_push_n: float = 0.0
        self.min_d_lr_mm: float = float("inf")
        self.slip_latched: bool = False
        self.seated_reached: bool = False
        self.seated_min_d_mm: float = float("inf")
        self._high_force_history: List[tuple] = []  # (t_s, d_lr_mm)
        self._prev_state: str = "FREE_SPACE"

    def calibrate_baseline(
        self,
        arm_q_14: Sequence[float],
        arm_tau_14: Sequence[float],
        hand_ang_raw: Dict[str, Sequence[float]],
        hand_frc_raw: Dict[str, Sequence[float]],
    ) -> None:
        """Calibrate online static baseline from a single frame or array of frames."""
        q_arr = np.asarray(arm_q_14, dtype=float)
        t_arr = np.asarray(arm_tau_14, dtype=float)
        if q_arr.ndim == 2:
            q0 = np.median(q_arr, axis=0)
            tau0 = np.median(t_arr, axis=0)
        else:
            q0 = q_arr
            tau0 = t_arr

        pL0, _, _ = forward_kinematics("left", q0[:7], EE_MATING_OFFSET)
        pR0, _, _ = forward_kinematics("right", q0[7:], EE_MATING_OFFSET)
        self.tau0_14 = tau0.copy()
        self.d0_mm = float(np.linalg.norm(pL0 - pR0)) * 1000.0
        self.base_r_idx_g = float(hand_frc_raw["right"][3])
        self.base_r_thb_g = float(hand_frc_raw["right"][4])
        self.base_ang_r6 = np.asarray(hand_ang_raw["right"], dtype=float).copy()
        self.pre_drop_ref_r_idx = self.base_r_idx_g
        self.pre_drop_ref_r_thb = self.base_r_thb_g
        self.min_d_lr_mm = self.d0_mm
        self.calibrated = True

    def update(
        self,
        t_s: float,
        arm_q_14: Sequence[float],
        arm_tau_14: Sequence[float],
        hand_ang_raw: Dict[str, Sequence[float]],
        hand_frc_raw: Dict[str, Sequence[float]],
        arm_cmd_14: Optional[Sequence[float]] = None,
        visual_phase: Optional[str] = None,
    ) -> ForceObservation:
        if not self.calibrated:
            self.calibrate_baseline(arm_q_14, arm_tau_14, hand_ang_raw, hand_frc_raw)

        q = np.asarray(arm_q_14, dtype=float)
        tau = np.asarray(arm_tau_14, dtype=float)
        ang_r = np.asarray(hand_ang_raw["right"], dtype=float)
        frc_r = hand_frc_raw["right"]
        frc_l = hand_frc_raw["left"]
        r_idx = float(frc_r[3])
        r_thb = float(frc_r[4])
        l_mid = float(frc_l[2])

        pL, _, JL = forward_kinematics("left", q[:7], EE_MATING_OFFSET)
        pR, _, JR = forward_kinematics("right", q[7:], EE_MATING_OFFSET)
        d_vec = pL - pR
        d_m = float(np.linalg.norm(d_vec))
        d_mm = d_m * 1000.0
        u_axis = d_vec / max(d_m, 1e-6)

        dtau_L = tau[:7] - self.tau0_14[:7]
        dtau_R = tau[7:] - self.tau0_14[7:]
        w_ext_L = np.linalg.pinv(JL.T, rcond=self.cfg.jacobian_rcond) @ dtau_L
        w_ext_R = np.linalg.pinv(JR.T, rcond=self.cfg.jacobian_rcond) @ dtau_R
        f_push_R = float(np.dot(w_ext_R[:3], u_axis))
        f_react_L = float(np.dot(w_ext_L[:3], -u_axis))

        fk_lag_mm = 0.0
        if arm_cmd_14 is not None:
            cmd = np.asarray(arm_cmd_14, dtype=float)
            pRc, _, _ = forward_kinematics("right", cmd[7:], EE_MATING_OFFSET)
            fk_lag_mm = float(np.linalg.norm(pRc - pR)) * 1000.0

        axial_adv_mm = float(self.d0_mm - d_mm)
        if d_mm < self.min_d_lr_mm:
            self.min_d_lr_mm = d_mm

        # Track rising pre-slip reference while not yet actively inserting hard
        if not self.in_contact:
            if r_idx > self.pre_drop_ref_r_idx and r_idx < self.cfg.jam_r_idx_high_g:
                self.pre_drop_ref_r_idx = r_idx
            if r_thb > self.pre_drop_ref_r_thb and r_thb < 1200.0:
                self.pre_drop_ref_r_thb = r_thb

        # Detect contact onset (require rising finger load OR clear bilateral force)
        r_idx_rise = r_idx - self.base_r_idx_g
        if not self.in_contact and (
            r_idx_rise >= self.cfg.contact_r_idx_rise_g
            or (f_push_R >= self.cfg.contact_f_push_n and f_react_L >= 2.0)
        ):
            self.in_contact = True
            self.contact_start_d_mm = d_mm
            self.peak_r_idx_g = r_idx
            self.peak_f_push_n = f_push_R

        contact_adv_mm = (
            float(self.contact_start_d_mm - d_mm)
            if (self.in_contact and self.contact_start_d_mm is not None)
            else 0.0
        )
        if self.in_contact:
            if r_idx > self.peak_r_idx_g:
                self.peak_r_idx_g = r_idx
            if f_push_R > self.peak_f_push_n:
                self.peak_f_push_n = f_push_R

        reasons: List[str] = []
        state = "FREE_SPACE"

        # 1. Pullout check (only after seating was achieved)
        if self.seated_reached:
            self.seated_min_d_mm = min(self.seated_min_d_mm, d_mm)
            reopen_mm = d_mm - self.seated_min_d_mm
            if reopen_mm >= self.cfg.pullout_reopen_mm:
                state = "PULLOUT_WARNING"
                reasons.append(f"reopened_{reopen_mm:.1f}mm_after_seated")
                self._prev_state = state
                return ForceObservation(
                    t_s=t_s,
                    w_ext_R=w_ext_R,
                    w_ext_L=w_ext_L,
                    f_push_R_n=round(f_push_R, 2),
                    f_react_L_n=round(f_react_L, 2),
                    fk_lag_mm=round(fk_lag_mm, 2),
                    inter_hand_dist_mm=round(d_mm, 2),
                    axial_advance_mm=round(axial_adv_mm, 2),
                    contact_advance_mm=round(contact_adv_mm, 2),
                    r_idx_g=r_idx,
                    r_thb_g=r_thb,
                    l_mid_g=l_mid,
                    state=state,
                    reasons=reasons,
                )
            state = "SEATED"
            reasons.append("seated_latched")
            self._prev_state = state
            return ForceObservation(
                t_s=t_s,
                w_ext_R=w_ext_R,
                w_ext_L=w_ext_L,
                f_push_R_n=round(f_push_R, 2),
                f_react_L_n=round(f_react_L, 2),
                fk_lag_mm=round(fk_lag_mm, 2),
                inter_hand_dist_mm=round(d_mm, 2),
                axial_advance_mm=round(axial_adv_mm, 2),
                contact_advance_mm=round(contact_adv_mm, 2),
                r_idx_g=r_idx,
                r_thb_g=r_thb,
                l_mid_g=l_mid,
                state=state,
                reasons=reasons,
            )

        # 2. Slip warning (finger load suddenly drops from baseline OR finger pries open)
        # Anchored to 235256 (real two-finger slip: R_idx 639->478, R_thb 414->320)
        # without false-latching on 001440's tiny single-thumb unloading dip during re-approach.
        idx_drop = self.pre_drop_ref_r_idx - r_idx
        thb_drop = self.pre_drop_ref_r_thb - r_thb
        ang_idx_open = float(ang_r[3] - self.base_ang_r6[3])
        ang_thb_open = float(ang_r[4] - self.base_ang_r6[4])

        slip_triggered = False
        if (idx_drop >= self.cfg.slip_r_idx_drop_g and r_idx < self.base_r_idx_g - 60.0) or (
            self.base_r_idx_g >= 600.0 and r_idx < 520.0
        ):
            slip_triggered = True
            reasons.append(f"R_idx_drop({r_idx:.0f}g, ref={self.pre_drop_ref_r_idx:.0f}g)")
        if (
            thb_drop >= self.cfg.slip_r_thb_drop_g
            and idx_drop >= 80.0
            and r_idx < self.base_r_idx_g - 40.0
        ) or (
            self.base_r_thb_g >= 390.0
            and r_thb < 350.0
            and r_idx < self.base_r_idx_g - 50.0
        ):
            slip_triggered = True
            reasons.append(f"bilateral_grip_drop(R_idx={r_idx:.0f}g, R_thbB={r_thb:.0f}g)")
        if ang_idx_open > self.cfg.slip_ang_open_ticks or ang_thb_open > self.cfg.slip_ang_open_ticks:
            slip_triggered = True
            reasons.append(f"finger_opened(d_ang={ang_idx_open:+.0f},{ang_thb_open:+.0f})")

        # Only treat load drop as slip BEFORE high-load insertion seating (or when R_idx is below base)
        if slip_triggered and (not self.in_contact or r_idx < self.base_r_idx_g + 100.0):
            self.slip_latched = True
            state = "SLIP_WARNING"
            self._prev_state = state
            return ForceObservation(
                t_s=t_s,
                w_ext_R=w_ext_R,
                w_ext_L=w_ext_L,
                f_push_R_n=round(f_push_R, 2),
                f_react_L_n=round(f_react_L, 2),
                fk_lag_mm=round(fk_lag_mm, 2),
                inter_hand_dist_mm=round(d_mm, 2),
                axial_advance_mm=round(axial_adv_mm, 2),
                contact_advance_mm=round(contact_adv_mm, 2),
                r_idx_g=r_idx,
                r_thb_g=r_thb,
                l_mid_g=l_mid,
                state=state,
                reasons=reasons,
            )

        # 3. Jam / hard contact detection
        high_load = (
            r_idx >= self.cfg.jam_r_idx_high_g
            or f_push_R >= self.cfg.jam_f_push_n
            or (fk_lag_mm >= self.cfg.jam_fk_lag_mm and r_idx >= 1200.0)
        )
        if high_load:
            self._high_force_history.append((t_s, d_mm))
            cutoff = t_s - self.cfg.jam_stall_window_s
            self._high_force_history = [(ts, dm) for ts, dm in self._high_force_history if ts >= cutoff]
        else:
            self._high_force_history.clear()

        stalled_under_load = False
        if len(self._high_force_history) >= 2:
            t_old, d_old = self._high_force_history[0]
            if (t_s - t_old) >= 0.45 * self.cfg.jam_stall_window_s:
                if (d_old - d_mm) < self.cfg.jam_stall_min_advance_mm:
                    stalled_under_load = True

        jam_triggered = False
        if r_idx >= self.cfg.jam_r_idx_sat_g:
            jam_triggered = True
            reasons.append(f"R_idx_saturated({r_idx:.0f}g >= {self.cfg.jam_r_idx_sat_g:.0f}g)")
        elif self.slip_latched and (r_idx >= self.cfg.jam_r_idx_high_g or f_push_R >= self.cfg.jam_f_push_n):
            jam_triggered = True
            reasons.append(f"post_slip_jam(R_idx={r_idx:.0f}g, fR={f_push_R:.1f}N)")
        elif high_load and stalled_under_load and contact_adv_mm < self.cfg.seat_min_contact_advance_mm:
            jam_triggered = True
            reasons.append(f"high_load_stall(adv={contact_adv_mm:.1f}mm, fR={f_push_R:.1f}N)")

        if jam_triggered:
            state = "JAM_HARD_CONTACT"
            self._prev_state = state
            return ForceObservation(
                t_s=t_s,
                w_ext_R=w_ext_R,
                w_ext_L=w_ext_L,
                f_push_R_n=round(f_push_R, 2),
                f_react_L_n=round(f_react_L, 2),
                fk_lag_mm=round(fk_lag_mm, 2),
                inter_hand_dist_mm=round(d_mm, 2),
                axial_advance_mm=round(axial_adv_mm, 2),
                contact_advance_mm=round(contact_adv_mm, 2),
                r_idx_g=r_idx,
                r_thb_g=r_thb,
                l_mid_g=l_mid,
                state=state,
                reasons=reasons,
            )

        # 4. Seating detection (must follow real advance + peak-then-drop, never after unrecovered slip jam)
        if self.in_contact and not self.slip_latched:
            idx_post_peak_drop = self.peak_r_idx_g - r_idx
            f_post_peak_drop = self.peak_f_push_n - f_push_R
            force_seated = (
                contact_adv_mm >= self.cfg.seat_min_contact_advance_mm
                and self.peak_r_idx_g >= self.cfg.seat_min_peak_r_idx_g
                and (
                    idx_post_peak_drop >= self.cfg.seat_min_r_idx_drop_g
                    or (f_post_peak_drop >= self.cfg.seat_min_f_push_drop_n and idx_post_peak_drop >= 25.0)
                )
            )
            vis_seated = (
                visual_phase == "SEATED_FLUSH"
                and contact_adv_mm >= max(self.cfg.seat_visual_min_advance_mm, 15.0)
                and self.peak_r_idx_g >= 1400.0
                and (idx_post_peak_drop >= 20.0 or f_post_peak_drop >= 1.0)
            )
            if force_seated or vis_seated:
                self.seated_reached = True
                self.seated_min_d_mm = d_mm
                state = "SEATED"
                if force_seated:
                    reasons.append(
                        f"force_snap_drop(adv={contact_adv_mm:.1f}mm, "
                        f"dIdx=-{idx_post_peak_drop:.0f}g, dF=-{f_post_peak_drop:.1f}N)"
                    )
                if vis_seated:
                    reasons.append("visual_seated_flush")
                self._prev_state = state
                return ForceObservation(
                    t_s=t_s,
                    w_ext_R=w_ext_R,
                    w_ext_L=w_ext_L,
                    f_push_R_n=round(f_push_R, 2),
                    f_react_L_n=round(f_react_L, 2),
                    fk_lag_mm=round(fk_lag_mm, 2),
                    inter_hand_dist_mm=round(d_mm, 2),
                    axial_advance_mm=round(axial_adv_mm, 2),
                    contact_advance_mm=round(contact_adv_mm, 2),
                    r_idx_g=r_idx,
                    r_thb_g=r_thb,
                    l_mid_g=l_mid,
                    state=state,
                    reasons=reasons,
                )

        state = "CONTACT_PUSHING" if self.in_contact else "FREE_SPACE"
        self._prev_state = state
        return ForceObservation(
            t_s=t_s,
            w_ext_R=w_ext_R,
            w_ext_L=w_ext_L,
            f_push_R_n=round(f_push_R, 2),
            f_react_L_n=round(f_react_L, 2),
            fk_lag_mm=round(fk_lag_mm, 2),
            inter_hand_dist_mm=round(d_mm, 2),
            axial_advance_mm=round(axial_adv_mm, 2),
            contact_advance_mm=round(contact_adv_mm, 2),
            r_idx_g=r_idx,
            r_thb_g=r_thb,
            l_mid_g=l_mid,
            state=state,
            reasons=reasons,
        )
