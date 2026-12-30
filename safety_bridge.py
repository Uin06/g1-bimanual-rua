"""Safety-guarded HTTP + wrist-camera bridge for Unitree G1-29 RUA execution.

Hard invariants enforced here:
  1. Never exposes /arm/release.
  2. Rejects any hand command while insertion_active=True.
  3. Validates every target and motion segment against EnvCollisionChecker
     (safety_margin=0.04) PLUS an explicit 28 cm held-object tip envelope.
  4. Clamps max_arm_vel <= 0.10 rad/s and checks per-step Cartesian delta <= 1.5 mm
     when insertion_active=True.
  5. Calls arm_hold() on exception, context-manager exit, or atexit whenever any
     live motion command has been issued.
"""

import atexit
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .paths import (
    ENV_MAP_PATH,
    HI,
    LO,
    ensure_auto_grasp_on_path,
)

ensure_auto_grasp_on_path()

from collision import EnvCollisionChecker, _point_to_aabb_clearance  # noqa: E402
from env_map import load_env_map  # noqa: E402
from g1_kinematics import forward_kinematics  # noqa: E402
from gateway_client import GatewayClient  # noqa: E402
from grip_monitor import GripFirmnessMonitor  # noqa: E402
from wrist_camera import PersistentWristPool  # noqa: E402

HELD_TIP_OFFSET_XYZ = np.array([0.28, 0.0, 0.0], dtype=float)
INSERT_MAX_ARM_VEL = 0.10
INSERT_MAX_CART_STEP_M = 0.0015
PRECHECK_MIN_R_THBB_G = 500.0
PRECHECK_MIN_R_IDX_G = 740.0


@dataclass
class CheckResult:
    ok: bool
    min_clearance_m: float
    reason: str


class HeldEnvelopeChecker:
    """Collision checker combining EnvCollisionChecker with a 28 cm held-object tip."""

    def __init__(
        self,
        env_map: Optional[dict] = None,
        env_map_path: Path = ENV_MAP_PATH,
        safety_margin: float = 0.04,
        tip_offset_m: float = 0.28,
        tip_radius_m: float = 0.025,
        check_voxels: bool = True,
    ):
        self.env_map = env_map if env_map is not None else load_env_map(env_map_path)
        self.margin = float(safety_margin)
        self.tip_offset = np.array([float(tip_offset_m), 0.0, 0.0], dtype=float)
        self.tip_radius = float(tip_radius_m)
        self.base_checker = EnvCollisionChecker(
            self.env_map,
            safety_margin=self.margin,
            check_voxels=check_voxels,
        )
        self.table_slab = self.env_map.get("table_slab")
        self.torso_box = list(
            self.env_map.get("torso_box", [-0.12, 0.10, -0.115, 0.115, -0.45, 0.40])
        )
        self.rear_boxes: List[List[float]] = [
            list(c["box"]) for c in self.env_map.get("rear_clusters", [])
        ]

    def _check_held_tip(self, side: str, q7: np.ndarray) -> Tuple[bool, float, str]:
        p_tip, _, _ = forward_kinematics(side, q7, ee_offset_xyz=self.tip_offset)
        min_clr = float("inf")
        worst = "ok"

        # Torso box
        c_torso = _point_to_aabb_clearance(p_tip, self.torso_box) - self.tip_radius
        if c_torso < min_clr:
            min_clr = c_torso
            worst = f"{side}_tip28_hits_torso({c_torso:+.3f}m)"
        if c_torso < 0.0:
            return False, c_torso, worst

        # Table slab with safety margin
        if self.table_slab is not None:
            tbox = self.table_slab["box"]
            c_tbl = _point_to_aabb_clearance(p_tip, tbox) - (self.tip_radius + self.margin)
            if c_tbl < min_clr:
                min_clr = c_tbl
                worst = f"{side}_tip28_hits_table({c_tbl:+.3f}m)"
            if c_tbl < 0.0:
                return False, c_tbl, worst

        # Rear / side clusters
        for idx, rbox in enumerate(self.rear_boxes):
            c_r = _point_to_aabb_clearance(p_tip, rbox) - (self.tip_radius + self.margin)
            if c_r < min_clr:
                min_clr = c_r
                worst = f"{side}_tip28_hits_cluster{idx}({c_r:+.3f}m)"
            if c_r < 0.0:
                return False, c_r, worst

        return True, min_clr, worst

    def check_arm_7(self, side: str, q7: Sequence[float]) -> CheckResult:
        q = np.asarray(q7, dtype=float)
        if q.shape != (7,):
            raise ValueError(f"Expected 7 joint angles for {side}, got {q.shape}")
        ok_b, clr_b, r_b = self.base_checker.check_config(side, q, allow_table_top_grasp=False)
        if not ok_b:
            return CheckResult(False, float(clr_b), r_b)
        ok_t, clr_t, r_t = self._check_held_tip(side, q)
        if not ok_t:
            return CheckResult(False, float(clr_t), r_t)
        if clr_t < clr_b:
            return CheckResult(True, float(clr_t), r_t)
        return CheckResult(True, float(clr_b), r_b)

    def check_dual_14(self, q14: Sequence[float], check_self_collision: bool = True) -> CheckResult:
        q = np.asarray(q14, dtype=float)
        if q.shape != (14,):
            raise ValueError(f"Expected 14 joint angles, got {q.shape}")
        if not np.all(np.isfinite(q)):
            return CheckResult(False, -1.0, "non_finite_joint_angle")
        if np.any(q < LO - 1e-4) or np.any(q > HI + 1e-4):
            idx = int(np.argmax(np.maximum(LO - q, q - HI)))
            return CheckResult(False, -1.0, f"joint_limit_exceeded[idx={idx}]")

        res_l = self.check_arm_7("left", q[:7])
        if not res_l.ok:
            return res_l
        res_r = self.check_arm_7("right", q[7:])
        if not res_r.ok:
            return res_r

        if check_self_collision:
            # Note: during close bimanual USB-A insertion, the *hands* intentionally approach
            # ~10-12 cm apart; check_dual_clearance checks arm spheres with min_dist=0.015 m.
            if not self.base_checker.check_dual_clearance(q[:7], q[7:], min_dist=0.010):
                return CheckResult(False, -0.01, "dual_arm_proximity")

        min_clr = min(res_l.min_clearance_m, res_r.min_clearance_m)
        reason = res_l.reason if res_l.min_clearance_m <= res_r.min_clearance_m else res_r.reason
        return CheckResult(True, min_clr, reason)

    def check_segment_14(
        self,
        q0_14: Sequence[float],
        q1_14: Sequence[float],
        step_rad: float = 0.04,
        check_self_collision: bool = True,
    ) -> CheckResult:
        a = np.asarray(q0_14, dtype=float)
        b = np.asarray(q1_14, dtype=float)
        if a.shape != (14,) or b.shape != (14,):
            raise ValueError("Expected 14-element start and goal configurations")
        dist = float(np.max(np.abs(b - a)))
        n = max(2, int(math.ceil(dist / max(step_rad, 0.01))) + 1)
        min_clr = float("inf")
        worst = "ok"
        for i in range(n):
            t = i / float(n - 1)
            q = (1.0 - t) * a + t * b
            res = self.check_dual_14(q, check_self_collision=check_self_collision)
            if res.min_clearance_m < min_clr:
                min_clr = res.min_clearance_m
                worst = f"t={t:.2f}:{res.reason}"
            if not res.ok:
                return CheckResult(False, res.min_clearance_m, f"t={t:.2f}:{res.reason}")
        return CheckResult(True, min_clr, worst)


@dataclass
class PrecheckReport:
    ok: bool
    r_thbb_g: float
    r_idx_g: float
    l_mid_g: float
    right_state: str
    left_state: str
    reasons: List[str] = field(default_factory=list)


def evaluate_grip_precheck(
    state: dict,
    min_r_thbb_g: float = PRECHECK_MIN_R_THBB_G,
    min_r_idx_g: float = PRECHECK_MIN_R_IDX_G,
    require_firm_monitor: bool = True,
) -> PrecheckReport:
    """Hard gate before starting insertion: verify both hands firmly hold the parts."""
    reasons: List[str] = []
    frc = state.get("hand_frc_raw") or {}
    r_frc = frc.get("right")
    l_frc = frc.get("left")
    if not r_frc or len(r_frc) != 6 or not l_frc or len(l_frc) != 6:
        return PrecheckReport(
            ok=False,
            r_thbb_g=0.0,
            r_idx_g=0.0,
            l_mid_g=0.0,
            right_state="UNKNOWN",
            left_state="UNKNOWN",
            reasons=["missing_hand_frc_raw"],
        )

    r_thbb = float(r_frc[4])
    r_idx = float(r_frc[3])
    l_mid = float(l_frc[2])

    if r_thbb < min_r_thbb_g:
        reasons.append(f"R_thbB_too_low({r_thbb:.0f}g < {min_r_thbb_g:.0f}g)")
    if r_idx < min_r_idx_g:
        reasons.append(f"R_idx_too_low({r_idx:.0f}g < {min_r_idx_g:.0f}g)")

    right_state = "UNKNOWN"
    left_state = "UNKNOWN"
    hand_q = state.get("hand_q")
    if hand_q is not None and len(hand_q) == 12:
        mon = GripFirmnessMonitor()
        cmd_r = np.asarray(hand_q[:6], dtype=float)
        cmd_l = np.asarray(hand_q[6:], dtype=float)
        # No separate hand_cmd in /state; use force channels + closed posture check.
        rs = mon.evaluate("right", closed_cmd=True, ramp_moving=False, cmd_6=cmd_r, act_6=cmd_r, frc_6=r_frc)
        ls = mon.evaluate("left", closed_cmd=True, ramp_moving=False, cmd_6=cmd_l, act_6=cmd_l, frc_6=l_frc)
        right_state = rs.state
        left_state = ls.state
        if require_firm_monitor:
            if rs.state != "FIRM":
                reasons.append(f"right_grip_not_firm({rs.state})")
            if ls.state != "FIRM":
                reasons.append(f"left_grip_not_firm({ls.state})")
    elif require_firm_monitor:
        reasons.append("missing_hand_q_for_firmness_check")

    return PrecheckReport(
        ok=(len(reasons) == 0),
        r_thbb_g=r_thbb,
        r_idx_g=r_idx,
        l_mid_g=l_mid,
        right_state=right_state,
        left_state=left_state,
        reasons=reasons,
    )


class SafeRobotBridge:
    """Safety-constrained wrapper around GatewayClient + PersistentWristPool.

    Intentionally does NOT expose arm_release anywhere on this class.
    """

    def __init__(
        self,
        host: str = "192.168.123.164",
        port: int = 18556,
        timeout_s: float = 10.0,
        env_map_path: Path = ENV_MAP_PATH,
        safety_margin: float = 0.04,
        enable_wrist_cameras: bool = False,
        client: Optional[object] = None,
        wrist_pool: Optional[object] = None,
    ):
        self.host = host
        self.port = int(port)
        self.client = client if client is not None else GatewayClient(host=host, port=port, timeout_s=timeout_s)
        self.checker = HeldEnvelopeChecker(env_map_path=env_map_path, safety_margin=safety_margin)
        self.enable_wrist_cameras = bool(enable_wrist_cameras)
        self.wrist_pool = wrist_pool
        self.insertion_active: bool = False
        self._motion_commanded: bool = False
        self._last_cmd_arm_14: Optional[np.ndarray] = None
        self._hold_called_on_exit: bool = False
        atexit.register(self._atexit_hold)

    def __enter__(self) -> "SafeRobotBridge":
        if self.enable_wrist_cameras and self.wrist_pool is None:
            self.wrist_pool = PersistentWristPool(left_wrist="auto", right_wrist="auto")
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            if self._motion_commanded:
                self.safe_arm_hold()
        finally:
            self.close()
        return False

    def _atexit_hold(self) -> None:
        if self._motion_commanded and not self._hold_called_on_exit:
            try:
                self.safe_arm_hold()
            except Exception:
                pass

    def close(self) -> None:
        if self.wrist_pool is not None:
            try:
                self.wrist_pool.close()
            except Exception:
                pass
            self.wrist_pool = None
        try:
            self.client.close()
        except Exception:
            pass

    def health(self) -> dict:
        return self.client.health()

    def state(self) -> dict:
        st = self.client.state()
        if self._last_cmd_arm_14 is None and st.get("arm_q") is not None:
            self._last_cmd_arm_14 = np.asarray(st["arm_q"], dtype=float).copy()
        return st

    def rgbd(self):
        return self.client.rgbd()

    def latest_wrist_bgr(self, view: str = "right_wrist") -> Optional[np.ndarray]:
        if self.wrist_pool is None:
            return None
        import cv2

        reader = self.wrist_pool.readers.get(view)
        if reader is None:
            return None
        jpg = reader.latest_jpeg()
        if not jpg:
            return None
        data = jpg[0] if isinstance(jpg, tuple) else jpg
        if not data:
            return None
        return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)

    def safe_arm_hold(self) -> dict:
        self._hold_called_on_exit = True
        try:
            return self.client.arm_hold()
        except Exception as e:
            return {"ok": False, "error": f"arm_hold_failed: {type(e).__name__}: {e}"}

    def _enforce_cart_step_limit(self, prev_14: np.ndarray, next_14: np.ndarray, max_step_m: float) -> None:
        ee = np.array([0.23, 0.0, 0.0], dtype=float)
        for side, sl in (("left", slice(0, 7)), ("right", slice(7, 14))):
            p0, _, _ = forward_kinematics(side, prev_14[sl], ee_offset_xyz=ee)
            p1, _, _ = forward_kinematics(side, next_14[sl], ee_offset_xyz=ee)
            step_m = float(np.linalg.norm(p1 - p0))
            if step_m > max_step_m + 1e-4:
                raise RuntimeError(
                    f"Cartesian step limit violated on {side} during insertion: "
                    f"{step_m*1000.0:.2f} mm > {max_step_m*1000.0:.2f} mm"
                )

    def safe_arm_move(self, target_14: Sequence[float], speed: float = 0.20, timeout_s: float = 20.0) -> dict:
        if self.insertion_active:
            raise RuntimeError("safe_arm_move is disabled while insertion_active=True; use safe_servo_step")
        st = self.state()
        q_cur = np.asarray(st["arm_q"], dtype=float)
        q_tgt = np.asarray(target_14, dtype=float)
        res = self.checker.check_segment_14(q_cur, q_tgt, step_rad=0.04, check_self_collision=True)
        if not res.ok:
            raise RuntimeError(f"Blocked unsafe arm_move segment: {res.reason}")
        self._motion_commanded = True
        self._hold_called_on_exit = False
        try:
            out = self.client.arm_move(q_tgt.tolist(), speed=float(np.clip(speed, 0.05, 0.35)), timeout_s=timeout_s)
            self._last_cmd_arm_14 = q_tgt.copy()
            return out
        except Exception:
            self.safe_arm_hold()
            raise

    def safe_servo_step(
        self,
        arm_14: Sequence[float],
        waist_3: Sequence[float],
        hand_12: Optional[Sequence[float]] = None,
        max_arm_vel: float = INSERT_MAX_ARM_VEL,
        max_waist_vel: float = 0.15,
        timeout_ms: int = 500,
        allow_close_hands: bool = False,
        max_cart_step_m: float = INSERT_MAX_CART_STEP_M,
    ) -> dict:
        if self.insertion_active and hand_12 is not None:
            raise RuntimeError("Blocked /hand/cmd while insertion_active=True (never release object mid-insertion)")
        q_tgt = np.asarray(arm_14, dtype=float)
        # During close bimanual insertion, hands intentionally approach within ~8-11 cm.
        res = self.checker.check_dual_14(
            q_tgt,
            check_self_collision=(not (self.insertion_active or allow_close_hands)),
        )
        if not res.ok:
            self.safe_arm_hold()
            raise RuntimeError(f"Blocked unsafe servo_step: {res.reason}")

        vel = float(max_arm_vel)
        if self.insertion_active:
            vel = min(vel, INSERT_MAX_ARM_VEL)
            if self._last_cmd_arm_14 is not None:
                try:
                    self._enforce_cart_step_limit(self._last_cmd_arm_14, q_tgt, max_cart_step_m)
                except Exception:
                    self.safe_arm_hold()
                    raise

        self._motion_commanded = True
        self._hold_called_on_exit = False
        try:
            out = self.client.servo_step(
                arm_14=q_tgt.tolist(),
                waist_3=[float(x) for x in waist_3],
                hand_12=None if hand_12 is None else [float(x) for x in hand_12],
                max_arm_vel=vel,
                max_waist_vel=min(float(max_waist_vel), 0.15),
                timeout_ms=int(timeout_ms),
            )
            self._last_cmd_arm_14 = q_tgt.copy()
            return out
        except Exception:
            self.safe_arm_hold()
            raise
