"""Comprehensive offline Stage 0 unit tests for d:\\Antigravity\\g1_rua.

Tests safety invariants, 28 cm held-object collision checking, DualForceObserver,
RightWristTracker / HeadD435Aligner on real recorded frames, and mocked
bimanual_skills closed-loop control (zero live hardware access).
"""

from pathlib import Path
import json
import sys
import unittest

import cv2
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from g1_rua import (
    HI,
    LO,
    READY_ARM_14,
    READY_OVER_HIGH_14,
    READY_WING_HIGH_14,
    READY_WING_OUT_14,
    REST_ARM_14,
    RUNS_DIR,
    ensure_auto_grasp_on_path,
)
from g1_rua.bimanual_skills import (
    compliant_insert,
    probe_image_jacobian,
    seat_and_lock,
    wrist_ibvs_align,
)
from g1_rua.force_observer import DualForceObserver, EE_MATING_OFFSET
from g1_rua.safety_bridge import (
    HeldEnvelopeChecker,
    SafeRobotBridge,
    evaluate_grip_precheck,
)
from g1_rua.vision_align import HeadD435Aligner, ROI_WIDE, RightWristTracker

ensure_auto_grasp_on_path()
from g1_kinematics import forward_kinematics  # noqa: E402


class FakeClient:
    """In-memory mock of GatewayClient for deterministic offline safety/skill tests."""

    def __init__(self, arm_q=None, arm_tau=None, hand_q=None, hand_ang=None, hand_frc=None):
        self.arm_q = np.asarray(READY_ARM_14 if arm_q is None else arm_q, dtype=float).copy()
        self.arm_cmd = self.arm_q.copy()
        self.waist_q = np.zeros(3, dtype=float)
        self.arm_tau = np.zeros(14, dtype=float) if arm_tau is None else np.asarray(arm_tau, dtype=float).copy()
        self.hand_q = [0.16, 0.16, 0.54, 0.59, 0.52, 0.18, 0.16, 0.52, 0.59, 0.64, 0.63, 0.10] if hand_q is None else list(hand_q)
        self.hand_ang = (
            {"right": [160, 157, 469, 598, 448, 165], "left": [161, 438, 647, 669, 538, 35]}
            if hand_ang is None
            else json.loads(json.dumps(hand_ang))
        )
        self.hand_frc = (
            {"right": [63, 6, -33, 744, 505, -200], "left": [34, 213, 586, 1330, 881, -2921]}
            if hand_frc is None
            else json.loads(json.dumps(hand_frc))
        )
        self.hold_calls = 0
        self.servo_calls = []
        self.move_calls = []
        self.fail_next_servo = False
        self.on_servo_cb = None

    def close(self):
        pass

    def health(self):
        return {"ok": True, "mock": True}

    def state(self):
        return {
            "arm_q": self.arm_q.tolist(),
            "arm_cmd": self.arm_cmd.tolist(),
            "arm_tau": self.arm_tau.tolist(),
            "waist_q": self.waist_q.tolist(),
            "hand_q": list(self.hand_q),
            "hand_ang_raw": json.loads(json.dumps(self.hand_ang)),
            "hand_frc_raw": json.loads(json.dumps(self.hand_frc)),
            "lowstate_valid": True,
            "motion_enabled": True,
        }

    def arm_hold(self):
        self.hold_calls += 1
        return {"ok": True, "held": True}

    def arm_move(self, target_14, speed=0.20, timeout_s=20.0):
        self.move_calls.append((list(target_14), float(speed)))
        self.arm_cmd = np.asarray(target_14, dtype=float).copy()
        self.arm_q = self.arm_cmd.copy()
        return {"ok": True}

    def servo_step(self, arm_14, waist_3, hand_12=None, max_arm_vel=0.10, max_waist_vel=0.15, timeout_ms=500, timeout_s=3.0):
        if self.fail_next_servo:
            raise TimeoutError("simulated gateway timeout")
        self.servo_calls.append(
            {
                "arm": list(arm_14),
                "waist": list(waist_3),
                "hand": hand_12,
                "max_arm_vel": float(max_arm_vel),
            }
        )
        self.arm_cmd = np.asarray(arm_14, dtype=float).copy()
        self.arm_q = self.arm_cmd.copy()
        if self.on_servo_cb is not None:
            self.on_servo_cb(self, len(self.servo_calls))
        return {
            "ok": True,
            "hand_ang_raw": json.loads(json.dumps(self.hand_ang)),
            "hand_frc_raw": json.loads(json.dumps(self.hand_frc)),
        }


class TestPoseAndSafety(unittest.TestCase):
    def test_pose_constants_match_exo_teleop_win(self):
        import exo_teleop_win as etw

        self.assertEqual(REST_ARM_14, list(etw.REST_ARM_14))
        self.assertEqual(READY_WING_OUT_14, list(etw.READY_WING_OUT_14))
        self.assertEqual(READY_WING_HIGH_14, list(etw.READY_WING_HIGH_14))
        self.assertEqual(READY_OVER_HIGH_14, list(etw.READY_OVER_HIGH_14))
        self.assertEqual(READY_ARM_14, list(etw.READY_ARM_14))
        np.testing.assert_allclose(LO, etw.LO)
        np.testing.assert_allclose(HI, etw.HI)

    def test_held_envelope_ready_waypoints_clear_and_table_dip_blocked(self):
        chk = HeldEnvelopeChecker(safety_margin=0.04)
        for name, a, b in (
            ("REST->WING_OUT", REST_ARM_14, READY_WING_OUT_14),
            ("WING_OUT->WING_HIGH", READY_WING_OUT_14, READY_WING_HIGH_14),
            ("WING_HIGH->OVER_HIGH", READY_WING_HIGH_14, READY_OVER_HIGH_14),
            ("OVER_HIGH->READY", READY_OVER_HIGH_14, READY_ARM_14),
        ):
            res = chk.check_segment_14(a, b, step_rad=0.04)
            self.assertTrue(res.ok, f"Safe waypoint segment {name} unexpectedly failed: {res.reason}")

        # Straight forward desk-height dive should be blocked by table slab + 28 cm tip
        dive = list(READY_ARM_14)
        dive[0] = 0.05
        dive[3] = 0.65
        dive[7] = 0.05
        dive[10] = 0.65
        res_bad = chk.check_dual_14(dive, check_self_collision=False)
        self.assertFalse(res_bad.ok, f"Expected tabletop collision dive to fail, got {res_bad}")

    def test_safe_bridge_has_no_arm_release(self):
        fc = FakeClient()
        br = SafeRobotBridge(client=fc)
        self.assertFalse(hasattr(br, "arm_release"))

    def test_safe_bridge_blocks_hand_cmd_during_insertion(self):
        fc = FakeClient()
        br = SafeRobotBridge(client=fc)
        br.insertion_active = True
        with self.assertRaises(RuntimeError):
            br.safe_servo_step(READY_ARM_14, [0, 0, 0], hand_12=[0.85] * 12)
        self.assertEqual(len(fc.servo_calls), 0)

    def test_safe_bridge_clamps_vel_and_step_during_insertion(self):
        fc = FakeClient()
        br = SafeRobotBridge(client=fc)
        br.state()
        br.insertion_active = True
        br.safe_servo_step(READY_ARM_14, [0, 0, 0], hand_12=None, max_arm_vel=0.45, allow_close_hands=True)
        self.assertLessEqual(fc.servo_calls[-1]["max_arm_vel"], 0.10)

        # Jump > 1.5 mm must be rejected and trigger arm_hold
        q_jump = list(READY_ARM_14)
        q_jump[7] += 0.12
        with self.assertRaises(RuntimeError):
            br.safe_servo_step(q_jump, [0, 0, 0], max_arm_vel=0.10, allow_close_hands=True)
        self.assertGreaterEqual(fc.hold_calls, 1)

    def test_safe_bridge_holds_on_timeout_and_exit(self):
        fc = FakeClient()
        with self.assertRaises(TimeoutError):
            with SafeRobotBridge(client=fc) as br:
                br.state()
                fc.fail_next_servo = True
                br.safe_servo_step(READY_ARM_14, [0, 0, 0], allow_close_hands=True)
        self.assertGreaterEqual(fc.hold_calls, 1)

    def test_grip_precheck_pass_and_fail(self):
        good = FakeClient().state()
        rep_ok = evaluate_grip_precheck(good)
        self.assertTrue(rep_ok.ok, rep_ok.reasons)

        weak = FakeClient(
            hand_frc={"right": [63, 6, -33, 639, 408, -200], "left": [34, 213, 586, 1330, 881, -2921]}
        ).state()
        rep_bad = evaluate_grip_precheck(weak)
        self.assertFalse(rep_bad.ok)
        self.assertTrue(any("R_thbB_too_low" in r for r in rep_bad.reasons))
        self.assertTrue(any("R_idx_too_low" in r for r in rep_bad.reasons))


class TestForceObserver(unittest.TestCase):
    def _load_ep(self, name):
        ep = RUNS_DIR / name
        return [json.loads(l) for l in (ep / "events.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    def test_real_episodes_classification(self):
        def run_ep(name):
            ev = self._load_ep(name)
            fo = DualForceObserver()
            fo.calibrate_baseline([d["arm_q"] for d in ev[:5]], [d["arm_tau"] for d in ev[:5]], ev[0]["hand_ang_raw"], ev[0]["hand_frc_raw"])
            states = set()
            for d in ev:
                o = fo.update(d["t_rel_s"], d["arm_q"], d["arm_tau"], d["hand_ang_raw"], d["hand_frc_raw"], d.get("arm_cmd"))
                states.add(o.state)
            return states

        s_ok = run_ep("teleop_ep_20261229_231739")
        self.assertIn("SEATED", s_ok)
        self.assertNotIn("PULLOUT_WARNING", s_ok)

        s_pull = run_ep("teleop_ep_20261230_001440")
        self.assertIn("SEATED", s_pull)
        self.assertIn("PULLOUT_WARNING", s_pull)

        s_jam = run_ep("teleop_ep_20261229_235256")
        self.assertIn("SLIP_WARNING", s_jam)
        self.assertIn("JAM_HARD_CONTACT", s_jam)
        self.assertNotIn("SEATED", s_jam)


class TestVisionAlign(unittest.TestCase):
    def test_real_wrist_frames(self):
        tr = RightWristTracker(roi=ROI_WIDE)
        p_pre = RUNS_DIR / "teleop_ep_20261229_231739" / "frames" / "right_wrist_000188.jpg"
        p_seated = RUNS_DIR / "teleop_ep_20261229_231739" / "frames" / "right_wrist_000271.jpg"
        obs_pre = tr.detect(cv2.imread(str(p_pre)))
        obs_seat = tr.detect(cv2.imread(str(p_seated)))
        self.assertTrue(obs_pre.ok)
        self.assertIsNotNone(obs_pre.charger_bbox)
        self.assertIsNotNone(obs_pre.blue_bbox)
        self.assertGreater(obs_pre.silver_area_px, 200.0)
        self.assertTrue(obs_pre.bottom_crop_risk)
        self.assertTrue(obs_seat.ok)
        self.assertEqual(obs_seat.visual_phase, "SEATED_FLUSH")
        self.assertLess(obs_seat.silver_area_px, obs_pre.silver_area_px)

    def test_head_aligner_uses_11deg_pitch_correction(self):
        ha = HeadD435Aligner()
        T_meas = ha.torso_from_opt_measured()
        self.assertEqual(T_meas.shape, (4, 4))
        p_rgb = RUNS_DIR / "teleop_ep_20261229_231739" / "frames" / "rgb_000189.jpg"
        obs = ha.detect(cv2.imread(str(p_rgb)))
        self.assertTrue(obs.ok)
        self.assertTrue(obs.top_crop_risk)


class FakeVisualTracker:
    """Linear synthetic eye-in-hand tracker tied to right-arm FK (x, z)."""

    def __init__(self, target_xz, J_img):
        self.target_xz = np.asarray(target_xz, dtype=float)
        self.J_img = np.asarray(J_img, dtype=float)

    def make_obs_for_q(self, q14):
        pR, _, _ = forward_kinematics("right", q14[7:], EE_MATING_OFFSET)
        dxz = np.array([pR[0] - self.target_xz[0], pR[2] - self.target_xz[1]])
        # plug_px moves as J_img @ dxz; err = slot - plug
        err = -self.J_img @ dxz
        return type(
            "Obs",
            (),
            {
                "ok": True,
                "du_px": float(err[0]),
                "dv_px": float(err[1]),
                "slot_angle_deg": 0.0,
                "bottom_crop_risk": False,
                "visual_phase": "ALIGNED_PRE_INSERT",
            },
        )()


class _MockTrackerBridge(SafeRobotBridge):
    def __init__(self, client, fake_tracker):
        super().__init__(client=client)
        self._ft = fake_tracker

    def latest_wrist_bgr(self, view="right_wrist"):
        return np.zeros((10, 10, 3), dtype=np.uint8)


class _PassThroughTracker:
    def __init__(self, bridge, ft):
        self.bridge = bridge
        self.ft = ft

    def detect(self, _bgr):
        return self.ft.make_obs_for_q(self.bridge.client.arm_q)


class TestBimanualSkills(unittest.TestCase):
    def test_probe_and_ibvs_converge(self):
        fc = FakeClient()
        pR0, _, _ = forward_kinematics("right", fc.arm_q[7:], EE_MATING_OFFSET)
        J_true = np.array([[4000.0, 200.0], [-150.0, -3800.0]], dtype=float)
        ft = FakeVisualTracker(target_xz=[pR0[0] + 0.006, pR0[2] - 0.004], J_img=J_true)
        br = _MockTrackerBridge(fc, ft)
        tr = _PassThroughTracker(br, ft)

        J_inv, p_res = probe_image_jacobian(br, tr, probe_step_m=0.003, sleep_fn=lambda _s: None)
        self.assertTrue(p_res.ok, p_res.message)
        # err = slot - plug = -J_true @ (pR - target), so measured d(err)/d(dxz) == -J_true
        # (small ~8% shrinkage comes from DLS damping in _step_arm_delta).
        np.testing.assert_allclose(np.linalg.inv(J_inv), -J_true, rtol=0.12, atol=100.0)

        a_res = wrist_ibvs_align(br, tr, J_inv, tol_px=6.0, max_steps=30, sleep_fn=lambda _s: None)
        self.assertTrue(a_res.ok, a_res.message)
        self.assertLessEqual(a_res.data["final_err_px"], 6.0)

    def test_compliant_insert_slip_aborts_and_holds(self):
        fc = FakeClient()

        def slip_cb(client, n):
            if n == 3:
                client.hand_frc["right"][3] = 480
                client.hand_frc["right"][4] = 320

        fc.on_servo_cb = slip_cb
        br = SafeRobotBridge(client=fc)
        tr = RightWristTracker(roi=ROI_WIDE)
        res = compliant_insert(br, tr, DualForceObserver(), max_steps=15, sleep_fn=lambda _s: None)
        self.assertFalse(res.ok)
        self.assertEqual(res.status, "SLIP_ABORT")
        self.assertGreaterEqual(fc.hold_calls, 1)
        self.assertFalse(br.insertion_active)

    def test_compliant_insert_jam_retracts_and_retries(self):
        fc = FakeClient()
        jam_fired = {"done": False}

        def jam_cb(client, n):
            if n == 3 and not jam_fired["done"]:
                client.hand_frc["right"][3] = 2350
                jam_fired["done"] = True
            elif n > 6 and n <= 16:
                client.hand_frc["right"][3] = min(1750, 760 + (n - 6) * 110)
            elif n > 16:
                client.hand_frc["right"][3] = 1500

        fc.on_servo_cb = jam_cb
        br = SafeRobotBridge(client=fc)
        tr = RightWristTracker(roi=ROI_WIDE)
        res = compliant_insert(br, tr, DualForceObserver(), max_steps=35, sleep_fn=lambda _s: None)
        self.assertGreaterEqual(res.retries, 1)
        self.assertTrue(res.ok, f"Expected retry to seat cleanly, got {res}")
        self.assertEqual(res.status, "SEATED")

    def test_seat_and_lock_zero_axial_pullback(self):
        fc = FakeClient()
        q_act = np.asarray(READY_ARM_14, dtype=float)
        pL, _, _ = forward_kinematics("left", q_act[:7], EE_MATING_OFFSET)
        pR, _, _ = forward_kinematics("right", q_act[7:], EE_MATING_OFFSET)
        u_axis = (pL - pR) / np.linalg.norm(pL - pR)
        # Simulate command ahead axially (+8 mm) + slight lateral (+3 mm)
        fc.arm_q = q_act.copy()
        from g1_rua.bimanual_skills import _step_arm_delta

        q_cmd = q_act.copy()
        q_cmd[7:] = _step_arm_delta("right", q_act[7:], u_axis * 0.008 + np.array([0.0, 0.0, 0.003]), max_step_m=0.015)
        fc.arm_cmd = q_cmd

        br = SafeRobotBridge(client=fc)
        res = seat_and_lock(br, lateral_relax_m=0.0015)
        self.assertTrue(res.ok)
        pR_after, _, _ = forward_kinematics("right", fc.arm_q[7:], EE_MATING_OFFSET)
        axial_delta = float(np.dot(pR_after - pR, u_axis)) * 1000.0
        self.assertGreaterEqual(axial_delta, -0.5, f"Unexpected axial pullback: {axial_delta:.2f} mm")
        self.assertGreaterEqual(fc.hold_calls, 1)


if __name__ == "__main__":
    unittest.main()
