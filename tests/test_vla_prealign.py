"""Offline unit tests for pure-local 3D visual pre-align reset and voice integration."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(r"d:\Antigravity")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
AUTO_GRASP = ROOT / "g1_auto_grasp"
if str(AUTO_GRASP) not in sys.path:
    sys.path.insert(0, str(AUTO_GRASP))

import voice_control as vc  # noqa: E402
from g1_rua.vla_prealign_reset import (  # noqa: E402
    PrealignConfig,
    _compute_generic_facing_q14,
    _pinch_pair,
    config_from_mode,
    load_anchor,
    run_prealign,
    save_anchor,
    try_sync_leader_to_q14,
    validate_slot_bbox,
)


class _MockLeaderGateway:
    def __init__(self, q14, motion_enabled=True):
        self._q14 = list(q14)
        self._motion_enabled = motion_enabled
        self.moves = []
        self.hold_calls = 0

    def state(self):
        return {
            "lowstate_valid": True,
            "motion_enabled": self._motion_enabled,
            "arm_q": list(self._q14),
        }

    def arm_move(self, target_14, **kwargs):
        self.moves.append(list(target_14))
        self._q14 = list(target_14)
        return {"ok": True, "reached": True}

    def arm_hold(self):
        self.hold_calls += 1
        return {"ok": True, "held": True}

    def close(self):
        pass


class _MockGateway:
    def __init__(self, q14, rgb, depth, intr):
        self._q14 = list(q14)
        self._rgb = rgb
        self._depth = depth
        self._intr = intr
        self.move_calls = 0
        self.hold_calls = 0

    def state(self):
        return {
            "lowstate_valid": True,
            "motion_enabled": True,
            "arm_q": list(self._q14),
            "hand_frc_raw": {
                "left": [45, 214, 572, 865, 647, -2900],
                "right": [68, 12, -10, 1014, 1051, -259],
            },
        }

    def rgbd(self):
        return self._rgb, self._depth, self._intr, 0

    def arm_move(self, *args, **kwargs):
        self.move_calls += 1
        return {"ok": True}

    def arm_hold(self):
        self.hold_calls += 1
        return {"ok": True}


class TestVlaPrealign(unittest.TestCase):
    def test_voice_command_mapping_and_no_shadowing(self):
        for phrase in ("自动对准", "自动预对准", "开始对准", "视觉对准"):
            self.assertEqual(vc.normalize_voice_command(phrase), "prealign")
        for cmd, phrases in vc.COMMAND_PHRASES.items():
            for phrase in phrases:
                self.assertEqual(vc.normalize_voice_command(phrase), cmd)

    def test_config_clamping(self):
        cfg = PrealignConfig(
            target_gap_mm=5.0,
            max_coax_iters=99,
            target_coax_deg=0.1,
            rand_pos_mm=50.0,
            rand_ang_deg=20.0,
            speed=1.0,
        )
        self.assertEqual(cfg.target_gap_mm, 15.0)
        self.assertEqual(cfg.max_coax_iters, 5)
        self.assertEqual(cfg.target_coax_deg, 1.5)
        self.assertEqual(cfg.rand_pos_mm, 25.0)
        self.assertEqual(cfg.rand_ang_deg, 8.0)
        self.assertEqual(cfg.speed, 0.25)

    def test_anchor_save_load_roundtrip(self):
        live_state = json.loads(
            Path(r"d:\Antigravity\g1_rua\outputs\runs\live_session\standoff4_state.json").read_text(encoding="utf-8")
        )
        gw = _MockGateway(live_state["q14"], None, None, {})
        with tempfile.TemporaryDirectory() as td:
            ap = Path(td) / "anchor.json"
            saved = save_anchor(gw, ap)
            loaded = load_anchor(ap)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["q14"], saved["q14"])
            self.assertEqual(len(loaded["rel_pinch_mm"]), 3)

    def test_run_prealign_dry_run_with_recorded_frame(self):
        live_dir = Path(r"d:\Antigravity\g1_rua\outputs\runs\live_session")
        live_state = json.loads((live_dir / "standoff4_state.json").read_text(encoding="utf-8"))
        rgb = cv2.imread(str(live_dir / "standoff4_head.jpg"))
        depth_raw = np.load(str(live_dir / "diag_depth.npy"))
        depth = depth_raw.astype(np.float32) * (0.001 if depth_raw.dtype == np.uint16 else 1.0)
        intr = {"width": 640, "height": 480, "fx": 606.91, "fy": 607.29, "ppx": 311.84, "ppy": 252.97}
        gw = _MockGateway(live_state["q14"], rgb, depth, intr)
        cfg = PrealignConfig(
            target_gap_mm=25.0,
            use_anchor=False,
            save_debug_dir=None,
            dry_run=True,
        )
        res = run_prealign(gw, cfg=cfg)
        self.assertTrue(res.ok)
        self.assertEqual(res.status, "DRY_RUN_OK")
        self.assertEqual(gw.move_calls, 0)
        self.assertEqual(gw.hold_calls, 0)
        self.assertEqual(len(res.q14_final), 14)

    def test_qwen_detector_config_validation(self):
        cfg = PrealignConfig(detector="qwen", wrist_coarse_tol_px=5.0, wrist_max_iters=10)
        self.assertEqual(cfg.detector, "qwen")
        self.assertEqual(cfg.wrist_coarse_tol_px, 20.0)
        self.assertEqual(cfg.wrist_max_iters, 7)
        with self.assertRaises(ValueError):
            PrealignConfig(detector="invalid")

    def test_config_from_mode_selector(self):
        c_geom = config_from_mode("geom", gap_mm=28.0, rand_pos_mm=12.0, rand_ang_deg=4.0)
        self.assertEqual(c_geom.detector, "geom")
        self.assertTrue(c_geom.use_anchor)
        self.assertEqual(c_geom.target_gap_mm, 28.0)
        self.assertEqual(c_geom.rand_pos_mm, 12.0)
        self.assertEqual(c_geom.rand_ang_deg, 4.0)

        c_qwen = config_from_mode("qwen", rand_pos_mm=10.0)
        self.assertEqual(c_qwen.detector, "qwen")
        self.assertFalse(c_qwen.use_anchor)

        c_qf = config_from_mode("qwen-fast")
        self.assertEqual(c_qf.detector, "qwen")
        self.assertTrue(c_qf.use_anchor)

        with self.assertRaises(ValueError):
            config_from_mode("bogus")

    def test_generic_facing_pose_is_unaligned(self):
        import g1_kinematics as gk

        anchor = load_anchor(Path(r"d:\Antigravity\g1_rua\outputs\prealign_anchor.json"))
        self.assertIsNotNone(anchor)
        offL = gk.wrist_to_pinch("left")
        offR = gk.wrist_to_pinch("right")
        q_face, _, _ = _compute_generic_facing_q14(anchor, offL, offR)
        self.assertEqual(len(q_face), 14)
        pL, _, pR, _ = _pinch_pair(q_face, offL, offR)
        rel_mm = (pR - pL) * 1000.0
        self.assertAlmostEqual(float(rel_mm[0]), 0.0, delta=3.0)
        self.assertAlmostEqual(float(rel_mm[1]), -180.0, delta=3.0)
        self.assertAlmostEqual(float(rel_mm[2]), 0.0, delta=3.0)

    def test_qwen_slot_bbox_plug_exclusion_and_size_filter(self):
        # Full frame 1280x720, ROI x=[537..1267] (w=730), y=[216..712] (h=496)
        rx0, ry0, rw, rh = 537, 216, 730, 496

        # Helper to turn full-frame bbox into normalized [0..1000] crop coords
        def norm(x1, y1, x2, y2):
            return [
                (x1 - rx0) / rw * 1000.0,
                (y1 - ry0) / rh * 1000.0,
                (x2 - rx0) / rw * 1000.0,
                (y2 - ry0) / rh * 1000.0,
            ]

        # 1. Valid vertical slot at (1185, 515) -> MUST PASS
        box, reason = validate_slot_bbox(norm(1145, 455, 1225, 575), rx0, ry0, rw, rh)
        self.assertIsNotNone(box)
        self.assertEqual(reason, "ok")

        # 2. Horizontal USB-C slot (56x20 px) -> MUST PASS
        box, reason = validate_slot_bbox(norm(1100, 480, 1156, 500), rx0, ry0, rw, rh)
        self.assertIsNotNone(box)
        self.assertEqual(reason, "ok")

        # 3. Square RJ45 / XT60 slot (48x48 px) -> MUST PASS
        box, reason = validate_slot_bbox(norm(1100, 460, 1148, 508), rx0, ry0, rw, rh)
        self.assertIsNotNone(box)
        self.assertEqual(reason, "ok")

        # 4. Male plug itself at (1015, 600) -> MUST BE REJECTED
        box, reason = validate_slot_bbox(norm(980, 540, 1050, 660), rx0, ry0, rw, rh)
        self.assertIsNone(box)
        self.assertIn("inside_plug_exclusion", reason)

        # 5. Tiny metal screw box (14x20 px) -> MUST BE REJECTED
        box, reason = validate_slot_bbox(norm(1210, 220, 1224, 240), rx0, ry0, rw, rh)
        self.assertIsNone(box)
        self.assertIn("bad_size", reason)

    def test_qwen_default_prompts_are_plug_agnostic(self):
        cfg = config_from_mode("qwen")
        combined = f"{cfg.left_obj_desc} {cfg.right_obj_desc} {cfg.slot_desc}".lower()
        for forbidden in ("white", "blue", "purple", "usb-a"):
            self.assertNotIn(forbidden, combined)

        custom = config_from_mode(
            "qwen",
            left_obj_desc="the aluminum chassis on the left",
            right_obj_desc="the XT60 plug on the right",
            slot_desc="the yellow XT60 female socket opening",
        )
        self.assertEqual(custom.left_obj_desc, "the aluminum chassis on the left")
        self.assertEqual(custom.right_obj_desc, "the XT60 plug on the right")
        self.assertEqual(custom.slot_desc, "the yellow XT60 female socket opening")

    def test_move_leader_direct_over_high_fallback(self):
        from env_map import load_env_map
        from exo_teleop_win import DEFAULT_ENV_MAP, READY_ARM_14, REST_ARM_14, _move_leader_direct

        env_map = load_env_map(DEFAULT_ENV_MAP)
        live_dir = Path(r"d:\Antigravity\g1_rua\outputs\runs\live_session")
        anc = json.loads(Path(r"d:\Antigravity\g1_rua\outputs\prealign_anchor.json").read_text(encoding="utf-8"))["q14"]
        q1 = json.loads((live_dir / "verify_qwen1_last.json").read_text(encoding="utf-8"))["q14_final"]
        q2 = json.loads((live_dir / "verify_qwen2_last.json").read_text(encoding="utf-8"))["q14_final"]

        # READY -> ANCHOR and READY -> QWEN2 previously aborted at abduct_mid; must succeed via over_high
        for q_start, q_tgt in [(READY_ARM_14, anc), (READY_ARM_14, q2), (REST_ARM_14, q1)]:
            lgw = _MockLeaderGateway(q_start)
            ok = _move_leader_direct(lgw, q_tgt, label="test-sync", speed=0.30, env_map=env_map, tol_rad=0.025)
            self.assertTrue(ok)
            self.assertGreaterEqual(lgw.hold_calls, 1)
            max_err = max(abs(a - b) for a, b in zip(lgw._q14, q_tgt))
            self.assertLess(max_err, 1e-3)
        # Verify READY -> QWEN2 took 2 hops (over_high midpoint + target)
        lgw_q2 = _MockLeaderGateway(READY_ARM_14)
        self.assertTrue(_move_leader_direct(lgw_q2, q2, label="test-q2", env_map=env_map, tol_rad=0.025))
        self.assertEqual(len(lgw_q2.moves), 2)

    def test_try_sync_leader_to_q14_online_and_offline(self):
        from exo_teleop_win import READY_ARM_14

        live_dir = Path(r"d:\Antigravity\g1_rua\outputs\runs\live_session")
        q2 = json.loads((live_dir / "verify_qwen2_last.json").read_text(encoding="utf-8"))["q14_final"]
        with tempfile.TemporaryDirectory() as td:
            # 1. Missing config -> returns None cleanly
            self.assertIsNone(try_sync_leader_to_q14(q2, leader_cfg_path=Path(td) / "missing.json"))

            # 2. Online mock Leader -> syncs to exact q14_final and returns True
            cfg_p = Path(td) / "leader_g1.json"
            cfg_p.write_text(json.dumps({"leader_host": "127.0.0.1", "leader_port": 18557}), encoding="utf-8")
            created = []

            def _factory(host, port, timeout_s=2.5):
                g = _MockLeaderGateway(READY_ARM_14)
                created.append(g)
                return g

            ok = try_sync_leader_to_q14(q2, leader_cfg_path=cfg_p, gateway_factory=_factory)
            self.assertTrue(ok)
            self.assertEqual(len(created), 1)
            self.assertLess(max(abs(a - b) for a, b in zip(created[0]._q14, q2)), 1e-3)


if __name__ == "__main__":
    unittest.main()
