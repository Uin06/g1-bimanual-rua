"""Offline unit tests for preflight_collect.py and audit_episodes.py."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(r"d:\Antigravity")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from g1_rua.audit_episodes import audit_episode  # noqa: E402
from g1_rua.preflight_collect import check_configs, check_disk_space, check_wrist_cameras  # noqa: E402


class TestCollectionTools(unittest.TestCase):
    def test_audit_real_episode(self):
        real_ep = ROOT / "g1_auto_grasp" / "runs" / "teleop_ep_20261230_001440"
        self.assertTrue(real_ep.is_dir())
        rep = audit_episode(real_ep)
        self.assertIn(rep["status"], ("PASS", "WARN"))
        self.assertEqual(rep["steps"], 1246)
        self.assertEqual(rep["camera_counts"]["front"], 638)
        self.assertEqual(rep["camera_counts"]["left_wrist"], 638)
        self.assertEqual(rep["camera_counts"]["right_wrist"], 638)

    def test_audit_missing_summary_fails(self):
        with tempfile.TemporaryDirectory() as td:
            ep = Path(td) / "teleop_ep_broken"
            ep.mkdir()
            (ep / "manifest.json").write_text(json.dumps({"format": "g1_exo_teleop_v1"}), encoding="utf-8")
            (ep / "events.jsonl").write_text("", encoding="utf-8")
            rep = audit_episode(ep)
            self.assertEqual(rep["status"], "FAIL")
            self.assertIn("missing_summary.json", rep["notes"])

    def test_audit_detects_nonfinite_joint(self):
        with tempfile.TemporaryDirectory() as td:
            ep = Path(td) / "teleop_ep_nan"
            ep.mkdir()
            (ep / "manifest.json").write_text(json.dumps({"format": "g1_exo_teleop_v1"}), encoding="utf-8")
            (ep / "summary.json").write_text(
                json.dumps(
                    {
                        "duration_s": 10.0,
                        "steps": 100,
                        "avg_hz": 15.0,
                        "camera_counts": {"front": 50, "left_wrist": 50, "right_wrist": 50},
                        "outcome": "success",
                    }
                ),
                encoding="utf-8",
            )
            (ep / "events.jsonl").write_text(
                '{"arm_q": [0.1, NaN, 0.2], "hand_frc_raw": {"left": [10], "right": [20]}}\n',
                encoding="utf-8",
            )
            rep = audit_episode(ep)
            self.assertEqual(rep["status"], "FAIL")
            self.assertIn("nonfinite_arm_q", rep["notes"])

    def test_preflight_configs_and_disk(self):
        with tempfile.TemporaryDirectory() as td:
            ok_cfg = Path(td) / "ok.json"
            ok_cfg.write_text('{"k": 1}', encoding="utf-8")
            self.assertEqual(check_configs([ok_cfg])["status"], "PASS")
            self.assertEqual(check_configs([Path(td) / "nope.json"])["status"], "FAIL")

        d_rep = check_disk_space(ROOT, min_free_gb=0.1)
        self.assertEqual(d_rep["status"], "PASS")
        self.assertEqual(check_wrist_cameras(skip_cam=True)["status"], "SKIP")


if __name__ == "__main__":
    unittest.main()
