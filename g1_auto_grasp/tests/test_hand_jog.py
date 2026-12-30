"""Offline unit tests for hand_jog parser, profile persistence, and exo_teleop_win loader."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import exo_teleop_win as et
import hand_jog as hj


class TestHandJog(unittest.TestCase):
    def test_single_and_multi_finger_jog(self):
        cur = np.full(12, 0.70, dtype=float)
        act, tgt, _ = hj.parse_jog_command("r4 -2", cur, step_size=0.01)
        self.assertEqual(act, "move")
        self.assertAlmostEqual(float(tgt[3]), 0.68, places=5)
        self.assertAlmostEqual(float(tgt[2]), 0.70, places=5)

        act2, tgt2, _ = hj.parse_jog_command("r345 -3", cur, step_size=0.01)
        self.assertEqual(act2, "move")
        for idx in (2, 3, 4):
            self.assertAlmostEqual(float(tgt2[idx]), 0.67, places=5)
        self.assertAlmostEqual(float(tgt2[0]), 0.70, places=5)

        act3, tgt3, _ = hj.parse_jog_command("l5 +4", cur, step_size=0.01)
        self.assertEqual(act3, "move")
        self.assertAlmostEqual(float(tgt3[10]), 0.74, places=5)

        act4, tgt4, _ = hj.parse_jog_command("r6=0.23", cur, step_size=0.01)
        self.assertEqual(act4, "move")
        self.assertAlmostEqual(float(tgt4[5]), 0.23, places=5)

    def test_clamping_and_special_commands(self):
        cur = np.full(12, 0.05, dtype=float)
        # Clamp per-command step to +-15 (+-0.15) and joint to [0, 1]
        act, tgt, _ = hj.parse_jog_command("r4 -100", cur, step_size=0.01)
        self.assertEqual(act, "move")
        self.assertAlmostEqual(float(tgt[3]), 0.0, places=5)

        prof = hj.default_profile()
        act_o, tgt_o, _ = hj.parse_jog_command("open r", cur, profile=prof)
        self.assertEqual(act_o, "move")
        np.testing.assert_allclose(tgt_o[0:6], prof["open"], atol=1e-5)

        act_p, tgt_p, _ = hj.parse_jog_command("pre r", cur, profile=prof)
        self.assertEqual(act_p, "move")
        np.testing.assert_allclose(tgt_p[0:6], hj.PRE_PINCH_6, atol=1e-5)

        act_c, tgt_c, _ = hj.parse_jog_command("close r", cur, profile=prof)
        self.assertEqual(act_c, "move")
        np.testing.assert_allclose(tgt_c[0:6], prof["right_close"], atol=1e-5)

        self.assertEqual(hj.parse_jog_command("save r", cur)[0], "save:r")
        self.assertEqual(hj.parse_jog_command("hold", cur)[0], "hold")
        self.assertEqual(hj.parse_jog_command("quit", cur)[0], "quit")
        self.assertEqual(hj.parse_jog_command("nonsense", cur)[0], "error")

    def test_profile_roundtrip_into_exo_teleop_hand_ramp(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hand_grasp_profile.json"
            prof = {
                "open": [0.88, 0.88, 0.86, 0.86, 0.82, 0.22],
                "left_close": [0.30, 0.28, 0.26, 0.24, 0.32, 0.22],
                "right_close": [0.86, 0.85, 0.19, 0.17, 0.21, 0.22],
            }
            hj.save_profile(p, prof)
            op, lc, rc = et._load_hand_poses(p)
            np.testing.assert_allclose(op, prof["open"], atol=1e-4)
            np.testing.assert_allclose(lc, prof["left_close"], atol=1e-4)
            np.testing.assert_allclose(rc, prof["right_close"], atol=1e-4)

            hc = et.HandRampController(
                np.concatenate([op, op]),
                max_step=0.10,
                open_6=op,
                left_close_6=lc,
                right_close_6=rc,
            )
            hc.set_right(True)
            for _ in range(20):
                _, moving = hc.step()
                if not moving:
                    break
            np.testing.assert_allclose(hc.cur[0:6], prof["right_close"], atol=1e-4)


if __name__ == "__main__":
    unittest.main()
