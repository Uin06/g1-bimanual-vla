from pathlib import Path
import sys
import unittest

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from grip_monitor import GripFirmnessMonitor, apply_firm_overtravel


class TestGripMonitor(unittest.TestCase):
    def test_apply_firm_overtravel_right_and_left(self):
        rc = [0.16, 0.16, 0.54, 0.60, 0.53, 0.18]
        rf = apply_firm_overtravel(rc, "right", overtravel=0.06)
        # Only axes 2,3,4 tightened
        self.assertAlmostEqual(rf[0], 0.16)
        self.assertAlmostEqual(rf[1], 0.16)
        self.assertAlmostEqual(rf[2], 0.48)
        self.assertAlmostEqual(rf[3], 0.54)
        self.assertAlmostEqual(rf[4], 0.47)
        self.assertAlmostEqual(rf[5], 0.18)

        lc = [0.16, 0.53, 0.59, 0.04, 0.63, 0.10]
        lf = apply_firm_overtravel(lc, "left", overtravel=0.06, min_q=0.02)
        self.assertAlmostEqual(lf[0], 0.16)
        self.assertAlmostEqual(lf[1], 0.47)
        self.assertAlmostEqual(lf[2], 0.53)
        self.assertAlmostEqual(lf[3], 0.02)  # clamped at min_q
        self.assertAlmostEqual(lf[4], 0.57)
        self.assertAlmostEqual(lf[5], 0.10)

    def test_monitor_open_moving_firm_and_loose(self):
        mon = GripFirmnessMonitor()
        # OPEN updates baseline (even with left index +430g static offset!)
        st_open = mon.evaluate("left", False, False, [0.85]*6, [0.85]*6, [40, 220, 20, 440, 0, -2900])
        self.assertEqual(st_open.state, "OPEN")
        self.assertGreater(mon.frc_zero["left"][3], 425.0)

        # MOVING
        st_mov = mon.evaluate("right", True, True, [0.5]*6, [0.7]*6, None)
        self.assertEqual(st_mov.state, "MOVING")

        # LOOSE: left index static +440g offset alone must NOT fool detector into FIRM!
        st_loose_l = mon.evaluate("left", True, False, [0.16, 0.47, 0.53, 0.58, 0.57, 0.10],
                                  [0.16, 0.47, 0.53, 0.58, 0.57, 0.10], [40, 220, 20, 440, 10, -2900])
        self.assertEqual(st_loose_l.state, "LOOSE")
        self.assertFalse(st_loose_l.thumb_ok)

        # FIRM via position lag (both thumb and opposing finger stopped on plug)
        st_firm_lag = mon.evaluate("right", True, False, [0.16, 0.16, 0.48, 0.54, 0.47, 0.18],
                                   [0.16, 0.16, 0.53, 0.59, 0.52, 0.18], None)
        self.assertEqual(st_firm_lag.state, "FIRM")
        self.assertTrue(st_firm_lag.thumb_ok and st_firm_lag.opp_ok)

        # FIRM via net force above baseline
        st_firm_frc = mon.evaluate("left", True, False, [0.16, 0.47, 0.53, 0.58, 0.57, 0.10],
                                   [0.16, 0.47, 0.53, 0.58, 0.57, 0.10], [40, 220, 20, 620, 250, -2900])
        self.assertEqual(st_firm_frc.state, "FIRM")
        self.assertGreaterEqual(st_firm_frc.net_frc_sum, 260.0)


if __name__ == "__main__":
    unittest.main()
