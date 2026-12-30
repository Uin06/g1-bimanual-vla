import pathlib
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import hand_primitives as hp  # noqa: E402
import vlm_agent as va  # noqa: E402


class TestVlmAgentAndHands(unittest.TestCase):
    def test_extract_json_with_think_and_fences(self):
        raw = (
            "<think>checking USB connector plastic housing</think>\n"
            "```json\n"
            '{"found": true, "bbox_1000": [400, 450, 520, 540], '
            '"pinch_1000": [460, 495], "tip_1000": [510, 495], '
            '"confidence": 0.91, "reason": "white housing"}\n'
            "```"
        )
        obj = va.extract_json_object(raw)
        det = va.validate_detection(obj)
        self.assertTrue(det["found"])
        self.assertEqual(det["pinch_1000"], [460.0, 495.0])
        px, py = va.norm_to_pixel((500.0, 250.0), 640, 480)
        self.assertEqual((px, py), (320.0, 120.0))

    def test_grid_and_overlay(self):
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        gridded = va.draw_grid_overlay(img, step=100)
        self.assertEqual(gridded.shape, img.shape)
        self.assertGreater(int(gridded.sum()), 0)

        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td) / "ov.jpg"
            det = {
                "found": True,
                "bbox_1000": [400, 400, 550, 500],
                "pinch_1000": [470, 450],
                "tip_1000": [540, 450],
                "confidence": 0.85,
                "reason": "test",
            }
            geom = {"pos_torso": [0.32, -0.08, -0.03], "yaw_deg": 12.0}
            va.save_debug_overlay(img, det, geom, out)
            self.assertTrue(out.exists() and out.stat().st_size > 1000)

    def test_hand_primitives_and_baseline(self):
        s = hp.open_ready_pose()
        steps = hp.progressive_close_steps(s, n_steps=6)
        self.assertEqual(len(steps), 6)
        # Thumb rotation fixed during closure
        for st in steps:
            self.assertAlmostEqual(float(st[5]), float(s[5]), places=6)
        hit, why = hp.check_contact_stop(np.array([0.8, 0.8, 0.5, 0.4, 0.4, 0.23]), np.array([0.8, 0.8, 0.5, 0.44, 0.4, 0.23]))
        self.assertTrue(hit)
        self.assertIn("lag_plateau", why)

        bl = hp.HandForceBaseline({"right_3": [[0, 1000], [1000, 0]]})
        d = bl.delta("right", [0, 0, 0, 500, 0, 0], [0, 0, 0, 700, 0, 0])
        self.assertAlmostEqual(float(d[3]), 200.0, places=3)

    def test_refine_target_pixels_synthetic_usb_and_charger(self):
        import cv2
        img = np.full((480, 640, 3), (90, 140, 40), dtype=np.uint8)  # green tabletop
        # White charger block with dark slot
        cv2.rectangle(img, (220, 140), (290, 210), (245, 245, 245), -1)
        cv2.rectangle(img, (258, 168), (272, 178), (30, 30, 30), -1)
        det_l = {
            "found": True, "bbox_1000": [330, 280, 465, 450],
            "pinch_1000": [360, 350], "tip_1000": [410, 350],
            "confidence": 0.9, "reason": "charger",
        }
        ref_l = va.refine_target_pixels(img, det_l, "left", "white rectangular USB wall charger block")
        self.assertTrue(ref_l["refined"])
        self.assertAlmostEqual(ref_l["pinch_1000"][0], 255 * 1000 / 640, delta=15)

        # Black USB-A plug grip + silver tip + thin wire
        cv2.rectangle(img, (420, 250), (442, 266), (20, 20, 20), -1)
        cv2.rectangle(img, (404, 251), (420, 265), (210, 210, 210), -1)
        cv2.line(img, (442, 258), (520, 268), (20, 20, 20), 2)
        det_r = {
            "found": True, "bbox_1000": [620, 500, 820, 580],
            "pinch_1000": [640, 540], "tip_1000": [810, 560],
            "confidence": 0.9, "reason": "plug",
        }
        ref_r = va.refine_target_pixels(img, det_r, "right", "black USB-A cable plug with silver metal head")
        self.assertTrue(ref_r["refined"])
        self.assertLess(ref_r["tip_1000"][0], ref_r["pinch_1000"][0])
        self.assertAlmostEqual(ref_r["pinch_1000"][0], 431 * 1000 / 640, delta=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
