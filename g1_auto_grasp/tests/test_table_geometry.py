import base64
import pathlib
import sys
import unittest
import zlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import g1_kinematics as gk  # noqa: E402
import table_geometry as tg  # noqa: E402


class TestTableGeometry(unittest.TestCase):
    def _synth_plane_depth(self, intr, T, table_z_torso=-0.04, noise_std=0.002):
        h, w = intr["height"], intr["width"]
        ys, xs = np.meshgrid(np.arange(h, dtype=float), np.arange(w, dtype=float), indexing="ij")
        rx = (xs - intr["ppx"]) / intr["fx"]
        ry = (ys - intr["ppy"]) / intr["fy"]
        R = T[:3, :3]
        t = T[:3, 3]
        n_opt = R.T @ np.array([0.0, 0.0, 1.0])
        d_opt = float(t[2] - table_z_torso)
        denom = n_opt[0] * rx + n_opt[1] * ry + n_opt[2]
        z = -d_opt / denom
        rng = np.random.default_rng(123)
        z = z + rng.normal(0.0, noise_std, size=z.shape)
        z = np.where((z > 0.25) & (z < 1.4), z, 0.0).astype(np.float32)
        return z

    def test_ransac_plane_and_depth_hole_fallback(self):
        intr = {"width": 640, "height": 480, "fx": 606.9, "fy": 607.3, "ppx": 320.0, "ppy": 240.0}
        T = gk.torso_from_d435_optical()
        true_table_z = -0.04
        depth = self._synth_plane_depth(intr, T, table_z_torso=true_table_z)

        # Punch a depth hole at target center simulating shiny metallic USB plug
        depth[230:250, 310:330] = 0.0
        plane = tg.fit_table_plane_ransac(depth, intr, T_torso_from_opt=T)
        self.assertGreater(plane["inlier_ratio"], 0.90)
        self.assertAlmostEqual(plane["table_z_torso"], true_table_z, delta=0.004)

        geom = tg.localize_grasp_point(
            (320.0, 240.0),
            (360.0, 240.0),
            depth,
            intr,
            T,
            plane,
            object_height_m=0.008,
        )
        self.assertEqual(geom["depth_source"], "plane_only_fallback")
        self.assertAlmostEqual(geom["pos_torso"][2], true_table_z + 0.008, delta=0.004)
        self.assertTrue(geom["workspace_ok"], f"Unexpected workspace issue: {geom}")

    def test_decode_depth_roundtrip(self):
        raw = np.full((10, 20), 650, dtype=np.uint16)
        b64 = base64.b64encode(zlib.compress(raw.tobytes())).decode("ascii")
        dec = tg.decode_depth_z16(b64, 20, 10, 0.001)
        self.assertEqual(dec.shape, (10, 20))
        self.assertAlmostEqual(float(dec[5, 5]), 0.65, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
