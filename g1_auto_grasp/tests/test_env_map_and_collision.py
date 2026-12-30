import math
import pathlib
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import collision as col  # noqa: E402
import env_map as em  # noqa: E402
import g1_kinematics as gk  # noqa: E402


class TestEnvMapAndCollision(unittest.TestCase):
    def test_waist_transform_orthonormal_and_yaw_polarity(self):
        R0 = em.rot_base_from_torso(np.zeros(3))
        self.assertTrue(np.allclose(R0, np.eye(3), atol=1e-9))
        # Positive waist yaw (+30 deg) rotates forward (+X) toward +Y (left)
        R = em.rot_base_from_torso(np.array([math.radians(30.0), 0.0, 0.0]))
        self.assertTrue(np.allclose(R.T @ R, np.eye(3), atol=1e-9))
        v = R @ np.array([1.0, 0.0, 0.0])
        self.assertAlmostEqual(v[0], math.cos(math.radians(30.0)), places=6)
        self.assertAlmostEqual(v[1], math.sin(math.radians(30.0)), places=6)

    def test_voxel_grid_table_slab_rear_cluster_and_mid360_align(self):
        rng = np.random.default_rng(123)
        # Synthetic tabletop at z=0.03, x in [0.16, 0.65], y in [-0.45, 0.45]
        tx = rng.uniform(0.16, 0.65, size=1800)
        ty = rng.uniform(-0.45, 0.45, size=1800)
        tz = rng.normal(0.03, 0.004, size=1800)
        d435_table = np.stack([tx, ty, tz], axis=1)

        # Synthetic rear gantry column behind left shoulder: x=-0.25..-0.18, y=0.22..0.32, z=-0.2..0.45
        gx = rng.uniform(-0.26, -0.18, size=500)
        gy = rng.uniform(0.22, 0.32, size=500)
        gz = rng.uniform(-0.20, 0.45, size=500)
        gantry = np.stack([gx, gy, gz], axis=1)

        # Create upside-down MID-360 view using rx(pi) @ rz(180 deg)
        R_true = gk.rpy_to_rot(math.pi, 0.0, math.radians(180.0))
        scene_world = np.concatenate([d435_table, gantry], axis=0)
        lidar_raw = (scene_world - em.URDF_MID360_XYZ) @ R_true

        aligned, info = em.align_mid360_to_d435(lidar_raw, d435_table)
        self.assertEqual(info["selected_yaw_deg"], 180)
        self.assertGreater(info["best_overlap_voxels"], 40)

        vox = em.build_voxel_occupancy(d435_table, aligned, voxel_size=0.02, min_d435_count=2, min_lidar_count=2)
        table = em.extract_table_slab(vox)
        self.assertIsNotNone(table)
        self.assertAlmostEqual(table["z_top"], 0.03, delta=0.025)
        self.assertAlmostEqual(table["x_front"], 0.16, delta=0.04)

        rear = em.extract_rear_clusters(vox, table, voxel_size=0.02, min_cluster_voxels=4)
        self.assertGreaterEqual(len(rear), 1)
        self.assertLess(rear[0]["box"][0], -0.15)

        data = {
            "voxel_size": 0.02,
            "voxels": vox.tolist(),
            "table_slab": table,
            "torso_box": em.TORSO_BOX,
            "rear_clusters": rear,
        }
        with tempfile.TemporaryDirectory() as td:
            p_top, p_side = em.save_env_map_plots(data, pathlib.Path(td))
            self.assertTrue(p_top.exists() and p_top.stat().st_size > 2000)
            self.assertTrue(p_side.exists() and p_side.stat().st_size > 2000)

    def test_collision_and_safe_path_planning_with_table_and_gantry(self):
        env_map = {
            "voxel_size": 0.02,
            "voxels": [],
            "table_slab": {
                "z_top": 0.03,
                "x_front": 0.16,
                "x_back": 0.70,
                "y_min": -0.50,
                "y_max": 0.50,
                "box": [0.14, 0.70, -0.52, 0.52, -0.13, 0.045],
            },
            "torso_box": em.TORSO_BOX,
            "rear_clusters": [
                {"voxels": 30, "box": [-0.30, -0.16, 0.24, 0.36, -0.25, 0.50]}
            ],
        }
        checker = col.EnvCollisionChecker(env_map, safety_margin=0.02, check_voxels=False)

        # Arm reaching straight into table underside should be rejected
        q_bad_table = np.array([-0.15, 0.15, 0.0, 1.35, 0.0, 0.0, 0.0])
        ok_t, _, reason_t = checker.check_config("left", q_bad_table)
        self.assertFalse(ok_t, f"Expected table collision, got ok ({reason_t})")

        # Hover pose high over table -> rest pose should find a verified collision-free path
        q_hover = np.array([-0.85, 0.35, 0.0, 0.35, 0.0, 0.25, 0.0])
        q_rest = np.array([0.29, 0.14, 0.0, 0.98, 0.0, 0.0, 0.0])
        self.assertTrue(checker.check_config("left", q_hover)[0])
        self.assertTrue(checker.check_config("left", q_rest)[0])

        path, info = checker.plan_safe_path("left", q_hover, q_rest)
        self.assertIsNotNone(path, f"Expected valid safe path, got {info}")
        self.assertGreaterEqual(len(path), 2)
        for a, b in zip(path, path[1:]):
            ok_seg, r_seg = checker.check_segment("left", a, b)
            self.assertTrue(ok_seg, f"Planned segment collides: {r_seg}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
