import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import g1_kinematics as gk  # noqa: E402


class TestG1Kinematics(unittest.TestCase):
    def test_zero_pose_symmetry(self):
        pl, Rl, _ = gk.forward_kinematics("left", np.zeros(7))
        pr, Rr, _ = gk.forward_kinematics("right", np.zeros(7))
        self.assertAlmostEqual(pl[0], pr[0], places=4)
        self.assertAlmostEqual(pl[1], -pr[1], delta=1e-3)
        self.assertAlmostEqual(pl[2], pr[2], places=4)
        self.assertEqual(Rl.shape, (3, 3))
        self.assertEqual(Rr.shape, (3, 3))

    def test_analytical_jacobian_vs_finite_diff(self):
        rng = np.random.default_rng(7)
        for side in ("left", "right"):
            q = rng.uniform(-0.4, 0.4, size=7)
            off = np.array([0.135, 0.0, 0.0])
            p0, R0, J = gk.forward_kinematics(side, q, off)
            eps = 1e-6
            J_fd = np.zeros((6, 7))
            for i in range(7):
                dq = np.zeros(7)
                dq[i] = eps
                p1, R1, _ = gk.forward_kinematics(side, q + dq, off)
                J_fd[:3, i] = (p1 - p0) / eps
                J_fd[3:, i] = gk.rot_to_rotvec(R1 @ R0.T) / eps
            err = float(np.max(np.abs(J - J_fd)))
            self.assertLess(err, 1e-5, f"{side} Jacobian mismatch: {err}")

    def test_ik_convergence_30_poses(self):
        rng = np.random.default_rng(42)
        off = np.array([0.135, 0.0, 0.0])
        for k in range(30):
            side = "right" if k % 2 == 0 else "left"
            lo, hi = gk.joint_limits(side)
            # Sample realistic reachable tabletop posture
            q_true = np.array([-0.4, -0.25 if side == "right" else 0.25, 0.0, 0.65, 0.0, 0.35, 0.0])
            q_true += rng.uniform(-0.25, 0.25, size=7)
            q_true = np.clip(q_true, lo, hi)
            p_t, R_t, _ = gk.forward_kinematics(side, q_true, off)
            q_seed = np.clip(q_true + rng.uniform(-0.20, 0.20, size=7), lo, hi)
            q_sol, info = gk.solve_ik(side, p_t, R_t, q_seed, ee_offset_xyz=off)
            self.assertTrue(info["converged"], f"pose {k} failed: {info}")
            self.assertLess(info["pos_err_m"], 0.002, f"pose {k} err too high: {info}")
            self.assertTrue(np.all((q_sol >= lo - 1e-9) & (q_sol <= hi + 1e-9)))

    def test_d435_transform_orthonormal_and_downward(self):
        T = gk.torso_from_d435_optical()
        R = T[:3, :3]
        self.assertTrue(np.allclose(R.T @ R, np.eye(3), atol=1e-6))
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=6)
        # Camera +Z optical axis should point forward (+X) and downward (-Z) in torso_link
        cam_fwd = R @ np.array([0.0, 0.0, 1.0])
        self.assertGreater(cam_fwd[0], 0.5)
        self.assertLess(cam_fwd[2], -0.5)

    def test_extended_tabletop_reach_048m(self):
        off = np.array([0.135, 0.0, 0.0])
        q_seed = np.zeros(7)
        for side, ty, yaw in (("left", 0.12, -1.6), ("right", -0.12, -1.7)):
            R_t = gk.make_topdown_grasp_rotation(side, yaw, tilt_down_deg=30.0)
            p_t = np.array([0.48, ty, 0.10])
            _, info = gk.solve_ik(side, p_t, R_t, q_seed, ee_offset_xyz=off)
            self.assertTrue(info["converged"], f"{side} failed at x=0.48: {info}")
            self.assertLess(info["pos_err_m"], 0.003, f"{side} pos_err too high: {info}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
