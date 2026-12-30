"""Comprehensive offline unit & integration tests for CC-AHC modules."""

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from diff_ik_cbf import DiffIKCBFController, waist_arm_fk, waist_rotation
from env_map import load_env_map
from force_contact import ForceContactEstimator, HandCalibration
from inspire_kinematics import (
    arc_compensation_wrist_delta,
    build_differential_close_schedule,
    build_flat_back_differential_schedule,
    build_hand_pregrasp_and_close_q,
    find_optimal_thumb_opp_q5,
    hand_fk,
    hand_pinch_jacobian,
    solve_flat_back_grasp_wrist_pose,
    solve_pronated_grasp_wrist_pose,
)
from perception_tracker import track_tabletop_target
from cc_ahc_grasp import solve_start_waist_and_arm


class TestInspireKinematics(unittest.TestCase):
    def test_thumb_index_tip_contact_under_2mm(self):
        for side in ("right", "left"):
            q5_p, d_p = find_optimal_thumb_opp_q5(side, mode="pinch", thumb_yaw_invert=False)
            self.assertLess(d_p, 0.002, f"{side} pinch min distance too large: {d_p}")
            q5_t, d_t = find_optimal_thumb_opp_q5(side, mode="tripod", thumb_yaw_invert=False)
            self.assertLess(d_t, 0.003, f"{side} tripod min distance too large: {d_t}")
            self.assertTrue(0.0 <= q5_p <= 1.0 and 0.0 <= q5_t <= 1.0)

    def test_left_right_mirror_symmetry(self):
        q = np.array([0.16, 0.16, 0.18, 0.55, 0.45, 0.30])
        fr = hand_fk("right", q, mode="pinch")
        fl = hand_fk("left", q, mode="pinch")
        np.testing.assert_allclose(fl["pinch_center"], [fr["pinch_center"][0], -fr["pinch_center"][1], fr["pinch_center"][2]], atol=1e-9)
        self.assertAlmostEqual(fl["aperture_m"], fr["aperture_m"], places=9)

    def test_monotonic_pregrasp_and_close(self):
        for side, mode, w in (("right", "pinch", 0.015), ("left", "tripod", 0.036)):
            q5, _ = find_optimal_thumb_opp_q5(side, mode=mode)
            hc = {"thumb_opp_q5": {side: q5}, "thumb_yaw_invert": {side: False}}
            qo, qc = build_hand_pregrasp_and_close_q(side, w, mode=mode, hand_calib=hc)
            self.assertGreater(qo[3], qc[3], "Index must close monotonically (q_open > q_close)")
            self.assertGreater(qo[4], qc[4], "Thumb bend must close monotonically (q_open > q_close)")
            self.assertAlmostEqual(qo[5], qc[5], places=9)
            ap_o = hand_fk(side, qo, mode, hc)["aperture_m"]
            ap_c = hand_fk(side, qc, mode, hc)["aperture_m"]
            self.assertGreater(ap_o, w + 0.015)
            self.assertLess(ap_c, w)

    def test_hand_jacobian_and_arc_compensation(self):
        q0 = np.array([0.16, 0.16, 0.18, 0.58, 0.50, 0.30])
        q1 = np.array([0.16, 0.16, 0.18, 0.56, 0.48, 0.30])
        Jp, Jap = hand_pinch_jacobian("right", q0, mode="pinch")
        dp_lin = Jp @ (q1 - q0)
        dp_true = hand_fk("right", q1)["pinch_center"] - hand_fk("right", q0)["pinch_center"]
        np.testing.assert_allclose(dp_lin, dp_true, atol=5e-4)
        self.assertGreater(abs(Jap[3]), 0.05)
        dp_comp = arc_compensation_wrist_delta("right", np.eye(3), q0, q1, mode="pinch")
        np.testing.assert_allclose(dp_comp + dp_true, np.zeros(3), atol=1e-9)

    def test_pronated_grasp_levelness_and_clearance(self):
        for side, mode, w, pt, la in (
            ("right", "pinch", 0.015, [0.35, -0.18, -0.022], [1.0, 0.25]),
            ("left", "tripod", 0.036, [0.36, 0.18, -0.012], [0.2, 1.0]),
        ):
            q5, _ = find_optimal_thumb_opp_q5(side, mode=mode)
            hc = {"thumb_opp_q5": {side: q5}, "thumb_yaw_invert": {side: False}}
            qo, _ = build_hand_pregrasp_and_close_q(side, w, mode=mode, hand_calib=hc)
            pw, Rw, meta = solve_pronated_grasp_wrist_pose(side, pt, la, qo, -0.030, mode=mode, hand_calib=hc)
            self.assertLessEqual(meta["thumb_opp_z_diff_mm"], 3.0)
            self.assertGreaterEqual(meta["min_non_pinch_clearance_mm"], 20.0)
            self.assertGreaterEqual(meta["palm_down_dot"], 0.45)
            self.assertLess(abs(meta["pinch_axis_perp_dot"]), 0.05)


class TestForceContactEstimator(unittest.TestCase):
    def test_fit_and_classify_bilateral_and_unilateral(self):
        # Synthetic preload bias curve matching live G1 behavior (strong angle dependence, low noise)
        samples = []
        for ang in np.linspace(150, 880, 24):
            ai = [int(ang)] * 6
            fi = [int(10 + 0.05 * ang), int(40 + 0.1 * ang), int(20), int(1100 - 1.2 * ang), int(1300 - 1.3 * ang), 900]
            samples.append((ai, fi))
        est = ForceContactEstimator(HandCalibration())
        stds = est.update_from_sweep("right", samples)
        for v in stds.values():
            self.assertLess(v, 25.0)

        # Free air at ang=500 -> residual near zero, no touch
        ang500 = [500] * 6
        frc_free = [int(10 + 25), int(40 + 50), 20, int(1100 - 600), int(1300 - 650), 900]
        touched, _ = est.detect_table_touch("right", ang500, frc_free, thresh_g=35.0)
        self.assertFalse(touched)

        # Gentle table touch (+60 g on index)
        frc_touch = list(frc_free)
        frc_touch[3] += 60
        touched, info = est.detect_table_touch("right", ang500, frc_touch, thresh_g=35.0)
        self.assertTrue(touched)
        self.assertGreater(info["index_df_g"], 50.0)

        # Bilateral grasp (+80 g on both index and thumb)
        frc_bi = list(frc_free)
        frc_bi[3] += 80
        frc_bi[4] += 85
        q_cmd = np.array([0.16, 0.16, 0.18, 0.50, 0.40, 0.30])
        c_bi = est.classify_pinch_contact("right", q_cmd, q_cmd, ang500, frc_bi, mode="pinch")
        self.assertEqual(c_bi["status"], "BILATERAL_GRASP")
        self.assertEqual(c_bi["nudge_sign"], 0)

        # Unilateral thumb only -> nudge toward index (+1)
        frc_th = list(frc_free)
        frc_th[4] += 90
        c_th = est.classify_pinch_contact("right", q_cmd, q_cmd, ang500, frc_th, mode="pinch")
        self.assertEqual(c_th["status"], "UNILATERAL_THUMB_ONLY")
        self.assertEqual(c_th["nudge_sign"], 1)

        # Non-pinch interference on pinky
        frc_pk = list(frc_free)
        frc_pk[0] += 120
        c_pk = est.classify_pinch_contact("right", q_cmd, q_cmd, ang500, frc_pk, mode="pinch")
        self.assertEqual(c_pk["status"], "NON_PINCH_INTERFERENCE")


class TestDiffIKCBFAndArcCompensation(unittest.TestCase):
    def test_waist_arm_jacobian_finite_diff(self):
        qw = np.array([0.15, 0.0, -0.05])
        qa = np.array([-0.4, 0.35, 0.1, 0.6, -0.5, 0.2, 0.1])
        ee = np.array([0.15, 0.03, 0.02])
        p0, R0, J = waist_arm_fk("left", qw, qa, ee)
        eps = 1e-5
        J_num = np.zeros((3, 10))
        for k in range(10):
            qw_p, qa_p = qw.copy(), qa.copy()
            qw_m, qa_m = qw.copy(), qa.copy()
            if k < 3:
                qw_p[k] += eps
                qw_m[k] -= eps
            else:
                qa_p[k - 3] += eps
                qa_m[k - 3] -= eps
            pp, _, _ = waist_arm_fk("left", qw_p, qa_p, ee)
            pm, _, _ = waist_arm_fk("left", qw_m, qa_m, ee)
            J_num[:, k] = (pp - pm) / (2.0 * eps)
        np.testing.assert_allclose(J[:3, :], J_num, atol=1e-4)

    def test_end_to_end_arc_compensated_close_both_hands(self):
        env_map = load_env_map(ROOT / "env_map.json")
        # Normalize table height so this kinematics/CBF test is independent of live standing height
        env_map["table_slab"]["z_top"] = -0.030
        env_map["table_slab"]["box"][4] = -0.19
        env_map["table_slab"]["box"][5] = -0.015
        tz = float(env_map["table_slab"]["z_top"])
        for side, mode, w, pt, la in (
            ("right", "pinch", 0.015, [0.35, -0.18, tz + 0.008], [1.0, 0.25]),
            ("left", "tripod", 0.036, [0.36, 0.18, tz + 0.018], [0.20, 1.0]),
        ):
            q5, _ = find_optimal_thumb_opp_q5(side, mode=mode)
            hc = {"thumb_opp_q5": {side: q5}, "thumb_yaw_invert": {side: False}}
            qo, qc = build_hand_pregrasp_and_close_q(side, w, mode=mode, hand_calib=hc)
            plan = solve_start_waist_and_arm(side, pt, la, qo, tz, mode, hc, env_map)
            self.assertTrue(plan["ok"], f"{side}/{mode} plan failed: {plan}")
            ctrl = DiffIKCBFController(env_map, hand_calib=hc)
            sim = ctrl.simulate_arc_compensated_close(
                side, plan["waist_q"], plan["arm_q"], qo, qc, plan["R_wrist_pelvis"], mode=mode, n_steps=80
            )
            self.assertLess(sim["max_compensated_drift_mm"], 1.5, f"{side} arc drift={sim['max_compensated_drift_mm']}")
            self.assertGreater(sim["max_uncompensated_drift_mm"], 4.0, "Expected significant raw arc drift to compensate")
            self.assertLess(sim["max_compensated_drift_mm"], 0.2 * sim["max_uncompensated_drift_mm"])
            self.assertGreaterEqual(sim["min_non_pinch_clr_mm"], 18.0)
            self.assertLess(sim["mean_solve_ms"], 5.0)

    def test_differential_close_schedule_equal_speed_and_opp_lead(self):
        for side, mode, width, q_wide_base in (
            ("left", "tripod", 0.036, np.array([0.18, 0.18, 0.94, 0.94, 0.94, 0.14])),
            ("right", "pinch", 0.008, np.array([0.16, 0.16, 0.18, 0.88, 0.88, 0.22])),
        ):
            q5, _ = find_optimal_thumb_opp_q5(side, mode=mode)
            hc = {"thumb_opp_q5": {side: q5}, "thumb_yaw_invert": {side: False}}
            q_mid, _ = build_hand_pregrasp_and_close_q(side, width, mode=mode, hand_calib=hc)
            q_wide = q_wide_base.copy()
            q_wide[5] = q_mid[5]
            sched = build_differential_close_schedule(
                side, mode, q_wide, q_mid, width,
                hand_calib=hc, n_steps=45, alpha_contact=0.72,
                opp_pad_bias_m=0.0015, squeeze_overtravel_m=0.008,
            )
            c_idx = sched["contact_step"] - 1
            q_steps = sched["q_steps"]
            r_opp = np.asarray(sched["r_opp_steps"], dtype=float)
            r_thm = np.asarray(sched["r_thumb_steps"], dtype=float)
            r_contact = float(sched["r_contact"])

            # All active fingers start closing simultaneously from step 1
            q_opp_arr = np.array([q[3] for q in q_steps], dtype=float)
            q_thm_arr = np.array([q[4] for q in q_steps], dtype=float)
            self.assertLess(q_opp_arr[0], q_wide[3], f"{side} opp did not move on step 1")
            self.assertLess(q_thm_arr[0], q_wide[4], f"{side} thumb did not move on step 1")

            # Monotonic non-increasing q_opp and q_thumb
            self.assertTrue(np.all(np.diff(q_opp_arr) <= 1e-12), f"{side} q_opp not monotonic")
            self.assertTrue(np.all(np.diff(q_thm_arr) <= 1e-12), f"{side} q_thumb not monotonic")

            # Simultaneous arrival at contact_step (within 1.0 mm)
            self.assertLess(abs(float(r_thm[c_idx]) - r_contact) * 1000.0, 1.0,
                            f"{side} thumb contact err={(r_thm[c_idx]-r_contact)*1000:.2f}mm")
            self.assertLess(abs(float(r_opp[c_idx]) - float(sched["r_opp_contact"])) * 1000.0, 1.0,
                            f"{side} opp contact err={(r_opp[c_idx]-sched['r_opp_contact'])*1000:.2f}mm")

            # Differential joint speed ratio (thumb moves faster in q than index/middle)
            dq_opp = float(q_wide[3] - q_steps[c_idx][3])
            dq_thm = float(q_wide[4] - q_steps[c_idx][4])
            ratio = dq_thm / dq_opp
            self.assertGreaterEqual(ratio, 1.15, f"{side} dq ratio={ratio:.3f}")
            self.assertLessEqual(ratio, 1.65, f"{side} dq ratio={ratio:.3f}")

        # Verify live hardware contact-offset mapping for left white charger
        q5_l, _ = find_optimal_thumb_opp_q5("left", mode="tripod")
        hc_l = {"thumb_opp_q5": {"left": q5_l}, "thumb_yaw_invert": {"left": False}}
        q_mid_l, _ = build_hand_pregrasp_and_close_q("left", 0.036, mode="tripod", hand_calib=hc_l)
        q_open_l = np.array([0.16, 0.16, 0.90, 0.90, 0.78, q5_l])
        s_hw = build_differential_close_schedule(
            "left", "tripod", q_open_l, q_mid_l, 0.036,
            hand_calib=hc_l, n_steps=48, alpha_contact=0.68,
            opp_pad_bias_m=0.001, squeeze_overtravel_m=0.015,
            hw_q_offset=(0.040, -0.106),
        )
        qc_hw = s_hw["q_steps"][s_hw["contact_step"] - 1]
        qe_hw = s_hw["q_steps"][-1]
        self.assertTrue(0.61 <= qc_hw[3] <= 0.67, f"left hw contact q_opp={qc_hw[3]:.3f}")
        self.assertTrue(0.38 <= qc_hw[4] <= 0.45, f"left hw contact q_thm={qc_hw[4]:.3f}")
        self.assertLessEqual(qe_hw[3], 0.56, f"left hw end q_opp={qe_hw[3]:.3f}")
        self.assertLessEqual(qe_hw[4], 0.30, f"left hw end q_thm={qe_hw[4]:.3f}")

    def test_flat_back_grasp_pose_and_differential_schedule(self):
        tz = -0.044
        for side, mode, width, tilt_deg, t_xy, la in (
            ("left", "tripod", 0.036, 12.0, np.array([0.36, 0.12]), np.array([0.20, 0.98])),
            ("right", "pinch", 0.008, 14.0, np.array([0.36, -0.15]), np.array([0.85, 0.52])),
        ):
            q5, _ = find_optimal_thumb_opp_q5(side, mode=mode)
            hc = {"thumb_opp_q5": {side: q5}, "thumb_yaw_invert": {side: False}}
            q_open = np.array([0.16, 0.16, 0.84 if mode == "tripod" else 0.18, 0.84, 0.84, q5])
            q_ref = np.array([0.16, 0.16, 0.62 if mode == "tripod" else 0.18, 0.62 if mode == "tripod" else 0.54, 0.56 if mode == "tripod" else 0.44, q5])
            _, R_flat, meta = solve_flat_back_grasp_wrist_pose(
                side, t_xy, la, q_open, q_ref, tz, mode=mode, hand_calib=hc, tilt_deg=tilt_deg, tip_clear_z_m=0.007
            )
            self.assertGreaterEqual(meta["palm_down_dot"], 0.96, f"{side} palm_down={meta['palm_down_dot']}")

            sched = build_flat_back_differential_schedule(
                side, mode, R_flat, meta["u_xy"], q_open, width, tz, t_xy,
                hand_calib=hc, n_steps=45, alpha_contact=0.72, opp_pad_bias_m=0.001, squeeze_overtravel_m=0.010, tip_clear_z_m=0.007,
            )
            q_steps = sched["q_steps"]
            p_wr = sched["p_wrist_steps"]
            c_idx = sched["contact_step"] - 1

            # All active fingers begin closing from step 1
            self.assertLess(q_steps[0][3], q_open[3])
            self.assertLess(q_steps[0][4], q_open[4])

            # Midpoint XY drift < 2.0 mm across entire stroke
            for k, (qk, pwk) in enumerate(zip(q_steps, p_wr)):
                fk_k = hand_fk(side, qk, mode=mode, hand_calib=hc)
                p_t = pwk + R_flat @ fk_k["tips"]["thumb"]
                p_o = pwk + R_flat @ (0.5 * (fk_k["tips"]["index"] + fk_k["tips"]["middle"]) if mode == "tripod" else fk_k["tips"]["index"])
                mid_err_mm = float(np.linalg.norm(0.5 * (p_t[:2] + p_o[:2]) - t_xy)) * 1000.0
                self.assertLess(mid_err_mm, 2.0, f"{side} step={k} mid_err={mid_err_mm:.2f}mm")

            # Heights: thumb stays >= 5 mm above table, opp descends cleanly onto [7, 35] mm at contact
            self.assertGreaterEqual(min(sched["thumb_z_tbl_steps"]) * 1000.0, 5.0)
            self.assertGreaterEqual(sched["opp_z_tbl_steps"][c_idx] * 1000.0, 7.0)
            self.assertLessEqual(sched["opp_z_tbl_steps"][c_idx] * 1000.0, 35.0)

            # Differential joint speed ratio
            dq_opp = float(q_open[3] - q_steps[c_idx][3])
            dq_thm = float(q_open[4] - q_steps[c_idx][4])
            ratio = dq_thm / dq_opp
            self.assertGreaterEqual(ratio, 1.2, f"{side} dq ratio={ratio:.3f}")
            self.assertLessEqual(ratio, 1.7, f"{side} dq ratio={ratio:.3f}")


class TestPerceptionTrackerRealLabImages(unittest.TestCase):
    def test_track_real_tabletop_photo_fast(self):
        import cv2

        img_path = ROOT / "runs" / "table_check_now.jpg"
        if not img_path.exists():
            self.skipTest("table_check_now.jpg not found")
        rgb = cv2.imread(str(img_path))
        self.assertIsNotNone(rgb)

        det_c = track_tabletop_target(rgb, None, None, None, None, "white_charger")
        self.assertTrue(det_c["found"], f"Charger not detected: {det_c}")
        self.assertLess(det_c["latency_ms"], 25.0)

        det_u = track_tabletop_target(rgb, None, None, None, None, "usb_plug")
        self.assertTrue(det_u["found"], f"USB plug not detected: {det_u}")
        self.assertLess(det_u["latency_ms"], 25.0)


if __name__ == "__main__":
    unittest.main()
