#!/usr/bin/env python3
"""CC-AHC: Contact-Centric Arm-Hand Coupled Control orchestrator for Unitree G1 + RH56DFQ-2R.

Modes:
  --mode sim-verify : 100% offline closed-loop simulation verifying BOTH right USB-A plug
                      (8 mm thin pinch) and left white charger (tripod pinch) on env_map.json.
                      Saves diagnostic plot runs/cc_ahc_sim_verify.jpg.
  --mode dry-run    : Read-only live perception + pronated pose solve + offline collision check.
  --mode live       : Full 50 Hz CC-AHC execution (requires calibrated_live=True in
                      hand_calibration.json unless --allow-uncalibrated is explicitly passed).
"""

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from diff_ik_cbf import DiffIKCBFController, waist_arm_fk, waist_rotation, whole_arm_hand_spheres_pelvis
from env_map import load_env_map
from force_contact import ForceContactEstimator, load_hand_calibration
from g1_kinematics import joint_limits, load_calib, solve_ik, torso_from_d435_optical
from gateway_client import GatewayClient
from inspire_kinematics import (
    LIVE_HW_CONTACT_OFFSET,
    arc_compensation_wrist_delta,
    build_differential_close_schedule,
    build_flat_back_differential_schedule,
    build_hand_pregrasp_and_close_q,
    find_optimal_thumb_opp_q5,
    hand_fk,
    solve_flat_back_grasp_wrist_pose,
    solve_pronated_grasp_wrist_pose,
)
from perception_tracker import HeadD435Provider, save_tracker_overlay, track_tabletop_target
from table_geometry import fit_table_plane_ransac

ROOT = Path(__file__).resolve().parent
DEFAULT_ENV_MAP = ROOT / "env_map.json"
DEFAULT_HAND_EYE = ROOT / "hand_eye_calib.json"
DEFAULT_HAND_CALIB = ROOT / "hand_calibration.json"
DEFAULT_RUNS = ROOT / "runs"

Q_REST_LEFT = np.array([0.29, 0.14, 0.0, 0.98, 0.0, 0.0, 0.0], dtype=float)
Q_REST_RIGHT = np.array([0.29, -0.14, 0.0, 0.98, 0.0, 0.0, 0.0], dtype=float)


def _side_slice(side: str) -> slice:
    return slice(0, 7) if side == "left" else slice(7, 14)


def _hand_slice(side: str) -> slice:
    # DFX wire order: right[0..5], left[6..11]
    return slice(0, 6) if side == "right" else slice(6, 12)


def solve_start_waist_and_arm(
    side: str,
    target_pinch_pelvis: np.ndarray,
    object_long_axis_xy_pelvis: np.ndarray,
    q_hand_open: np.ndarray,
    table_z: float,
    mode: str,
    hand_calib_dict: dict,
    env_map: dict,
    hover_dz: float = 0.0,
) -> dict:
    """Search modest waist yaw + natural outward arm IK achieving pronated grasp pose."""
    s = 1.0 if side == "left" else -1.0
    p_pel = np.asarray(target_pinch_pelvis, dtype=float) + np.array([0.0, 0.0, hover_dz])
    la_pel = np.array([float(object_long_axis_xy_pelvis[0]), float(object_long_axis_xy_pelvis[1]), 0.0])

    # Search waist yaw angles gently turning shoulder toward target
    yaw_candidates_deg = [-22, -16, -12, -8, -4, 0] if side == "left" else [22, 16, 12, 8, 4, 0]
    best = None
    best_score = -1e9
    ctrl = DiffIKCBFController(env_map, hand_calib=hand_calib_dict)

    lo_a, hi_a = joint_limits(side)
    for wy_deg in yaw_candidates_deg:
        wy = math.radians(float(wy_deg))
        qw = np.array([wy, 0.0, 0.0], dtype=float)
        R_w = waist_rotation(qw)
        p_torso = R_w.T @ p_pel
        la_torso = R_w.T @ la_pel
        pw_t, Rw_t, pmeta = solve_pronated_grasp_wrist_pose(
            side, p_torso, la_torso[:2], q_hand_open, table_z, mode=mode, hand_calib=hand_calib_dict
        )
        # Try 3 natural outward seeds
        seeds = [
            np.array([-0.55, 0.45 * s, -0.20 * s, 0.55, -0.70 * s, 0.25, 0.0]),
            np.array([-0.40, 0.55 * s, -0.10 * s, 0.70, -1.10 * s, 0.35, 0.0]),
            np.array([-0.65, 0.40 * s, -0.35 * s, 0.45, -1.35 * s, 0.20, 0.0]),
        ]
        for seed in seeds:
            qa, ik_info = solve_ik(side, pw_t, Rw_t, seed, ee_offset_xyz=None, rot_weight=0.35, pos_tol=0.002, rot_tol=0.02)
            fk_h = hand_fk(side, q_hand_open, mode=mode, hand_calib=hand_calib_dict)
            p_act, R_act, _ = waist_arm_fk(side, qw, qa, ee_offset_wrist=fk_h["pinch_center"])
            pos_err = float(np.linalg.norm(p_act - p_pel))
            min_np, min_pt, worst = ctrl._sphere_table_clearance(side, qw, qa, q_hand_open, mode, allow_table_touch=True)
            joint_margin = float(np.min(np.minimum(qa - lo_a, hi_a - qa)))

            p_t = p_act + R_act @ (fk_h["tips"]["thumb"] - fk_h["pinch_center"])
            p_o = p_act + R_act @ (
                (0.5 * (fk_h["tips"]["index"] + fk_h["tips"]["middle"]) if mode == "tripod" else fk_h["tips"]["index"])
                - fk_h["pinch_center"]
            )
            z_diff = abs(float(p_t[2] - p_o[2]))
            sh_out = s * float(qa[1])
            score = (
                -18.0 * pos_err
                - 12.0 * z_diff
                + 2.5 * min(min_np, 0.06)
                + 0.4 * min(sh_out, 0.5)
                + 1.2 * min(joint_margin, 0.30)
                - 0.015 * abs(wy_deg)
                - 0.25 * abs(float(qa[5]))
            )
            if sh_out < 0.06:
                score -= 5.0 * (0.06 - sh_out)
            if min_np < 0.025:
                score -= 8.0 * (0.025 - min_np)
            if score > best_score:
                best_score = score
                best = {
                    "ok": bool(pos_err < 0.012 and sh_out >= 0.04 and min_np >= 0.020 and z_diff <= 0.008),
                    "waist_q": qw,
                    "arm_q": qa,
                    "p_wrist_pelvis": R_w @ pw_t,
                    "R_wrist_pelvis": R_w @ Rw_t,
                    "pos_err_mm": round(pos_err * 1000.0, 2),
                    "thumb_opp_z_diff_mm": round(z_diff * 1000.0, 2),
                    "min_non_pinch_clr_mm": round(min_np * 1000.0, 1),
                    "worst_np": worst,
                    "sh_roll_out": round(sh_out, 3),
                    "waist_yaw_deg": float(wy_deg),
                    "joint_margin_rad": round(joint_margin, 3),
                    "wrist_pitch_rad": round(float(qa[5]), 3),
                    "wrist_roll_rad": round(float(qa[4]), 3),
                    "pronated_meta": pmeta,
                    "ik_info": ik_info,
                }
    return best


def _render_sim_plot(results: List[dict], table_z: float, out_path: Path) -> None:
    """Render clean 2x2 diagnostic summary (arc drift + side-view finger skeleton)."""
    W, H = 1280, 760
    canvas = np.full((H, W, 3), 248, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for col, res in enumerate(results):
        ox = col * (W // 2)
        pw = W // 2
        title = f"{res['label']} ({res['side']}/{res['mode']})"
        cv2.putText(canvas, title, (ox + 28, 36), font, 0.72, (20, 20, 20), 2, cv2.LINE_AA)

        # Panel A: Arc drift curve
        px0, py0, px1, py1 = ox + 55, 70, ox + pw - 35, 310
        cv2.rectangle(canvas, (px0, py0), (px1, py1), (210, 210, 210), 1)
        du = res["sim"]["drifts_uncomp"]
        dc = res["sim"]["drifts_comp"]
        ymax = max(12.0, max(du) * 1.15)
        n = len(du)
        def to_pt(idx, val):
            x = int(px0 + (px1 - px0) * (idx / max(n - 1, 1)))
            y = int(py1 - (py1 - py0) * (val / ymax))
            return (x, y)
        for i in range(n - 1):
            cv2.line(canvas, to_pt(i, du[i]), to_pt(i + 1, du[i + 1]), (40, 40, 220), 2, cv2.LINE_AA)
            cv2.line(canvas, to_pt(i, dc[i]), to_pt(i + 1, dc[i + 1]), (40, 165, 40), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Uncomp max: {max(du):.1f} mm (red)", (px0 + 10, py0 + 22), font, 0.48, (40, 40, 220), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"CC-AHC max: {max(dc):.2f} mm (green)", (px0 + 10, py0 + 44), font, 0.48, (30, 140, 30), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Pinch-Center Arc Drift During Closure (50 Hz)", (px0 + 60, py1 + 22), font, 0.46, (60, 60, 60), 1, cv2.LINE_AA)

        # Panel B: Side view (X vs Z in pelvis frame) showing palm/pinky high & thumb+index on object
        sx0, sy0, sx1, sy1 = ox + 55, 365, ox + pw - 35, 675
        cv2.rectangle(canvas, (sx0, sy0), (sx1, sy1), (210, 210, 210), 1)
        xmin, xmax = 0.05, 0.50
        zmin, zmax = table_z - 0.06, table_z + 0.28
        def xz(p):
            u = int(sx0 + (sx1 - sx0) * ((p[0] - xmin) / (xmax - xmin)))
            v = int(sy1 - (sy1 - sy0) * ((p[2] - zmin) / (zmax - zmin)))
            return (u, v)

        # Green table surface
        p_tl = xz([0.21, 0, table_z])
        p_tr = xz([xmax, 0, table_z])
        cv2.line(canvas, p_tl, p_tr, (40, 150, 40), 3)
        cv2.rectangle(canvas, p_tl, (p_tr[0], sy1), (205, 232, 205), -1)
        cv2.line(canvas, p_tl, p_tr, (40, 140, 40), 3)
        cv2.putText(canvas, f"table z={table_z:+.3f}m", (p_tl[0] + 6, p_tl[1] + 18), font, 0.42, (20, 100, 20), 1)

        # Target object marker
        pt = xz(res["target_pelvis"])
        cv2.circle(canvas, pt, 7, (0, 140, 255), -1)

        # Draw forearm/palm/fingers from hand FK at pre-grasp pose
        qw = np.asarray(res["plan"]["waist_q"])
        qa = np.asarray(res["plan"]["arm_q"])
        R_w = waist_rotation(qw)
        p_wr, R_wr, _ = waist_arm_fk(res["side"], qw, qa, None)
        fk_h = hand_fk(res["side"], res["q_open"], mode=res["mode"], hand_calib=res["hand_calib"])
        pc = p_wr + R_wr @ fk_h["palm_center"]
        cv2.line(canvas, xz(p_wr), xz(pc), (110, 110, 110), 4, cv2.LINE_AA)
        cv2.circle(canvas, xz(p_wr), 5, (80, 80, 80), -1)
        cv2.circle(canvas, xz(pc), 6, (120, 120, 120), -1)

        colors = {
            "thumb": (0, 0, 220),
            "index": (220, 60, 0),
            "middle": (180, 120, 0),
            "ring": (160, 160, 160),
            "pinky": (190, 90, 190),
        }
        for fn in ("pinky", "ring", "middle", "index", "thumb"):
            pk = p_wr + R_wr @ fk_h["knuckles"][fn]
            pm = p_wr + R_wr @ fk_h["mids"][fn]
            ptf = p_wr + R_wr @ fk_h["tips"][fn]
            cv2.line(canvas, xz(pc), xz(pk), colors[fn], 2, cv2.LINE_AA)
            cv2.line(canvas, xz(pk), xz(pm), colors[fn], 2, cv2.LINE_AA)
            cv2.line(canvas, xz(pm), xz(ptf), colors[fn], 2, cv2.LINE_AA)
            cv2.circle(canvas, xz(ptf), 4, colors[fn], -1)

        # Stats footer
        stats1 = (
            f"z_diff={res['plan']['thumb_opp_z_diff_mm']:.2f}mm  "
            f"min_np_clr={res['sim']['min_non_pinch_clr_mm']:.1f}mm  "
            f"sh_roll={res['plan']['sh_roll_out']:+.2f}  "
            f"waist={res['plan']['waist_yaw_deg']:+.0f}d"
        )
        stats2 = (
            f"qp_mean={res['sim']['mean_solve_ms']:.2f}ms  "
            f"qp_max={res['sim']['max_solve_ms']:.2f}ms  "
            f"PASS={res['passed']}"
        )
        cv2.putText(canvas, stats1, (sx0, 708), font, 0.48, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(canvas, stats2, (sx0, 735), font, 0.48, (20, 120, 20) if res["passed"] else (20, 20, 200), 2, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def run_sim_verify(env_map_path: Path, out_dir: Path) -> int:
    env_map = load_env_map(env_map_path)
    tz = float(env_map["table_slab"]["z_top"])
    print(f"[sim-verify] Loaded {env_map_path.name}: table_z={tz:+.4f} m, rear_clusters={len(env_map.get('rear_clusters', []))}")

    scenarios = [
        {
            "label": "USB-A Plug (8mm thin)",
            "side": "right",
            "mode": "pinch",
            "width_m": 0.015,
            "target_pelvis": np.array([0.35, -0.18, tz + 0.008]),
            "long_axis_xy": np.array([1.0, 0.25]),
        },
        {
            "label": "White Charger (32mm)",
            "side": "left",
            "mode": "tripod",
            "width_m": 0.036,
            "target_pelvis": np.array([0.36, 0.18, tz + 0.018]),
            "long_axis_xy": np.array([0.20, 1.0]),
        },
    ]

    results = []
    all_ok = True
    for sc in scenarios:
        side = sc["side"]
        mode = sc["mode"]
        q5_opt, min_d = find_optimal_thumb_opp_q5(side, mode=mode, thumb_yaw_invert=False)
        hc = {"thumb_opp_q5": {side: q5_opt}, "thumb_yaw_invert": {side: False}}
        q_open, q_close = build_hand_pregrasp_and_close_q(side, sc["width_m"], mode=mode, hand_calib=hc)
        plan = solve_start_waist_and_arm(
            side, sc["target_pelvis"], sc["long_axis_xy"], q_open, tz, mode, hc, env_map
        )
        ctrl = DiffIKCBFController(env_map, hand_calib=hc)
        sim = ctrl.simulate_arc_compensated_close(
            side,
            plan["waist_q"],
            plan["arm_q"],
            q_open,
            q_close,
            plan["R_wrist_pelvis"],
            mode=mode,
            n_steps=80,
        )
        gates = {
            "ik_ok": bool(plan["ok"]),
            "level_ok": bool(sim["max_thumb_opp_z_diff_mm"] <= 3.5),
            "arc_ok": bool(sim["max_compensated_drift_mm"] <= 1.5),
            "np_clear_ok": bool(sim["min_non_pinch_clr_mm"] >= 18.0),
            "speed_ok": bool(sim["mean_solve_ms"] < 5.0),
        }
        passed = all(gates.values())
        if not passed:
            all_ok = False
        print(f"\n=== {sc['label']} ({side}/{mode}) ===")
        print(f"  thumb_opp prior: q5={q5_opt:.3f} (min tip-to-tip d={min_d*1000:.2f} mm)")
        print(f"  hand q_open={np.round(q_open, 3).tolist()} -> q_close={np.round(q_close, 3).tolist()}")
        print(f"  waist_yaw={plan['waist_yaw_deg']:+.1f} deg, sh_roll_out={plan['sh_roll_out']:+.3f}, wr_pitch={plan['wrist_pitch_rad']:+.3f}, wr_roll={plan['wrist_roll_rad']:+.3f}")
        print(f"  IK pos_err={plan['pos_err_mm']:.2f} mm, z_diff={plan['thumb_opp_z_diff_mm']:.2f} mm, worst_np={plan['worst_np']}")
        print(f"  ARC drift: uncomp={sim['max_uncompensated_drift_mm']:.2f} mm -> CC-AHC={sim['max_compensated_drift_mm']:.3f} mm (mean {sim['mean_compensated_drift_mm']:.3f} mm)")
        print(f"  50Hz QP-CBF solve: mean={sim['mean_solve_ms']:.2f} ms, max={sim['max_solve_ms']:.2f} ms")
        print(f"  GATES: {gates} -> {'PASS' if passed else 'FAIL'}")
        results.append({
            "label": sc["label"],
            "side": side,
            "mode": mode,
            "target_pelvis": sc["target_pelvis"],
            "hand_calib": hc,
            "q_open": q_open,
            "q_close": q_close,
            "plan": plan,
            "sim": sim,
            "passed": passed,
        })

    plot_path = out_dir / "cc_ahc_sim_verify.jpg"
    _render_sim_plot(results, tz, plot_path)
    print(f"\n[sim-verify] Saved diagnostic plot -> {plot_path}")
    print(f"[sim-verify] OVERALL: {'ALL GATES PASSED' if all_ok else 'FAILED'}")
    return 0 if all_ok else 1


def _servo_to_target(
    gw: GatewayClient,
    ctrl: DiffIKCBFController,
    side: str,
    target_pinch_pelvis: np.ndarray,
    target_R_wrist_pelvis: np.ndarray,
    q_hand6: np.ndarray,
    mode: str,
    allow_table_touch: bool = False,
    pos_tol_m: float = 0.012,
    rot_tol_deg: float = 12.0,
    max_steps: int = 300,
    waist_yaw_pref: float = 0.0,
    force_est: Optional[ForceContactEstimator] = None,
    touch_stop_g: float = 0.0,
    ref_q_hand6: Optional[np.ndarray] = None,
    max_lin_vel: float = 0.24,
) -> Tuple[bool, dict]:
    """Stream 50 Hz Diff-IK-CBF commands over /servo/step until reached or force touch.

    Integrates commanded (qw_cmd, qa_cmd) smoothly (avoiding PD-lag stall) with
    anti-windup clamping +-0.14 rad around measured joints, while checking arrival
    against the actual measured FK error.
    """
    from g1_kinematics import rot_to_rotvec

    q_ref = np.asarray(q_hand6 if ref_q_hand6 is None else ref_q_hand6, dtype=float)
    st = gw.state()
    qw_cmd = np.asarray(st["waist_q"], dtype=float).copy()
    qw_cmd[1] = 0.0
    qw_cmd[2] = 0.0
    qa_cmd = np.asarray(st["arm_q"], dtype=float).copy()
    qw_meas = np.asarray(st["waist_q"], dtype=float)
    qa_meas = np.asarray(st["arm_q"], dtype=float)
    hq_all = np.asarray(st["hand_q"], dtype=float)
    hq_all[_hand_slice(side)] = np.clip(q_hand6, 0.0, 1.0)
    sl = _side_slice(side)
    fk_h = hand_fk(side, q_ref, mode=mode, hand_calib=ctrl.hand_calib)
    lo_a, hi_a = joint_limits(side)

    last_info = {}
    touch_base = None
    touch_streak = 0
    p_trim = np.zeros(3, dtype=float)
    for step in range(max_steps):
        t0 = time.perf_counter()
        target_eff = target_pinch_pelvis + p_trim
        qw_next, qa_next, info = ctrl.compute_step(
            side,
            qw_cmd,
            qa_cmd[sl],
            q_ref,
            target_eff,
            target_R_wrist_pelvis,
            mode=mode,
            allow_table_touch=allow_table_touch,
            max_lin_vel=max_lin_vel,
            waist_yaw_pref=waist_yaw_pref,
        )
        # Gentle exponential blending for fluid motion without jerk + anti-windup clamp
        alpha_s = 0.72
        qw_next = qw_cmd + alpha_s * (qw_next - qw_cmd)
        qa_next = qa_cmd[sl] + alpha_s * (qa_next - qa_cmd[sl])
        qa_next = np.clip(qa_next, qa_meas[sl] - 0.14, qa_meas[sl] + 0.14)
        qa_next = np.clip(qa_next, lo_a, hi_a)
        qw_cmd = qw_next
        qa_cmd[sl] = qa_next

        resp = gw.servo_step(qa_cmd.tolist(), qw_cmd.tolist(), hand_12=hq_all.tolist(), max_arm_vel=0.55, max_waist_vel=0.35)
        if not resp.get("ok") or resp.get("servo_fault"):
            return False, {"reason": resp.get("servo_fault") or resp.get("error"), "step": step}
        qw_meas = np.asarray(resp["waist_q"], dtype=float)
        qa_meas = np.asarray(resp["arm_q"], dtype=float)

        p_m, R_m, _ = waist_arm_fk(side, qw_meas, qa_meas[sl], ee_offset_wrist=fk_h["pinch_center"])
        e_meas = target_pinch_pelvis - p_m
        if (not allow_table_touch) and info["pos_err_mm"] < 20.0:
            p_trim = np.clip(p_trim + 0.05 * e_meas, -0.045, 0.045)
            p_trim[2] = float(np.clip(p_trim[2], 0.0, 0.045))
        meas_pos_err_mm = float(np.linalg.norm(e_meas)) * 1000.0
        meas_rot_err_deg = math.degrees(float(np.linalg.norm(rot_to_rotvec(target_R_wrist_pelvis @ R_m.T))))
        info["meas_pos_err_mm"] = round(meas_pos_err_mm, 2)
        info["meas_rot_err_deg"] = round(meas_rot_err_deg, 2)
        info["p_trim_mm"] = [round(float(x) * 1000.0, 1) for x in p_trim]
        last_info = info

        if touch_stop_g > 0.0 and force_est is not None:
            ang = resp.get("hand_ang_raw", {}).get(side)
            frc = resp.get("hand_frc_raw", {}).get(side)
            if ang and frc:
                df_cur = force_est.residual(side, ang, frc)
                if touch_base is None:
                    touch_base = df_cur.copy()
                rel_idx = abs(float(df_cur[3] - touch_base[3]))
                rel_thm = abs(float(df_cur[4] - touch_base[4]))
                if step >= 12 and max(rel_idx, rel_thm) >= touch_stop_g:
                    touch_streak += 1
                    if touch_streak >= 3:
                        return True, {
                            "reason": "table_touch",
                            "touch": {
                                "rel_idx_g": round(float(df_cur[3] - touch_base[3]), 1),
                                "rel_thm_g": round(float(df_cur[4] - touch_base[4]), 1),
                                "thresh_g": float(touch_stop_g),
                            },
                            "step": step,
                            "info": info,
                        }
                else:
                    touch_streak = 0

        if allow_table_touch:
            reached = (meas_pos_err_mm <= pos_tol_m * 1000.0 and meas_rot_err_deg <= rot_tol_deg) or (
                step >= 45 and info["pos_err_mm"] <= 2.0 and info["rot_err_deg"] <= 3.0 and meas_pos_err_mm <= 20.0
            )
        else:
            reached = (meas_pos_err_mm <= pos_tol_m * 1000.0 and meas_rot_err_deg <= rot_tol_deg) or (
                step >= 65 and info["pos_err_mm"] <= 3.0 and info["rot_err_deg"] <= 4.0 and meas_pos_err_mm <= 32.0
            )
        if reached:
            return True, {"reason": "reached", "info": info, "step": step}

        elapsed = time.perf_counter() - t0
        if elapsed < ctrl.dt:
            time.sleep(ctrl.dt - elapsed)
    return False, {"reason": "max_steps", "last_info": last_info}


def _save_snapshot(obs: HeadD435Provider, out_path: Path) -> None:
    try:
        fr = obs.capture()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), fr["rgb"])
        print(f"  saved {out_path.name}")
    except Exception as e:
        print(f"  WARNING: failed to save {out_path.name}: {e}")


def _lift_from_rest_if_needed(gw: GatewayClient, side: str, tz: float, mode: str = "pinch", hand_calib: Optional[dict] = None) -> bool:
    """Safely raise hanging arm behind the wide tabletop before streaming servo."""
    st = gw.state()
    qw = np.asarray(st["waist_q"], dtype=float)
    qa_all = list(st["arm_q"])
    sl = _side_slice(side)
    hsl = _hand_slice(side)
    p_cur, _, _ = waist_arm_fk(side, qw, np.asarray(qa_all[sl], dtype=float), None)
    fk_h = hand_fk(side, np.asarray(st["hand_q"][hsl], dtype=float), mode=mode, hand_calib=hand_calib)
    p_tip, _, _ = waist_arm_fk(side, qw, np.asarray(qa_all[sl], dtype=float), ee_offset_wrist=fk_h["pinch_center"])
    if float(p_cur[2]) >= tz + 0.08:
        return True
    s = 1.0 if side == "left" else -1.0
    print(f"[{side}] Arm wrist z={p_cur[2]:+.3f}m tip_x={p_tip[0]:+.3f}m < table+{0.08:.2f}m -> behind-table lift sequence")
    seq = (
        ("pull_back",  [ 0.38, 0.40 * s, 0.10 * s, 0.98, 0.0, 0.0, 0.0], 0.36),
        ("out_side",   [ 0.38, 1.35 * s, 0.10 * s, 0.98, 0.0, 0.0, 0.0], 0.36),
        ("lift_side",  [-0.45, 1.35 * s, 0.10 * s, 0.55, 0.0, 0.0, 0.0], 0.36),
        ("ready_high", [-0.95, 0.55 * s, 0.00,     0.85, 0.0, 0.0, 0.0], 0.36),
    )
    for lbl, qt, spd in seq:
        st_cur = gw.state()
        arm = list(st_cur["arm_q"])
        arm[sl] = [float(x) for x in qt]
        res = gw.arm_move(arm, speed=spd, timeout_s=25.0)
        print(f"  [{side}] {lbl}: {res}")
        if not res.get("ok"):
            return False
    return True


def retract_to_rest(gw: GatewayClient, side: str, tz: float) -> bool:
    """Safely retract arm AROUND the outside (left for left arm, right for right arm) to rest."""
    sl = _side_slice(side)
    s = 1.0 if side == "left" else -1.0
    lo_a, hi_a = joint_limits(side)
    res_h = gw.arm_hold()
    print(f"[{side}] retract arm_hold: {res_h}")
    st = gw.state()
    qw = np.asarray(st["waist_q"], dtype=float)
    qa = np.asarray(st["arm_q"][sl], dtype=float)
    p_wr, _, _ = waist_arm_fk(side, qw, qa, None)
    if float(p_wr[0]) < 0.08 and abs(float(p_wr[1])) < 0.25 and float(p_wr[2]) < float(tz) + 0.02 and abs(float(qw[0])) < 0.08:
        print(f"[{side}] already at rest (wr={np.round(p_wr,3).tolist()}, waist_yaw={qw[0]:+.3f})")
        return True

    if float(p_wr[2]) < float(tz) - 0.02:
        # Arm is BELOW the tabletop -> NEVER lift straight up into the table underside!
        # Pull straight back low behind the table, then to rest.
        print(f"[{side}] wrist z={p_wr[2]:+.3f}m is BELOW table z={tz:+.3f}m -> low pull_back -> rest (NO vert_up!)")
        for lbl, qt in (
            ("pull_back", [0.38, 0.40 * s, 0.10 * s, 0.98, 0.0, 0.0, 0.0]),
            ("rest",      [0.29, 0.14 * s, 0.00,     0.98, 0.0, 0.0, 0.0]),
        ):
            arm = list(gw.state()["arm_q"])
            arm[sl] = [float(x) for x in qt]
            res = gw.arm_move(arm, speed=0.30, timeout_s=25.0)
            print(f"  [{side}] retract {lbl}: {res}")
            if not res.get("ok"):
                return False
        return True

    print(f"[{side}] retracting around {'LEFT' if side=='left' else 'RIGHT'} side from wr={np.round(p_wr,3).tolist()} waist_yaw={qw[0]:+.3f}")
    if float(p_wr[2]) < float(tz) + 0.12 and float(p_wr[0]) > 0.05:
        q_vert = np.array([
            min(float(qa[0]), -0.35),
            max(float(qa[1]) * s, 0.40) * s,
            float(qa[2]) * 0.6,
            min(float(qa[3]), 0.15),
            float(qa[4]) * 0.8,
            float(qa[5]) * 0.6,
            float(qa[6]) * 0.5,
        ], dtype=float)
        q_vert = np.clip(q_vert, lo_a, hi_a)
        arm_v = list(gw.state()["arm_q"])
        arm_v[sl] = [float(x) for x in q_vert]
        res_v = gw.arm_move(arm_v, speed=0.28, timeout_s=25.0)
        print(f"  [{side}] retract vert_up: {res_v}")
        if not res_v.get("ok"):
            return False

    # Swing wide out around the outside while high
    arm_ol = list(gw.state()["arm_q"])
    arm_ol[sl] = [0.10, 1.35 * s, 0.10 * s, 0.15, 0.0, 0.0, 0.0]
    res_ol = gw.arm_move(arm_ol, speed=0.36, timeout_s=25.0)
    print(f"  [{side}] retract out_side_high: {res_ol}")
    if not res_ol.get("ok"):
        return False

    # Return waist yaw to 0 cleanly while arm is high and wide outside the table
    qw_cur = np.asarray(gw.state()["waist_q"], dtype=float)
    if abs(float(qw_cur[0])) > 0.03:
        res_w = gw.waist_move([0.0, 0.0, 0.0], speed=0.32, timeout_s=25.0)
        print(f"  [{side}] retract waist_zero: {res_w}")
        if not res_w.get("ok"):
            return False

    for lbl, qt in (
        ("out_side_low", [0.38, 1.35 * s, 0.10 * s, 0.98, 0.0, 0.0, 0.0]),
        ("pull_back",    [0.38, 0.40 * s, 0.10 * s, 0.98, 0.0, 0.0, 0.0]),
        ("rest",         [0.29, 0.14 * s, 0.00,     0.98, 0.0, 0.0, 0.0]),
    ):
        arm = list(gw.state()["arm_q"])
        arm[sl] = [float(x) for x in qt]
        res = gw.arm_move(arm, speed=0.36, timeout_s=25.0)
        print(f"  [{side}] retract {lbl}: {res}")
        if not res.get("ok"):
            return False
    return True


def solve_flat_back_start_pose(
    side: str,
    target_xy_pelvis: np.ndarray,
    object_long_axis_xy_pelvis: np.ndarray,
    q_open: np.ndarray,
    target_width_m: float,
    table_z: float,
    mode: str,
    hand_calib: Optional[dict],
    tilt_deg: float = 12.0,
    tip_clear_z_m: float = 0.007,
) -> dict:
    """Search waist yaw + pinch sign for flat back-of-hand grasp covering open & closed heights."""
    s = 1.0 if side == "left" else -1.0
    lo_a, hi_a = joint_limits(side)
    q_ref = np.array([0.16, 0.16, 0.62 if mode == "tripod" else 0.18, 0.62 if mode == "tripod" else 0.54, 0.56 if mode == "tripod" else 0.44, float(q_open[5])], dtype=float)
    _, R_main, meta = solve_flat_back_grasp_wrist_pose(
        side, target_xy_pelvis, object_long_axis_xy_pelvis, q_open, q_ref, table_z,
        mode=mode, hand_calib=hand_calib, tilt_deg=tilt_deg, tip_clear_z_m=tip_clear_z_m,
    )
    ori_cands = [
        (R_main, meta["u_xy"]),
        (meta["alt_R"], meta["alt_u_xy"]),
    ]
    q_seed = np.array([-0.20, 0.35 * s, 0.0, 0.70, 1.20 * s, 0.0, 0.0], dtype=float)
    best = None
    for R_pel, u_pel in ori_cands:
        sched = build_flat_back_differential_schedule(
            side, mode, R_pel, u_pel, q_open, target_width_m, table_z, target_xy_pelvis,
            hand_calib=hand_calib, n_steps=45, alpha_contact=0.72,
            opp_pad_bias_m=0.001, squeeze_overtravel_m=0.010, tip_clear_z_m=tip_clear_z_m,
        )
        p_w_open = sched["p_wrist_steps"][0]
        p_w_cls = sched["p_wrist_steps"][-1]
        for wy_deg in range(-24, 25, 4):
            wy = math.radians(float(wy_deg))
            qw = np.array([wy, 0.0, 0.0], dtype=float)
            Rw = waist_rotation(qw)
            RwT = Rw.T
            ik_o = solve_ik(side, RwT @ p_w_open, RwT @ R_pel, q_seed)
            if not ik_o[1].get("converged"):
                continue
            ik_c = solve_ik(side, RwT @ p_w_cls, RwT @ R_pel, ik_o[0])
            if not ik_c[1].get("converged"):
                continue
            qa_o = np.asarray(ik_o[0], dtype=float)
            qa_c = np.asarray(ik_c[0], dtype=float)
            margin = float(min(
                np.min(np.minimum(qa_o - lo_a, hi_a - qa_o)),
                np.min(np.minimum(qa_c - lo_a, hi_a - qa_c)),
            ))
            sh_out = float(s * qa_o[1])
            score = margin - 0.015 * abs(float(wy_deg)) - (1.0 if sh_out < 0.08 else 0.0)
            if best is None or score > best[0]:
                best = (score, {
                    "ok": margin >= 0.06,
                    "waist_q": qw,
                    "waist_yaw_deg": float(wy_deg),
                    "arm_q": qa_o,
                    "arm_q_closed": qa_c,
                    "R_wrist_pelvis": R_pel,
                    "u_xy_pelvis": u_pel,
                    "p_wrist_open_pelvis": p_w_open,
                    "p_wrist_closed_pelvis": p_w_cls,
                    "sh_roll_out": sh_out,
                    "margin_rad": round(margin, 3),
                    "palm_down_dot": meta["palm_down_dot"],
                    "tilt_deg": float(tilt_deg),
                    "sched": sched,
                })
    if best is None:
        return {"ok": False, "reason": "no_flat_back_ik_solution"}
    return best[1]


def _execute_live_target(
    gw: GatewayClient,
    obs: HeadD435Provider,
    env_map: dict,
    hand_calib,
    force_est: ForceContactEstimator,
    side: str,
    target_type: str,
    mode: str,
    out_dir: Path,
    dry_run: bool = False,
) -> int:
    import copy

    sl = _side_slice(side)
    hsl = _hand_slice(side)
    hc_dict = hand_calib.to_dict()
    env_tz = float(env_map["table_slab"]["z_top"])
    if not dry_run:
        # Always start from a clean retracted rest pose (retracting AROUND the outside!)
        if not retract_to_rest(gw, side, env_tz):
            print(f"[{target_type}] ERROR: initial retract_to_rest failed; holding safely.")
            return 2
        time.sleep(0.35)

    frame = obs.capture()
    st_obs = gw.state()
    R_w_cur = waist_rotation(st_obs["waist_q"])
    plane = fit_table_plane_ransac(frame["depth_m"], frame["intrinsics"], T_torso_from_opt=frame["T_torso_from_opt"])
    det = track_tabletop_target(
        frame["rgb"], frame["depth_m"], frame["intrinsics"], frame["T_torso_from_opt"], plane, target_type
    )
    save_tracker_overlay(frame["rgb"], det, out_dir / f"cc_ahc_{target_type}_detect.jpg")
    print(f"[{target_type}] DET: {det}")
    if det.get("com_method"):
        print(f"[{target_type}] COM_REFINE method={det['com_method']} delta_mm={det.get('com_delta_mm')} top_pts={det.get('com_top_pts')}")
    if not det.get("found"):
        return 3

    q_mid, _ = build_hand_pregrasp_and_close_q(side, det["width_m"], mode=mode, hand_calib=hc_dict)
    hw_off = LIVE_HW_CONTACT_OFFSET.get(side, (0.0, 0.0))
    if mode == "tripod" and target_type == "white_charger":
        q_wide_open = np.array([0.16, 0.90, 0.90, 0.90, 0.84, float(q_mid[5])], dtype=float)
        grasp_z_off = 0.013
        include_ring = True
        opp_pad_bias = 0.0035
    elif mode == "tripod":
        # Natural pre-curved 3-finger precision tripod (~52 mm real HW span -> +13 mm air gap/side)
        q_wide_open = np.array([0.16, 0.16, 0.80, 0.80, 0.76, float(q_mid[5])], dtype=float)
        grasp_z_off = 0.010 if float(det.get("height_m", 0.008)) >= 0.012 else 0.009
        include_ring = False
        opp_pad_bias = 0.0035
    else:
        q_wide_open = np.array([0.16, 0.16, 0.18, 0.88, 0.88, float(q_mid[5])], dtype=float)
        grasp_z_off = 0.006
        include_ring = False
        opp_pad_bias = 0.0015

    tz = float(det["table_z_torso"])
    if not (-0.08 <= tz <= 0.08):
        print(f"  WARNING: live table_z={tz:+.4f} out of [-0.08, +0.08]; using env_map table_z={env_tz:+.4f}")
        tz = env_tz
    env_live = copy.deepcopy(env_map)
    env_live["table_slab"]["z_top"] = float(tz)
    env_live["table_slab"]["box"][5] = float(tz) + 0.015

    p_pel_raw = R_w_cur @ np.asarray(det["pos_torso"], dtype=float)
    la_pel = (R_w_cur @ np.array([det["long_axis_xy"][0], det["long_axis_xy"][1], 0.0], dtype=float))[:2]
    x_bias = -0.028 if target_type == "usb_plug" else 0.0
    y_bias = 0.010 if target_type == "usb_plug" else 0.0
    p_pel = np.array([float(p_pel_raw[0]) + x_bias, float(p_pel_raw[1]) + y_bias, float(tz + grasp_z_off)], dtype=float)

    plan = solve_start_waist_and_arm(side, p_pel, la_pel, q_mid, tz, mode, hc_dict, env_live)
    ctrl = DiffIKCBFController(env_live, hand_calib=hc_dict)
    _, q_close_sim = build_hand_pregrasp_and_close_q(side, max(0.010, det["width_m"] - 0.010), mode=mode, hand_calib=hc_dict)
    sim = ctrl.simulate_arc_compensated_close(
        side, plan["waist_q"], plan["arm_q"], q_mid, q_close_sim, plan["R_wrist_pelvis"], mode=mode, n_steps=60
    )
    print(
        f"[{target_type}] PLAN ok={plan['ok']} waist={plan['waist_yaw_deg']:+.1f}d "
        f"sh_out={plan['sh_roll_out']:+.3f} grasp_pel={np.round(p_pel,4).tolist()} "
        f"z_diff={plan['thumb_opp_z_diff_mm']:.2f}mm np_clr={sim['min_non_pinch_clr_mm']:.1f}mm "
        f"arc_drift={sim['max_compensated_drift_mm']:.2f}mm (vs uncomp {sim['max_uncompensated_drift_mm']:.1f}mm)"
    )
    n_close_steps = 34 if target_type == "usb_plug" else 44
    close_step_dt = 0.028 if target_type == "usb_plug" else 0.036
    sched = build_differential_close_schedule(
        side, mode, q_wide_open, q_mid, det["width_m"],
        hand_calib=hc_dict, n_steps=n_close_steps, alpha_contact=0.66,
        opp_pad_bias_m=opp_pad_bias, squeeze_overtravel_m=0.015,
        hw_q_offset=hw_off, include_ring=include_ring,
    )
    q_steps = sched["q_steps"]
    n_sched = len(q_steps)
    c_step = int(sched["contact_step"])
    q_c = q_steps[c_step - 1]
    q_end = q_steps[-1]
    dq_opp_c = float(q_wide_open[3] - q_c[3])
    dq_thm_c = float(q_wide_open[4] - q_c[4])
    dq_ratio = (dq_thm_c / dq_opp_c) if dq_opp_c > 1e-6 else 0.0
    print(
        f"[{target_type}] DIFF_SCHED N={n_sched} c_step={c_step} hw_off={hw_off} "
        f"r0=(opp={sched['r_opp_0']*1000:.1f},thm={sched['r_thm_0']*1000:.1f})mm -> "
        f"rc={sched['r_contact']*1000:.1f}mm -> rf={sched['r_final']*1000:.1f}mm | "
        f"open=({q_wide_open[3]:.3f},{q_wide_open[4]:.3f}) c_q=({q_c[3]:.3f},{q_c[4]:.3f}) "
        f"end_q=({q_end[3]:.3f},{q_end[4]:.3f}) dq_t/dq_f={dq_ratio:.2f}"
    )
    if dry_run:
        return 0 if plan["ok"] else 1
    if not plan["ok"]:
        print(f"[{target_type}] ERROR: safety gates failed; aborting before motion.")
        return 3

    R_grasp = plan["R_wrist_pelvis"]
    fk_mid = hand_fk(side, q_mid, mode=mode, hand_calib=hc_dict)
    p_obj = sched["p_obj"].copy()
    u_h = sched["u_h"].copy()

    try:
        # 0. Pre-shape hand WIDE OPEN (hardware-symmetric) while at rest
        hq_pre = np.asarray(st_obs["hand_q"], dtype=float)
        hq_pre[hsl] = np.clip(q_wide_open, 0.0, 1.0)
        gw.hand_cmd(hq_pre.tolist())
        time.sleep(0.30)

        # 0b. Raise arm around the outside to ready_high
        if not _lift_from_rest_if_needed(gw, side, tz, mode=mode, hand_calib=hc_dict):
            print(f"[{target_type}] ERROR: lift-from-rest aborted.")
            return 2

        # 1. Hover 8.0 cm above level-fingertip grasp pose
        hover_p = p_pel + np.array([0.0, 0.0, 0.080])
        ok, res = _servo_to_target(
            gw, ctrl, side, hover_p, R_grasp, q_wide_open, mode,
            allow_table_touch=False, pos_tol_m=0.015, rot_tol_deg=14.0, max_steps=320,
            waist_yaw_pref=float(plan["waist_q"][0]),
            ref_q_hand6=q_mid,
            max_lin_vel=0.24,
        )
        print(f"[{target_type}] hover: {ok} {res}")
        _save_snapshot(obs, out_dir / f"cc_ahc_{target_type}_hover.jpg")
        if not ok:
            return 2

        # 2. Vertical descent straight down onto mid-height CoM of object (dead-level fingertips!)
        touch_p = p_pel + np.array([0.0, 0.0, -0.002])
        ok, res = _servo_to_target(
            gw, ctrl, side, touch_p, R_grasp, q_wide_open, mode,
            allow_table_touch=True, pos_tol_m=0.005, rot_tol_deg=8.0, max_steps=220,
            waist_yaw_pref=float(plan["waist_q"][0]),
            touch_stop_g=0.0,
            ref_q_hand6=q_mid,
            max_lin_vel=0.15,
        )
        print(f"[{target_type}] descend: {ok} {res}")
        time.sleep(0.08)
        _save_snapshot(obs, out_dir / f"cc_ahc_{target_type}_bottom.jpg")
        if not ok:
            return 2

        # 3. Pure deterministic 4-finger kinematic differential close (FORCE_ACT logged only)
        st = gw.state()
        qw_cmd = np.asarray(st["waist_q"], dtype=float).copy()
        qw_cmd[1] = 0.0
        qw_cmd[2] = 0.0
        qa_cmd = np.asarray(st["arm_q"], dtype=float).copy()
        qa_meas = qa_cmd.copy()
        hq_all = np.asarray(st["hand_q"], dtype=float)
        lo_a, hi_a = joint_limits(side)

        p_lock, _, _ = waist_arm_fk(side, qw_cmd, qa_cmd[sl], ee_offset_wrist=fk_mid["pinch_center"])
        ee_offset_cur = p_obj.copy()
        q_urdf_steps = sched["q_urdf_steps"]
        qh_prev = q_wide_open.copy()
        qh_u_prev = q_urdf_steps[0].copy()

        close_base_df = None
        if st.get("hand_ang_raw") and st.get("hand_frc_raw"):
            close_base_df = force_est.residual(side, st["hand_ang_raw"][side], st["hand_frc_raw"][side])

        step_dt = max(ctrl.dt, close_step_dt)
        for step in range(1, n_sched + 1):
            t0 = time.perf_counter()
            qh_next = q_steps[step - 1].copy()
            qh_u_next = q_urdf_steps[step - 1].copy()

            _, R_wr, _ = waist_arm_fk(side, qw_cmd, qa_cmd[sl], None)
            fk_prev = hand_fk(side, qh_u_prev, mode=mode, hand_calib=hc_dict)
            fk_next = hand_fk(side, qh_u_next, mode=mode, hand_calib=hc_dict)
            dp_hand = fk_next["pinch_center"] - fk_prev["pinch_center"]
            dp_perp = dp_hand - float(np.dot(dp_hand, u_h)) * u_h
            ee_offset_cur = ee_offset_cur + dp_perp
            v_ff = -(R_wr @ dp_perp) / step_dt

            p_target_step = p_lock - R_wr @ (ee_offset_cur - p_obj)
            qw_n, qa_n, _ = ctrl.compute_step(
                side, qw_cmd, qa_cmd[sl], q_mid, p_target_step, R_grasp,
                mode=mode, v_ff_pelvis=v_ff, allow_table_touch=True,
                w_pos=12.0, w_rot=0.8, damping=0.04, max_lin_vel=0.22,
                waist_yaw_pref=float(plan["waist_q"][0]),
            )
            qa_n = np.clip(qa_n, qa_meas[sl] - 0.14, qa_meas[sl] + 0.14)
            qa_n = np.clip(qa_n, lo_a, hi_a)
            qw_cmd = qw_n
            qa_cmd[sl] = qa_n
            hq_all[hsl] = qh_next
            resp = gw.servo_step(qa_cmd.tolist(), qw_cmd.tolist(), hand_12=hq_all.tolist(), max_arm_vel=0.50)
            if not resp.get("ok") or resp.get("servo_fault"):
                print(f"[{target_type}] servo fault during close: {resp}")
                return 2
            qa_meas = np.asarray(resp["arm_q"], dtype=float)
            act_h = np.asarray(resp["hand_q"], dtype=float)[hsl]
            ang = resp.get("hand_ang_raw", {}).get(side)
            frc = resp.get("hand_frc_raw", {}).get(side)
            df_rel = None
            if ang and frc:
                df_cur = force_est.residual(side, ang, frc)
                if close_base_df is None:
                    close_base_df = df_cur.copy()
                df_rel = df_cur - close_base_df

            if step % 8 == 0 or step == c_step or step == n_sched:
                df_str = [round(float(x), 1) for x in df_rel] if df_rel is not None else None
                print(
                    f"  close s={step:2d}/{n_sched} cmd=({qh_next[3]:.3f},{qh_next[4]:.3f}) "
                    f"act=({act_h[3]:.3f},{act_h[4]:.3f}) ang={ang} df_rel={df_str}"
                )
            qh_prev = qh_next
            qh_u_prev = qh_u_next
            el = time.perf_counter() - t0
            if el < step_dt:
                time.sleep(step_dt - el)

        # Settle compliantly under hardware SetForce=350g limit (diagnostic logging only)
        time.sleep(0.28)
        st_hold = gw.state()
        act_hold = np.asarray(st_hold["hand_q"], dtype=float)[hsl]
        stall = act_hold - qh_prev
        df_h_str = None
        if st_hold.get("hand_ang_raw") and st_hold.get("hand_frc_raw") and close_base_df is not None:
            df_h = force_est.residual(side, st_hold["hand_ang_raw"][side], st_hold["hand_frc_raw"][side]) - close_base_df
            df_h_str = [round(float(x), 1) for x in df_h]
        print(
            f"  settled: ang={st_hold.get('hand_ang_raw', {}).get(side)} "
            f"cmd={np.round(qh_prev, 3).tolist()} stall={np.round(stall, 3).tolist()} df_rel={df_h_str}"
        )

        # 4. Lift +12 cm straight up, hold 1.0 s, capture lift.jpg for honest visual verification
        lift_p = p_lock + np.array([0.0, 0.0, 0.12])
        ok, res = _servo_to_target(
            gw, ctrl, side, lift_p, R_grasp, qh_prev, mode,
            allow_table_touch=False, pos_tol_m=0.025, rot_tol_deg=18.0, max_steps=180,
            waist_yaw_pref=float(plan["waist_q"][0]),
            ref_q_hand6=q_mid,
            max_lin_vel=0.24,
        )
        print(f"[{target_type}] lift: {ok} {res}")
        time.sleep(1.0)
        _save_snapshot(obs, out_dir / f"cc_ahc_{target_type}_lift.jpg")

        # 5. Gently lower 6 cm, open hand to release object cleanly, lift back +8 cm
        put_p = lift_p + np.array([0.0, 0.0, -0.06])
        _servo_to_target(
            gw, ctrl, side, put_p, R_grasp, qh_prev, mode,
            allow_table_touch=False, pos_tol_m=0.025, rot_tol_deg=18.0, max_steps=120,
            waist_yaw_pref=float(plan["waist_q"][0]),
            ref_q_hand6=q_mid,
            max_lin_vel=0.24,
        )
        hq_rel = np.asarray(gw.state()["hand_q"], dtype=float)
        hq_rel[hsl] = np.clip(q_wide_open, 0.0, 1.0)
        gw.hand_cmd(hq_rel.tolist())
        time.sleep(0.30)
        up_p = put_p + np.array([0.0, 0.0, 0.08])
        _servo_to_target(
            gw, ctrl, side, up_p, R_grasp, q_wide_open, mode,
            allow_table_touch=False, pos_tol_m=0.030, rot_tol_deg=20.0, max_steps=100,
            waist_yaw_pref=float(plan["waist_q"][0]),
            ref_q_hand6=q_mid,
            max_lin_vel=0.24,
        )
        return 0 if ok else 2
    finally:
        print(f"[{target_type}] Immediate outside retract to rest...")
        retract_to_rest(gw, side, tz)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("sim-verify", "dry-run", "live", "retract"), default="sim-verify")
    p.add_argument("--target", choices=("usb", "charger", "both"), default="both")
    p.add_argument("--host", default="192.168.123.164")
    p.add_argument("--port", type=int, default=18556)
    p.add_argument("--env-map", default=str(DEFAULT_ENV_MAP))
    p.add_argument("--hand-eye", default=str(DEFAULT_HAND_EYE))
    p.add_argument("--hand-calib", default=str(DEFAULT_HAND_CALIB))
    p.add_argument("--allow-uncalibrated", action="store_true")
    p.add_argument("--out-dir", default=str(DEFAULT_RUNS))
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    if args.mode == "sim-verify":
        return run_sim_verify(Path(args.env_map), out_dir)

    env_map = load_env_map(Path(args.env_map))
    gw = GatewayClient(args.host, args.port)
    if args.mode == "retract":
        tz = float(env_map["table_slab"]["z_top"])
        try:
            sides = ("left",) if args.target == "charger" else (("right",) if args.target == "usb" else ("left", "right"))
            ok_all = True
            for sd in sides:
                ok_all = retract_to_rest(gw, sd, tz) and ok_all
            return 0 if ok_all else 2
        finally:
            gw.close()

    hand_calib = load_hand_calibration(Path(args.hand_calib))
    if args.mode == "live" and not hand_calib.calibrated_live and not args.allow_uncalibrated:
        print("ERROR: hand_calibration.json is not live-calibrated yet! Run cc_ahc_calibrate.py --step all first.")
        return 2

    he_calib = load_calib(Path(args.hand_eye))
    force_est = ForceContactEstimator(hand_calib)
    obs = HeadD435Provider(gw, he_calib)

    order = []
    if args.target in ("usb", "both"):
        order.append(("right", "usb_plug", "tripod"))
    if args.target in ("charger", "both"):
        order.append(("left", "white_charger", "tripod"))

    try:
        for side, ttype, mode in order:
            rc = _execute_live_target(gw, obs, env_map, hand_calib, force_est, side, ttype, mode, out_dir, dry_run=(args.mode == "dry-run"))
            if rc != 0:
                return rc
    finally:
        gw.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
