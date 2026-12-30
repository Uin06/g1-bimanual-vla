"""Dual-arm autonomous pickup and closed-loop 3D visual-servoed USB-A insertion.

Sequence:
  Phase 1: Sequential dual pickup with exact verified CC-AHC parameters:
           - Left  arm (4-finger caging): white USB-A charger (female port facing -Y / right).
           - Right arm (3-finger tripod): upright blue USB-A drive (silver plug facing +Y / left).
  Phase 2: Chest-front coaxial staging in D435i center FOV (waist = 0 deg).
  Phase 3: Closed-loop relative 3D visual servoing (p_socket_3d - p_plug_tip_3d in same RGB-D frame).
  Phase 4: Coaxial +Y insertion + 10-point (X, Z) micro-spiral peg-in-hole search.
  Phase 5: Lockstep gentle lower onto desk, dual release, and dual outside retract to rest.
"""

import argparse
import copy
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from cc_ahc_grasp import (
    DEFAULT_ENV_MAP,
    DEFAULT_HAND_CALIB,
    DEFAULT_HAND_EYE,
    DEFAULT_RUNS,
    HeadD435Provider,
    _hand_slice,
    _side_slice,
    retract_to_rest,
    solve_start_waist_and_arm,
)
from diff_ik_cbf import DiffIKCBFController, waist_arm_fk, waist_rotation
from env_map import load_env_map
from force_contact import ForceContactEstimator, load_hand_calibration
from g1_kinematics import forward_kinematics, joint_limits, load_calib, rot_to_rotvec, solve_ik
from gateway_client import GatewayClient
from inspire_kinematics import (
    LIVE_HW_CONTACT_OFFSET,
    build_differential_close_schedule,
    build_hand_pregrasp_and_close_q,
    hand_fk,
    solve_pronated_grasp_wrist_pose,
)
from perception_tracker import _blue_usb_mask, _green_table_mask, track_tabletop_target
from table_geometry import fit_table_plane_ransac


SPIRAL_OFFSETS_XZ_M: List[Tuple[float, float]] = [
    (0.0, 0.0025),
    (0.0, -0.0025),
    (0.0025, 0.0),
    (-0.0025, 0.0),
    (0.0025, 0.0025),
    (-0.0025, -0.0025),
    (0.0025, -0.0025),
    (-0.0025, 0.0025),
    (0.0, 0.0045),
    (0.0, -0.0045),
]


Q_SHOW_LEFT = np.array([-0.600, 0.633, -0.664, 0.467, -0.136, -0.639, -0.599], dtype=float)


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def detect_socket_slot_in_wrist_frame(
    rgb_bgr: np.ndarray,
    depth_m: np.ndarray,
    intr: Dict[str, float],
    T_torso_from_opt: np.ndarray,
    R_w: np.ndarray,
    p_L_wr: np.ndarray,
    R_L_wr: np.ndarray,
    p_L_pinch: np.ndarray,
    out_overlay: Optional[Path] = None,
) -> dict:
    """Detect the white charger's USB-A female slot face normal and offset in rigid left-wrist frame."""
    h_img, w_img = rgb_bgr.shape[:2]
    fx, fy = float(intr["fx"]), float(intr["fy"])
    cx = float(intr.get("ppx", intr.get("cx", w_img * 0.5)))
    cy = float(intr.get("ppy", intr.get("cy", h_img * 0.5)))

    hsv = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2HSV)
    valid_d = np.isfinite(depth_m) & (depth_m > 0.25) & (depth_m < 0.68)
    white_m = (hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 165) & valid_d
    vs, us = np.where(white_m)
    if us.size < 40:
        return {"ok": False, "slot_found": False, "n_face_pts": int(us.size)}

    zs = depth_m[vs, us]
    popt = np.stack([(us - cx) * zs / fx, (vs - cy) * zs / fy, zs], axis=1)
    pt = (T_torso_from_opt[:3, :3] @ popt.T).T + T_torso_from_opt[:3, 3]
    pp = (R_w @ pt.T).T
    keep = np.linalg.norm(pp - p_L_pinch, axis=1) < 0.048
    pf = pp[keep]
    uf, vf = us[keep], vs[keep]
    if pf.shape[0] < 40:
        return {"ok": False, "slot_found": False, "n_face_pts": int(pf.shape[0])}

    # Fit 3D SVD plane to white charger face points, orient normal toward camera
    p_face_mean = pf.mean(axis=0)
    _, _, vt = np.linalg.svd(pf - p_face_mean, full_matrices=False)
    n_face_pel = vt[-1].copy()
    n_face_pel /= max(float(np.linalg.norm(n_face_pel)), 1e-8)
    cam_pos_pel = R_w @ T_torso_from_opt[:3, 3]
    if float(np.dot(n_face_pel, cam_pos_pel - p_face_mean)) < 0.0:
        n_face_pel = -n_face_pel

    # Find dark rectangular USB-A slot strictly inside the closed white face mask
    face_mask_2d = np.zeros((h_img, w_img), dtype=np.uint8)
    face_mask_2d[vf, uf] = 255
    closed_2d = cv2.morphologyEx(face_mask_2d, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    interior_2d = cv2.erode(closed_2d, np.ones((3, 3), np.uint8), iterations=2)
    face_v_med = float(np.median(hsv[vf, uf, 2]))
    v_thresh = max(40.0, face_v_med - 35.0)
    dark_slot = ((interior_2d > 0) & (hsv[:, :, 2] < v_thresh)).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(dark_slot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    u_fc, v_fc = float(np.mean(uf)), float(np.mean(vf))
    best_slot = None
    for c in cnts:
        area = float(cv2.contourArea(c))
        if not (10.0 <= area <= 600.0):
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        short_s = max(min(rw, rh), 1e-3)
        long_s = max(rw, rh)
        aspect = long_s / short_s
        if aspect < 1.15:
            continue
        M = cv2.moments(c)
        if M["m00"] < 1e-3:
            continue
        cu = M["m10"] / M["m00"]
        cv_px = M["m01"] / M["m00"]
        dist = math.hypot(cu - u_fc, cv_px - v_fc)
        if best_slot is None or dist < best_slot[0]:
            best_slot = (dist, cu, cv_px, area, aspect)

    slot_found = best_slot is not None
    slot_offset_in_L_wr = np.zeros(3, dtype=float)
    p_slot_pel = p_face_mean.copy()
    if slot_found:
        _, su, sv, _, _ = best_slot
        ray_opt = np.array([(su - cx) / fx, (sv - cy) / fy, 1.0], dtype=float)
        ray_pel = R_w @ (T_torso_from_opt[:3, :3] @ ray_opt)
        denom = float(np.dot(n_face_pel, ray_pel))
        if abs(denom) > 1e-5:
            s_hit = float(np.dot(n_face_pel, p_face_mean - cam_pos_pel)) / denom
            if 0.15 <= s_hit <= 1.0:
                p_slot_pel = cam_pos_pel + s_hit * ray_pel
                slot_offset_in_L_wr = np.clip(R_L_wr.T @ (p_slot_pel - p_face_mean), -0.010, 0.010)
            else:
                slot_found = False
        else:
            slot_found = False

    n_slot_in_L_wr = R_L_wr.T @ n_face_pel
    n_slot_in_L_wr /= max(float(np.linalg.norm(n_slot_in_L_wr)), 1e-8)

    if out_overlay is not None:
        vis = rgb_bgr.copy()
        vis[vf, uf] = (0, 220, 0)
        if slot_found:
            cv2.circle(vis, (int(round(best_slot[1])), int(round(best_slot[2]))), 6, (0, 0, 255), -1)
        off_mm = np.round(slot_offset_in_L_wr * 1000.0, 1).tolist()
        n_str = np.round(n_slot_in_L_wr, 2).tolist()
        txt = f"slot={int(slot_found)} n_pts={pf.shape[0]} off_mm={off_mm} n_wr={n_str}"
        cv2.putText(vis, txt, (10, vis.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, txt, (10, vis.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 1, cv2.LINE_AA)
        out_overlay.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_overlay), vis)

    return {
        "ok": True,
        "slot_found": slot_found,
        "n_slot_in_L_wr": n_slot_in_L_wr,
        "slot_offset_in_L_wr": slot_offset_in_L_wr,
        "n_face_pts": int(pf.shape[0]),
    }


def estimate_dual_wrench(
    st: dict,
    tau_l0: np.ndarray,
    tau_r0: np.ndarray,
    fk_ml_pc: np.ndarray,
    fk_mr_pc: np.ndarray,
    lam: float = 0.08,
) -> dict:
    """Estimate cooperative dual-arm end-effector wrench in pelvis frame via damped Jacobian transpose inverse."""
    qw = np.asarray(st["waist_q"], dtype=float)
    qa = np.asarray(st["arm_q"], dtype=float)
    tau = np.asarray(st["arm_tau"], dtype=float)
    R_w = waist_rotation(qw)
    R_blk = np.zeros((6, 6), dtype=float)
    R_blk[:3, :3] = R_w
    R_blk[3:, 3:] = R_w

    _, _, J_l_t = forward_kinematics("left", qa[_side_slice("left")], fk_ml_pc)
    _, _, J_r_t = forward_kinematics("right", qa[_side_slice("right")], fk_mr_pc)
    J_l = R_blk @ J_l_t
    J_r = R_blk @ J_r_t

    dtau_l = tau[_side_slice("left")] - np.asarray(tau_l0, dtype=float)
    dtau_r = tau[_side_slice("right")] - np.asarray(tau_r0, dtype=float)
    reg = (lam ** 2) * np.eye(6, dtype=float)
    w_l = np.linalg.solve(J_l @ J_l.T + reg, J_l @ dtau_l)
    w_r = np.linalg.solve(J_r @ J_r.T + reg, J_r @ dtau_r)
    return {
        "f_l": w_l[:3],
        "m_l": w_l[3:],
        "f_r": w_r[:3],
        "m_r": w_r[3:],
        "Fx": float(0.5 * (w_r[0] - w_l[0])),
        "Fy": float(0.5 * (w_r[1] - w_l[1])),
        "Fz": float(0.5 * (w_r[2] - w_l[2])),
        "Mx": float(0.5 * (w_r[3] - w_l[3])),
        "Mz": float(0.5 * (w_r[5] - w_l[5])),
        "dtau_tot": float(np.linalg.norm(dtau_r) + np.linalg.norm(dtau_l)),
    }


def _other_side(side: str) -> str:
    return "right" if side == "left" else "left"


def _resolve_table_z(plane: Optional[dict], env_tz: float) -> float:
    """Trust live RANSAC table_z_torso when well-supported and within sane pelvis height."""
    if plane is not None and plane.get("table_z_torso") is not None:
        tz_live = float(plane["table_z_torso"])
        inliers = int(plane.get("inlier_count", plane.get("inliers", plane.get("n_inliers", 0))))
        ratio = float(plane.get("inlier_ratio", 0.0))
        if (inliers >= 1500 or ratio >= 0.15) and (-0.08 <= tz_live <= 0.08):
            return tz_live
        print(f"WARNING: live table_z={tz_live:+.4f} (inliers={inliers}, ratio={ratio:.3f}) rejected; using env_map={env_tz:+.4f}")
    return float(env_tz)


def _save_rgb(obs: HeadD435Provider, out_path: Path) -> None:
    try:
        fr = obs.capture()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), fr["rgb"])
        print(f"  saved {out_path.name}")
    except Exception as e:
        print(f"  WARNING: failed to save {out_path.name}: {e}")


def _lift_arm_holding_other(
    gw: GatewayClient,
    side: str,
    tz: float,
    mode: str,
    hand_calib: dict,
    hold_other_arm7: Optional[np.ndarray] = None,
    hold_other_hand6: Optional[np.ndarray] = None,
) -> bool:
    """Safely raise hanging arm behind the wide tabletop while locking the opposite arm."""
    st = gw.state()
    qw = np.asarray(st["waist_q"], dtype=float)
    qa_all = np.asarray(st["arm_q"], dtype=float)
    sl = _side_slice(side)
    osl = _side_slice(_other_side(side))
    hsl = _hand_slice(side)
    ohsl = _hand_slice(_other_side(side))

    p_cur, _, _ = waist_arm_fk(side, qw, qa_all[sl], None)
    fk_h = hand_fk(side, np.asarray(st["hand_q"][hsl], dtype=float), mode=mode, hand_calib=hand_calib)
    p_tip, _, _ = waist_arm_fk(side, qw, qa_all[sl], ee_offset_wrist=fk_h["pinch_center"])
    if float(p_cur[2]) >= tz + 0.08:
        return True

    s = 1.0 if side == "left" else -1.0
    print(f"[{side}] Arm wrist z={p_cur[2]:+.3f}m tip_x={p_tip[0]:+.3f}m -> behind-table lift (other locked={hold_other_arm7 is not None})")
    seq = (
        ("pull_back",  [ 0.38, 0.40 * s, 0.10 * s, 0.98, 0.0, 0.0, 0.0], 0.36),
        ("out_side",   [ 0.38, 1.35 * s, 0.10 * s, 0.98, 0.0, 0.0, 0.0], 0.36),
        ("lift_side",  [-0.45, 1.35 * s, 0.10 * s, 0.55, 0.0, 0.0, 0.0], 0.36),
        ("ready_high", [-0.95, 0.55 * s, 0.00,     0.85, 0.0, 0.0, 0.0], 0.36),
    )
    for lbl, qt, spd in seq:
        st_cur = gw.state()
        arm = np.asarray(st_cur["arm_q"], dtype=float)
        arm[sl] = [float(x) for x in qt]
        if hold_other_arm7 is not None:
            arm[osl] = np.asarray(hold_other_arm7, dtype=float)
        if hold_other_hand6 is not None:
            hq = np.asarray(st_cur["hand_q"], dtype=float)
            hq[ohsl] = np.asarray(hold_other_hand6, dtype=float)
            gw.hand_cmd(hq.tolist())
        res = gw.arm_move(arm.tolist(), speed=spd, timeout_s=25.0)
        print(f"  [{side}] {lbl}: {res}")
        if not res.get("ok"):
            return False
    return True


def _servo_arm_holding_other(
    gw: GatewayClient,
    ctrl: DiffIKCBFController,
    side: str,
    target_pinch_pelvis: np.ndarray,
    target_R_wrist_pelvis: np.ndarray,
    q_hand6: np.ndarray,
    mode: str,
    hold_other_arm7: Optional[np.ndarray] = None,
    hold_other_hand6: Optional[np.ndarray] = None,
    allow_table_touch: bool = False,
    pos_tol_m: float = 0.012,
    rot_tol_deg: float = 12.0,
    max_steps: int = 260,
    waist_yaw_pref: float = 0.0,
    ref_q_hand6: Optional[np.ndarray] = None,
    max_lin_vel: float = 0.22,
    enable_z_trim_all: bool = False,
    w_pos: float = 10.0,
    w_rot: float = 1.0,
    lock_waist: bool = False,
) -> Tuple[bool, dict]:
    """Stream 50 Hz Diff-IK-CBF on `side` while rigidly locking the opposite arm and hand."""
    q_ref = np.asarray(q_hand6 if ref_q_hand6 is None else ref_q_hand6, dtype=float)
    st = gw.state()
    qw_cmd = np.asarray(st["waist_q"], dtype=float).copy()
    qw_cmd[1] = 0.0
    qw_cmd[2] = 0.0
    qw_lock = qw_cmd.copy()
    qa_cmd = np.asarray(st["arm_q"], dtype=float).copy()
    qa_meas = qa_cmd.copy()
    hq_all = np.asarray(st["hand_q"], dtype=float).copy()

    sl = _side_slice(side)
    osl = _side_slice(_other_side(side))
    hsl = _hand_slice(side)
    ohsl = _hand_slice(_other_side(side))

    hq_all[hsl] = np.clip(q_hand6, 0.0, 1.0)
    if hold_other_arm7 is not None:
        qa_cmd[osl] = np.asarray(hold_other_arm7, dtype=float)
    if hold_other_hand6 is not None:
        hq_all[ohsl] = np.clip(np.asarray(hold_other_hand6, dtype=float), 0.0, 1.0)

    fk_h = hand_fk(side, q_ref, mode=mode, hand_calib=ctrl.hand_calib)
    lo_a, hi_a = joint_limits(side)
    p_trim = np.zeros(3, dtype=float)
    last_info: dict = {}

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
            w_pos=w_pos,
            w_rot=w_rot,
            max_lin_vel=max_lin_vel,
            waist_yaw_pref=waist_yaw_pref,
        )
        if lock_waist:
            qw_next = qw_lock.copy()
        alpha_s = 0.72
        qw_next = qw_cmd + alpha_s * (qw_next - qw_cmd)
        qa_next = qa_cmd[sl] + alpha_s * (qa_next - qa_cmd[sl])
        qa_next = np.clip(qa_next, qa_meas[sl] - 0.14, qa_meas[sl] + 0.14)
        qa_next = np.clip(qa_next, lo_a, hi_a)
        qw_cmd = qw_next
        qa_cmd[sl] = qa_next
        if hold_other_arm7 is not None:
            qa_cmd[osl] = np.asarray(hold_other_arm7, dtype=float)

        resp = gw.servo_step(qa_cmd.tolist(), qw_cmd.tolist(), hand_12=hq_all.tolist(), max_arm_vel=0.55, max_waist_vel=0.35)
        if not resp.get("ok") or resp.get("servo_fault"):
            return False, {"reason": resp.get("servo_fault") or resp.get("error"), "step": step}

        qw_meas = np.asarray(resp["waist_q"], dtype=float)
        qa_meas = np.asarray(resp["arm_q"], dtype=float)
        p_m, R_m, _ = waist_arm_fk(side, qw_meas, qa_meas[sl], ee_offset_wrist=fk_h["pinch_center"])
        e_meas = target_pinch_pelvis - p_m
        if (not allow_table_touch) and info["pos_err_mm"] < 28.0:
            p_trim = np.clip(p_trim + 0.06 * e_meas, -0.045, 0.045)
            if not enable_z_trim_all:
                p_trim[2] = float(np.clip(p_trim[2], 0.0, 0.045))

        meas_pos_err_mm = float(np.linalg.norm(e_meas)) * 1000.0
        meas_rot_err_deg = math.degrees(float(np.linalg.norm(rot_to_rotvec(target_R_wrist_pelvis @ R_m.T))))
        info["meas_pos_err_mm"] = round(meas_pos_err_mm, 2)
        info["meas_rot_err_deg"] = round(meas_rot_err_deg, 2)
        info["p_trim_mm"] = [round(float(x) * 1000.0, 1) for x in p_trim]
        info["p_meas"] = [round(float(x), 4) for x in p_m]
        last_info = info

        if allow_table_touch:
            reached = (meas_pos_err_mm <= pos_tol_m * 1000.0 and meas_rot_err_deg <= rot_tol_deg) or (
                step >= 45 and info["pos_err_mm"] <= 4.5 and info["rot_err_deg"] <= 4.0 and meas_pos_err_mm <= 28.0
            )
        elif enable_z_trim_all:
            reached = (meas_pos_err_mm <= pos_tol_m * 1000.0 and meas_rot_err_deg <= rot_tol_deg) or (
                step >= 90 and info["pos_err_mm"] <= 4.5 and meas_pos_err_deg <= max(pos_tol_m * 1000.0 + 4.0, 9.0)
            )
        else:
            reached = (meas_pos_err_mm <= pos_tol_m * 1000.0 and meas_rot_err_deg <= rot_tol_deg) or (
                step >= 65 and info["pos_err_mm"] <= 3.0 and info["rot_err_deg"] <= 4.0 and meas_pos_err_mm <= 32.0
            )
        if reached:
            return True, {"reason": "reached", "info": info, "step": step, "qa_cmd": qa_cmd.copy(), "qa_meas": qa_meas.copy(), "p_meas": p_m.copy()}

        el = time.perf_counter() - t0
        if el < ctrl.dt:
            time.sleep(ctrl.dt - el)
    return False, {"reason": "max_steps", "last_info": last_info, "qa_cmd": qa_cmd.copy(), "qa_meas": qa_meas.copy()}


def _servo_both_arms_lockstep(
    gw: GatewayClient,
    ctrl: DiffIKCBFController,
    p_l_target: np.ndarray,
    R_l: np.ndarray,
    qh_l: np.ndarray,
    qmid_l: np.ndarray,
    p_r_target: np.ndarray,
    R_r: np.ndarray,
    qh_r: np.ndarray,
    qmid_r: np.ndarray,
    steps: int = 60,
    max_lin_vel: float = 0.14,
    w_pos: float = 16.0,
    w_rot: float = 1.0,
    early_tol_mm: float = 1.8,
    early_tol_deg: float = 1.8,
    min_steps: int = 12,
) -> bool:
    """Simultaneously move both arms in lockstep (waist locked to 0) preserving relative pose."""
    st = gw.state()
    qw_lock = np.array([0.0, 0.0, 0.0], dtype=float)
    qa_cmd = np.asarray(st["arm_q"], dtype=float).copy()
    qa_meas = qa_cmd.copy()
    hq_all = np.zeros(12, dtype=float)
    hq_all[_hand_slice("left")] = np.clip(qh_l, 0.0, 1.0)
    hq_all[_hand_slice("right")] = np.clip(qh_r, 0.0, 1.0)
    sl_l, sl_r = _side_slice("left"), _side_slice("right")
    lo_l, hi_l = joint_limits("left")
    lo_r, hi_r = joint_limits("right")

    for step in range(steps):
        t0 = time.perf_counter()
        _, ql_n, il = ctrl.compute_step(
            "left", qw_lock, qa_cmd[sl_l], qmid_l, p_l_target, R_l,
            mode="tripod", allow_table_touch=True, w_pos=w_pos, w_rot=w_rot,
            max_lin_vel=max_lin_vel, waist_yaw_pref=0.0,
        )
        _, qr_n, ir = ctrl.compute_step(
            "right", qw_lock, qa_cmd[sl_r], qmid_r, p_r_target, R_r,
            mode="tripod", allow_table_touch=True, w_pos=w_pos, w_rot=w_rot,
            max_lin_vel=max_lin_vel, waist_yaw_pref=0.0,
        )
        ql_n = np.clip(0.72 * ql_n + 0.28 * qa_cmd[sl_l], qa_meas[sl_l] - 0.12, qa_meas[sl_l] + 0.12)
        qr_n = np.clip(0.72 * qr_n + 0.28 * qa_cmd[sl_r], qa_meas[sl_r] - 0.12, qa_meas[sl_r] + 0.12)
        qa_cmd[sl_l] = np.clip(ql_n, lo_l, hi_l)
        qa_cmd[sl_r] = np.clip(qr_n, lo_r, hi_r)
        resp = gw.servo_step(qa_cmd.tolist(), qw_lock.tolist(), hand_12=hq_all.tolist(), max_arm_vel=0.40, max_waist_vel=0.20)
        if not resp.get("ok") or resp.get("servo_fault"):
            print(f"[lockstep] servo fault: {resp}")
            return False
        qa_meas = np.asarray(resp["arm_q"], dtype=float)
        if (
            step + 1 >= min_steps
            and il["pos_err_mm"] <= early_tol_mm
            and ir["pos_err_mm"] <= early_tol_mm
            and il["rot_err_deg"] <= early_tol_deg
            and ir["rot_err_deg"] <= early_tol_deg
        ):
            break
        el = time.perf_counter() - t0
        if el < ctrl.dt:
            time.sleep(ctrl.dt - el)
    return True


def _pickup_single(
    gw: GatewayClient,
    obs: HeadD435Provider,
    env_map: dict,
    force_est: ForceContactEstimator,
    hc_dict: dict,
    side: str,
    target_type: str,
    tz: float,
    park_pos_pel: np.ndarray,
    hold_other_arm7: Optional[np.ndarray],
    hold_other_hand6: Optional[np.ndarray],
    out_dir: Path,
    tag_prefix: str,
    fallback_det: Optional[dict] = None,
    park_arm_q7: Optional[np.ndarray] = None,
) -> Optional[dict]:
    """Execute one verified CC-AHC pickup and park smoothly above the table."""
    sl = _side_slice(side)
    osl = _side_slice(_other_side(side))
    hsl = _hand_slice(side)
    ohsl = _hand_slice(_other_side(side))
    mode = "tripod"

    det = {"found": False}
    plane_used: Optional[dict] = None
    st_obs = gw.state()
    for try_i in range(3):
        frame = obs.capture()
        st_obs = gw.state()
        R_w_cur = waist_rotation(st_obs["waist_q"])
        plane = fit_table_plane_ransac(frame["depth_m"], frame["intrinsics"], T_torso_from_opt=frame["T_torso_from_opt"])
        cand = track_tabletop_target(
            frame["rgb"], frame["depth_m"], frame["intrinsics"], frame["T_torso_from_opt"], plane, target_type
        )
        need_blue = (target_type == "usb_plug" and fallback_det is not None and fallback_det.get("plug_variant") == "blue_usb")
        if cand.get("found") and ((not need_blue) or cand.get("plug_variant") == "blue_usb"):
            det = cand
            plane_used = plane
            break
        print(f"[{side}/{target_type}] DET retry {try_i+1}/3 missed (var={cand.get('plug_variant')} reason={cand.get('reason')})")
        time.sleep(0.25)
    if (not det.get("found")) and fallback_det is not None and fallback_det.get("found"):
        print(f"[{side}/{target_type}] Reusing clean initial detection (var={fallback_det.get('plug_variant')} pos={fallback_det.get('pos_torso')})")
        det = copy.deepcopy(fallback_det)
        st_obs = gw.state()
        R_w_cur = waist_rotation(st_obs["waist_q"])
    print(f"[{side}/{target_type}] DET found={det.get('found')} var={det.get('plug_variant')} conf={det.get('confidence')} pos={det.get('pos_torso')} w={det.get('width_m')} h={det.get('height_m')}")
    if not det.get("found"):
        return None

    tz_t = _resolve_table_z(plane_used, float(env_map["table_slab"]["z_top"])) if plane_used is not None else float(tz)
    tz_pel = float((R_w_cur @ np.array([det["pos_torso"][0], det["pos_torso"][1], tz_t], dtype=float))[2])

    q_mid, _ = build_hand_pregrasp_and_close_q(side, det["width_m"], mode=mode, hand_calib=hc_dict)
    hw_off = LIVE_HW_CONTACT_OFFSET.get(side, (0.0, 0.0))
    if target_type == "white_charger":
        q_wide_open = np.array([0.16, 0.90, 0.90, 0.90, 0.84, float(q_mid[5])], dtype=float)
        grasp_z_off = 0.013
        include_ring = True
        opp_pad_bias = 0.0035
        x_bias, y_bias = 0.0, 0.0
        n_close_steps, close_step_dt = 44, 0.036
    else:
        q_wide_open = np.array([0.16, 0.16, 0.80, 0.80, 0.76, float(q_mid[5])], dtype=float)
        grasp_z_off = 0.008 if float(det.get("height_m", 0.012)) >= 0.014 else 0.007
        include_ring = False
        opp_pad_bias = 0.0035
        x_bias, y_bias = -0.028, 0.010
        n_close_steps, close_step_dt = 34, 0.028

    env_live = copy.deepcopy(env_map)
    env_live["table_slab"]["z_top"] = float(tz_t)
    env_live["table_slab"]["box"][5] = float(tz_t) + 0.015
    p_pel_raw = R_w_cur @ np.asarray(det["pos_torso"], dtype=float)
    la_pel = (R_w_cur @ np.array([det["long_axis_xy"][0], det["long_axis_xy"][1], 0.0], dtype=float))[:2]
    p_pel = np.array([float(p_pel_raw[0]) + x_bias, float(p_pel_raw[1]) + y_bias, float(tz_pel + grasp_z_off)], dtype=float)

    plan = solve_start_waist_and_arm(side, p_pel, la_pel, q_mid, tz_pel, mode, hc_dict, env_live)
    print(f"[{side}/{target_type}] PLAN ok={plan['ok']} waist={plan['waist_yaw_deg']:+.1f}d tz_t={tz_t:+.4f} tz_pel={tz_pel:+.4f} grasp_pel={np.round(p_pel,4).tolist()} z_diff={plan['thumb_opp_z_diff_mm']:.2f}mm")
    if not plan["ok"]:
        return None

    sched = build_differential_close_schedule(
        side, mode, q_wide_open, q_mid, det["width_m"],
        hand_calib=hc_dict, n_steps=n_close_steps, alpha_contact=0.66,
        opp_pad_bias_m=opp_pad_bias, squeeze_overtravel_m=0.015,
        hw_q_offset=hw_off, include_ring=include_ring,
    )
    q_steps = sched["q_steps"]
    q_urdf_steps = sched["q_urdf_steps"]
    c_step = int(sched["contact_step"])
    p_obj = sched["p_obj"].copy()
    u_h = sched["u_h"].copy()
    ctrl = DiffIKCBFController(env_live, hand_calib=hc_dict)
    R_grasp = plan["R_wrist_pelvis"]
    fk_mid = hand_fk(side, q_mid, mode=mode, hand_calib=hc_dict)

    # Pre-shape hand while locking opposite hand
    hq_pre = np.asarray(st_obs["hand_q"], dtype=float).copy()
    hq_pre[hsl] = np.clip(q_wide_open, 0.0, 1.0)
    if hold_other_hand6 is not None:
        hq_pre[ohsl] = np.clip(hold_other_hand6, 0.0, 1.0)
    gw.hand_cmd(hq_pre.tolist())
    time.sleep(0.30)

    if not _lift_arm_holding_other(gw, side, tz_pel, mode, hc_dict, hold_other_arm7, hold_other_hand6):
        return None

    # High overhead +140 mm IK hover (torso frame via Rw_lock.T) + gravity-trimmed 16-waypoint SEQ-IK descent
    touch_p = p_pel + np.array([0.0, 0.0, -0.002])
    st_cur = gw.state()
    qw_lock = np.asarray(st_cur["waist_q"], dtype=float).copy()
    qw_lock[1] = 0.0
    qw_lock[2] = 0.0
    Rw_lock = waist_rotation(qw_lock)
    pw_hov = (p_pel + np.array([0.0, 0.0, 0.140])) - R_grasp @ fk_mid["pinch_center"]
    q_hov, info_h = solve_ik(side, Rw_lock.T @ pw_hov, Rw_lock.T @ R_grasp, plan["arm_q"])
    seq_ik_ok = False
    if info_h.get("converged"):
        fk_open = hand_fk(side, q_wide_open, mode=mode, hand_calib=hc_dict)
        qa_cur_s = np.asarray(st_cur["arm_q"][sl], dtype=float)
        min_tip_z = float("inf")
        for a in np.linspace(0.0, 1.0, 25):
            qa_i = (1.0 - a) * qa_cur_s + a * q_hov
            p_wi, R_wi, _ = waist_arm_fk(side, qw_lock, qa_i, None)
            zm = min(float((p_wi + R_wi @ v)[2]) for v in fk_open["tips"].values())
            if zm < min_tip_z:
                min_tip_z = zm
        min_tip_clr_mm = (min_tip_z - float(tz_pel)) * 1000.0
        print(f"[{side}/{target_type}] hover+140 IK ok err={info_h['pos_err_m']*1000:.2f}mm min_tip_clr={min_tip_clr_mm:+.1f}mm")

        if min_tip_z >= float(tz_pel) + 0.095:
            # Move overhead to hover+140 via smooth joint-space arm_move FIRST to measure real gravity droop
            hq_hov = np.asarray(st_cur["hand_q"], dtype=float).copy()
            hq_hov[hsl] = np.clip(q_wide_open, 0.0, 1.0)
            if hold_other_hand6 is not None:
                hq_hov[ohsl] = np.clip(hold_other_hand6, 0.0, 1.0)
            gw.hand_cmd(hq_hov.tolist())
            arm_hov = np.asarray(st_cur["arm_q"], dtype=float).copy()
            arm_hov[sl] = q_hov
            if hold_other_arm7 is not None:
                arm_hov[osl] = np.asarray(hold_other_arm7, dtype=float)
            res_hov = gw.arm_move(arm_hov.tolist(), speed=0.36, timeout_s=25.0)
            if not res_hov.get("ok"):
                print(f"[{side}/{target_type}] ERROR: hover+140 arm_move failed: {res_hov}")
                return None

            time.sleep(0.15)
            st_h = gw.state()
            qw_h = np.asarray(st_h["waist_q"], dtype=float)
            qa_h = np.asarray(st_h["arm_q"], dtype=float)
            Rw_h = waist_rotation(qw_h)
            p_m_hov, _, _ = waist_arm_fk(side, qw_h, qa_h[sl], ee_offset_wrist=fk_mid["pinch_center"])
            e_hov = (p_pel + np.array([0.0, 0.0, 0.140])) - p_m_hov
            p_trim = np.array([
                float(np.clip(0.55 * e_hov[0], -0.012, 0.012)),
                float(np.clip(0.55 * e_hov[1], -0.012, 0.012)),
                float(np.clip(0.55 * e_hov[2], 0.0, 0.012)),
            ], dtype=float)
            print(f"[{side}/{target_type}] hover_meas_err={np.round(e_hov*1000,1).tolist()}mm p_trim_mm={np.round(p_trim*1000,1).tolist()}")

            # Build 16 sequential IK waypoints straight down (+140 mm -> -2 mm) in live torso frame
            q_wpts = [q_hov.copy()]
            all_conv = True
            for dz in np.linspace(0.140, -0.002, 16)[1:]:
                pw_k = (p_pel + p_trim + np.array([0.0, 0.0, float(dz)])) - R_grasp @ fk_mid["pinch_center"]
                qk, ik_k = solve_ik(side, Rw_h.T @ pw_k, Rw_h.T @ R_grasp, q_wpts[-1])
                if (not ik_k.get("converged")) or float(ik_k.get("pos_err_m", 1.0)) >= 0.005:
                    print(f"[{side}/{target_type}] SEQ-IK waypoint dz={dz*1000:.0f}mm failed (conv={ik_k.get('converged')} err={ik_k.get('pos_err_m', 1.0)*1000:.2f}mm); falling back to Diff-IK")
                    all_conv = False
                    break
                q_wpts.append(qk)

            if all_conv:
                seq_ik_ok = True
                # Stream 15 segments x 4 ticks = 60 smooth 50 Hz ticks straight down
                qw_stream = qw_h.copy()
                qw_stream[1] = 0.0
                qw_stream[2] = 0.0
                qa_stream = qa_h.copy()
                if hold_other_arm7 is not None:
                    qa_stream[osl] = np.asarray(hold_other_arm7, dtype=float)
                hq_stream = np.asarray(st_h["hand_q"], dtype=float).copy()
                hq_stream[hsl] = np.clip(q_wide_open, 0.0, 1.0)
                if hold_other_hand6 is not None:
                    hq_stream[ohsl] = np.clip(hold_other_hand6, 0.0, 1.0)
                max_xy_drift_mm = 0.0
                desc_dt = 0.022
                for seg_i in range(len(q_wpts) - 1):
                    qa0, qa1 = q_wpts[seg_i], q_wpts[seg_i + 1]
                    for sub_k in range(1, 5):
                        t0 = time.perf_counter()
                        frac = sub_k / 4.0
                        qa_stream[sl] = (1.0 - frac) * qa0 + frac * qa1
                        resp = gw.servo_step(qa_stream.tolist(), qw_stream.tolist(), hand_12=hq_stream.tolist(), max_arm_vel=0.45, max_waist_vel=0.25)
                        if not resp.get("ok") or resp.get("servo_fault"):
                            print(f"[{side}/{target_type}] ERROR: servo fault during SEQ-IK descent: {resp}")
                            return None
                        pm_k, _, _ = waist_arm_fk(side, qw_h, qa_stream[sl], ee_offset_wrist=fk_mid["pinch_center"])
                        xy_d = float(np.linalg.norm(pm_k[:2] - (p_pel + p_trim)[:2])) * 1000.0
                        if xy_d > max_xy_drift_mm:
                            max_xy_drift_mm = xy_d
                        el = time.perf_counter() - t0
                        if el < desc_dt:
                            time.sleep(desc_dt - el)

                time.sleep(0.15)
                st_bot = gw.state()
                qw_b = np.asarray(st_bot["waist_q"], dtype=float)
                qa_b = np.asarray(st_bot["arm_q"], dtype=float)
                p_m_bot, _, _ = waist_arm_fk(side, qw_b, qa_b[sl], ee_offset_wrist=fk_mid["pinch_center"])
                print(f"[{side}/{target_type}] descend vertical SEQ-IK ok: max_xy_drift={max_xy_drift_mm:.2f}mm p_meas={np.round(p_m_bot,4).tolist()}")
                _save_rgb(obs, out_dir / f"{tag_prefix}_bottom.jpg")
        else:
            print(f"[{side}/{target_type}] hover+140 tip clearance {min_tip_clr_mm:+.1f}mm < +95mm; falling back to Diff-IK")

    if not seq_ik_ok:
        ok, res = _servo_arm_holding_other(
            gw, ctrl, side, p_pel + np.array([0.0, 0.0, 0.140]), R_grasp, q_wide_open, mode,
            hold_other_arm7, hold_other_hand6,
            allow_table_touch=False, pos_tol_m=0.015, rot_tol_deg=14.0, max_steps=280,
            waist_yaw_pref=float(plan["waist_q"][0]), ref_q_hand6=q_mid, max_lin_vel=0.24,
            lock_waist=True,
        )
        print(f"[{side}/{target_type}] hover (fallback): {ok} step={res.get('step')}")
        if not ok:
            return None

        ok, res = _servo_arm_holding_other(
            gw, ctrl, side, touch_p, R_grasp, q_wide_open, mode,
            hold_other_arm7, hold_other_hand6,
            allow_table_touch=True, pos_tol_m=0.005, rot_tol_deg=8.0, max_steps=200,
            waist_yaw_pref=float(plan["waist_q"][0]), ref_q_hand6=q_mid, max_lin_vel=0.15,
            lock_waist=True,
        )
        print(f"[{side}/{target_type}] descend (fallback): {ok} step={res.get('step')} info={res.get('info') or res.get('last_info')}")
        if not ok:
            return None
        time.sleep(0.08)

    # Pure deterministic differential close
    st = gw.state()
    qw_cmd = np.asarray(st["waist_q"], dtype=float).copy()
    qw_cmd[1] = 0.0
    qw_cmd[2] = 0.0
    qa_cmd = np.asarray(st["arm_q"], dtype=float).copy()
    qa_meas = qa_cmd.copy()
    if hold_other_arm7 is not None:
        qa_cmd[osl] = np.asarray(hold_other_arm7, dtype=float)
    hq_all = np.asarray(st["hand_q"], dtype=float).copy()
    if hold_other_hand6 is not None:
        hq_all[ohsl] = np.clip(hold_other_hand6, 0.0, 1.0)
    lo_a, hi_a = joint_limits(side)

    p_lock, _, _ = waist_arm_fk(side, qw_cmd, qa_cmd[sl], ee_offset_wrist=fk_mid["pinch_center"])
    ee_offset_cur = p_obj.copy()
    qh_prev = q_wide_open.copy()
    qh_u_prev = q_urdf_steps[0].copy()
    close_base_df = None
    if st.get("hand_ang_raw") and st.get("hand_frc_raw"):
        close_base_df = force_est.residual(side, st["hand_ang_raw"][side], st["hand_frc_raw"][side])

    step_dt = max(ctrl.dt, close_step_dt)
    for step in range(1, len(q_steps) + 1):
        t0 = time.perf_counter()
        qh_next = q_steps[step - 1].copy()
        qh_u_next = q_urdf_steps[step - 1].copy()
        _, R_wr, _ = waist_arm_fk(side, qw_cmd, qa_cmd[sl], None)
        dp_hand = hand_fk(side, qh_u_next, mode=mode, hand_calib=hc_dict)["pinch_center"] - hand_fk(side, qh_u_prev, mode=mode, hand_calib=hc_dict)["pinch_center"]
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
        qw_n = qw_cmd.copy()
        qa_n = np.clip(qa_n, qa_meas[sl] - 0.14, qa_meas[sl] + 0.14)
        qa_n = np.clip(qa_n, lo_a, hi_a)
        qw_cmd = qw_n
        qa_cmd[sl] = qa_n
        hq_all[hsl] = qh_next
        resp = gw.servo_step(qa_cmd.tolist(), qw_cmd.tolist(), hand_12=hq_all.tolist(), max_arm_vel=0.50)
        if not resp.get("ok") or resp.get("servo_fault"):
            print(f"[{side}/{target_type}] servo fault during close: {resp}")
            return None
        qa_meas = np.asarray(resp["arm_q"], dtype=float)
        qh_prev = qh_next
        qh_u_prev = qh_u_next
        el = time.perf_counter() - t0
        if el < step_dt:
            time.sleep(step_dt - el)

    time.sleep(0.30)
    st_hold = gw.state()
    act_hold = np.asarray(st_hold["hand_q"], dtype=float)[hsl]
    stall = act_hold - qh_prev
    df_h = np.zeros(6, dtype=float)
    if st_hold.get("hand_ang_raw") and st_hold.get("hand_frc_raw") and close_base_df is not None:
        df_h = force_est.residual(side, st_hold["hand_ang_raw"][side], st_hold["hand_frc_raw"][side]) - close_base_df
    active_idx = [2, 3, 4]
    max_stall = float(np.max(stall[active_idx]))
    max_df = float(np.max(df_h[active_idx]))
    print(f"[{side}/{target_type}] settled ang={st_hold.get('hand_ang_raw', {}).get(side)} stall={np.round(stall,3).tolist()} df_rel={np.round(df_h,1).tolist()}")
    thumb_ok = float(stall[4]) >= 0.035
    opp_ok = float(max(stall[2], stall[3])) >= 0.030
    if not (thumb_ok and opp_ok):
        print(f"[{side}/{target_type}] ERROR: bilateral grasp check failed (thumb_ok={thumb_ok}, opp_ok={opp_ok}, stall={np.round(stall,3).tolist()}, df={np.round(df_h,1).tolist()})!")
        hq_rel = np.asarray(gw.state()["hand_q"], dtype=float).copy()
        hq_rel[hsl] = np.clip(q_wide_open, 0.0, 1.0)
        if hold_other_hand6 is not None:
            hq_rel[ohsl] = np.clip(hold_other_hand6, 0.0, 1.0)
        gw.hand_cmd(hq_rel.tolist())
        time.sleep(0.25)
        _save_rgb(obs, out_dir / f"{tag_prefix}.jpg")
        return None

    # Lift to park position
    ok, res_l = _servo_arm_holding_other(
        gw, ctrl, side, park_pos_pel, R_grasp, qh_prev, mode,
        hold_other_arm7, hold_other_hand6,
        allow_table_touch=False, pos_tol_m=0.012, rot_tol_deg=14.0, max_steps=180,
        waist_yaw_pref=0.0, ref_q_hand6=q_mid, max_lin_vel=0.22,
        enable_z_trim_all=True, lock_waist=True,
    )
    print(f"[{side}/{target_type}] park lift: {ok} step={res_l.get('step')} info={res_l.get('info')}")
    if not ok:
        return None
    _save_rgb(obs, out_dir / f"{tag_prefix}.jpg")
    arm_out = res_l["qa_cmd"][sl].copy()
    if park_arm_q7 is not None:
        hq_pk = np.asarray(gw.state()["hand_q"], dtype=float).copy()
        hq_pk[hsl] = np.clip(qh_prev, 0.0, 1.0)
        if hold_other_hand6 is not None:
            hq_pk[ohsl] = np.clip(hold_other_hand6, 0.0, 1.0)
        gw.hand_cmd(hq_pk.tolist())
        arm_pk = np.asarray(gw.state()["arm_q"], dtype=float).copy()
        arm_pk[sl] = np.asarray(park_arm_q7, dtype=float)
        if hold_other_arm7 is not None:
            arm_pk[osl] = np.asarray(hold_other_arm7, dtype=float)
        res_pk = gw.arm_move(arm_pk.tolist(), speed=0.34, timeout_s=25.0)
        print(f"[{side}/{target_type}] park off-FOV: {res_pk}")
        if not res_pk.get("ok"):
            return None
        arm_out = np.asarray(park_arm_q7, dtype=float).copy()
    return {
        "arm_q7": arm_out,
        "hand_q6": qh_prev.copy(),
        "q_open6": q_wide_open.copy(),
        "q_mid6": q_mid.copy(),
        "R_grasp": R_grasp.copy(),
        "p_park": res_l["p_meas"].copy(),
        "det": det,
    }


def detect_held_connectors_3d(
    rgb_bgr: np.ndarray,
    depth_m: np.ndarray,
    intr: Dict[str, float],
    T_torso_from_opt: np.ndarray,
    R_w: np.ndarray,
    p_left_pel: np.ndarray,
    p_right_pel: np.ndarray,
    out_overlay: Optional[Path] = None,
    slot_offset_pel: Optional[np.ndarray] = None,
) -> dict:
    """Measure relative 3D pose of held white charger socket face & blue USB silver tip in pelvis frame."""
    h_img, w_img = rgb_bgr.shape[:2]
    fx, fy = float(intr["fx"]), float(intr["fy"])
    cx = float(intr.get("ppx", intr.get("cx", w_img * 0.5)))
    cy = float(intr.get("ppy", intr.get("cy", h_img * 0.5)))

    hsv = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2HSV)
    # Build pixel grid for upper-table ROI
    us_grid, vs_grid = np.meshgrid(np.arange(w_img), np.arange(h_img))
    valid_d = np.isfinite(depth_m) & (depth_m > 0.25) & (depth_m < 0.72)

    # White charger mask (exclude wrist/forearm above fingers via z < p_left_pel[2] + 0.035)
    white_m = (hsv[:, :, 1] < 60) & (hsv[:, :, 2] > 175) & valid_d
    blue_m = (hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 135) & (hsv[:, :, 1] >= 85) & (hsv[:, :, 2] >= 40) & valid_d
    silver_m = (hsv[:, :, 1] < 95) & (hsv[:, :, 2] > 130) & valid_d

    def pts_pel(mask_bool: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        vs, us = np.where(mask_bool)
        if us.size == 0:
            return np.zeros((0, 3)), us, vs
        zs = depth_m[vs, us]
        popt = np.stack([(us - cx) * zs / fx, (vs - cy) * zs / fy, zs], axis=1)
        pt = (T_torso_from_opt[:3, :3] @ popt.T).T + T_torso_from_opt[:3, 3]
        pp = (R_w @ pt.T).T
        return pp, us, vs

    pw_all, uw, vw = pts_pel(white_m)
    pb_all, ub, vb = pts_pel(blue_m)

    # Filter white points strictly inside 75 mm sphere of left pinch and below forearm
    kw = (np.linalg.norm(pw_all - p_left_pel, axis=1) < 0.075) & (pw_all[:, 2] < p_left_pel[2] + 0.035)
    pw = pw_all[kw]
    uw, vw = uw[kw], vw[kw]

    # Filter blue points inside 85 mm sphere of right pinch and away from left hand shadow
    kb = (np.linalg.norm(pb_all - p_right_pel, axis=1) < 0.085) & (pb_all[:, 1] <= p_right_pel[1] + 0.055)
    pb = pb_all[kb]
    ub, vb = ub[kb], vb[kb]

    out = {"ok": False, "n_white": int(pw.shape[0]), "n_blue": int(pb.shape[0])}
    if pw.shape[0] < 50 or pb.shape[0] < 100:
        return out

    x_socket = 0.5 * float(np.percentile(pw[:, 0], 10) + np.percentile(pw[:, 0], 90))
    y_socket = float(np.percentile(pw[:, 1], 5))  # rightmost wall = USB-A female face
    z_socket = float(np.percentile(pw[:, 2], 92)) - 0.016

    x_plug = 0.5 * float(np.percentile(pb[:, 0], 10) + np.percentile(pb[:, 0], 90))
    y_blue_left = float(np.percentile(pb[:, 1], 95))  # left shoulder where silver plug emerges
    z_plug = float(np.percentile(pb[:, 2], 92)) - 0.012
    y_plug_tip = y_blue_left + 0.012

    # Optional bright silver tip refinement
    ps_all, us_s, vs_s = pts_pel(silver_m)
    silver_used = False
    ps = np.zeros((0, 3), dtype=float)
    if ps_all.shape[0] > 0:
        ks = (
            (ps_all[:, 1] >= y_blue_left - 0.002)
            & (ps_all[:, 1] <= y_blue_left + 0.022)
            & (np.abs(ps_all[:, 0] - x_plug) < 0.025)
            & (np.abs(ps_all[:, 2] - z_plug) < 0.025)
        )
        ps = ps_all[ks]
        if ps.shape[0] >= 12:
            x_plug = float(np.median(ps[:, 0]))
            y_plug_tip = float(np.percentile(ps[:, 1], 90))
            silver_used = True

    if slot_offset_pel is not None:
        x_socket += float(np.clip(slot_offset_pel[0], -0.010, 0.010))
        z_socket += float(np.clip(slot_offset_pel[2], -0.010, 0.010))

    # 3D PCA principal axis of combined blue + silver points (oriented toward silver plug, +Y)
    p_bs = np.vstack([pb, ps]) if ps.shape[0] >= 12 else pb
    p_bs_c = p_bs - p_bs.mean(axis=0)
    _, _, vt_bs = np.linalg.svd(p_bs_c, full_matrices=False)
    u_plug = vt_bs[0].copy()
    if u_plug[1] < 0.0:
        u_plug = -u_plug
    plug_pitch_rad = float(math.atan2(u_plug[2], max(abs(u_plug[1]), 1e-6)))
    plug_yaw_rad = float(math.atan2(u_plug[0], max(abs(u_plug[1]), 1e-6)))

    p_socket = np.array([x_socket, y_socket, z_socket], dtype=float)
    p_plug_tip = np.array([x_plug, y_plug_tip, z_plug], dtype=float)
    err_x = float(x_socket - x_plug)
    err_z = float(z_socket - z_plug)
    gap_y = float(y_socket - y_plug_tip)
    shoulder_gap_y = float(y_socket - y_blue_left)

    if out_overlay is not None:
        vis = rgb_bgr.copy()
        T_opt_t = np.linalg.inv(T_torso_from_opt)

        def proj(pt_p: np.ndarray) -> Tuple[int, int]:
            pt_t = R_w.T @ pt_p
            po = (T_opt_t[:3, :3] @ pt_t) + T_opt_t[:3, 3]
            return int(round(cx + fx * po[0] / po[2])), int(round(cy + fy * po[1] / po[2]))

        vis[vw, uw] = (0, 255, 0)
        vis[vb, ub] = (255, 160, 0)
        ps_uv = proj(p_socket)
        pp_uv = proj(p_plug_tip)
        cv2.circle(vis, ps_uv, 6, (0, 0, 255), -1)
        cv2.circle(vis, pp_uv, 6, (255, 255, 0), -1)
        cv2.line(vis, ps_uv, pp_uv, (0, 255, 255), 2)
        txt = f"ex={err_x*1000:+.1f}mm ez={err_z*1000:+.1f}mm gy={gap_y*1000:+.1f}mm sg={shoulder_gap_y*1000:+.1f}mm ag={int(silver_used)}"
        cv2.putText(vis, txt, (10, vis.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, txt, (10, vis.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        out_overlay.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_overlay), vis)

    return {
        "ok": True,
        "p_socket": p_socket,
        "p_plug_tip": p_plug_tip,
        "y_blue_left": y_blue_left,
        "err_x": err_x,
        "err_z": err_z,
        "gap_y": gap_y,
        "shoulder_gap_y": shoulder_gap_y,
        "n_white": int(pw.shape[0]),
        "n_blue": int(pb.shape[0]),
        "silver_used": silver_used,
        "plug_pitch_rad": plug_pitch_rad,
        "plug_yaw_rad": plug_yaw_rad,
        "u_plug": u_plug,
    }


def _chest_ik_check(tz: float, hc_dict: dict) -> Tuple[bool, dict]:
    q_mid_l, _ = build_hand_pregrasp_and_close_q("left", 0.036, mode="tripod", hand_calib=hc_dict)
    q_mid_r, _ = build_hand_pregrasp_and_close_q("right", 0.018, mode="tripod", hand_calib=hc_dict)
    la = np.array([0.0, 1.0], dtype=float)
    p_l = np.array([0.365, 0.065, tz + 0.050], dtype=float)
    p_rs = np.array([0.350, -0.065, tz + 0.050], dtype=float)
    p_ri = np.array([0.365, 0.005, tz + 0.050], dtype=float)
    pw_l, Rw_l, _ = solve_pronated_grasp_wrist_pose("left", p_l, la, q_mid_l, tz, mode="tripod", hand_calib=hc_dict)
    pw_rs, Rw_rs, _ = solve_pronated_grasp_wrist_pose("right", p_rs, la, q_mid_r, tz, mode="tripod", hand_calib=hc_dict)
    pw_ri, Rw_ri, _ = solve_pronated_grasp_wrist_pose("right", p_ri, la, q_mid_r, tz, mode="tripod", hand_calib=hc_dict)
    ql, il = solve_ik("left", pw_l, Rw_l, np.array([-0.60, 0.25, -0.25, 0.40, 1.10, 0.30, -1.0]))
    qrs, irs = solve_ik("right", pw_rs, Rw_rs, np.array([-0.60, -0.25, 0.25, 0.40, -1.10, 0.30, 1.0]))
    _, iri = solve_ik("right", pw_ri, Rw_ri, qrs)
    wgap_mm = float(np.linalg.norm(pw_l - pw_ri)) * 1000.0
    ok = bool(il["converged"] and irs["converged"] and iri["converged"] and wgap_mm >= 100.0)
    return ok, {
        "L_err_mm": round(il["pos_err_m"] * 1000.0, 2),
        "Rs_err_mm": round(irs["pos_err_m"] * 1000.0, 2),
        "Ri_err_mm": round(iri["pos_err_m"] * 1000.0, 2),
        "wrist_gap_ins_mm": round(wgap_mm, 1),
        "R_left_ins": Rw_l,
        "R_right_ins": Rw_ri,
        "p_left_stage": p_l,
        "p_right_stage": p_rs,
        "q_left_stage": ql.copy(),
        "q_right_stage": qrs.copy(),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("dry-run", "live"), default="dry-run")
    p.add_argument("--host", default="192.168.123.164")
    p.add_argument("--port", type=int, default=18556)
    p.add_argument("--env-map", default=str(DEFAULT_ENV_MAP))
    p.add_argument("--hand-eye", default=str(DEFAULT_HAND_EYE))
    p.add_argument("--hand-calib", default=str(DEFAULT_HAND_CALIB))
    p.add_argument("--out-dir", default=str(DEFAULT_RUNS))
    p.add_argument("--assume-left-held", action="store_true", help="Reuse white charger already clamped in left hand.")
    p.add_argument("--assume-both-held", action="store_true", help="Reuse both white charger and blue USB already clamped in left & right hands.")
    p.add_argument("--right-first", action="store_true", help="Pick up right blue USB first, park off-FOV, then left white charger.")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env_map = load_env_map(Path(args.env_map))
    env_tz = float(env_map["table_slab"]["z_top"])
    he_calib = load_calib(Path(args.hand_eye))
    hand_calib = load_hand_calibration(Path(args.hand_calib))
    hc_dict = hand_calib.to_dict()
    force_est = ForceContactEstimator(hand_calib)
    gw = GatewayClient(args.host, args.port)
    obs = HeadD435Provider(gw, he_calib)
    insertion_attempted = False
    left_raised = False
    right_raised = False

    try:
        # Check live scene & both pickup plans + chest-front staging IK
        fr = obs.capture()
        plane = fit_table_plane_ransac(fr["depth_m"], fr["intrinsics"], T_torso_from_opt=fr["T_torso_from_opt"])
        tz = _resolve_table_z(plane, env_tz)
        env_live = copy.deepcopy(env_map)
        env_live["table_slab"]["z_top"] = tz
        env_live["table_slab"]["box"][5] = tz + 0.015

        det_u = None
        det_c = None
        pl_u = {"ok": True, "waist_yaw_deg": 0.0}
        pl_c = {"ok": True, "waist_yaw_deg": 0.0}
        q_ml, _ = build_hand_pregrasp_and_close_q("left", 0.036, mode="tripod", hand_calib=hc_dict)
        q_mr, _ = build_hand_pregrasp_and_close_q("right", 0.018, mode="tripod", hand_calib=hc_dict)
        chest_ok, chest_info = _chest_ik_check(tz, hc_dict)

        if args.assume_both_held:
            print(f"[check] --assume-both-held: reusing white charger (L) and blue USB (R) already clamped! tz={tz:+.4f}")
        else:
            det_u = track_tabletop_target(fr["rgb"], fr["depth_m"], fr["intrinsics"], fr["T_torso_from_opt"], plane, "usb_plug")
            print(f"[check] usb_plug     : found={det_u.get('found')} var={det_u.get('plug_variant')} conf={det_u.get('confidence')} pos={det_u.get('pos_torso')} tz={tz:+.4f}")
            if not det_u.get("found"):
                print("ERROR: blue_usb must be visible before dual insertion!")
                return 2
            q_mr, _ = build_hand_pregrasp_and_close_q("right", det_u["width_m"], mode="tripod", hand_calib=hc_dict)
            u_z_off = 0.008 if float(det_u.get("height_m", 0.012)) >= 0.014 else 0.007
            pu = np.array([det_u["pos_torso"][0] - 0.028, det_u["pos_torso"][1] + 0.010, tz + u_z_off], dtype=float)
            pl_u = solve_start_waist_and_arm("right", pu, det_u["long_axis_xy"], q_mr, tz, "tripod", hc_dict, env_live)

            if not args.assume_left_held:
                det_c = track_tabletop_target(fr["rgb"], fr["depth_m"], fr["intrinsics"], fr["T_torso_from_opt"], plane, "white_charger")
                print(f"[check] white_charger: found={det_c.get('found')} conf={det_c.get('confidence')} pos={det_c.get('pos_torso')}")
                if not det_c.get("found"):
                    print("ERROR: Both targets must be visible before dual insertion!")
                    return 2
                q_ml, _ = build_hand_pregrasp_and_close_q("left", det_c["width_m"], mode="tripod", hand_calib=hc_dict)
                pc = np.array([det_c["pos_torso"][0], det_c["pos_torso"][1], tz + 0.013], dtype=float)
                pl_c = solve_start_waist_and_arm("left", pc, det_c["long_axis_xy"], q_ml, tz, "tripod", hc_dict, env_live)
            else:
                print("[check] --assume-left-held: reusing white charger already clamped in left hand!")

        print(f"[check] PLAN charger={pl_c['ok']} (waist={pl_c['waist_yaw_deg']:+.1f}d) | usb={pl_u['ok']} (waist={pl_u['waist_yaw_deg']:+.1f}d)")
        print(f"[check] CHEST IK ok={chest_ok} L_err={chest_info['L_err_mm']}mm Rs_err={chest_info['Rs_err_mm']}mm Ri_err={chest_info['Ri_err_mm']}mm wgap={chest_info['wrist_gap_ins_mm']}mm")
        if args.mode == "dry-run":
            return 0 if (pl_c["ok"] and pl_u["ok"] and chest_ok) else 1
        if not (pl_c["ok"] and pl_u["ok"] and chest_ok):
            print("ERROR: Safety/IK check failed; aborting before motion.")
            return 2

        if args.assume_both_held:
            st_init = gw.state()
            qa_init = np.asarray(st_init["arm_q"], dtype=float).copy()
            qa_right_init = qa_init[_side_slice("right")].copy()
            qh_left_hold = np.array([0.16, 0.55, 0.55, 0.55, 0.247, float(q_ml[5])], dtype=float)
            qh_right_hold = np.array([0.16, 0.16, 0.485, 0.485, 0.355, float(q_mr[5])], dtype=float)
            q_open_l = np.array([0.16, 0.90, 0.90, 0.90, 0.84, float(q_ml[5])], dtype=float)
            q_open_r = np.array([0.16, 0.16, 0.80, 0.80, 0.76, float(q_mr[5])], dtype=float)
            hq_lock = np.zeros(12, dtype=float)
            hq_lock[_hand_slice("left")] = np.clip(qh_left_hold, 0.0, 1.0)
            hq_lock[_hand_slice("right")] = np.clip(qh_right_hold, 0.0, 1.0)
            gw.hand_cmd(hq_lock.tolist())
            time.sleep(0.15)
            gw.arm_hold()

            left_raised = True
            if not _lift_arm_holding_other(gw, "left", tz, "tripod", hc_dict, qa_right_init, qh_right_hold):
                print("ERROR: Left behind-table lift failed.")
                return 2
            qa_left_high = np.asarray(gw.state()["arm_q"], dtype=float)[_side_slice("left")].copy()

            right_raised = True
            if not _lift_arm_holding_other(gw, "right", tz, "tripod", hc_dict, qa_left_high, qh_left_hold):
                print("ERROR: Right behind-table lift failed.")
                return 2
            qa_after = np.asarray(gw.state()["arm_q"], dtype=float)
            left_res = {
                "arm_q7": qa_after[_side_slice("left")].copy(),
                "hand_q6": qh_left_hold.copy(),
                "q_open6": q_open_l.copy(),
                "q_mid6": q_ml.copy(),
            }
            right_res = {
                "arm_q7": qa_after[_side_slice("right")].copy(),
                "hand_q6": qh_right_hold.copy(),
                "q_open6": q_open_r.copy(),
                "q_mid6": q_mr.copy(),
            }
        elif args.assume_left_held:
            st_init = gw.state()
            qa_left_rest = np.asarray(st_init["arm_q"], dtype=float)[_side_slice("left")].copy()
            qh_left_hold = np.array([0.16, 0.55, 0.55, 0.55, 0.247, float(q_ml[5])], dtype=float)
            q_open_l = np.array([0.16, 0.90, 0.90, 0.90, 0.84, float(q_ml[5])], dtype=float)
            # Step A: Right arm picks up blue_usb FIRST while left arm stays holding white charger at rest
            if not retract_to_rest(gw, "right", tz):
                print("ERROR: Initial right retract_to_rest failed.")
                return 2
            right_raised = True
            right_res = _pickup_single(
                gw, obs, env_map, force_est, hc_dict, "right", "usb_plug", tz,
                np.array([0.33, -0.16, tz + 0.12], dtype=float),
                qa_left_rest, qh_left_hold, out_dir, "dual_02_both_lifted",
                fallback_det=det_u,
            )
            if right_res is None:
                return 2
            # Step B: Left arm (already gripping white charger!) lifts strictly around LEFT side
            left_raised = True
            if not _lift_arm_holding_other(gw, "left", tz, "tripod", hc_dict, right_res["arm_q7"], right_res["hand_q6"]):
                print("ERROR: Left behind-table lift failed.")
                return 2
            left_res = {
                "arm_q7": np.asarray(gw.state()["arm_q"], dtype=float)[_side_slice("left")].copy(),
                "hand_q6": qh_left_hold.copy(),
                "q_open6": q_open_l.copy(),
                "q_mid6": q_ml.copy(),
            }
        elif args.right_first:
            # Phase 1 (--right-first): Start from rest, pick up RIGHT (blue_usb) FIRST, park off-FOV, then LEFT (white_charger)
            if not (retract_to_rest(gw, "left", tz) and retract_to_rest(gw, "right", tz)):
                print("ERROR: Initial retract_to_rest failed.")
                return 2

            right_raised = True
            q_r_park = np.array([-0.65, -0.75, -0.10, 0.75, 0.0, 0.0, 0.0], dtype=float)
            right_res = _pickup_single(
                gw, obs, env_map, force_est, hc_dict, "right", "usb_plug", tz,
                np.array([0.33, -0.16, tz + 0.12], dtype=float), None, None, out_dir, "dual_01_right_lifted",
                fallback_det=det_u, park_arm_q7=q_r_park,
            )
            if right_res is None:
                return 2

            left_raised = True
            left_res = _pickup_single(
                gw, obs, env_map, force_est, hc_dict, "left", "white_charger", tz,
                np.array([0.33, 0.16, tz + 0.13], dtype=float), right_res["arm_q7"], right_res["hand_q6"], out_dir, "dual_02_both_lifted",
                fallback_det=det_c,
            )
            if left_res is None:
                return 2
        else:
            # Phase 1: Start from rest
            if not (retract_to_rest(gw, "left", tz) and retract_to_rest(gw, "right", tz)):
                print("ERROR: Initial retract_to_rest failed.")
                return 2

            left_raised = True
            left_res = _pickup_single(
                gw, obs, env_map, force_est, hc_dict, "left", "white_charger", tz,
                np.array([0.33, 0.16, tz + 0.13], dtype=float), None, None, out_dir, "dual_01_left_lifted",
                fallback_det=det_c,
            )
            if left_res is None:
                return 2

            right_raised = True
            right_res = _pickup_single(
                gw, obs, env_map, force_est, hc_dict, "right", "usb_plug", tz,
                np.array([0.33, -0.16, tz + 0.12], dtype=float), left_res["arm_q7"], left_res["hand_q6"], out_dir, "dual_02_both_lifted",
                fallback_det=det_u,
            )
            if right_res is None:
                return 2

        # Phase 2A: Active Show-to-Eye calibration of the left USB-A female slot face
        ctrl = DiffIKCBFController(env_live, hand_calib=hc_dict)
        fk_ml = hand_fk("left", left_res["q_mid6"], mode="tripod", hand_calib=hc_dict)
        fk_mr = hand_fk("right", right_res["q_mid6"], mode="tripod", hand_calib=hc_dict)
        hq_stage = np.asarray(gw.state()["hand_q"], dtype=float).copy()
        hq_stage[_hand_slice("left")] = np.clip(left_res["hand_q6"], 0.0, 1.0)
        hq_stage[_hand_slice("right")] = np.clip(right_res["hand_q6"], 0.0, 1.0)
        gw.hand_cmd(hq_stage.tolist())

        show_res = {"ok": False, "slot_found": False, "n_slot_in_L_wr": None, "slot_offset_in_L_wr": np.zeros(3, dtype=float), "n_face_pts": 0}
        if args.assume_both_held:
            print("[show-to-eye] skipped (--assume-both-held; keeping verified dead-level slot pose).")
        else:
            arm_show = np.asarray(gw.state()["arm_q"], dtype=float).copy()
            arm_show[_side_slice("left")] = Q_SHOW_LEFT
            arm_show[_side_slice("right")] = right_res["arm_q7"]
            res_show_mv = gw.arm_move(arm_show.tolist(), speed=0.34, timeout_s=25.0)
            if res_show_mv.get("ok"):
                time.sleep(0.25)
                fr_sh = obs.capture()
                st_sh = gw.state()
                Rw_sh = waist_rotation(st_sh["waist_q"])
                p_L_wr_sh, R_L_wr_sh, _ = waist_arm_fk("left", st_sh["waist_q"], st_sh["arm_q"][_side_slice("left")], None)
                p_L_pc_sh, _, _ = waist_arm_fk("left", st_sh["waist_q"], st_sh["arm_q"][_side_slice("left")], fk_ml["pinch_center"])
                show_res = detect_socket_slot_in_wrist_frame(
                    fr_sh["rgb"], fr_sh["depth_m"], fr_sh["intrinsics"], fr_sh["T_torso_from_opt"],
                    Rw_sh, p_L_wr_sh, R_L_wr_sh, p_L_pc_sh,
                    out_overlay=out_dir / "dual_02b_show_socket.jpg",
                )
                print(f"[show-to-eye] ok={show_res.get('ok')} slot_found={show_res.get('slot_found')} n_pts={show_res.get('n_face_pts')} off_mm={np.round(show_res.get('slot_offset_in_L_wr', np.zeros(3))*1000,1).tolist()} n_wr={np.round(show_res['n_slot_in_L_wr'],2).tolist() if show_res.get('n_slot_in_L_wr') is not None else None}")
            else:
                print(f"[show-to-eye] WARNING: arm_move failed ({res_show_mv}); continuing with nominal slot pose.")

        # Phase 2B: Bring both held objects coaxially to D435i center FOV via joint-space staging
        R_l_ins = chest_info["R_left_ins"].copy()
        R_r_ins = chest_info["R_right_ins"].copy()
        p_l_stage = chest_info["p_left_stage"].copy()
        p_r_stage = chest_info["p_right_stage"].copy()

        gw.hand_cmd(hq_stage.tolist())
        arm_ls = np.asarray(gw.state()["arm_q"], dtype=float).copy()
        arm_ls[_side_slice("left")] = chest_info["q_left_stage"]
        arm_ls[_side_slice("right")] = right_res["arm_q7"]
        res_ls = gw.arm_move(arm_ls.tolist(), speed=0.32, timeout_s=25.0)
        ok_ls = bool(res_ls.get("ok"))
        print(f"[stage] left -> {ok_ls} res={res_ls}")
        if not ok_ls:
            return 2
        qa_left_stage = chest_info["q_left_stage"].copy()

        gw.hand_cmd(hq_stage.tolist())
        arm_rs = np.asarray(gw.state()["arm_q"], dtype=float).copy()
        arm_rs[_side_slice("left")] = qa_left_stage
        arm_rs[_side_slice("right")] = chest_info["q_right_stage"]
        res_rs = gw.arm_move(arm_rs.tolist(), speed=0.32, timeout_s=25.0)
        ok_rs = bool(res_rs.get("ok"))
        print(f"[stage] right -> {ok_rs} res={res_rs}")
        if not ok_rs:
            return 2
        _save_rgb(obs, out_dir / "dual_03_staged.jpg")
        p_l_cur = p_l_stage.copy()
        p_r_cur = p_r_stage.copy()

        # Keep both wrists dead-level (removing bogus single-view PCA ±12.6 deg twist)
        def _cur_slot_offset_pel(st_x: dict) -> Optional[np.ndarray]:
            if not (show_res.get("slot_found") and show_res.get("n_face_pts", 9999) < 2500):
                return None
            _, R_L_x, _ = waist_arm_fk("left", st_x["waist_q"], st_x["arm_q"][_side_slice("left")], None)
            return R_L_x @ show_res["slot_offset_in_L_wr"]

        # Phase 3: Dual-arm symmetric 3D visual servoing to gap_y in [5, 11] mm
        last_vis = None
        for it in range(1, 7):
            time.sleep(0.18)
            fr_v = obs.capture()
            st_v = gw.state()
            Rw_v = waist_rotation(st_v["waist_q"])
            p_l_fk, _, _ = waist_arm_fk("left", st_v["waist_q"], st_v["arm_q"][_side_slice("left")], fk_ml["pinch_center"])
            p_r_fk, _, _ = waist_arm_fk("right", st_v["waist_q"], st_v["arm_q"][_side_slice("right")], fk_mr["pinch_center"])
            vis = detect_held_connectors_3d(
                fr_v["rgb"], fr_v["depth_m"], fr_v["intrinsics"], fr_v["T_torso_from_opt"],
                Rw_v, p_l_fk, p_r_fk, out_overlay=out_dir / "dual_04_align.jpg",
                slot_offset_pel=_cur_slot_offset_pel(st_v),
            )
            print(f"[vis-servo {it}/6] ok={vis['ok']} nw={vis['n_white']} nb={vis['n_blue']} " + (
                f"ex={vis['err_x']*1000:+.1f}mm ez={vis['err_z']*1000:+.1f}mm gy={vis['gap_y']*1000:+.1f}mm sg={vis['shoulder_gap_y']*1000:+.1f}mm silver={vis['silver_used']} pp={math.degrees(vis['plug_pitch_rad']):+.1f}d"
                if vis["ok"] else ""
            ))
            if not vis["ok"]:
                print("ERROR: Visual servo segmentation lost held object!")
                return 2
            last_vis = vis
            if abs(vis["err_x"]) <= 0.0020 and abs(vis["err_z"]) <= 0.0020 and 0.005 <= vis["gap_y"] <= 0.011:
                print(f"[vis-servo] CONVERGED at iter {it}!")
                break
            dp_x = float(np.clip(0.75 * vis["err_x"], -0.025, 0.025))
            dp_y = float(np.clip(0.55 * (vis["gap_y"] - 0.008), -0.025, 0.025))
            dp_z = float(np.clip(0.75 * vis["err_z"], -0.025, 0.025))
            p_l_cur = p_l_cur - np.array([0.25 * dp_x, 0.35 * dp_y, 0.25 * dp_z], dtype=float)
            p_r_cur = p_r_cur + np.array([0.75 * dp_x, 0.65 * dp_y, 0.75 * dp_z], dtype=float)
            ok_v = _servo_both_arms_lockstep(
                gw, ctrl, p_l_cur, R_l_ins, left_res["hand_q6"], left_res["q_mid6"],
                p_r_cur, R_r_ins, right_res["hand_q6"], right_res["q_mid6"],
                steps=45, max_lin_vel=0.10, w_pos=16.0, w_rot=1.0,
            )
            if not ok_v:
                print(f"[vis-servo {it}] move incomplete; continuing to re-measure")

        _save_rgb(obs, out_dir / "dual_04_aligned_ready.jpg")

        # Phase 4: Cooperative force-guided dual-arm insertion + left-hand active rocking
        st_b = gw.state()
        tau_l0 = np.asarray(st_b["arm_tau"], dtype=float)[_side_slice("left")].copy()
        tau_r0 = np.asarray(st_b["arm_tau"], dtype=float)[_side_slice("right")].copy()
        gap_y0 = float(last_vis["gap_y"]) if last_vis else 0.008
        p_l_align = p_l_cur.copy()
        p_r_align = p_r_cur.copy()
        seated = False
        blocked = False
        sg_touch: Optional[float] = None
        last_wrench = {"Fx": 0.0, "Fy": 0.0, "Fz": 0.0, "Mx": 0.0, "Mz": 0.0, "dtau_tot": 0.0}

        max_dy_mm = min(33, max(18, int(round(gap_y0 * 1000.0)) + 20))
        dx_adm = 0.0
        dz_adm = 0.0
        for dy_mm in range(3, max_dy_mm + 1, 3):
            dy = dy_mm / 1000.0
            comp_vec = np.array([dx_adm, 0.0, dz_adm], dtype=float)
            p_l_try = p_l_align + np.array([0.0, -0.5 * dy, 0.0], dtype=float) - 0.5 * comp_vec
            p_r_try = p_r_align + np.array([0.0, +0.5 * dy, 0.0], dtype=float) + 0.5 * comp_vec
            _servo_both_arms_lockstep(
                gw, ctrl, p_l_try, R_l_ins, left_res["hand_q6"], left_res["q_mid6"],
                p_r_try, R_r_ins, right_res["hand_q6"], right_res["q_mid6"],
                steps=28, max_lin_vel=0.07, w_pos=16.0, w_rot=1.0,
            )
            time.sleep(0.10)
            st_i = gw.state()
            Rw_i = waist_rotation(st_i["waist_q"])
            p_l_fk, _, _ = waist_arm_fk("left", st_i["waist_q"], st_i["arm_q"][_side_slice("left")], fk_ml["pinch_center"])
            p_r_fk, _, _ = waist_arm_fk("right", st_i["waist_q"], st_i["arm_q"][_side_slice("right")], fk_mr["pinch_center"])
            lag_tot = float((p_r_try[1] - p_r_fk[1]) + (p_l_fk[1] - p_l_try[1]))
            wr = estimate_dual_wrench(st_i, tau_l0, tau_r0, fk_ml["pinch_center"], fk_mr["pinch_center"])
            last_wrench = wr
            fr_i = obs.capture()
            vis_i = detect_held_connectors_3d(
                fr_i["rgb"], fr_i["depth_m"], fr_i["intrinsics"], fr_i["T_torso_from_opt"],
                Rw_i, p_l_fk, p_r_fk, slot_offset_pel=_cur_slot_offset_pel(st_i),
            )
            sg = vis_i.get("shoulder_gap_y", 99.0) if vis_i.get("ok") else 99.0
            print(f"[coop-ins dy=+{dy_mm:2d}mm] sg={sg*1000:+.1f}mm Fy={wr['Fy']:+.1f}N Fx={wr['Fx']:+.1f}N Fz={wr['Fz']:+.1f}N lag={lag_tot*1000:+.1f}mm dtau={wr['dtau_tot']:.2f}Nm")

            # Gentle bilateral admittance compliance for lateral/vertical contact forces
            if abs(wr["Fx"]) > 1.5:
                dx_adm = float(np.clip(dx_adm + np.clip(0.0008 * wr["Fx"], -0.002, 0.002), -0.005, 0.005))
            if abs(wr["Fz"]) > 1.5:
                dz_adm = float(np.clip(dz_adm + np.clip(0.0008 * wr["Fz"], -0.002, 0.002), -0.005, 0.005))

            if (
                (vis_i.get("ok") and sg <= 0.0075)
                or (sg_touch is not None and vis_i.get("ok") and sg <= sg_touch - 0.0085)
                or (dy >= gap_y0 + 0.014 and lag_tot < 0.0045 and sg <= 0.0105)
            ):
                seated = True
                p_l_cur = p_l_try.copy()
                p_r_cur = p_r_try.copy()
                print(f"[coop-ins] SEATED (sg={sg*1000:.1f}mm)!")
                break
            if dy >= max(0.006, gap_y0 - 0.002) and sg >= 0.009 and (lag_tot >= 0.0035 or wr["Fy"] >= 3.0 or wr["dtau_tot"] >= 1.25):
                blocked = True
                sg_touch = sg if vis_i.get("ok") else None
                print(f"[coop-ins] BEZEL BLOCKED (sg_touch={sg_touch*1000 if sg_touch is not None else -1:.1f}mm, Fy={wr['Fy']:+.1f}N) -> force-guided cooperative rocking search...")
                break

        if blocked and (not seated):
            dy_back = max(0.0, gap_y0 - 0.004)
            p_l_back = p_l_align + np.array([0.0, -0.5 * dy_back, 0.0], dtype=float)
            p_r_back = p_r_align + np.array([0.0, +0.5 * dy_back, 0.0], dtype=float)
            _servo_both_arms_lockstep(
                gw, ctrl, p_l_back, R_l_ins, left_res["hand_q6"], left_res["q_mid6"],
                p_r_back, R_r_ins, right_res["hand_q6"], right_res["q_mid6"],
                steps=30, max_lin_vel=0.09, w_pos=16.0, w_rot=1.0,
            )

            # 12-point (X, Z) grid sorted by measured (Fx, Fz) / (Mx, Mz) alignment
            grid_12 = [
                (0.0025, 0.0), (-0.0025, 0.0), (0.0, 0.0025), (0.0, -0.0025),
                (0.0025, 0.0025), (-0.0025, -0.0025), (0.0025, -0.0025), (-0.0025, 0.0025),
                (0.0050, 0.0), (-0.0050, 0.0), (0.0, 0.0050), (0.0, -0.0050),
            ]
            f_dir = np.array([
                last_wrench["Fx"] + 2.0 * last_wrench["Mz"],
                last_wrench["Fz"] - 2.0 * last_wrench["Mx"],
            ], dtype=float)
            if float(np.linalg.norm(f_dir)) > 0.2:
                f_unit = f_dir / float(np.linalg.norm(f_dir))
                grid_12.sort(key=lambda o: -(o[0] * f_unit[0] + o[1] * f_unit[1]))

            rock_seq = [
                (0.0, 0.0),
                (+3.0, 0.0),
                (-3.0, 0.0),
                (0.0, +3.0),
                (0.0, -3.0),
            ]
            for idx, (ox, oz) in enumerate(grid_12, 1):
                p_l_sp = p_l_back + np.array([-0.5 * ox, 0.0, -0.5 * oz], dtype=float)
                p_r_sp = p_r_back + np.array([+0.5 * ox, 0.0, +0.5 * oz], dtype=float)
                _servo_both_arms_lockstep(
                    gw, ctrl, p_l_sp, R_l_ins, left_res["hand_q6"], left_res["q_mid6"],
                    p_r_sp, R_r_ins, right_res["hand_q6"], right_res["q_mid6"],
                    steps=24, max_lin_vel=0.09, w_pos=16.0, w_rot=1.0,
                )
                fy_prev = None
                for k_s, pstep in enumerate((0.004, 0.008, 0.012, 0.016)):
                    rp_d, ry_d = rock_seq[k_s % len(rock_seq)]
                    R_l_rock = _rot_z(math.radians(ry_d)) @ _rot_x(math.radians(rp_d)) @ R_l_ins
                    p_l_pr = p_l_sp + np.array([0.0, -0.5 * pstep, 0.0], dtype=float)
                    p_r_pr = p_r_sp + np.array([0.0, +0.5 * pstep, 0.0], dtype=float)
                    _servo_both_arms_lockstep(
                        gw, ctrl, p_l_pr, R_l_rock, left_res["hand_q6"], left_res["q_mid6"],
                        p_r_pr, R_r_ins, right_res["hand_q6"], right_res["q_mid6"],
                        steps=24, max_lin_vel=0.07, w_pos=16.0, w_rot=1.0,
                    )
                    st_s = gw.state()
                    Rw_s = waist_rotation(st_s["waist_q"])
                    p_l_fk, _, _ = waist_arm_fk("left", st_s["waist_q"], st_s["arm_q"][_side_slice("left")], fk_ml["pinch_center"])
                    p_r_fk, _, _ = waist_arm_fk("right", st_s["waist_q"], st_s["arm_q"][_side_slice("right")], fk_mr["pinch_center"])
                    wr_s = estimate_dual_wrench(st_s, tau_l0, tau_r0, fk_ml["pinch_center"], fk_mr["pinch_center"])
                    fr_s = obs.capture()
                    vis_s = detect_held_connectors_3d(
                        fr_s["rgb"], fr_s["depth_m"], fr_s["intrinsics"], fr_s["T_torso_from_opt"],
                        Rw_s, p_l_fk, p_r_fk, slot_offset_pel=_cur_slot_offset_pel(st_s),
                    )
                    sg = vis_s.get("shoulder_gap_y", 99.0) if vis_s.get("ok") else 99.0
                    fy_drop = (fy_prev - wr_s["Fy"]) if fy_prev is not None else 0.0
                    fy_prev = wr_s["Fy"]
                    print(f"[rock {idx:2d}/12 ({ox*1000:+.1f},{oz*1000:+.1f}) +{pstep*1000:.0f}mm L=({rp_d:+.0f},{ry_d:+.0f})d] sg={sg*1000:+.1f}mm Fy={wr_s['Fy']:+.1f}N")
                    if (
                        (vis_s.get("ok") and sg <= 0.0075)
                        or (sg_touch is not None and vis_s.get("ok") and sg <= sg_touch - 0.0085)
                        or (sg_touch is not None and vis_s.get("ok") and fy_drop >= 2.0 and sg <= sg_touch - 0.006)
                    ):
                        # Level both wrists back and seat flush (+4 mm split cooperatively)
                        p_l_seat = p_l_pr + np.array([0.0, -0.002, 0.0], dtype=float)
                        p_r_seat = p_r_pr + np.array([0.0, +0.002, 0.0], dtype=float)
                        _servo_both_arms_lockstep(
                            gw, ctrl, p_l_seat, R_l_ins, left_res["hand_q6"], left_res["q_mid6"],
                            p_r_seat, R_r_ins, right_res["hand_q6"], right_res["q_mid6"],
                            steps=28, max_lin_vel=0.06, w_pos=16.0, w_rot=1.0,
                        )
                        p_l_cur = p_l_seat.copy()
                        p_r_cur = p_r_seat.copy()
                        seated = True
                        print(f"[rock] SEATED at probe {idx}!")
                        break
                if seated:
                    break
                _servo_both_arms_lockstep(
                    gw, ctrl, p_l_sp, R_l_ins, left_res["hand_q6"], left_res["q_mid6"],
                    p_r_sp, R_r_ins, right_res["hand_q6"], right_res["q_mid6"],
                    steps=20, max_lin_vel=0.09, w_pos=16.0, w_rot=1.0,
                )

        print(f"[insert] FINAL seated={seated}")
        time.sleep(2.0)
        _save_rgb(obs, out_dir / "dual_05_inserted.jpg")
        insertion_attempted = True

        # Phase 5: Gently lower mated pair onto desk in lockstep, release both hands, lift up
        p_l_low = np.array([p_l_cur[0], p_l_cur[1], tz + 0.035], dtype=float)
        p_r_low = np.array([p_r_cur[0], p_r_cur[1], tz + 0.035], dtype=float)
        _servo_both_arms_lockstep(
            gw, ctrl, p_l_low, R_l_ins, left_res["hand_q6"], left_res["q_mid6"],
            p_r_low, R_r_ins, right_res["hand_q6"], right_res["q_mid6"],
            steps=60, max_lin_vel=0.12,
        )
        hq_open = np.zeros(12, dtype=float)
        hq_open[_hand_slice("left")] = np.clip(left_res["q_open6"], 0.0, 1.0)
        hq_open[_hand_slice("right")] = np.clip(right_res["q_open6"], 0.0, 1.0)
        gw.hand_cmd(hq_open.tolist())
        time.sleep(0.40)

        p_l_up = p_l_low + np.array([0.0, 0.0, 0.10], dtype=float)
        p_r_up = p_r_low + np.array([0.0, 0.0, 0.10], dtype=float)
        _servo_both_arms_lockstep(
            gw, ctrl, p_l_up, R_l_ins, left_res["q_open6"], left_res["q_mid6"],
            p_r_up, R_r_ins, right_res["q_open6"], right_res["q_mid6"],
            steps=45, max_lin_vel=0.18,
        )
        _save_rgb(obs, out_dir / "dual_06_final_desk.jpg")
        return 0 if seated else 1
    finally:
        if args.mode == "live":
            if right_raised or insertion_attempted:
                print("[dual] Retracting right arm around outside to rest...")
                try:
                    retract_to_rest(gw, "right", env_tz)
                except Exception as e:
                    print(f"  WARNING right retract: {e}")
            if insertion_attempted:
                print("[dual] Retracting left arm around outside to rest...")
                try:
                    retract_to_rest(gw, "left", env_tz)
                except Exception as e:
                    print(f"  WARNING left retract: {e}")
            elif left_raised and (not args.assume_left_held):
                print("[dual] Retracting left arm around outside to rest...")
                try:
                    retract_to_rest(gw, "left", env_tz)
                except Exception as e:
                    print(f"  WARNING left retract: {e}")
            else:
                print("[dual] Preserving left arm/hand grip intact (insertion not yet completed).")
        gw.close()


if __name__ == "__main__":
    raise SystemExit(main())
