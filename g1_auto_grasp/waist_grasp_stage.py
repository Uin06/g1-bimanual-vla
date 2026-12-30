#!/usr/bin/env python3
"""Waist-assisted outward-shoulder grasp helper for Unitree G1 + RH56DFQ.

Rotates waist (-16 deg right for left charger, +14 deg left for right USB-A plug)
so each target sits directly in front of the grasping shoulder, enabling outward
shoulder_roll (no chest self-collision) and natural shoulder-to-target approach yaw.
"""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from collision import EnvCollisionChecker
from env_map import load_env_map
from g1_kinematics import (
    forward_kinematics,
    load_calib,
    make_topdown_grasp_rotation,
    solve_ik,
    torso_from_d435_optical,
)
from gateway_client import GatewayClient
from hand_primitives import (
    charger_grasp_pose,
    check_contact_stop,
    open_ready_pose,
    plug_pinch_pose,
    progressive_close_steps,
)
from table_geometry import fit_table_plane_ransac, localize_grasp_point
from vlm_agent import VlmAgent, norm_to_pixel, refine_target_pixels, save_debug_overlay

ROOT = Path(__file__).resolve().parent
DEFAULT_CALIB = ROOT / "hand_eye_calib.json"
DEFAULT_ENV_MAP = ROOT / "env_map.json"
DEFAULT_RUNS = ROOT / "runs"


def _side_slice(side: str) -> slice:
    return slice(0, 7) if side == "left" else slice(7, 14)


def _hand_slice(side: str) -> slice:
    # DFX wire order: right[0..5], left[6..11]
    return slice(0, 6) if side == "right" else slice(6, 12)


def _move_arm(gw: GatewayClient, side: str, q7: np.ndarray, speed: float, label: str) -> bool:
    st = gw.state()
    arm = list(st["arm_q"])
    arm[_side_slice(side)] = [float(x) for x in q7]
    res = gw.arm_move(arm, speed=speed, timeout_s=25.0)
    print(f"[{side}] {label}: {res}")
    return bool(res.get("ok"))


def _set_hand(gw: GatewayClient, side: str, q6: np.ndarray) -> None:
    st = gw.state()
    hq = np.asarray(st["hand_q"], dtype=float)
    hq[_hand_slice(side)] = np.clip(q6, 0.0, 1.0)
    gw.hand_cmd(hq.tolist())


def _checker_for_live_table(base_chk: EnvCollisionChecker, live_table_z: float) -> EnvCollisionChecker:
    env_copy = dict(base_chk.env_map)
    if env_copy.get("table_slab"):
        ts = dict(env_copy["table_slab"])
        b = list(ts["box"])
        ts["z_top"] = round(float(live_table_z), 4)
        b[4] = round(float(live_table_z) - 0.16, 4)
        b[5] = round(float(live_table_z) + 0.015, 4)
        ts["box"] = b
        env_copy["table_slab"] = ts
    return EnvCollisionChecker(env_copy, safety_margin=base_chk.margin, check_voxels=False)


def _plan_outward_grasp(side: str, geom: dict, table_z: float, ee_off: np.ndarray, hover_dz: float, grasp_dz: float, lift_dz: float, chk: EnvCollisionChecker):
    live_chk = _checker_for_live_table(chk, table_z)
    s = 1.0 if side == "left" else -1.0
    p_obj = np.asarray(geom["pos_torso"], dtype=float)
    p_grasp = np.array([p_obj[0], p_obj[1], float(table_z) + grasp_dz])
    p_hover = np.array([p_obj[0], p_obj[1], float(table_z) + hover_dz])
    p_lift = np.array([p_obj[0], p_obj[1], float(table_z) + lift_dz])

    nat_yaw = float(math.atan2(p_grasp[1] - 0.16 * s, p_grasp[0]))
    R = make_topdown_grasp_rotation(side, nat_yaw, tilt_down_deg=15.0)
    seed = np.array([-0.55, 0.45 * s, -0.20 * s, 0.60, 0.0, 0.15, 0.0])

    q_hover, ih = solve_ik(side, p_hover, R, seed, ee_offset_xyz=ee_off, rot_weight=0.05)
    q_grasp, ig = solve_ik(side, p_grasp, R, q_hover, ee_offset_xyz=ee_off, rot_weight=0.05)
    q_lift, il = solve_ik(side, p_lift, R, q_grasp, ee_offset_xyz=ee_off, rot_weight=0.05)

    ok_g, clr_g, why_g = live_chk.check_config(side, q_grasp, allow_table_top_grasp=True)
    ok_h, clr_h, why_h = live_chk.check_config(side, q_hover, allow_table_top_grasp=False)
    info = {
        "nat_yaw_deg": round(math.degrees(nat_yaw), 1),
        "p_hover": np.round(p_hover, 4).tolist(),
        "p_grasp": np.round(p_grasp, 4).tolist(),
        "p_lift": np.round(p_lift, 4).tolist(),
        "q_hover": np.round(q_hover, 4).tolist(),
        "q_grasp": np.round(q_grasp, 4).tolist(),
        "q_lift": np.round(q_lift, 4).tolist(),
        "ih": ih,
        "ig": ig,
        "il": il,
        "sh_roll_grasp": round(float(q_grasp[1]), 4),
        "wr_pitch_grasp": round(float(q_grasp[5]), 4),
        "outward_ok": bool(s * float(q_grasp[1]) >= 0.06),
        "wr_pitch_ok": bool(abs(float(q_grasp[5])) <= 0.65),
        "chk_hover": [ok_h, round(clr_h, 4), why_h],
        "chk_grasp": [ok_g, round(clr_g, 4), why_g],
    }
    return q_hover, q_grasp, q_lift, info


def _descend_with_z_trim(
    gw: GatewayClient,
    side: str,
    p_grasp: np.ndarray,
    R: np.ndarray,
    q_grasp: np.ndarray,
    ee_off: np.ndarray,
    chk: EnvCollisionChecker,
    speed: float = 0.08,
) -> bool:
    """Descend to q_grasp and run up to 2 encoder-feedback Z-trim steps before closing."""
    s = 1.0 if side == "left" else -1.0
    if not _move_arm(gw, side, q_grasp, speed, "grasp"):
        return False
    time.sleep(1.2)
    p_cmd = np.asarray(p_grasp, dtype=float).copy()
    for it in range(1, 3):
        st = gw.state()
        q_act = np.asarray(st["arm_q"][_side_slice(side)], dtype=float)
        p_act, _, _ = forward_kinematics(side, q_act, ee_off)
        dz = float(p_grasp[2] - p_act[2])
        print(f"  [z-trim {it}] actual={np.round(p_act,4).tolist()} desired_z={p_grasp[2]:+.4f} dz_mm={dz*1000:+.1f} waist={np.round(st['waist_q'],4).tolist()}")
        if abs(dz) <= 0.008:
            break
        p_cmd[2] = max(float(p_grasp[2]) - 0.015, p_cmd[2] + float(np.clip(dz, -0.028, 0.020)))
        q_trim, info_t = solve_ik(side, p_cmd, R, q_act, ee_offset_xyz=ee_off, rot_weight=0.05)
        ok_t, clr_t, why_t = chk.check_config(side, q_trim, allow_table_top_grasp=True)
        if not (info_t["converged"] and s * float(q_trim[1]) >= 0.04 and ok_t):
            print(f"  [z-trim {it}] skipped (conv={info_t['converged']}, sh_r={q_trim[1]:+.3f}, chk={ok_t}:{why_t})")
            break
        if not _move_arm(gw, side, q_trim, 0.06, f"z_trim_{it}"):
            return False
        time.sleep(1.0)
    st_f = gw.state()
    p_f, _, _ = forward_kinematics(side, np.asarray(st_f["arm_q"][_side_slice(side)], dtype=float), ee_off)
    err_mm = (p_f - p_grasp) * 1000.0
    print(f"  [z-trim DONE] actual={np.round(p_f,4).tolist()} err_mm={np.round(err_mm,1).tolist()}")
    return True


def run_stage_left(gw: GatewayClient, calib: dict, chk: EnvCollisionChecker, vlm: VlmAgent, out_dir: Path) -> int:
    s = 1.0
    # 0. Open left hand and park out of view if currently raised above table
    _set_hand(gw, "left", open_ready_pose())
    time.sleep(0.45)
    st0 = gw.state()
    left_q0 = np.asarray(st0["arm_q"][:7], dtype=float)
    left_needs_park = float(np.max(np.abs(left_q0 - np.array([0.29, 0.14, 0.0, 0.98, 0.0, 0.0, 0.0])))) > 0.25
    if left_needs_park:
        for lbl, qt, spd in (
            ("park_up",   [-0.45, 0.45, 0.0, 0.55, 0.0, 0.0, 0.0], 0.12),
            ("park_q1",   [ 0.05, 1.20, 0.80, 0.70, 0.0, 0.0, 0.0], 0.14),
            ("park_q2",   [ 0.35, 1.10, 0.35, 1.05, 0.0, 0.0, 0.0], 0.14),
            ("park_rest", [ 0.29, 0.14, 0.0,  0.98, 0.0, 0.0, 0.0], 0.14),
        ):
            if not _move_arm(gw, "left", np.array(qt), spd, lbl):
                return 2
    left_already_up = False

    # 1. Rotate waist -16 deg right so white charger sits in front of LEFT shoulder
    print("[left] Rotating waist -> yaw=-16 deg (-0.28 rad)...")
    res = gw.waist_move([-0.28, 0.0, 0.0], speed=0.18, timeout_s=25.0)
    print("  waist_move:", res)
    if not res.get("ok"):
        return 2
    time.sleep(0.45)

    # 2. Fresh RGB-D + VLM + OpenCV refinement
    rgb, depth_m, intr, _ = gw.rgbd()
    T_opt = torso_from_d435_optical(calib)
    plane = fit_table_plane_ransac(depth_m, intr, T_torso_from_opt=T_opt)
    desc = "white rectangular USB wall charger block"
    det, _ = vlm.detect_target(rgb, desc, "left")
    det = refine_target_pixels(rgb, det, "left", desc)
    print("  DET:", det)
    if not det["found"]:
        return 3
    h, w = rgb.shape[:2]
    p_px = norm_to_pixel(tuple(det["pinch_1000"]), w, h)
    t_px = norm_to_pixel(tuple(det["tip_1000"]), w, h)
    geom = localize_grasp_point(p_px, t_px, depth_m, intr, T_opt, plane, object_height_m=0.032)
    print("  GEOM:", geom, "table_z:", plane["table_z_torso"])
    save_debug_overlay(rgb, det, geom, out_dir / "grasp_left_waist_detect.jpg")
    if float(geom["pos_torso"][1]) <= 0.04 or "hand" in str(det.get("reason", "")).lower():
        print(f"ERROR: invalid charger detection y={geom['pos_torso'][1]:+.3f} reason={det.get('reason')!r}; aborting!")
        return 3

    # 3. Solve natural-approach outward IK with calibrated left grasping pocket offset
    ee_off = np.array([0.185, -0.050, 0.0])
    tz = float(plane["table_z_torso"])
    q_hover, q_grasp, q_lift, info = _plan_outward_grasp("left", geom, tz, ee_off, hover_dz=0.13, grasp_dz=0.012, lift_dz=0.14, chk=chk)
    print("  PLAN:", json.dumps(info, indent=2))
    if not (info["ig"]["converged"] and info["ih"]["converged"] and info["outward_ok"] and info["wr_pitch_ok"] and info["chk_grasp"][0]):
        print("ERROR: left grasp plan failed safety gates; aborting before move!")
        return 3

    # 4. Approach -> hover -> descend with closed-loop Z trim -> capture bottom photo BEFORE closing
    if not left_already_up:
        q2 = np.array([0.35, 1.10 * s, 0.35 * s, 1.05, 0.0, 0.0, 0.0])
        q1 = np.array([0.05, 1.20 * s, 0.80 * s, 0.70, 0.0, 0.0, 0.0])
        for lbl, qt, spd in (("q2_back", q2, 0.14), ("q1_lift_out", q1, 0.14)):
            if not _move_arm(gw, "left", qt, spd, lbl):
                return 2
    if not _move_arm(gw, "left", q_hover, 0.14, "hover"):
        return 2

    nat_yaw = float(math.atan2(float(info["p_grasp"][1]) - 0.16 * s, float(info["p_grasp"][0])))
    R_g = make_topdown_grasp_rotation("left", nat_yaw, tilt_down_deg=15.0)
    if not _descend_with_z_trim(gw, "left", np.asarray(info["p_grasp"], dtype=float), R_g, q_grasp, ee_off, _checker_for_live_table(chk, tz), speed=0.08):
        return 2
    rgb_bot, _, _, _ = gw.rgbd()
    cv2.imwrite(str(out_dir / "grasp_left_at_bottom.jpg"), rgb_bot)
    print("  Saved runs/grasp_left_at_bottom.jpg")

    # 5. Progressive close toward charger_grasp_pose (squeeze ONLY on detected contact)
    ready_q = open_ready_pose()
    goal_q = charger_grasp_pose()
    contacted = False
    for step_idx, step_q in enumerate(progressive_close_steps(ready_q, goal_q, n_steps=6), start=1):
        _set_hand(gw, "left", step_q)
        time.sleep(0.45)
        st2 = gw.state()
        act_q = np.asarray(st2["hand_q"], dtype=float)[_hand_slice("left")]
        print(f"  close {step_idx}/6 cmd={np.round(step_q,2).tolist()} act={np.round(act_q,3).tolist()} frc={st2.get('hand_frc_raw',{}).get('left')}")
        if step_idx >= 2:
            lags = [abs(float(step_q[i] - act_q[i])) for i in (1, 2, 3, 4)]
            if max(lags) >= 0.035:
                print(f"  CONTACT STOP: lag={max(lags):.3f} on ch1..4 -> firm squeeze")
                squeeze = np.clip(act_q - np.array([0.06, 0.06, 0.06, 0.06, 0.06, 0.0]), 0.05, 1.0)
                squeeze[5] = act_q[5]
                _set_hand(gw, "left", squeeze)
                time.sleep(0.5)
                contacted = True
                break
    print(f"  close_contacted={contacted}")

    # 6. Lift straight UP -> chest-left hold pose [0.29, +0.14, +0.11]
    if not _move_arm(gw, "left", q_lift, 0.10, "lift"):
        return 2
    q_hold_seed = np.array([-0.40, 0.35, 0.0, 0.65, 0.70, 0.10, 0.0])
    q_hold, ihld = solve_ik("left", np.array([0.29, 0.14, 0.11]), None, q_hold_seed, ee_offset_xyz=ee_off)
    if ihld["converged"] and q_hold[1] >= 0.06 and chk.check_config("left", q_hold, allow_table_top_grasp=True)[0]:
        if not _move_arm(gw, "left", q_hold, 0.12, "chest_left_hold"):
            return 2
    else:
        print("  NOTE: staying at q_lift (chest_left_hold check:", ihld["converged"], round(float(q_hold[1]), 3), chk.check_config("left", q_hold, allow_table_top_grasp=True), ")")

    # 7. Rotate waist to +20 deg left so charger's former tabletop spot is 100% visually exposed!
    print("[left] Rotating waist -> yaw=+20 deg (+0.35 rad) to expose former charger spot...")
    res_w = gw.waist_move([0.35, 0.0, 0.0], speed=0.16, timeout_s=25.0)
    print("  waist_move:", res_w)
    time.sleep(0.45)

    st_f = gw.state()
    print("FINAL left ee(0.160):", np.round(forward_kinematics("left", np.asarray(st_f["arm_q"][:7]), ee_off)[0], 4).tolist())
    print("FINAL left hand_ang :", st_f.get("hand_ang_raw", {}).get("left"))
    print("FINAL left hand_frc :", st_f.get("hand_frc_raw", {}).get("left"))
    rgb2, _, _, _ = gw.rgbd()
    cv2.imwrite(str(out_dir / "grasp_left_waist_check.jpg"), rgb2)
    print("Saved runs/grasp_left_waist_check.jpg")
    return 0


def run_stage_right(gw: GatewayClient, calib: dict, chk: EnvCollisionChecker, vlm: VlmAgent, out_dir: Path) -> int:
    s = -1.0
    # 1. Rotate waist +20 deg left so black USB-A plug sits at y_torso ~ -0.11 m with large torso clearance
    print("[right] Rotating waist -> yaw=+20 deg (+0.35 rad)...")
    res = gw.waist_move([0.35, 0.0, 0.0], speed=0.16, timeout_s=25.0)
    print("  waist_move:", res)
    if not res.get("ok"):
        return 2
    time.sleep(0.45)

    # 2. Fresh RGB-D + VLM + OpenCV refinement
    rgb, depth_m, intr, _ = gw.rgbd()
    T_opt = torso_from_d435_optical(calib)
    plane = fit_table_plane_ransac(depth_m, intr, T_torso_from_opt=T_opt)
    desc = "black USB-A cable plug with silver metal head"
    det, _ = vlm.detect_target(rgb, desc, "right")
    det = refine_target_pixels(rgb, det, "right", desc)
    print("  DET:", det)
    if not det["found"]:
        return 3
    h, w = rgb.shape[:2]
    p_px = norm_to_pixel(tuple(det["pinch_1000"]), w, h)
    t_px = norm_to_pixel(tuple(det["tip_1000"]), w, h)
    geom = localize_grasp_point(p_px, t_px, depth_m, intr, T_opt, plane, object_height_m=0.008)
    print("  GEOM:", geom, "table_z:", plane["table_z_torso"])
    save_debug_overlay(rgb, det, geom, out_dir / "grasp_right_waist_detect.jpg")
    if float(geom["pos_torso"][1]) >= -0.04:
        print(f"ERROR: plug y={geom['pos_torso'][1]:+.3f} not far enough right (-0.04); aborting before move!")
        return 3

    # 3. Solve natural-approach outward IK with calibrated right pinch pocket offset
    ee_off = np.array([0.185, 0.045, 0.0])
    tz = float(plane["table_z_torso"])
    q_hover, q_grasp, q_lift, info = _plan_outward_grasp("right", geom, tz, ee_off, hover_dz=0.12, grasp_dz=0.010, lift_dz=0.13, chk=chk)
    print("  PLAN:", json.dumps(info, indent=2))
    if not (info["ig"]["converged"] and info["ih"]["converged"] and info["outward_ok"] and info["wr_pitch_ok"] and info["chk_grasp"][0]):
        print("ERROR: right grasp plan failed safety gates; aborting before move!")
        return 3

    # 4. Open hand + outward-yaw clearance approach -> hover -> descend with closed-loop Z trim
    _set_hand(gw, "right", open_ready_pose())
    time.sleep(0.45)
    q2 = np.array([0.35, 1.10 * s, 0.35 * s, 1.05, 0.0, 0.0, 0.0])
    q1 = np.array([0.05, 1.20 * s, 0.80 * s, 0.70, 0.0, 0.0, 0.0])
    for lbl, qt, spd in (("q2_back", q2, 0.14), ("q1_lift_out", q1, 0.14), ("hover", q_hover, 0.14)):
        if not _move_arm(gw, "right", qt, spd, lbl):
            return 2
    nat_yaw = float(math.atan2(float(info["p_grasp"][1]) - 0.16 * s, float(info["p_grasp"][0])))
    R_g = make_topdown_grasp_rotation("right", nat_yaw, tilt_down_deg=15.0)
    if not _descend_with_z_trim(gw, "right", np.asarray(info["p_grasp"], dtype=float), R_g, q_grasp, ee_off, _checker_for_live_table(chk, tz), speed=0.08):
        return 2
    rgb_bot, _, _, _ = gw.rgbd()
    cv2.imwrite(str(out_dir / "grasp_right_at_bottom.jpg"), rgb_bot)
    print("  Saved runs/grasp_right_at_bottom.jpg")

    # 5. Progressive close toward plug_pinch_pose
    ready_q = open_ready_pose()
    goal_q = plug_pinch_pose()
    contacted = False
    for step_idx, step_q in enumerate(progressive_close_steps(ready_q, goal_q, n_steps=6), start=1):
        _set_hand(gw, "right", step_q)
        time.sleep(0.45)
        st2 = gw.state()
        act_q = np.asarray(st2["hand_q"], dtype=float)[_hand_slice("right")]
        print(f"  close {step_idx}/6 cmd={np.round(step_q,2).tolist()} act={np.round(act_q,3).tolist()} frc={st2.get('hand_frc_raw',{}).get('right')}")
        if step_idx >= 2:
            hit, why = check_contact_stop(step_q, act_q)
            if hit:
                print(f"  CONTACT STOP: {why} -> firm squeeze")
                squeeze = np.clip(act_q - np.array([0.0, 0.0, 0.05, 0.05, 0.05, 0.0]), 0.05, 1.0)
                squeeze[5] = act_q[5]
                _set_hand(gw, "right", squeeze)
                time.sleep(0.4)
                contacted = True
                break
    print(f"  close_contacted={contacted}")

    # 6. Lift straight UP, rotate waist back to 0, bring both arms to chest presentation view
    if not _move_arm(gw, "right", q_lift, 0.10, "lift"):
        return 2
    print("[right] Returning waist -> [0, 0, 0]...")
    res_w = gw.waist_move([0.0, 0.0, 0.0], speed=0.16, timeout_s=25.0)
    print("  waist_move:", res_w)
    if not res_w.get("ok"):
        return 2

    q_r_chest, ir = solve_ik("right", np.array([0.27, -0.07, 0.10]), None, np.array([-0.40, -0.35, 0.0, 0.65, -0.70, 0.10, 0.0]), ee_offset_xyz=ee_off)
    q_l_chest, il = solve_ik("left", np.array([0.27, 0.07, 0.10]), None, np.array([-0.40, 0.35, 0.0, 0.65, 0.70, 0.10, 0.0]), ee_offset_xyz=np.array([0.160, 0.0, 0.0]))
    if ir["converged"] and chk.check_config("right", q_r_chest, allow_table_top_grasp=True)[0]:
        _move_arm(gw, "right", q_r_chest, 0.12, "chest_right")
    if il["converged"] and chk.check_config("left", q_l_chest, allow_table_top_grasp=True)[0]:
        _move_arm(gw, "left", q_l_chest, 0.12, "chest_left")

    time.sleep(0.5)
    st_f = gw.state()
    print("FINAL left  ee:", np.round(forward_kinematics("left", np.asarray(st_f["arm_q"][:7]), np.array([0.160, 0.0, 0.0]))[0], 4).tolist())
    print("FINAL right ee:", np.round(forward_kinematics("right", np.asarray(st_f["arm_q"][7:]), ee_off)[0], 4).tolist())
    print("FINAL hand_ang:", st_f.get("hand_ang_raw"))
    print("FINAL hand_frc:", st_f.get("hand_frc_raw"))
    rgb2, _, _, _ = gw.rgbd()
    cv2.imwrite(str(out_dir / "grasp_both_chest.jpg"), rgb2)
    print("Saved runs/grasp_both_chest.jpg")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("left", "right"), required=True)
    p.add_argument("--host", default="192.168.123.164")
    p.add_argument("--port", type=int, default=18556)
    p.add_argument("--calib", default=str(DEFAULT_CALIB))
    p.add_argument("--env-map", default=str(DEFAULT_ENV_MAP))
    p.add_argument("--out-dir", default=str(DEFAULT_RUNS))
    args = p.parse_args()

    gw = GatewayClient(args.host, args.port)
    calib = load_calib(Path(args.calib))
    env = load_env_map(Path(args.env_map))
    if env is None:
        print("ERROR: env_map.json required", file=sys.stderr)
        return 1
    chk = EnvCollisionChecker(env)
    vlm = VlmAgent()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "left":
        return run_stage_left(gw, calib, chk, vlm, out_dir)
    return run_stage_right(gw, calib, chk, vlm, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
