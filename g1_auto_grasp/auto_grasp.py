#!/usr/bin/env python3
"""Autonomous tabletop USB grasp & Qwen-guided insertion agent for Unitree G1 + RH56DFQ.

Modes:
  dry-run      (default, ZERO motion): fetch RGB-D + state (or offline --image),
               run local VLM (qwen3-vl:4b-instruct), fit tabletop plane, compute 3D pose,
               solve 7-DoF IK, save debug overlay JPEG(s). Supports --side left|right|both.
  scan-env     (requires --confirm-motion): sweep waist + Livox MID-360 snapshot to build
               3D voxel occupancy map & keep-out boxes (env_map.json).
  hover        (requires --confirm-motion): open hand & move arm(s) 15 cm above target(s).
  retract      (requires --confirm-motion): safely lift both arms high, then return via
               collision-free paths to rest and release control.
  grasp        (requires --confirm-motion): single-arm grasp -> VLM+q verify -> chest handover
               -> smooth release for exoskeleton teleop (G1_Inspire).
  insert       (requires --confirm-motion): dual-arm grasp (left charger, right USB plug) ->
               Qwen visual-servo chest alignment -> gentle compliant push + spiral retry ->
               post-insertion visual verification.
  calib-offset: update hand_eye_calib.json residual offset from hover discrepancy.
"""

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Optional

import cv2
import numpy as np

from collision import EnvCollisionChecker
from env_map import load_env_map, scan_environment
from g1_kinematics import (
    forward_kinematics,
    load_calib,
    make_topdown_grasp_rotation,
    solve_ik,
    torso_from_d435_optical,
    wrist_to_pinch,
)
from gateway_client import GatewayClient
from hand_primitives import (
    HandForceBaseline,
    charger_grasp_pose,
    check_contact_stop,
    open_ready_pose,
    pinch_target_pose,
    plug_pinch_pose,
    progressive_close_steps,
)
from table_geometry import fit_table_plane_ransac, localize_grasp_point
from vlm_agent import VlmAgent, draw_grid_overlay, norm_to_pixel, refine_target_pixels, save_debug_overlay

DEFAULT_CALIB = Path(__file__).resolve().parent / "hand_eye_calib.json"
DEFAULT_ENV_MAP = Path(__file__).resolve().parent / "env_map.json"
DEFAULT_RUNS = Path(__file__).resolve().parent / "runs"


def _side_slice(side: str) -> slice:
    return slice(0, 7) if side == "left" else slice(7, 14)


def _hand_wire_slice(side: str) -> slice:
    # DFX wire order: right[0..5], left[6..11]
    return slice(0, 6) if side == "right" else slice(6, 12)


def _set_side_hand(wire_12: np.ndarray, side: str, q6: np.ndarray) -> list:
    out = np.asarray(wire_12, dtype=float).copy()
    out[_hand_wire_slice(side)] = np.clip(q6, 0.0, 1.0)
    return [float(x) for x in out]


def _set_side_arm(arm_14: np.ndarray, side: str, q7: np.ndarray) -> list:
    out = np.asarray(arm_14, dtype=float).copy()
    out[_side_slice(side)] = q7
    return [float(x) for x in out]


def _check_side_guard(side: str, geom: Optional[dict]) -> Optional[str]:
    if not geom or "pos_torso" not in geom:
        return "missing geometry"
    y = float(geom["pos_torso"][1])
    if side == "left" and y < -0.10:
        return f"left target crosses far right (pos_torso.y={y:+.3f} < -0.10)"
    if side == "right" and y > 0.10:
        return f"right target crosses far left (pos_torso.y={y:+.3f} > +0.10)"
    return None


def _plan_pick(
    side: str,
    arm_q_14: np.ndarray,
    geom: dict,
    calib: dict,
    hover_z: float = 0.15,
    lift_z: float = 0.10,
    tilt_down_deg: float = 15.0,
    checker: Optional[EnvCollisionChecker] = None,
) -> dict:
    ee_off = wrist_to_pinch(side, calib)
    s = 1.0 if side == "left" else -1.0
    seeds = [
        np.array([-0.45, 0.35 * s, 0.0, 0.50, 0.0, 0.20, 0.0]),
        np.array([-0.55, 0.70 * s, 0.0, 0.30, 0.0, 0.35, 0.0]),
        np.array([-0.35, 0.55 * s, -0.20 * s, 0.65, 0.0, 0.15, 0.0]),
    ]
    p_grasp = np.asarray(geom["pos_torso"], dtype=float)
    p_hover = p_grasp + np.array([0.0, 0.0, hover_z])
    p_lift = p_grasp + np.array([0.0, 0.0, lift_z])
    R_target = make_topdown_grasp_rotation(side, float(geom["yaw_rad"]), tilt_down_deg=tilt_down_deg)

    best_score = None
    q_hover, info_hover = None, None
    for q_seed in seeds:
        q_cand, info_cand = solve_ik(side, p_hover, R_target, q_seed, ee_offset_xyz=ee_off)
        outward = bool(s * float(q_cand[1]) >= 0.0)
        if checker is not None:
            ok_chk, clr, _ = checker.check_config(side, q_cand, allow_table_top_grasp=False)
        else:
            ok_chk, clr = True, -float(info_cand["max_dq_rad"])
        score = (bool(info_cand["converged"]), ok_chk, outward, float(clr))
        if best_score is None or score > best_score:
            best_score = score
            q_hover, info_hover = q_cand, info_cand

    assert q_hover is not None and info_hover is not None
    q_grasp, info_grasp = solve_ik(side, p_grasp, R_target, q_hover, ee_offset_xyz=ee_off)
    q_lift, info_lift = solve_ik(side, p_lift, R_target, q_grasp, ee_offset_xyz=ee_off)
    q_chest = np.asarray(calib["chest_handover_q"][side], dtype=float)

    return {
        "side": side,
        "hover_pos": [round(float(x), 4) for x in p_hover],
        "grasp_pos": [round(float(x), 4) for x in p_grasp],
        "lift_pos": [round(float(x), 4) for x in p_lift],
        "q_hover": [round(float(x), 5) for x in q_hover],
        "q_grasp": [round(float(x), 5) for x in q_grasp],
        "q_lift": [round(float(x), 5) for x in q_lift],
        "q_chest": [round(float(x), 5) for x in q_chest],
        "ik_hover": info_hover,
        "ik_grasp": info_grasp,
        "ik_lift": info_lift,
        "all_converged": bool(info_hover["converged"] and info_grasp["converged"] and info_lift["converged"]),
    }


def _offline_synth_depth(h: int, w: int, intr: dict, T_torso_from_opt: np.ndarray, table_z_torso: float = -0.05):
    ys, xs = np.meshgrid(np.arange(h, dtype=float), np.arange(w, dtype=float), indexing="ij")
    rx = (xs - float(intr["ppx"])) / float(intr["fx"])
    ry = (ys - float(intr["ppy"])) / float(intr["fy"])
    R = T_torso_from_opt[:3, :3]
    t = T_torso_from_opt[:3, 3]
    n_opt = R.T @ np.array([0.0, 0.0, 1.0])
    d_opt = float(t[2] - table_z_torso)
    denom = n_opt[0] * rx + n_opt[1] * ry + n_opt[2]
    z = np.where(np.abs(denom) > 1e-4, -d_opt / np.where(np.abs(denom) > 1e-4, denom, 1.0), 0.0)
    z = np.where((z >= 0.25) & (z <= 1.4), z, 0.0).astype(np.float32)
    return z


def _perceive_one_side(
    args,
    side: str,
    target_desc: str,
    object_height: float,
    rgb: np.ndarray,
    depth_m: np.ndarray,
    intr: dict,
    arm_q_14: np.ndarray,
    plane: dict,
    T_torso_opt: np.ndarray,
    calib: dict,
    vlm: VlmAgent,
    checker: Optional[EnvCollisionChecker] = None,
) -> dict:
    t0 = time.monotonic()
    det, raw_vlm = vlm.detect_target(rgb, target_desc, side)
    if det.get("found"):
        det = refine_target_pixels(rgb, det, side, target_desc)
    vlm_s = time.monotonic() - t0
    geom = None
    plan = None
    if det["found"]:
        h, w = rgb.shape[:2]
        pinch_px = norm_to_pixel(tuple(det["pinch_1000"]), w, h)
        tip_px = norm_to_pixel(tuple(det["tip_1000"]), w, h)
        geom = localize_grasp_point(
            pinch_px, tip_px, depth_m, intr, T_torso_opt, plane, object_height_m=object_height
        )
        if math.hypot(det["tip_1000"][0] - det["pinch_1000"][0], det["tip_1000"][1] - det["pinch_1000"][1]) < 15.0:
            geom["yaw_rad"] = 0.0
            geom["yaw_deg"] = 0.0
        plan = _plan_pick(
            side, arm_q_14, geom, calib,
            hover_z=args.hover_z, lift_z=args.lift_z, tilt_down_deg=15.0, checker=checker,
        )

    out_img = Path(args.out_dir) / f"{args.mode}_{side}_overlay.jpg"
    save_debug_overlay(rgb, det, geom, out_img)
    report = {
        "mode": args.mode,
        "side": side,
        "target": target_desc,
        "object_height_m": object_height,
        "vlm_model": args.vlm_model,
        "vlm_latency_s": round(vlm_s, 2),
        "detection": det,
        "table_plane": {
            "inlier_ratio": plane["inlier_ratio"],
            "inlier_count": plane["inlier_count"],
            "table_z_torso": plane["table_z_torso"],
        },
        "geometry": geom,
        "plan": plan,
        "overlay_path": str(out_img),
        "raw_vlm": raw_vlm,
    }
    out_json = Path(args.out_dir) / f"{args.mode}_{side}_report.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def run_perceive_and_plan(
    args,
    calib: dict,
    gw: Optional[GatewayClient],
    vlm: VlmAgent,
    checker: Optional[EnvCollisionChecker] = None,
) -> dict:
    T_torso_opt = torso_from_d435_optical(calib)
    if args.image:
        rgb = cv2.imread(str(args.image))
        if rgb is None:
            raise RuntimeError(f"Failed to read offline image: {args.image}")
        h, w = rgb.shape[:2]
        intr = {"width": w, "height": h, "fx": 606.9, "fy": 607.3, "ppx": w / 2.0, "ppy": h / 2.0}
        depth_m = _offline_synth_depth(h, w, intr, T_torso_opt, table_z_torso=-0.05)
        arm_q_14 = np.zeros(14, dtype=float)
    else:
        assert gw is not None
        state = gw.state()
        if not state.get("lowstate_valid"):
            raise RuntimeError(f"Gateway lowstate invalid: {state}")
        arm_q_14 = np.asarray(state["arm_q"], dtype=float)
        rgb, depth_m, intr, _ = gw.rgbd()

    plane = fit_table_plane_ransac(depth_m, intr, T_torso_from_opt=T_torso_opt)
    if args.side == "both":
        rep_l = _perceive_one_side(
            args, "left", args.left_target, args.left_height,
            rgb, depth_m, intr, arm_q_14, plane, T_torso_opt, calib, vlm, checker=checker,
        )
        rep_r = _perceive_one_side(
            args, "right", args.right_target, args.right_height,
            rgb, depth_m, intr, arm_q_14, plane, T_torso_opt, calib, vlm, checker=checker,
        )
        return {"mode": args.mode, "side": "both", "left": rep_l, "right": rep_r}

    target = args.target if args.target else (args.left_target if args.side == "left" else args.right_target)
    obj_h = args.object_height if args.object_height is not None else (
        args.left_height if args.side == "left" else args.right_height
    )
    return _perceive_one_side(
        args, args.side, target, obj_h,
        rgb, depth_m, intr, arm_q_14, plane, T_torso_opt, calib, vlm, checker=checker,
    )


def _checked_move_side(
    gw: GatewayClient,
    side: str,
    q_goal,
    checker: Optional[EnvCollisionChecker],
    speed: float,
    allow_table_top_grasp: bool = False,
    label: str = "goal",
) -> bool:
    """Validate/plan a collision-free path using EnvCollisionChecker before moving."""
    st = gw.state()
    arm_cur = np.asarray(st["arm_q"], dtype=float)
    q_start = arm_cur[_side_slice(side)]
    other_q = arm_cur[_side_slice("right" if side == "left" else "left")]
    qg = np.asarray(q_goal, dtype=float)

    if checker is not None:
        path, info = checker.plan_safe_path(
            side, q_start, qg, other_q=other_q, allow_table_top_grasp=allow_table_top_grasp
        )
        if path is None:
            print(f"[{side}] BLOCKED by collision checker ({label}): {info}")
            return False
        print(f"[{side}] Collision-checked path -> {label}: {info}")
        waypoints = path[1:]
    else:
        waypoints = [qg]

    for idx, wp in enumerate(waypoints, start=1):
        st_w = gw.state()
        res = gw.arm_move(_set_side_arm(np.asarray(st_w["arm_q"], dtype=float), side, wp), speed=speed, timeout_s=25.0)
        if not res.get("ok"):
            print(f"[{side}] ERROR: arm_move({label} wp {idx}/{len(waypoints)}) failed:", res)
            return False
    return True


def _safe_approach_above_table(
    gw: GatewayClient,
    side: str,
    q_hover,
    calib: dict,
    table_z: Optional[float],
    speed: float,
    open_hand: bool = True,
    checker: Optional[EnvCollisionChecker] = None,
) -> bool:
    """Open hand and move safely to hover using env_map collision planner when available."""
    st = gw.state()
    if open_hand:
        res_h = gw.hand_cmd(_set_side_hand(np.asarray(st["hand_q"], dtype=float), side, open_ready_pose()))
        if not res_h.get("ok"):
            print(f"[{side}] ERROR: hand_cmd rejected:", res_h)
            return False
        time.sleep(0.5)

    if checker is not None:
        return _checked_move_side(gw, side, q_hover, checker, speed=speed, allow_table_top_grasp=False, label="hover")

    # Fallback heuristic when env_map.json does not exist yet
    tz = 0.10 if table_z is None else float(table_z)
    ee_off = wrist_to_pinch(side, calib)
    st = gw.state()
    arm_cur = np.asarray(st["arm_q"], dtype=float)
    p_cur, _, _ = forward_kinematics(side, arm_cur[_side_slice(side)], ee_off)
    s = 1.0 if side == "left" else -1.0

    if p_cur[2] < tz + 0.08:
        q_side_out = np.array([0.25, 1.25 * s, 0.0, 1.05, 0.0, 0.0, 0.0])
        q_side_high = np.array([-0.55, 1.30 * s, 0.0, 0.55, 0.0, 0.0, 0.0])
        q_over = np.array([-0.85, 0.35 * s, 0.0, 0.35, 0.0, 0.25, 0.0])

        print(f"[{side}] Below table height (z={p_cur[2]:+.3f} < {tz+0.08:+.3f}): swinging out wide behind edge...")
        res = gw.arm_move(_set_side_arm(arm_cur, side, q_side_out), speed=speed)
        if not res.get("ok"):
            print(f"[{side}] ERROR: arm_move(side_out) failed:", res)
            return False

        for label, wp in (("side_high", q_side_high), ("above_table", q_over)):
            print(f"[{side}] Clearing table -> {label}...")
            st_w = gw.state()
            res = gw.arm_move(_set_side_arm(np.asarray(st_w["arm_q"], dtype=float), side, wp), speed=speed)
            if not res.get("ok"):
                print(f"[{side}] ERROR: arm_move({label}) failed:", res)
                return False
    elif abs(arm_cur[_side_slice(side)][1]) >= 0.85:
        q_over = np.array([-0.85, 0.35 * s, 0.0, 0.35, 0.0, 0.25, 0.0])
        print(f"[{side}] Wide posture (sh_roll={arm_cur[_side_slice(side)][1]:+.2f}): sweeping inward via q_over...")
        res = gw.arm_move(_set_side_arm(arm_cur, side, q_over), speed=speed)
        if not res.get("ok"):
            print(f"[{side}] ERROR: arm_move(q_over) failed:", res)
            return False

    print(f"[{side}] Moving to hover pose...")
    st_fin = gw.state()
    res = gw.arm_move(_set_side_arm(np.asarray(st_fin["arm_q"], dtype=float), side, np.asarray(q_hover, dtype=float)), speed=speed)
    if not res.get("ok"):
        print(f"[{side}] ERROR: arm_move(hover) failed:", res)
        return False
    return True


def _execute_grasp_one_arm(
    gw: GatewayClient,
    vlm: VlmAgent,
    side: str,
    report: dict,
    calib: dict,
    speed: float,
    baseline: Optional[HandForceBaseline],
    target_desc: str,
    checker: Optional[EnvCollisionChecker] = None,
) -> bool:
    if not report["detection"]["found"]:
        print(f"[{side}] VLM did not find target:", report["detection"]["reason"])
        return False
    if not report["geometry"]["workspace_ok"]:
        print(f"[{side}] ERROR: target outside workspace:", report["geometry"]["workspace_issues"])
        return False
    guard_err = _check_side_guard(side, report["geometry"])
    if guard_err:
        print(f"[{side}] ERROR: side safety guard blocked move: {guard_err}")
        return False
    if not report["plan"]["all_converged"]:
        print(f"[{side}] ERROR: IK did not converge:", report["plan"])
        return False

    table_z = report["table_plane"].get("table_z_torso")
    if not _safe_approach_above_table(gw, side, report["plan"]["q_hover"], calib, table_z, speed, open_hand=True, checker=checker):
        return False

    ready_q = open_ready_pose()
    print(f"[{side}] Descending to grasp pose {report['plan']['grasp_pos']}...")
    if not _checked_move_side(gw, side, report["plan"]["q_grasp"], checker, speed=min(speed, 0.10), allow_table_top_grasp=True, label="grasp"):
        return False

    print(f"[{side}] Closing hand progressively...")
    close_goal = charger_grasp_pose() if side == "left" else plug_pinch_pose()
    for step_idx, step_q in enumerate(progressive_close_steps(ready_q, close_goal, n_steps=6), start=1):
        st_cur = gw.state()
        hand_cur = np.asarray(st_cur["hand_q"], dtype=float)
        gw.hand_cmd(_set_side_hand(hand_cur, side, step_q))
        time.sleep(0.45)
        st2 = gw.state()
        actual_q = np.asarray(st2["hand_q"], dtype=float)[_hand_wire_slice(side)]
        if step_idx < 2:
            continue
        fdelta = None
        if baseline and st2.get("hand_ang_raw") and st2.get("hand_frc_raw"):
            fdelta = baseline.delta(side, st2["hand_ang_raw"][side], st2["hand_frc_raw"][side])
        stop_hit, why = check_contact_stop(step_q, actual_q, force_delta=fdelta)
        if stop_hit:
            print(f"[{side}] Contact stop triggered at step {step_idx}: {why} -> applying firm squeeze")
            squeeze = np.clip(actual_q - np.array([0.0, 0.0, 0.04, 0.04, 0.04, 0.0]), 0.05, 1.0)
            squeeze[5] = actual_q[5]
            gw.hand_cmd(_set_side_hand(np.asarray(st2["hand_q"], dtype=float), side, squeeze))
            time.sleep(0.4)
            break

    print(f"[{side}] Lifting...")
    st_lift = gw.state()
    res = gw.arm_move(_set_side_arm(np.asarray(st_lift["arm_q"], dtype=float), side, report["plan"]["q_lift"]), speed=min(speed, 0.12))
    if not res.get("ok"):
        print(f"[{side}] ERROR: arm_move(lift) failed:", res)
        return False

    rgb_after, _, _, _ = gw.rgbd()
    st_after = gw.state()
    q_after = np.asarray(st_after["hand_q"], dtype=float)[_hand_wire_slice(side)].tolist()
    verdict = vlm.verify_grasp(rgb_after, target_desc, side, q_after)
    print(f"[{side}] Post-grasp verdict:", json.dumps(verdict, ensure_ascii=False))
    return bool(verdict["grasped"])


def _save_align_overlay(rgb: np.ndarray, res: dict, out_path: Path):
    vis = draw_grid_overlay(rgb, step=100)
    h, w = vis.shape[:2]
    if res.get("visible") and res.get("socket_1000") and res.get("plug_tip_1000"):
        sx, sy = norm_to_pixel(tuple(res["socket_1000"]), w, h)
        px, py = norm_to_pixel(tuple(res["plug_tip_1000"]), w, h)
        cv2.circle(vis, (int(sx), int(sy)), 6, (0, 255, 0), -1)
        cv2.circle(vis, (int(px), int(py)), 6, (0, 0, 255), -1)
        cv2.arrowedLine(vis, (int(px), int(py)), (int(sx), int(sy)), (255, 255, 0), 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def run_insert_mode(
    args,
    calib: dict,
    gw: GatewayClient,
    vlm: VlmAgent,
    baseline: Optional[HandForceBaseline],
    checker: Optional[EnvCollisionChecker] = None,
) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dual-arm tabletop grasp
    for side, desc, obj_h in (
        ("left", args.left_target, args.left_height),
        ("right", args.right_target, args.right_height),
    ):
        ok = False
        for attempt in range(1, args.max_retries + 2):
            print(f"\n=== [{side}] Grasp attempt {attempt}/{args.max_retries + 1} ===")
            st = gw.state()
            arm_q_14 = np.asarray(st["arm_q"], dtype=float)
            rgb, depth_m, intr, _ = gw.rgbd()
            T_torso_opt = torso_from_d435_optical(calib)
            plane = fit_table_plane_ransac(depth_m, intr, T_torso_from_opt=T_torso_opt)
            rep = _perceive_one_side(args, side, desc, obj_h, rgb, depth_m, intr, arm_q_14, plane, T_torso_opt, calib, vlm, checker=checker)
            if _execute_grasp_one_arm(gw, vlm, side, rep, calib, args.speed, baseline, desc, checker=checker):
                ok = True
                break
            if attempt <= args.max_retries:
                st_r = gw.state()
                gw.hand_cmd(_set_side_hand(np.asarray(st_r["hand_q"], dtype=float), side, open_ready_pose()))
                time.sleep(0.5)
        if not ok:
            print(f"FAILED: could not grasp {side} object.")
            return 3
        if side == "left":
            # Move left charger safely up to chest pose before right arm sweeps in
            ee_l = wrist_to_pinch("left", calib)
            st_lc = gw.state()
            arm_lc = np.asarray(st_lc["arm_q"], dtype=float)
            p_left_chest = np.array([0.27, 0.06, 0.10])
            q_l_chest, info_lc = solve_ik("left", p_left_chest, None, arm_lc[:7], ee_offset_xyz=ee_l)
            if info_lc["converged"]:
                print("\n=== Raising left charger to chest pose (clear of right arm) ===")
                res_lc = gw.arm_move(_set_side_arm(arm_lc, "left", q_l_chest), speed=min(args.speed, 0.15))
                if not res_lc.get("ok"):
                    print("ERROR: left chest raise failed:", res_lc)
                    return 2

    # 2. Bring right arm to chest presentation pose (left is already holding charger at chest)
    ee_r = wrist_to_pinch("right", calib)
    st = gw.state()
    arm_cur = np.asarray(st["arm_q"], dtype=float)

    p_right_pre = np.array([0.27, -0.06, 0.10])
    q_r_pre, info_r = solve_ik("right", p_right_pre, None, arm_cur[7:], ee_offset_xyz=ee_r)
    if not info_r["converged"]:
        print("ERROR: right chest pose IK failed:", info_r)
        return 2
    print("\n=== Moving right arm to chest pre-alignment pose ===")
    res = gw.arm_move(_set_side_arm(arm_cur, "right", q_r_pre), speed=min(args.speed, 0.15))
    if not res.get("ok"):
        print("ERROR: arm_move(chest) failed:", res)
        return 2

    # 3. Qwen closed-loop visual-servo alignment
    T_torso_opt = torso_from_d435_optical(calib)
    R_torso_opt = T_torso_opt[:3, :3]
    for it in range(1, args.align_iters + 1):
        rgb, depth_m, intr, _ = gw.rgbd()
        al = vlm.estimate_alignment(rgb)
        _save_align_overlay(rgb, al, out_dir / f"align_iter_{it}.jpg")
        print(f"[align {it}/{args.align_iters}]", json.dumps({k: v for k, v in al.items() if k != "raw"}, ensure_ascii=False))
        if not al["visible"]:
            print("WARNING: socket/plug not both visible; stopping alignment loop.")
            break
        if al["aligned"] or al["action"] == "push":
            print("[align] Qwen reports aligned -> proceeding to compliant push.")
            break

        h, w = rgb.shape[:2]
        sx, sy = norm_to_pixel(tuple(al["socket_1000"]), w, h)
        px, py = norm_to_pixel(tuple(al["plug_tip_1000"]), w, h)
        z_est = 0.40
        patch = depth_m[max(0, int(sy) - 5) : min(h, int(sy) + 6), max(0, int(sx) - 5) : min(w, int(sx) + 6)]
        valid = patch[np.isfinite(patch) & (patch >= 0.20) & (patch <= 1.0)]
        if valid.size >= 3:
            z_est = float(np.median(valid))

        # Back-project pixel delta into torso frame (clamp each micro-step to <= 2.5 cm)
        d_opt = np.array([(sx - px) * z_est / float(intr["fx"]), (sy - py) * z_est / float(intr["fy"]), 0.0])
        d_torso = R_torso_opt @ d_opt
        step_xz = np.clip(np.array([d_torso[0], 0.0, d_torso[2]]), -0.025, 0.025)

        st_a = gw.state()
        arm_a = np.asarray(st_a["arm_q"], dtype=float)
        p_cur, _, _ = forward_kinematics("right", arm_a[7:], ee_r)
        p_next = p_cur + step_xz
        q_next, info_n = solve_ik("right", p_next, None, arm_a[7:], ee_offset_xyz=ee_r)
        if not info_n["converged"]:
            print("[align] micro-step IK failed:", info_n)
            break
        print(f"[align] stepping right arm by {np.round(step_xz * 1000, 1).tolist()} mm")
        gw.arm_move(_set_side_arm(arm_a, "right", q_next), speed=0.06)

    # 4. Gentle compliant push along +Y in 5 mm increments with spiral retry on resistance
    print("\n=== Gentle compliant push along +Y ===")
    st_p = gw.state()
    arm_base = np.asarray(st_p["arm_q"], dtype=float)
    tau_base = np.asarray(st_p["arm_tau"][7:], dtype=float)
    p_start, _, _ = forward_kinematics("right", arm_base[7:], ee_r)

    spiral_offsets = [(0.0, 0.0), (0.004, 0.0), (-0.004, 0.0), (0.0, 0.004)]
    for attempt_idx, (ox, oz) in enumerate(spiral_offsets, start=1):
        p_off = p_start + np.array([ox, 0.0, oz])
        if attempt_idx > 1:
            print(f"[push] spiral retry {attempt_idx}: offset x={ox*1000:+.1f}mm z={oz*1000:+.1f}mm")
            st_c = gw.state()
            q_o, _ = solve_ik("right", p_off, None, np.asarray(st_c["arm_q"][7:]), ee_offset_xyz=ee_r)
            gw.arm_move(_set_side_arm(np.asarray(st_c["arm_q"]), "right", q_o), speed=0.04)

        blocked = False
        for k in range(1, 9):  # up to 4.0 cm in 5 mm steps
            p_step = p_off + np.array([0.0, 0.005 * k, 0.0])
            st_s = gw.state()
            arm_s = np.asarray(st_s["arm_q"], dtype=float)
            q_s, info_s = solve_ik("right", p_step, None, arm_s[7:], ee_offset_xyz=ee_r)
            if not info_s["converged"]:
                blocked = True
                break
            gw.arm_move(_set_side_arm(arm_s, "right", q_s), speed=0.04)
            st_after = gw.state()
            dtau = float(np.linalg.norm(np.asarray(st_after["arm_tau"][7:]) - tau_base))
            print(f"  step {k}/8 (+{5*k}mm): |dtau|={dtau:.2f} N.m")
            if dtau > 1.5 and k < 4:
                print("  resistance detected early -> spiral retry")
                blocked = True
                break
        if not blocked:
            break

    # 5. Final visual verification
    rgb_fin, _, _, _ = gw.rgbd()
    cv2.imwrite(str(out_dir / "insert_final.jpg"), rgb_fin)
    verdict = vlm.verify_inserted(rgb_fin)
    print("\n=== Final insertion check ===")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    print("Done. Arms are holding pose. Run Ctrl+C or POST /stop to release smoothly.")
    return 0 if verdict["inserted"] else 3


def run_retract_mode(
    gw: GatewayClient,
    speed: float,
    checker: Optional[EnvCollisionChecker] = None,
) -> int:
    """Safely lift BOTH arms high first, then return both via collision-free paths to rest."""
    print("=== Safe retract (dual-lift first, collision-checked return to rest) ===")
    rest = {
        "left": np.array([0.29, 0.14, 0.0, 0.98, 0.0, 0.0, 0.0]),
        "right": np.array([0.29, -0.14, 0.0, 0.98, 0.0, 0.0, 0.0]),
    }

    # Step A: Raise both arms high clear of the tabletop BEFORE either descends
    for side in ("left", "right"):
        s = 1.0 if side == "left" else -1.0
        st = gw.state()
        q_cur = np.asarray(st["arm_q"], dtype=float)[_side_slice(side)]
        if float(np.max(np.abs(q_cur - rest[side]))) < 0.25:
            print(f"[{side}] Already near rest pose; skipping lift.")
            continue
        q_high = np.array([-0.85, 0.35 * s, 0.0, 0.35, 0.0, 0.25, 0.0])
        if checker is not None and not checker.check_config(side, q_high)[0]:
            q_high = np.array([-1.05, 0.55 * s, 0.0, 0.65, 0.0, 0.10, 0.0])
        print(f"[{side}] Step A: lifting clear above table...")
        if not _checked_move_side(gw, side, q_high, checker, speed=speed, allow_table_top_grasp=True, label="lift_high"):
            # Safe upward escape if current pose grazes a tabletop object voxel (strictly rising to q_high)
            can_escape = checker is None
            if checker is not None:
                ok_hi, _, _ = checker.check_config(side, q_high, allow_table_top_grasp=False)
                # Verify upper portion (t in [0.30, 1.0]) is completely collision-free
                q_mid = 0.70 * q_cur + 0.30 * q_high
                ok_upper, upper_why = checker.check_segment(side, q_mid, q_high, allow_table_top_grasp=True)
                p_cur_z = float(forward_kinematics(side, q_cur, np.array([0.185, 0.0, 0.0]))[0][2])
                p_hi_z = float(forward_kinematics(side, q_high, np.array([0.185, 0.0, 0.0]))[0][2])
                can_escape = bool(ok_hi and ok_upper and p_hi_z > p_cur_z + 0.08)
                if not can_escape:
                    print(f"[{side}] ERROR: upward escape unsafe (ok_hi={ok_hi}, ok_upper={ok_upper}:{upper_why}, dz={p_hi_z-p_cur_z:+.3f}m)")
                    return 2
            print(f"[{side}] Executing gentle direct upward escape -> q_high...")
            st_e = gw.state()
            res_e = gw.arm_move(_set_side_arm(np.asarray(st_e["arm_q"], dtype=float), side, q_high), speed=min(speed, 0.12), timeout_s=25.0)
            if not res_e.get("ok"):
                print(f"[{side}] ERROR: upward escape arm_move failed:", res_e)
                return 2

    # Step B: Move each arm cleanly from high clearance back to rest around mapped obstacles
    for side in ("left", "right"):
        st = gw.state()
        q_cur = np.asarray(st["arm_q"], dtype=float)[_side_slice(side)]
        if float(np.max(np.abs(q_cur - rest[side]))) < 0.25:
            print(f"[{side}] Already at rest pose.")
            continue
        print(f"[{side}] Step B: returning to rest pose...")
        if not _checked_move_side(gw, side, rest[side], checker, speed=speed, allow_table_top_grasp=True, label="q_rest"):
            return 2

    # Step C: Release only after BOTH arms are confirmed back at rest
    res_hw = gw.hand_release_writer()
    res_ar = gw.arm_release()
    print("hand_release_writer:", res_hw)
    print("arm_release:", res_ar)
    return 0 if res_ar.get("ok") else 2


def run_calib_offset(args) -> int:
    calib_path = Path(args.calib)
    calib = load_calib(calib_path)
    old = list(calib["d435_offset_xyz"])
    calib["d435_offset_xyz"] = [
        round(old[0] + args.dx, 5),
        round(old[1] + args.dy, 5),
        round(old[2] + args.dz, 5),
    ]
    calib_path.write_text(json.dumps(calib, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {calib_path}: d435_offset_xyz {old} -> {calib['d435_offset_xyz']}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("dry-run", "scan-env", "hover", "retract", "grasp", "insert", "calib-offset"), default="dry-run")
    p.add_argument("--env-map", default=str(DEFAULT_ENV_MAP))
    p.add_argument("--no-lidar", action="store_true")
    p.add_argument("--host", default="192.168.123.164")
    p.add_argument("--port", type=int, default=18556)
    p.add_argument("--side", choices=("left", "right", "both"), default="right")
    p.add_argument("--target", default="")
    p.add_argument("--left-target", default="white rectangular USB wall charger block")
    p.add_argument("--right-target", default="black USB-A cable plug with silver metal head")
    p.add_argument("--object-height", type=float, default=None)
    p.add_argument("--left-height", type=float, default=0.032)
    p.add_argument("--right-height", type=float, default=0.008)
    p.add_argument("--hover-z", type=float, default=0.15)
    p.add_argument("--lift-z", type=float, default=0.10)
    p.add_argument("--speed", type=float, default=0.18)
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--align-iters", type=int, default=4)
    p.add_argument("--calib", default=str(DEFAULT_CALIB))
    p.add_argument("--force-baseline", default="")
    p.add_argument("--image", default="", help="Optional offline RGB image for dry-run")
    p.add_argument("--out-dir", default=str(DEFAULT_RUNS))
    p.add_argument("--vlm-url", default="http://127.0.0.1:11434/api/chat")
    p.add_argument("--vlm-model", default="qwen3-vl:4b-instruct")
    p.add_argument("--vlm-api-key", default="ollama")
    p.add_argument("--confirm-motion", action="store_true")
    p.add_argument("--dx", type=float, default=0.0)
    p.add_argument("--dy", type=float, default=0.0)
    p.add_argument("--dz", type=float, default=0.0)
    args = p.parse_args()

    if args.mode == "calib-offset":
        return run_calib_offset(args)

    if args.mode in ("scan-env", "hover", "retract", "grasp", "insert") and not args.confirm_motion:
        print("ERROR: scan-env, hover, retract, grasp, and insert require explicit --confirm-motion.", file=sys.stderr)
        return 1

    calib = load_calib(Path(args.calib))
    gw = None if args.image else GatewayClient(args.host, args.port)

    if args.mode == "scan-env":
        assert gw is not None
        scan_environment(
            gw, calib,
            use_lidar=not args.no_lidar,
            out_dir=Path(args.out_dir),
            map_path=Path(args.env_map),
        )
        return 0

    env_data = load_env_map(Path(args.env_map))
    checker = EnvCollisionChecker(env_data) if env_data is not None else None
    if checker is not None:
        print(f"[collision] Loaded {args.env_map} (voxels={len(checker.voxels)}, rear_boxes={len(checker.rear_boxes)}, table={'yes' if checker.table_slab else 'no'})")

    if args.mode == "retract":
        assert gw is not None
        return run_retract_mode(gw, min(args.speed, 0.16), checker=checker)

    vlm = VlmAgent(args.vlm_url, args.vlm_model, args.vlm_api_key)
    baseline = HandForceBaseline.load(Path(args.force_baseline)) if args.force_baseline else None

    if args.mode == "dry-run":
        report = run_perceive_and_plan(args, calib, gw, vlm, checker=checker)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    assert gw is not None
    if args.mode == "insert":
        return run_insert_mode(args, calib, gw, vlm, baseline, checker=checker)

    if args.mode == "hover" and args.side == "both":
        rep = run_perceive_and_plan(args, calib, gw, vlm, checker=checker)
        # Validate BOTH arms BEFORE executing any arm_move
        for side in ("left", "right"):
            r = rep[side]
            if not r["detection"]["found"] or not r["geometry"]["workspace_ok"] or not r["plan"]["all_converged"]:
                print(f"ERROR: [{side}] hover plan invalid:", r["detection"], r["geometry"], r["plan"])
                return 2
            guard_err = _check_side_guard(side, r["geometry"])
            if guard_err:
                print(f"ERROR: [{side}] side safety guard blocked hover: {guard_err}")
                return 2
            if checker is not None:
                ok_c, clr_c, why_c = checker.check_config(side, r["plan"]["q_hover"], allow_table_top_grasp=False)
                if not ok_c:
                    print(f"ERROR: [{side}] hover goal in collision before move: {why_c} (clearance={clr_c:+.3f}m)")
                    return 2
        for side in ("left", "right"):
            r = rep[side]
            table_z = r["table_plane"].get("table_z_torso")
            if not _safe_approach_above_table(gw, side, r["plan"]["q_hover"], calib, table_z, args.speed, open_hand=True, checker=checker):
                return 2
        rgb_chk, _, _, _ = gw.rgbd()
        chk_path = Path(args.out_dir) / "hover_check.jpg"
        chk_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(chk_path), rgb_chk)
        print(f"BOTH hover poses reached. Saved visual check -> {chk_path}")
        return 0

    if args.side == "both":
        print("ERROR: use --mode dry-run, hover, or insert with --side both.", file=sys.stderr)
        return 1

    if args.mode == "hover":
        rep = run_perceive_and_plan(args, calib, gw, vlm, checker=checker)
        if not rep["detection"]["found"] or not rep["geometry"]["workspace_ok"] or not rep["plan"]["all_converged"]:
            print("ERROR: hover plan invalid:", rep["detection"], rep["geometry"], rep["plan"])
            return 2
        guard_err = _check_side_guard(args.side, rep["geometry"])
        if guard_err:
            print(f"ERROR: [{args.side}] side safety guard blocked hover: {guard_err}")
            return 2
        table_z = rep["table_plane"].get("table_z_torso")
        if not _safe_approach_above_table(gw, args.side, rep["plan"]["q_hover"], calib, table_z, args.speed, open_hand=True, checker=checker):
            return 2
        rgb_chk, _, _, _ = gw.rgbd()
        chk_path = Path(args.out_dir) / "hover_check.jpg"
        chk_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(chk_path), rgb_chk)
        print(f"Hover reached. Saved visual check -> {chk_path}. Measure discrepancy visually, then run calib-offset or Ctrl+C.")
        return 0

    # single-arm grasp
    target_desc = args.target if args.target else (args.left_target if args.side == "left" else args.right_target)
    for attempt in range(1, args.max_retries + 2):
        print(f"\n=== Attempt {attempt}/{args.max_retries + 1} (grasp, side={args.side}) ===")
        rep = run_perceive_and_plan(args, calib, gw, vlm, checker=checker)
        if _execute_grasp_one_arm(gw, vlm, args.side, rep, calib, args.speed, baseline, target_desc, checker=checker):
            st_c = gw.state()
            print("Moving to chest handover pose...")
            gw.arm_move(_set_side_arm(np.asarray(st_c["arm_q"], dtype=float), args.side, rep["plan"]["q_chest"]), speed=args.speed)
            gw.hand_release_writer()
            gw.arm_release()
            print("SUCCESS: USB grasped and handed over. Ready for G1_Inspire exoskeleton teleop.")
            return 0
        if attempt <= args.max_retries:
            st_r = gw.state()
            gw.hand_cmd(_set_side_hand(np.asarray(st_r["hand_q"], dtype=float), args.side, open_ready_pose()))
            time.sleep(0.5)
    print("FAILED: max retries exhausted.")
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
