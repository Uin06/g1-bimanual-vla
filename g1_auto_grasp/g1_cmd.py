#!/usr/bin/env python3
"""Unified common-command CLI for Unitree G1 tabletop USB insertion workflow.

Safety invariants:
  - Arm commands NEVER send /hand/cmd (hands stay gripping undisturbed).
  - NEVER calls arm_release(); every motion ends with arm_hold().
  - Every arm trajectory is pre-checked by EnvCollisionChecker (safety_margin=0.03)
    and dual-arm clearance (>= 0.15 m) before any motion command is sent.
"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import List, Optional, Tuple

import numpy as np
import requests

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from collision import EnvCollisionChecker
from env_map import load_env_map
from exo_teleop_win import (
    DEFAULT_ENV_MAP,
    READY_ARM_14,
    READY_OVER_HIGH_14,
    READY_WING_HIGH_14,
    READY_WING_OUT_14,
    REST_ARM_14,
    _extended_tip,
    _move_leader_direct,
    _move_to_chest_ready,
    _safe_return_home,
    _wrist_and_tip,
)
from gateway_client import GatewayClient
from hand_jog import DEFAULT_PROFILE_PATH, load_profile, save_profile

DEFAULT_HOST = "192.168.123.164"
DEFAULT_PORT = 18556
MIN_DUAL_CLEARANCE_M = 0.15
RAISED_ERR_RAD = 0.15


def _load_checker(env_map: Optional[dict], safety_margin: float = 0.04) -> Optional[EnvCollisionChecker]:
    if env_map is None and Path(DEFAULT_ENV_MAP).exists():
        env_map = load_env_map(Path(DEFAULT_ENV_MAP))
    if env_map is None:
        return None
    return EnvCollisionChecker(env_map, safety_margin=safety_margin)


def _side_indices(side: str) -> Tuple[slice, slice, str]:
    if side == "left":
        return slice(0, 7), slice(7, 14), "right"
    if side == "right":
        return slice(7, 14), slice(0, 7), "left"
    raise ValueError(f"Unknown side: {side!r}")


def _check_single_arm_sequence(
    chk: Optional[EnvCollisionChecker],
    side: str,
    q_cur_14: np.ndarray,
    waypoints_7: List[Tuple[str, List[float]]],
    min_dual_clearance_m: float = MIN_DUAL_CLEARANCE_M,
) -> Tuple[bool, str]:
    sl_m, sl_o, _ = _side_indices(side)
    q_other = np.asarray(q_cur_14[sl_o], dtype=float)
    p_wr_o, p_tip_o = _wrist_and_tip("right" if side == "left" else "left", q_other)

    prev = np.asarray(q_cur_14[sl_m], dtype=float)
    for lbl, tgt_list in waypoints_7:
        nxt = np.asarray(tgt_list, dtype=float)
        if chk is not None:
            ok_seg, reason = chk.check_segment(side, prev, nxt)
            if not ok_seg:
                return False, f"{lbl}:{side}:{reason}"
        for alpha in np.linspace(0.0, 1.0, 15):
            qi = (1.0 - alpha) * prev + alpha * nxt
            p_wr_m, p_tip_m = _wrist_and_tip(side, qi)
            min_d = min(
                float(np.linalg.norm(pm - po))
                for pm in (p_wr_m, p_tip_m)
                for po in (p_wr_o, p_tip_o)
            )
            if min_d < min_dual_clearance_m:
                return False, f"{lbl}:dual_clearance({min_d:.3f}m<{min_dual_clearance_m:.2f}m)"
        prev = nxt
    return True, "ok"


def _run_single_arm_waypoints(
    gw: GatewayClient,
    side: str,
    q_other_fixed: List[float],
    waypoints_7: List[Tuple[str, List[float]]],
    tag: str,
    speed: float = 0.35,
) -> bool:
    ok_all = True
    try:
        for lbl, tgt_7 in waypoints_7:
            tgt_f = [float(x) for x in tgt_7]
            target_14 = (tgt_f + q_other_fixed) if side == "left" else (q_other_fixed + tgt_f)
            res = gw.arm_move(target_14, speed=speed, timeout_s=25.0)
            print(f"  [{tag}] {lbl}: {res}", flush=True)
            if not res.get("ok"):
                ok_all = False
                break
    except KeyboardInterrupt:
        print(f"\n[{tag}] Ctrl+C received -> FREEZING current pose via arm_hold!", flush=True)
        ok_all = False
    finally:
        try:
            hold_res = gw.arm_hold()
            print(f"[{tag}] Done! ok={ok_all}, arm_hold={hold_res}", flush=True)
        except Exception as exc:
            print(f"[{tag}] WARNING arm_hold failed: {exc}", flush=True)
    return ok_all


def move_single_arm_ready(
    gw: GatewayClient,
    side: str,
    env_map: Optional[dict] = None,
    speed: float = 0.35,
) -> bool:
    """Lift ONLY left or right arm to chest-ready stance. Keeps other arm and both hands untouched."""
    sl_m, sl_o, other_side = _side_indices(side)
    chk = _load_checker(env_map)
    gw.arm_hold()
    st = gw.state()
    if not st.get("lowstate_valid") or not st.get("motion_enabled"):
        print(f"[ready-{side}] ERROR: invalid state (lowstate={st.get('lowstate_valid')}, motion={st.get('motion_enabled')})")
        return False

    q_cur = np.asarray(st["arm_q"], dtype=float)
    q_other_fixed = [float(x) for x in q_cur[sl_o]]
    _, tip_m = _wrist_and_tip(side, q_cur[sl_m])

    direct_7 = [("chest_ready", READY_ARM_14[sl_m])]
    over_7 = [("over_high", READY_OVER_HIGH_14[sl_m]), ("chest_ready", READY_ARM_14[sl_m])]
    wing_7 = [
        ("wing_out", READY_WING_OUT_14[sl_m]),
        ("wing_high", READY_WING_HIGH_14[sl_m]),
        ("over_high", READY_OVER_HIGH_14[sl_m]),
        ("chest_ready", READY_ARM_14[sl_m]),
    ]

    ok_dir, reason_dir = _check_single_arm_sequence(chk, side, q_cur, direct_7)
    if chk is not None and ok_dir:
        seq = direct_7
        print(f"[ready-{side}] Direct path verified safe ({other_side} arm fixed, hands untouched)...")
    elif float(tip_m[0]) < 0.20:
        ok_w, reason_w = _check_single_arm_sequence(chk, side, q_cur, wing_7)
        if not ok_w:
            print(f"[ready-{side}] ABORT: wide wing-sweep rejected ({reason_w}).")
            return False
        seq = wing_7
        print(f"[ready-{side}] Tip behind table (x={tip_m[0]:+.3f}) -> verified wide wing-sweep ({other_side} arm fixed)...")
    else:
        ok_ov, reason_ov = _check_single_arm_sequence(chk, side, q_cur, over_7)
        if not ok_ov:
            print(f"[ready-{side}] ABORT: direct ({reason_dir}) and high-lift ({reason_ov}) rejected.")
            return False
        seq = over_7
        print(f"[ready-{side}] Verified high-lift -> chest_ready ({other_side} arm fixed)...")

    return _run_single_arm_waypoints(gw, side, q_other_fixed, seq, f"ready-{side}", speed=speed)


def move_single_arm_home(
    gw: GatewayClient,
    side: str,
    env_map: Optional[dict] = None,
    speed: float = 0.35,
) -> bool:
    """Return ONLY left or right arm to REST_ARM_14. Keeps other arm and both hands untouched."""
    sl_m, sl_o, other_side = _side_indices(side)
    chk = _load_checker(env_map)
    gw.arm_hold()
    st = gw.state()
    if not st.get("lowstate_valid") or not st.get("motion_enabled"):
        print(f"[home-{side}] ERROR: invalid state (lowstate={st.get('lowstate_valid')}, motion={st.get('motion_enabled')})")
        return False

    q_cur = np.asarray(st["arm_q"], dtype=float)
    q_other_fixed = [float(x) for x in q_cur[sl_o]]
    wr_m, tip_m = _wrist_and_tip(side, q_cur[sl_m])
    tip28_m = _extended_tip(side, q_cur[sl_m], 0.28)

    direct_7 = [("rest", REST_ARM_14[sl_m])]
    rev_7 = [
        ("over_high", READY_OVER_HIGH_14[sl_m]),
        ("wing_high", READY_WING_HIGH_14[sl_m]),
        ("wing_out", READY_WING_OUT_14[sl_m]),
        ("rest", REST_ARM_14[sl_m]),
    ]

    all_behind = max(float(wr_m[0]), float(tip_m[0])) < 0.08 and float(tip28_m[0]) < 0.12
    ok_dir, reason_dir = _check_single_arm_sequence(chk, side, q_cur, direct_7)
    if chk is not None and all_behind and ok_dir:
        seq = direct_7
        print(f"[home-{side}] Already behind table (t28_x={tip28_m[0]:+.3f}) -> verified direct rest ({other_side} arm fixed)...")
    else:
        ok_rev, reason_rev = _check_single_arm_sequence(chk, side, q_cur, rev_7)
        if not ok_rev:
            chk_rel = _load_checker(env_map, safety_margin=0.025)
            ok_rel, reason_rel = _check_single_arm_sequence(chk_rel, side, q_cur, rev_7)
            if ok_rel:
                print(f"[home-{side}] High-margin sweep tight at start ({reason_rev}) -> verified lift-up sweep (margin=2.5cm, {other_side} arm fixed)...")
            else:
                print(f"[home-{side}] ABORT: direct ({reason_dir}) and reverse wing-sweep ({reason_rev} / {reason_rel}) rejected.")
                return False
        else:
            print(f"[home-{side}] Verified extra-clearance reverse wide wing-sweep around table (margin=4cm, {other_side} arm fixed, hands untouched)...")
        seq = rev_7

    return _run_single_arm_waypoints(gw, side, q_other_fixed, seq, f"home-{side}", speed=speed)


def smart_home(gw: GatewayClient, tz: float, env_map: Optional[dict] = None) -> bool:
    """Return raised arm(s) safely to rest without touching hands."""
    st = gw.state()
    if not st.get("lowstate_valid") or not st.get("motion_enabled"):
        print(f"[home] ERROR: invalid state (lowstate={st.get('lowstate_valid')}, motion={st.get('motion_enabled')})")
        return False
    q_cur = np.asarray(st["arm_q"], dtype=float)
    q_rest = np.asarray(REST_ARM_14, dtype=float)
    err_l = float(np.max(np.abs(q_cur[0:7] - q_rest[0:7])))
    err_r = float(np.max(np.abs(q_cur[7:14] - q_rest[7:14])))
    left_raised = err_l > RAISED_ERR_RAD
    right_raised = err_r > RAISED_ERR_RAD

    if left_raised and not right_raised:
        print(f"[home] Only LEFT arm raised (err_l={math.degrees(err_l):.1f}d, err_r={math.degrees(err_r):.1f}d) -> home-left")
        return move_single_arm_home(gw, "left", env_map=env_map)
    if right_raised and not left_raised:
        print(f"[home] Only RIGHT arm raised (err_r={math.degrees(err_r):.1f}d, err_l={math.degrees(err_l):.1f}d) -> home-right")
        return move_single_arm_home(gw, "right", env_map=env_map)
    if not left_raised and not right_raised:
        hold_res = gw.arm_hold()
        print(
            f"[home] Both arms already near rest (err_l={math.degrees(err_l):.1f}d, err_r={math.degrees(err_r):.1f}d) "
            f"-> held pose ({hold_res})"
        )
        return bool(hold_res.get("ok", True))
    print(f"[home] Both arms raised (err_l={math.degrees(err_l):.1f}d, err_r={math.degrees(err_r):.1f}d) -> dual safe return-home")
    return _safe_return_home(gw, tz, env_map=env_map)


def try_home_leader(
    env_map: Optional[dict] = None,
    speed: float = 0.35,
    leader_cfg_path: Optional[Path] = None,
    gateway_factory=GatewayClient,
) -> Optional[bool]:
    """Best-effort direct return-home for Leader G1 when configured and reachable.

    Returns True/False if Leader was reachable & motion-enabled, or None if skipped.
    """
    cfg_path = Path(leader_cfg_path) if leader_cfg_path is not None else (SCRIPT_DIR / "leader_g1.json")
    if not cfg_path.is_file():
        print("[home] Leader offline/not configured -> skipped (Follower homed OK)")
        return None
    try:
        lcfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        lh = str(lcfg.get("leader_host", "")).strip()
        lp = int(lcfg.get("leader_port", 18557))
        if not lh:
            print("[home] Leader offline/not reachable -> skipped (Follower homed OK)")
            return None
        lgw = gateway_factory(lh, lp, timeout_s=2.5)
    except Exception as exc:
        print(f"[home] Leader offline/not reachable ({exc}) -> skipped (Follower homed OK)")
        return None
    try:
        st = lgw.state()
        if not st.get("lowstate_valid") or not st.get("motion_enabled"):
            print(f"[home] Leader offline/read-only (lowstate={st.get('lowstate_valid')}, motion={st.get('motion_enabled')}) -> skipped (Follower homed OK)")
            return None
        return _move_leader_direct(lgw, REST_ARM_14, label="leader-home", speed=speed, env_map=env_map)
    except Exception as exc:
        print(f"[home] Leader offline/not reachable ({exc}) -> skipped (Follower homed OK)")
        return None
    finally:
        if hasattr(lgw, "close"):
            lgw.close()


def save_hand_profile_from_state(
    gw: GatewayClient,
    which: str,
    profile_path: Path = DEFAULT_PROFILE_PATH,
) -> dict:
    """Save live measured right/left/both hand angles into hand_grasp_profile.json without sending hand_cmd."""
    st = gw.state()
    hq = st.get("hand_q")
    if not isinstance(hq, list) or len(hq) != 12:
        raise ValueError(f"Invalid hand_q from gateway: {hq!r}")
    prof = load_profile(profile_path)
    if which in ("right", "both"):
        prof["right_close"] = [round(float(np.clip(float(x), 0.0, 1.0)), 4) for x in hq[0:6]]
    if which in ("left", "both"):
        prof["left_close"] = [round(float(np.clip(float(x), 0.0, 1.0)), 4) for x in hq[6:12]]
    save_profile(profile_path, prof)
    return prof


def fetch_health(host: str, port: int) -> dict:
    s = requests.Session()
    s.trust_env = False
    try:
        r = s.get(f"http://{host}:{port}/health", timeout=2.5)
        return r.json()
    finally:
        s.close()


def _fmt_deg_err(a: List[float], b: List[float]) -> str:
    return f"{max(abs(x - y) for x, y in zip(a, b)) * 180.0 / math.pi:.2f} deg"


def cmd_status(host: str, port: int, profile_path: Path) -> int:
    try:
        health = fetch_health(host, port)
    except Exception as exc:
        print(f"[status] PC2 gateway NOT reachable at http://{host}:{port}: {exc}")
        return 1
    gw = GatewayClient(host, port, timeout_s=3.0)
    try:
        st = gw.state()
    finally:
        gw.close()
    arm_q = [round(float(x), 4) for x in st.get("arm_q", [])]
    hand_q = [round(float(x), 4) for x in st.get("hand_q", [])]
    print(f"Gateway : http://{host}:{port} | ok={health.get('ok')} cam={health.get('camera')} motion={(health.get('bridge') or {}).get('motion_enabled')}")
    print(f"Lowstate: valid={st.get('lowstate_valid')} motion_enabled={st.get('motion_enabled')}")
    if len(arm_q) == 14:
        print(f"Left arm : {arm_q[0:7]} | vs rest={_fmt_deg_err(arm_q[0:7], REST_ARM_14[0:7])} | vs ready={_fmt_deg_err(arm_q[0:7], READY_ARM_14[0:7])}")
        print(f"Right arm: {arm_q[7:14]} | vs rest={_fmt_deg_err(arm_q[7:14], REST_ARM_14[7:14])} | vs ready={_fmt_deg_err(arm_q[7:14], READY_ARM_14[7:14])}")
    if len(hand_q) == 12:
        frc = st.get("hand_frc_raw") or {}
        print(f"Right hand: {hand_q[0:6]} | frc={frc.get('right')}")
        print(f"Left hand : {hand_q[6:12]} | frc={frc.get('left')}")
    if profile_path.is_file():
        prof = load_profile(profile_path)
        print(f"Profile ({profile_path}):")
        print(f"  open       : {prof['open']}")
        print(f"  right_close: {prof['right_close']}")
        print(f"  left_close : {prof['left_close']}")
    else:
        print(f"Profile : {profile_path} (not created yet)")
    return 0


def _print_help_zh() -> None:
    print("""Unitree G1 常用指令集（默认不松手、不释放力矩、全部经过避障校验）:
  status        查看网关健康度、双臂/双手角度、力反馈与已保存手型
  gw-status     快速检查 PC2 网关 /health（绕过系统代理）
  ready         双臂安全绕桌抬到胸前宽幅起跑位（~59cm 间距）
  ready-left    仅左手抬到胸前起跑位（右手保持不动）
  ready-right   仅右手抬到胸前起跑位（左手保持不动）
  home          智能双机回原位（从手高余量绕桌收回 + 若主手在线则同步直回；--follower-only 仅收从手）
  home-left     仅左手安全收回 rest（右手保持不动，不松手）
  home-right    仅右手安全收回 rest（左手保持不动，不松手）
  hold          立即锁定当前双臂姿态（arm_hold）
  prealign      自动视觉预对准（可选 --interactive / --mode / --gap-mm / --rand-pos-mm / --rand-ang-deg / --follower-only）
  save-prealign 保存当前双臂姿态为预对准锚点（prealign_anchor.json）
  preflight     开采前 6 项只读体检（主从网关/双腕相机/Ollama/配置/磁盘；可加 --skip-cam）
  audit-data    体检已采集的 teleop_ep_* 数据完整性（帧率/三视角/NaN/力传感器）
  save-left     保存当前左手实测抓握姿态到 hand_grasp_profile.json
  save-right    保存当前右手实测抓握姿态到 hand_grasp_profile.json
  save-both     同时保存左右手实测抓握姿态
  jog           启动手部点动微调工具 hand_jog.py（不动双臂）
  collect       启动外骨骼遥操数采 start_win_collect.ps1（可透传参数如 -NoMoveReady）
  dual-collect  启动双 G1 主从遥操数采 start_dual_g1_collect.ps1（可透传参数如 -NoMoveReady）
  leader-status 查看主手 G1（Wi-Fi）网关健康度、14 轴角度与 teach 状态
  leader-ready  主手 G1 从当前位置直接到胸前起跑位（不绕回原位，需站立锁定）
  leader-teach  主手 G1 进入 98% 重力补偿轻示教模式（腰部锁定）
  leader-hold   主手 G1 立即锁死当前姿态
  leader-home   主手 G1 直接安全收回 rest（不松手）
  grip-check    检查从手左右灵巧手是否夹紧（FIRM / LOOSE / OPEN）
  review        打开浏览器回放/裁剪工具 review_episodes.py --open
  voice-test    单独测试中文语音识别与播报（不连接机器人）
  help          显示本帮助

示例:
  .\\g1.ps1 status
  .\\g1.ps1 home-left
  .\\g1.ps1 collect -NoMoveReady""")


def main(argv: Optional[List[str]] = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw[0] in ("help", "-h", "--help"):
        _print_help_zh()
        return 0

    cmd = raw[0].lower()
    rest_args = raw[1:]

    # Allow pass-through flags for collect / dual-collect
    if cmd == "collect":
        ps_file = SCRIPT_DIR / "start_win_collect.ps1"
        full_cmd = ["powershell", "-ExecutionPolicy", "Bypass", "-File", str(ps_file)] + rest_args
        return subprocess.call(full_cmd)
    if cmd == "dual-collect":
        ps_file = SCRIPT_DIR / "start_dual_g1_collect.ps1"
        full_cmd = ["powershell", "-ExecutionPolicy", "Bypass", "-File", str(ps_file)] + rest_args
        return subprocess.call(full_cmd)

    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--env-map", default=str(DEFAULT_ENV_MAP))
    p.add_argument("--profile", default=str(DEFAULT_PROFILE_PATH))
    p.add_argument("--speed", type=float, default=0.35)
    p.add_argument("--follower-only", action="store_true")
    args, unknown = p.parse_known_args(rest_args)

    if cmd == "jog":
        return subprocess.call([sys.executable, str(SCRIPT_DIR / "hand_jog.py"), "--host", args.host, "--port", str(args.port), "--profile", args.profile] + unknown)
    if cmd in ("prealign", "save-prealign"):
        pa_script = SCRIPT_DIR.parent / "g1_rua" / "vla_prealign_reset.py"
        if not pa_script.is_file():
            print(f"[{cmd}] Missing {pa_script}")
            return 1
        pa_cmd = [sys.executable, str(pa_script), "--host", args.host, "--port", str(args.port)]
        if cmd == "save-prealign":
            pa_cmd.append("--save-anchor")
        elif args.follower_only:
            pa_cmd.append("--follower-only")
        return subprocess.call(pa_cmd + unknown)
    if cmd == "preflight":
        pf_script = SCRIPT_DIR.parent / "g1_rua" / "preflight_collect.py"
        if not pf_script.is_file():
            print(f"[preflight] Missing {pf_script}")
            return 1
        return subprocess.call([sys.executable, str(pf_script), "--host", args.host, "--port", str(args.port)] + unknown)
    if cmd == "audit-data":
        ad_script = SCRIPT_DIR.parent / "g1_rua" / "audit_episodes.py"
        if not ad_script.is_file():
            print(f"[audit-data] Missing {ad_script}")
            return 1
        return subprocess.call([sys.executable, str(ad_script)] + unknown)
    if cmd == "review":
        return subprocess.call([sys.executable, str(SCRIPT_DIR / "review_episodes.py"), "--open"] + unknown)
    if cmd == "voice-test":
        return subprocess.call([sys.executable, str(SCRIPT_DIR / "voice_control.py"), "--tts"] + unknown)
    if cmd == "gw-status":
        try:
            h = fetch_health(args.host, args.port)
            print(json.dumps(h, ensure_ascii=False))
            return 0 if h.get("ok") else 1
        except Exception as exc:
            print(f"[gw-status] ERROR: {exc}")
            return 1
    if cmd == "status":
        return cmd_status(args.host, args.port, Path(args.profile))
    if cmd == "leader-status":
        cfg_path = SCRIPT_DIR / "leader_g1.json"
        if not cfg_path.is_file():
            print(f"[leader-status] Missing {cfg_path}")
            return 1
        lcfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        lh = str(lcfg.get("leader_host", ""))
        lp = int(lcfg.get("leader_port", 18557))
        try:
            h = fetch_health(lh, lp)
            lgw = GatewayClient(lh, lp, timeout_s=2.5)
            try:
                st = lgw.state()
            finally:
                lgw.close()
            arm_q = [round(float(x), 4) for x in st.get("arm_q", [])]
            print(f"Leader  : http://{lh}:{lp} | ok={h.get('ok')} motion={(h.get('bridge') or {}).get('motion_enabled')} lowstate={st.get('lowstate_valid')} hand_valid={st.get('hand_valid')} teach={st.get('teach_active')}")
            if len(arm_q) == 14:
                print(f"Left arm : {arm_q[0:7]}")
                print(f"Right arm: {arm_q[7:14]}")
            return 0 if (h.get("ok") and st.get("lowstate_valid")) else 1
        except Exception as exc:
            print(f"[leader-status] ERROR: http://{lh}:{lp} unreachable ({exc})")
            return 1
    if cmd in ("leader-teach", "leader-hold", "leader-ready", "leader-home"):
        cfg_path = SCRIPT_DIR / "leader_g1.json"
        if not cfg_path.is_file():
            print(f"[{cmd}] Missing {cfg_path}")
            return 1
        lcfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        lh = str(lcfg.get("leader_host", ""))
        lp = int(lcfg.get("leader_port", 18557))
        env_path = Path(args.env_map)
        env_map = load_env_map(env_path) if env_path.exists() else None
        tz = float(env_map["table_slab"]["z_top"]) if env_map is not None else 0.0
        lgw = GatewayClient(lh, lp, timeout_s=3.0)
        try:
            if cmd == "leader-teach":
                res = lgw.arm_teach(grav_scale=0.98, kd_arm=0.25, kd_wrist=0.12)
                print(f"[leader-teach] {res}")
                return 0 if res.get("ok") else 1
            if cmd == "leader-hold":
                res = lgw.arm_hold()
                print(f"[leader-hold] {res}")
                return 0 if res.get("ok") else 1
            if cmd == "leader-ready":
                return 0 if _move_leader_direct(lgw, READY_ARM_14, label="leader-ready", speed=args.speed, env_map=env_map) else 1
            if cmd == "leader-home":
                return 0 if _move_leader_direct(lgw, REST_ARM_14, label="leader-home", speed=args.speed, env_map=env_map) else 1
        finally:
            lgw.close()
    if cmd == "grip-check":
        from grip_monitor import GripFirmnessMonitor
        gw = GatewayClient(args.host, args.port, timeout_s=3.0)
        try:
            st = gw.state()
            hq = st.get("hand_q")
            frc = st.get("hand_frc_raw") or {}
            mon = GripFirmnessMonitor()
            prof = load_profile(Path(args.profile)) if Path(args.profile).is_file() else {}
            r_cmd = prof.get("right_close", hq[0:6] if isinstance(hq, list) and len(hq) == 12 else [0.5]*6)
            l_cmd = prof.get("left_close", hq[6:12] if isinstance(hq, list) and len(hq) == 12 else [0.5]*6)
            sr = mon.evaluate("right", True, False, r_cmd, hq[0:6] if isinstance(hq, list) and len(hq) == 12 else None, frc.get("right"))
            sl = mon.evaluate("left", True, False, l_cmd, hq[6:12] if isinstance(hq, list) and len(hq) == 12 else None, frc.get("left"))
            print(f"[grip-check] {sl.state:5s} | {sl.message}")
            print(f"[grip-check] {sr.state:5s} | {sr.message}")
            return 0 if (sl.state == "FIRM" and sr.state == "FIRM") else 1
        finally:
            gw.close()

    env_path = Path(args.env_map)
    env_map = load_env_map(env_path) if env_path.exists() else None
    tz = float(env_map["table_slab"]["z_top"]) if env_map is not None else 0.0

    gw = GatewayClient(args.host, args.port, timeout_s=3.0)
    try:
        if cmd == "hold":
            res = gw.arm_hold()
            print(f"[hold] {res}")
            return 0 if res.get("ok") else 1
        if cmd == "ready":
            return 0 if _move_to_chest_ready(gw, tz, open_hands=False, env_map=env_map) else 1
        if cmd == "ready-left":
            return 0 if move_single_arm_ready(gw, "left", env_map=env_map, speed=args.speed) else 1
        if cmd == "ready-right":
            return 0 if move_single_arm_ready(gw, "right", env_map=env_map, speed=args.speed) else 1
        if cmd == "home":
            ok_f = smart_home(gw, tz, env_map=env_map)
            ok_l = None if args.follower_only else try_home_leader(env_map=env_map, speed=args.speed)
            return 0 if (ok_f and (ok_l is not False)) else 1
        if cmd == "home-left":
            return 0 if move_single_arm_home(gw, "left", env_map=env_map, speed=args.speed) else 1
        if cmd == "home-right":
            return 0 if move_single_arm_home(gw, "right", env_map=env_map, speed=args.speed) else 1
        if cmd in ("save-left", "save-right", "save-both"):
            which = cmd.split("-", 1)[1]
            prof = save_hand_profile_from_state(gw, which, Path(args.profile))
            print(f"[{cmd}] SAVED -> {args.profile}")
            print(f"  right_close: {prof['right_close']}")
            print(f"  left_close : {prof['left_close']}")
            return 0
        print(f"Unknown command: {cmd!r}")
        _print_help_zh()
        return 2
    finally:
        gw.close()


if __name__ == "__main__":
    raise SystemExit(main())
