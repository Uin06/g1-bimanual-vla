#!/usr/bin/env python3
"""Interactive finger-by-finger RH56DFQ-2R hand jog & grasp-pose teaching tool.

Strictly controls HANDS ONLY (/hand/cmd) — ZERO arm motion commands are ever sent.
Saves taught close/open targets to hand_grasp_profile.json, which exo_teleop_win.py
automatically loads for single-key [1]/[2]/[0] button control during data collection.

Wire order (verified on live G1 RH56DFQ-2R): right[0..5], left[6..11]
Per-hand channels (1..6 -> index 0..5):
  1: pinky (小指)  2: ring (无名指)  3: middle (中指)
  4: index (食指)  5: thumb_bend (拇指弯)  6: thumb_rot (拇指旋)
Convention: smaller q = more closed ([0.0, 1.0]).

Examples inside prompt `jog> `:
  pre r          # Smoothly move right hand to pre-pinch open pose
  r345 -2        # Synchronously close right middle/index/thumb_bend by 2 steps (-0.02)
  r45 -1         # Close right index + thumb_bend by 1 step (-0.01)
  r4 +1          # Open right index slightly (+0.01)
  r6=0.23        # Set right thumb rotation to exact 0.23
  save r         # Save current right hand q as right_close in hand_grasp_profile.json
  save l         # Save current left hand q as left_close
  open r         # Smoothly open right hand
  hold           # Re-sync command to current measured q
  show           # Print current cmd/act/lag/force table
  quit           # Exit WITHOUT opening hands (keeps current grip!)
"""

import argparse
import json
from pathlib import Path
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gateway_client import GatewayClient

DEFAULT_PROFILE_PATH = SCRIPT_DIR / "hand_grasp_profile.json"
CHANNEL_NAMES = ("1:小指", "2:无名指", "3:中指", "4:食指", "5:拇指弯", "6:拇指旋")

DEFAULT_OPEN_6 = [0.85, 0.85, 0.85, 0.88, 0.82, 0.23]
DEFAULT_LEFT_CLOSE_6 = [0.25, 0.25, 0.22, 0.22, 0.30, 0.23]
DEFAULT_RIGHT_CLOSE_6 = [0.85, 0.85, 0.12, 0.10, 0.15, 0.23]
PRE_PINCH_6 = [0.85, 0.85, 0.72, 0.72, 0.68, 0.23]

_JOG_RE = re.compile(r"^([lr])([1-6]+)\s*([+-]?\d+(?:\.\d+)?)$")
_SET_RE = re.compile(r"^([lr])([1-6]+)\s*=\s*([0-9]*\.?[0-9]+)$")


def default_profile() -> dict:
    return {
        "format": "g1_hand_grasp_profile_v1",
        "hand_order": "right[0..5], left[6..11]",
        "open": list(DEFAULT_OPEN_6),
        "left_close": list(DEFAULT_LEFT_CLOSE_6),
        "right_close": list(DEFAULT_RIGHT_CLOSE_6),
    }


def load_profile(path: Path = DEFAULT_PROFILE_PATH) -> dict:
    prof = default_profile()
    p = Path(path)
    if not p.is_file():
        return prof
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for key in ("open", "left_close", "right_close"):
                vals = raw.get(key)
                if isinstance(vals, list) and len(vals) == 6:
                    prof[key] = [round(float(np.clip(float(x), 0.0, 1.0)), 4) for x in vals]
    except Exception:
        pass
    return prof


def save_profile(path: Path, profile: dict) -> None:
    p = Path(path)
    out = dict(default_profile())
    for key in ("open", "left_close", "right_close"):
        vals = profile.get(key)
        if isinstance(vals, list) and len(vals) == 6:
            out[key] = [round(float(np.clip(float(x), 0.0, 1.0)), 4) for x in vals]
    out["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


def _side_slice(side: str) -> slice:
    return slice(0, 6) if side == "r" else slice(6, 12)


def parse_jog_command(
    line: str,
    cur_12: np.ndarray,
    step_size: float = 0.01,
    profile: Optional[dict] = None,
) -> Tuple[str, Optional[np.ndarray], str]:
    """Parse one interactive jog command into (action, target_12, message)."""
    prof = profile if profile is not None else default_profile()
    s = (line or "").strip().lower()
    if not s or s == "show":
        return "show", None, ""
    if s in ("help", "?"):
        return "help", None, ""
    if s in ("quit", "q", "exit"):
        return "quit", None, "Keeping current grip and exiting."
    if s in ("hold", "sync"):
        return "hold", None, "Synced cmd to actual q."

    if s in ("save r", "save l", "save both", "save open"):
        which = s.split()[1]
        return f"save:{which}", None, f"Save target={which}"

    cur = np.clip(np.asarray(cur_12, dtype=float).copy(), 0.0, 1.0)
    if s in ("open r", "open l", "open both"):
        which = s.split()[1]
        open_6 = np.asarray(prof.get("open", DEFAULT_OPEN_6), dtype=float)
        if which in ("r", "both"):
            cur[0:6] = np.clip(open_6, 0.0, 1.0)
        if which in ("l", "both"):
            cur[6:12] = np.clip(open_6, 0.0, 1.0)
        return "move", cur, f"Opening {which} -> {np.round(open_6, 3).tolist()}"

    if s in ("pre r", "pre l"):
        which = s.split()[1]
        pre_6 = np.asarray(PRE_PINCH_6, dtype=float)
        cur[_side_slice(which)] = np.clip(pre_6, 0.0, 1.0)
        return "move", cur, f"Pre-pinch {which} -> {np.round(pre_6, 3).tolist()}"

    if s in ("close r", "close l"):
        which = s.split()[1]
        key = "right_close" if which == "r" else "left_close"
        goal_6 = np.asarray(prof.get(key, DEFAULT_RIGHT_CLOSE_6 if which == "r" else DEFAULT_LEFT_CLOSE_6), dtype=float)
        cur[_side_slice(which)] = np.clip(goal_6, 0.0, 1.0)
        return "move", cur, f"Closing {which} ({key}) -> {np.round(goal_6, 3).tolist()}"

    m_set = _SET_RE.match(s)
    if m_set:
        side, digits, val_str = m_set.groups()
        val = float(np.clip(float(val_str), 0.0, 1.0))
        base = 0 if side == "r" else 6
        axes = sorted({int(ch) for ch in digits})
        for ax in axes:
            cur[base + ax - 1] = val
        return "move", cur, f"Set {side}{''.join(str(a) for a in axes)} = {val:.3f}"

    m_jog = _JOG_RE.match(s)
    if m_jog:
        side, digits, step_str = m_jog.groups()
        steps = float(np.clip(float(step_str), -15.0, 15.0))
        delta = steps * float(step_size)
        base = 0 if side == "r" else 6
        axes = sorted({int(ch) for ch in digits})
        for ax in axes:
            idx = base + ax - 1
            cur[idx] = float(np.clip(cur[idx] + delta, 0.0, 1.0))
        return "move", cur, f"Jog {side}{''.join(str(a) for a in axes)} {delta:+.3f}"

    return "error", None, f"Unrecognized command: {line!r}. Type 'help' for usage."


def ramp_hand_cmd(
    gw: GatewayClient,
    cur_12: np.ndarray,
    target_12: np.ndarray,
    max_step: float = 0.02,
    dt_s: float = 0.04,
) -> np.ndarray:
    """Smoothly step hand_cmd from cur_12 to target_12 so fingers never flick the USB plug."""
    cur = np.clip(np.asarray(cur_12, dtype=float).copy(), 0.0, 1.0)
    goal = np.clip(np.asarray(target_12, dtype=float).copy(), 0.0, 1.0)
    diff = float(np.max(np.abs(goal - cur)))
    n_steps = max(1, int(np.ceil(diff / max(0.005, float(max_step)))))
    for k in range(1, n_steps + 1):
        alpha = k / float(n_steps)
        cmd = np.clip((1.0 - alpha) * cur + alpha * goal, 0.0, 1.0)
        res = gw.hand_cmd(cmd.tolist())
        if not res.get("ok"):
            print(f"[jog] WARNING hand_cmd failed at step {k}/{n_steps}: {res}")
            break
        if k < n_steps:
            time.sleep(max(0.01, float(dt_s)))
    return goal


def print_hand_status(cmd_12: np.ndarray, st: dict) -> None:
    act = np.asarray(st.get("hand_q") or [float("nan")] * 12, dtype=float)
    frc = st.get("hand_frc_raw") or {}
    r_frc = frc.get("right") if isinstance(frc, dict) else None
    l_frc = frc.get("left") if isinstance(frc, dict) else None
    print("\n  轴       | 右手 r (cmd / act / lag / frc_g)       | 左手 l (cmd / act / lag / frc_g)")
    print("  ---------+-----------------------------------------+----------------------------------------")
    for ch in range(6):
        rc, ra = float(cmd_12[ch]), float(act[ch])
        rlag = ra - rc
        rtag = " [LAG!]" if np.isfinite(rlag) and abs(rlag) >= 0.025 else ""
        rf = f"{r_frc[ch]:5d}" if isinstance(r_frc, list) and len(r_frc) == 6 else "   --"

        lc, la = float(cmd_12[6 + ch]), float(act[6 + ch])
        llag = la - lc
        ltag = " [LAG!]" if np.isfinite(llag) and abs(llag) >= 0.025 else ""
        lf = f"{l_frc[ch]:5d}" if isinstance(l_frc, list) and len(l_frc) == 6 else "   --"

        print(
            f"  {CHANNEL_NAMES[ch]:8s} | {rc:.3f} / {ra:.3f} / {rlag:+.3f} / {rf}{rtag:<7s} "
            f"| {lc:.3f} / {la:.3f} / {llag:+.3f} / {lf}{ltag:<7s}"
        )
    print()


def _print_help(step_size: float) -> None:
    print(f"""
常用点动指令（每 1 步 = {step_size:.3f}，数值减小 = 合拢；仅控双手，绝不动双臂）：
  pre r / pre l        平滑张到预捏姿态 (中/食/拇指对掌，不碰飞插头)
  r345 -2              右手 中指+食指+拇指弯 同步合拢 2 步 (-{2*step_size:.2f})
  r45 -1               右手 食指+拇指弯 同步微收 1 步 (-{step_size:.2f})
  r4 +1 / r5 -1        单指微调 (+张开 / -合拢)
  r6=0.23              精确设定拇指旋转轴
  open r / open l      平滑张开 (open both 同时张开)
  close r / close l    平滑闭合到当前已保存的抓取位
  save r / save l      把当前实测手形存进 hand_grasp_profile.json (供数采单键 1/2 自动加载)
  save open            把当前右手实测姿态存为 open 姿态
  hold                 将目标重新同步到当前实测位置
  show (或直接回车)     刷新显示 cmd / act / lag / 力反馈
  quit                 保持当前夹持状态并退出（不会松手！）
""")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="192.168.123.164")
    p.add_argument("--port", type=int, default=18556)
    p.add_argument("--step", type=float, default=0.01, help="Normalized q change per jog step (default 0.01).")
    p.add_argument("--profile", default=str(DEFAULT_PROFILE_PATH))
    args = p.parse_args()

    prof_path = Path(args.profile)
    profile = load_profile(prof_path)
    gw = GatewayClient(args.host, args.port, timeout_s=3.0)
    try:
        try:
            st = gw.state()
        except Exception as exc:
            print(f"[jog] ERROR: Cannot reach PC2 gateway http://{args.host}:{args.port} ({exc})")
            print("  Please start PC2 gateway first:")
            print("    ssh unitree@192.168.123.164")
            print("    cd ~/g1_onboard_tools && bash start_grasp_gateway.sh --enable-motion")
            return 1

        if not st.get("motion_enabled"):
            print("[jog] ERROR: PC2 gateway is READ-ONLY (motion_enabled=false).")
            print("  Restart PC2 gateway with: bash start_grasp_gateway.sh --enable-motion")
            return 1

        hq = st.get("hand_q")
        if not isinstance(hq, list) or len(hq) != 12:
            print(f"[jog] ERROR: Invalid hand_q from gateway: {hq}")
            return 1

        cmd_12 = np.clip(np.asarray(hq, dtype=float), 0.0, 1.0)
        print(f"[jog] Connected! HANDS ONLY (zero arm motion). step={args.step:.3f}, profile={prof_path}")
        _print_help(args.step)
        print_hand_status(cmd_12, st)

        while True:
            try:
                line = input("jog> ")
            except (EOFError, KeyboardInterrupt):
                print("\n[jog] Exiting (current grip held undisturbed).")
                break

            action, target_12, msg = parse_jog_command(line, cmd_12, step_size=args.step, profile=profile)
            if action == "help":
                _print_help(args.step)
                continue
            if action == "quit":
                print(f"[jog] {msg}")
                break
            if action == "error":
                print(f"[jog] {msg}")
                continue
            if action == "hold":
                st = gw.state()
                cmd_12 = np.clip(np.asarray(st["hand_q"], dtype=float), 0.0, 1.0)
                print(f"[jog] {msg}")
                print_hand_status(cmd_12, st)
                continue
            if action == "show":
                st = gw.state()
                print_hand_status(cmd_12, st)
                continue
            if action.startswith("save:"):
                which = action.split(":", 1)[1]
                st = gw.state()
                act = np.clip(np.asarray(st["hand_q"], dtype=float), 0.0, 1.0)
                if which in ("r", "both"):
                    profile["right_close"] = [round(float(x), 4) for x in act[0:6]]
                if which in ("l", "both"):
                    profile["left_close"] = [round(float(x), 4) for x in act[6:12]]
                if which == "open":
                    profile["open"] = [round(float(x), 4) for x in act[0:6]]
                save_profile(prof_path, profile)
                print(f"[jog] SAVED ({which}) -> {prof_path}")
                continue
            if action == "move" and target_12 is not None:
                print(f"[jog] {msg}")
                cmd_12 = ramp_hand_cmd(gw, cmd_12, target_12, max_step=0.02, dt_s=0.04)
                time.sleep(0.15)
                st = gw.state()
                print_hand_status(cmd_12, st)
        return 0
    finally:
        gw.close()


if __name__ == "__main__":
    raise SystemExit(main())
