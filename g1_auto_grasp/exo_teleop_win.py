"""Cross-platform (Windows + Ubuntu) 1:1 exoskeleton teleop with Chinese voice recording.

Connects directly to OpenRB-150 (14 x Dynamixel XL330, Protocol 2.0, 1 Mbps) via
pure pyserial — no dynamixel_sdk or CycloneDDS required — and streams 1:1 relative
joint commands to PC2's running g1_grasp_gateway.py (HTTP port 18556).

Voice workflow (Windows SAPI zh-CN built-in; Ubuntu Vosk offline Chinese):
  1. Run:  python exo_teleop_win.py --mode live --scale 1.0 --one-shot
  2. Say:  "开始采集"  -> anchors current pose, starts recording & following
  3. Move exoskeleton -> G1 follows 1:1; D435i RGB + joints/torques/hands saved
  4. Say:  "停止采集"  -> saves episode, stops recording, returns G1 safely home

Usage:
  python exo_teleop_win.py --mode zero
  python exo_teleop_win.py --mode probe
  python exo_teleop_win.py --mode shadow --seconds 3
  python exo_teleop_win.py --mode voice-test
  python exo_teleop_win.py --mode home
  python exo_teleop_win.py --mode live --scale 0.5 --one-shot
"""

import argparse
import base64
import glob
import json
import math
from pathlib import Path
import platform
import struct
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
import serial
import serial.tools.list_ports as list_ports

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cc_ahc_grasp import DEFAULT_ENV_MAP, DEFAULT_RUNS, retract_to_rest
from collision import EnvCollisionChecker
from env_map import load_env_map
from g1_kinematics import forward_kinematics
from gateway_client import GatewayClient
from grip_monitor import GripFirmnessMonitor, apply_firm_overtravel
from voice_control import VoiceListener, VoiceSpeaker
from wrist_camera import MultiViewAsyncGrabber, PersistentWristPool, parse_wrist_spec

IS_WIN = platform.system().lower().startswith("win")
if IS_WIN:
    import msvcrt
else:
    import select
    import termios
    import tty

TAU = 2.0 * math.pi
TICKS_PER_REV = 4096
DEFAULT_ZERO_FILE = SCRIPT_DIR / "exo_zero_win.json"
DEFAULT_HAND_PROFILE = SCRIPT_DIR / "hand_grasp_profile.json"
DEFAULT_BAUD = 1_000_000
OPENRB_VID_PID = "2F5D:2202"

# Verified order matching G1 arm_q[0..13].
# ALL 14 signs flipped on 2026-12-26 per user live exoskeleton direction check
# (inverted from original G1_Inspire/src/openhomie_xl330/config/calibrated.yaml).
DEFAULT_JOINTS: List[dict] = [
    {"id": 14, "name": "left_shoulder_pitch",  "sign": -1},
    {"id": 13, "name": "left_shoulder_roll",   "sign":  1},
    {"id": 12, "name": "left_shoulder_yaw",    "sign":  1},
    {"id": 11, "name": "left_elbow",           "sign": -1},
    {"id": 10, "name": "left_wrist_roll",      "sign": -1},
    {"id":  9, "name": "left_wrist_pitch",     "sign": -1},
    {"id":  8, "name": "left_wrist_yaw",       "sign": -1},
    {"id":  7, "name": "right_shoulder_pitch", "sign":  1},
    {"id":  6, "name": "right_shoulder_roll",  "sign":  1},
    {"id":  5, "name": "right_shoulder_yaw",   "sign":  1},
    {"id":  4, "name": "right_elbow",          "sign":  1},
    {"id":  3, "name": "right_wrist_roll",     "sign": -1},
    {"id":  2, "name": "right_wrist_pitch",    "sign":  1},
    {"id":  1, "name": "right_wrist_yaw",      "sign": -1},
]

# Exact G1-29 soft limits matching G1_Inspire/vla/g1_control.py (0.04 rad margin inside URDF)
LO = np.array([
    -3.0892, -1.5882, -2.6180, -1.0472, -1.9722, -1.6144, -1.6144,
    -3.0892, -2.2515, -2.6180, -1.0472, -1.9722, -1.6144, -1.6144,
], dtype=float) + 0.04

HI = np.array([
    2.6704, 2.2515, 2.6180, 2.0944, 1.9722, 1.6144, 1.6144,
    2.6704, 1.5882, 2.6180, 2.0944, 1.9722, 1.6144, 1.6144,
], dtype=float) - 0.04

# Inspire RH56DFQ normalized [0=closed, 1=open], gateway hand order: right[0..5], left[6..11]
HAND_OPEN_6 = np.array([0.85, 0.85, 0.85, 0.88, 0.82, 0.23], dtype=float)
HAND_LEFT_CLOSE_6 = np.array([0.25, 0.25, 0.22, 0.22, 0.30, 0.23], dtype=float)   # 4-finger charger/socket wrap
HAND_RIGHT_CLOSE_6 = np.array([0.85, 0.85, 0.12, 0.10, 0.15, 0.23], dtype=float)  # 3-finger USB plug tripod pinch
HAND_CLOSE_6 = HAND_LEFT_CLOSE_6.copy()

# Canonical safe rest pose for both G1-29 arms (matching cc_ahc_grasp.retract_to_rest)
REST_ARM_14 = [
    0.29,  0.14, 0.0, 0.98, 0.0, 0.0, 0.0,
    0.29, -0.14, 0.0, 0.98, 0.0, 0.0, 0.0,
]

# Verified against env_map.json with EnvCollisionChecker(safety_margin=0.04):
#   Extra held-object clearance (+28 cm tip): 0 collisions across table slab, ALL clusters, ALL voxels, and dual-arm clearance.
# Step 1: Abduct wide & tuck far BEHIND table front edge (t28_x=+0.060m << 0.21m, t28_z=+0.323m, +17.1cm clr on WING_OUT<->REST)
READY_WING_OUT_14 = [
    0.55,  1.75, 0.0, 1.35, 0.0, 0.0, 0.0,
    0.55, -1.75, 0.0, 1.35, 0.0, 0.0, 0.0,
]
# Step 2: Unfold forearms high & wide (wr_z=+0.347m, t28_z=+0.429m, +35.7cm clr)
READY_WING_HIGH_14 = [
    -0.30,  1.75, 0.0, 0.05, 0.0, 0.0, 0.0,
    -0.30, -1.75, 0.0, 0.05, 0.0, 0.0, 0.0,
]
# Step 3: Lift straight up HIGH with bent elbows (wr_z=+0.332m, t28_z=+0.569m, +49.8cm clr; zero downward dip from READY)
READY_OVER_HIGH_14 = [
    -0.78,  0.78,  0.15, -0.25, 0.0, 0.0, 0.0,
    -0.78, -0.78, -0.15, -0.25, 0.0, 0.0, 0.0,
]
# Step 4: Natural human elbows-down, chest-close horizontal ready stance (大臂自然下垂不架肘 + 贴胸前约10cm + D435i实机居中):
#   sh_roll=+-26 deg (vs old flared 56 deg), elbow_gap=45.6cm > wr_gap=44.9cm > pinch_gap=19.8cm > tip_gap=11.4cm,
#   wr=[0.183, +-0.225, +0.119], pinch=[0.265, +-0.099, +0.128], tip=[0.292, +-0.057, +0.131],
#   fwdL=[+0.54, -0.84, +0.06] (114 deg converging), backL=[+0.82, +0.55, +0.15] (palm toward chest/inward),
#   thumb=[0, 0, +0.99], min_joint_limit_margin=36.2 deg,
#   Real D435i (dp=+11 deg) pinch=(173,211) & (451,211); nominal URDF=(173,328) & (451,328).
READY_ARM_14 = [
    0.087,  0.454,  0.087, -0.349, -0.436, 0.105, -0.942,
    0.087, -0.454, -0.087, -0.349,  0.436, 0.105,  0.942,
]
# Backward-compatible aliases
READY_OUTWARD_LOW_14 = READY_WING_OUT_14
READY_OUTWARD_HIGH_14 = READY_WING_HIGH_14


def _load_hand_poses(profile_path: Path = DEFAULT_HAND_PROFILE) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load saved (open_6, left_close_6, right_close_6) from hand_grasp_profile.json if present."""
    op = HAND_OPEN_6.copy()
    lc = HAND_LEFT_CLOSE_6.copy()
    rc = HAND_RIGHT_CLOSE_6.copy()
    p = Path(profile_path)
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if isinstance(raw.get("open"), list) and len(raw["open"]) == 6:
                    op = np.clip(np.asarray(raw["open"], dtype=float), 0.0, 1.0)
                if isinstance(raw.get("left_close"), list) and len(raw["left_close"]) == 6:
                    lc = np.clip(np.asarray(raw["left_close"], dtype=float), 0.0, 1.0)
                if isinstance(raw.get("right_close"), list) and len(raw["right_close"]) == 6:
                    rc = np.clip(np.asarray(raw["right_close"], dtype=float), 0.0, 1.0)
        except Exception:
            pass
    return op, lc, rc


class HandRampController:
    """Non-blocking per-tick hand target ramp (right[0..5], left[6..11])."""

    def __init__(
        self,
        init_12: np.ndarray,
        max_step: float = 0.04,
        open_6: Optional[np.ndarray] = None,
        left_close_6: Optional[np.ndarray] = None,
        right_close_6: Optional[np.ndarray] = None,
        overtravel: float = 0.0,
    ):
        self.cur = np.clip(np.asarray(init_12, dtype=float).copy(), 0.0, 1.0)
        self.target = self.cur.copy()
        self.open_6 = HAND_OPEN_6.copy() if open_6 is None else np.clip(np.asarray(open_6, dtype=float), 0.0, 1.0)
        lc = HAND_LEFT_CLOSE_6.copy() if left_close_6 is None else np.clip(np.asarray(left_close_6, dtype=float), 0.0, 1.0)
        rc = HAND_RIGHT_CLOSE_6.copy() if right_close_6 is None else np.clip(np.asarray(right_close_6, dtype=float), 0.0, 1.0)
        self.left_close_6 = apply_firm_overtravel(lc, "left", overtravel=overtravel) if overtravel > 0 else lc
        self.right_close_6 = apply_firm_overtravel(rc, "right", overtravel=overtravel) if overtravel > 0 else rc
        self.right_closed = bool(np.mean(self.cur[2:5]) < 0.55)
        self.left_closed = bool(np.mean(self.cur[8:11]) < 0.55)
        self.active = False
        self.max_step = float(max(0.005, max_step))

    def set_left(self, closed: bool) -> bool:
        self.left_closed = bool(closed)
        self.target[6:12] = self.left_close_6 if self.left_closed else self.open_6
        self.active = True
        return self.left_closed

    def set_right(self, closed: bool) -> bool:
        self.right_closed = bool(closed)
        self.target[0:6] = self.right_close_6 if self.right_closed else self.open_6
        self.active = True
        return self.right_closed

    def toggle_left(self) -> bool:
        return self.set_left(not self.left_closed)

    def toggle_right(self) -> bool:
        return self.set_right(not self.right_closed)

    def open_both(self) -> None:
        self.set_left(False)
        self.set_right(False)

    def is_moving(self) -> bool:
        return bool(self.active and float(np.max(np.abs(self.target - self.cur))) > 1e-4)

    def step(self) -> Tuple[np.ndarray, bool]:
        if self.active:
            diff = self.target - self.cur
            self.cur = np.clip(self.cur + np.clip(diff, -self.max_step, self.max_step), 0.0, 1.0)
        return self.cur.copy(), self.is_moving()


class _KeyboardPoller:
    """Cross-platform non-blocking single-key poller (Windows msvcrt / Linux termios)."""

    def __init__(self) -> None:
        self._fd: Optional[int] = None
        self._old_attrs = None

    def __enter__(self) -> "_KeyboardPoller":
        if not IS_WIN and sys.stdin.isatty():
            try:
                self._fd = sys.stdin.fileno()
                self._old_attrs = termios.tcgetattr(self._fd)
                tty.setcbreak(self._fd)
            except Exception:
                self._fd = None
                self._old_attrs = None
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not IS_WIN and self._fd is not None and self._old_attrs is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)
            except Exception:
                pass

    def poll(self) -> Optional[str]:
        if IS_WIN:
            if not msvcrt.kbhit():
                return None
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):
                if msvcrt.kbhit():
                    msvcrt.getwch()
                return None
            return ch
        if self._fd is None:
            return None
        try:
            r, _, _ = select.select([self._fd], [], [], 0.0)
            if r:
                return sys.stdin.read(1)
        except Exception:
            pass
        return None


class EpisodeRecorder:
    """Writes one self-contained teleop demonstration episode to disk."""

    def __init__(self, base_dir: Path, meta: Optional[dict] = None):
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        base_dir = Path(base_dir)
        ep_dir = base_dir / f"teleop_ep_{stamp}"
        suffix = 1
        while ep_dir.exists():
            ep_dir = base_dir / f"teleop_ep_{stamp}_{suffix:02d}"
            suffix += 1
        self.ep_dir = ep_dir
        self.frames_dir = ep_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = ep_dir / "events.jsonl"
        self.manifest_path = ep_dir / "manifest.json"
        self.summary_path = ep_dir / "summary.json"
        self._fp = self.events_path.open("w", encoding="utf-8")
        self.begin_ns = time.monotonic_ns()
        self.started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.steps = 0
        self.last_t_ns = self.begin_ns
        self.meta = dict(meta or {})
        self.manifest_path.write_text(
            json.dumps(
                {
                    "format": "g1_exo_teleop_v1",
                    "started_utc": self.started_utc,
                    "begin_ns": self.begin_ns,
                    "platform": platform.platform(),
                    "action_dim": 14,
                    "hand_dim": 12,
                    "arm_order": [j["name"] for j in DEFAULT_JOINTS],
                    "hand_order": "right[0..5], left[6..11]",
                    "camera_views": list(self.meta.get("camera_views", ["front"])),
                    **self.meta,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def write_step(
        self,
        *,
        step: int,
        exo_ticks: List[int],
        exo_rad: np.ndarray,
        exo_delta_rad: np.ndarray,
        arm_cmd: np.ndarray,
        arm_q: np.ndarray,
        arm_dq: Optional[np.ndarray],
        arm_tau: Optional[np.ndarray],
        waist_q: np.ndarray,
        hand_q: Optional[np.ndarray],
        hand_ang_raw: Optional[dict],
        hand_frc_raw: Optional[dict],
        rgb_frame: Optional[str] = None,
        rgb_t_ns: Optional[int] = None,
        left_wrist_frame: Optional[str] = None,
        left_wrist_t_ns: Optional[int] = None,
        right_wrist_frame: Optional[str] = None,
        right_wrist_t_ns: Optional[int] = None,
    ) -> None:
        now_ns = time.monotonic_ns()
        self.last_t_ns = now_ns
        rec = {
            "step": int(step),
            "t_ns": int(now_ns),
            "t_rel_s": round((now_ns - self.begin_ns) / 1e9, 4),
            "exo_ticks": [int(x) for x in exo_ticks],
            "exo_rad": [round(float(x), 5) for x in exo_rad],
            "exo_delta_rad": [round(float(x), 5) for x in exo_delta_rad],
            "arm_cmd": [round(float(x), 5) for x in arm_cmd],
            "arm_q": [round(float(x), 5) for x in arm_q],
            "arm_dq": [round(float(x), 5) for x in arm_dq] if arm_dq is not None else None,
            "arm_tau": [round(float(x), 5) for x in arm_tau] if arm_tau is not None else None,
            "waist_q": [round(float(x), 5) for x in waist_q],
            "hand_q": [round(float(x), 5) for x in hand_q] if hand_q is not None else None,
            "hand_ang_raw": hand_ang_raw,
            "hand_frc_raw": hand_frc_raw,
            "rgb_frame": rgb_frame,
            "rgb_t_ns": int(rgb_t_ns) if rgb_t_ns is not None else None,
            "left_wrist_frame": left_wrist_frame,
            "left_wrist_t_ns": int(left_wrist_t_ns) if left_wrist_t_ns is not None else None,
            "right_wrist_frame": right_wrist_frame,
            "right_wrist_t_ns": int(right_wrist_t_ns) if right_wrist_t_ns is not None else None,
        }
        self._fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.steps += 1

    def close(self, rgb_count: int = 0, camera_counts: Optional[Dict[str, int]] = None) -> dict:
        if not self._fp.closed:
            self._fp.flush()
            self._fp.close()
        counts = {"front": int(rgb_count), "left_wrist": 0, "right_wrist": 0}
        if camera_counts is not None:
            for k in ("front", "left_wrist", "right_wrist"):
                if k in camera_counts:
                    counts[k] = int(camera_counts[k])
        dur_s = max(0.0, (self.last_t_ns - self.begin_ns) / 1e9)
        summary = {
            "episode_dir": str(self.ep_dir),
            "started_utc": self.started_utc,
            "ended_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "duration_s": round(dur_s, 3),
            "steps": int(self.steps),
            "avg_hz": round(self.steps / max(dur_s, 1e-3), 2),
            "rgb_frames": int(counts["front"]),
            "left_wrist_frames": int(counts["left_wrist"]),
            "right_wrist_frames": int(counts["right_wrist"]),
            "camera_counts": counts,
            "outcome": "unlabeled",
            "meta": self.meta,
        }
        self.summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary


class AsyncCameraGrabber:
    """Fetches D435i RGB JPEGs from gateway /rgbd asynchronously without blocking servo loop."""

    def __init__(self, host: str, port: int, frames_dir: Path, hz: float = 6.0):
        self.url = f"http://{host}:{port}/rgbd"
        self.frames_dir = Path(frames_dir)
        self.interval_s = 1.0 / max(0.5, float(hz))
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: Tuple[Optional[str], Optional[int]] = (None, None)
        self.count = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def latest(self) -> Tuple[Optional[str], Optional[int]]:
        with self._lock:
            return self._latest

    def _run(self) -> None:
        sess = requests.Session()
        sess.trust_env = False
        try:
            while not self._stop.is_set():
                t0 = time.perf_counter()
                try:
                    r = sess.get(self.url, timeout=3.0)
                    if r.status_code == 200:
                        meta = r.json()
                        jpg_b64 = meta.get("rgb_jpeg_b64")
                        if jpg_b64:
                            idx = self.count
                            rel = f"frames/rgb_{idx:06d}.jpg"
                            out_p = self.frames_dir / f"rgb_{idx:06d}.jpg"
                            out_p.write_bytes(base64.b64decode(jpg_b64))
                            t_ns = time.monotonic_ns()
                            with self._lock:
                                self._latest = (rel, t_ns)
                            self.count += 1
                except Exception:
                    pass
                el = time.perf_counter() - t0
                rem = self.interval_s - el
                if rem > 0:
                    self._stop.wait(timeout=rem)
        finally:
            sess.close()

    def close(self) -> int:
        self._stop.set()
        self._thread.join(timeout=2.5)
        return int(self.count)


def _safe_return_home(gw: GatewayClient, tz: float, env_map: Optional[dict] = None) -> bool:
    """Safely return both arms around the outsides of the table to canonical rest pose.

    Prefers EnvCollisionChecker-verified reverse wide wing-sweep so the full 20 cm
    RH56DFQ hands clear all clusters/table edges. Pressing Ctrl+C a second time
    during return-home immediately freezes via arm_hold. Never calls arm_release().
    """
    ok_all = True
    try:
        print("\n[home] Returning BOTH arms safely to canonical rest (press Ctrl+C again to freeze immediately)...")
        if env_map is None and Path(DEFAULT_ENV_MAP).exists():
            env_map = load_env_map(Path(DEFAULT_ENV_MAP))
        chk = EnvCollisionChecker(env_map, safety_margin=0.04) if env_map is not None else None
        chk_relaxed = EnvCollisionChecker(env_map, safety_margin=0.025) if env_map is not None else None

        st = gw.state()
        q_cur = np.asarray(st["arm_q"], dtype=float)
        qw_cur = np.asarray(st.get("waist_q", [0.0, 0.0, 0.0]), dtype=float)
        wr_l, tip_l = _wrist_and_tip("left", q_cur[:7])
        wr_r, tip_r = _wrist_and_tip("right", q_cur[7:])
        tip28_l = _extended_tip("left", q_cur[:7], 0.28)
        tip28_r = _extended_tip("right", q_cur[7:], 0.28)

        direct_seq: Tuple[Tuple[str, List[float]], ...] = (("rest", REST_ARM_14),)
        rev_seq: Tuple[Tuple[str, List[float]], ...] = (
            ("over_high", READY_OVER_HIGH_14),
            ("wing_high", READY_WING_HIGH_14),
            ("wing_out", READY_WING_OUT_14),
            ("rest", REST_ARM_14),
        )

        seq: Optional[Tuple[Tuple[str, List[float]], ...]] = None
        if chk is not None:
            all_behind = (
                max(float(wr_l[0]), float(wr_r[0]), float(tip_l[0]), float(tip_r[0])) < 0.08
                and max(float(tip28_l[0]), float(tip28_r[0])) < 0.12
            )
            if all_behind and _check_dual_sequence(chk, q_cur, direct_seq)[0]:
                print(
                    f"[home] Already behind table (L_t28_x={tip28_l[0]:+.3f}, R_t28_x={tip28_r[0]:+.3f}) "
                    "-> verified direct rest"
                )
                seq = direct_seq
            else:
                ok_rev, rev_reason = _check_dual_sequence(chk, q_cur, rev_seq)
                if ok_rev:
                    print("[home] Verified extra-clearance reverse wide wing-sweep around table (margin=4cm)...")
                    seq = rev_seq
                else:
                    ok_rel, rel_reason = _check_dual_sequence(chk_relaxed, q_cur, rev_seq)
                    if ok_rel:
                        print(f"[home] High-margin sweep tight at start ({rev_reason}) -> verified lift-up sweep (margin=2.5cm)...")
                        seq = rev_seq
                    else:
                        print(f"[home] Reverse wide wing-sweep rejected ({rev_reason} / {rel_reason}) -> falling back to retract_to_rest.")

        if seq is not None:
            for lbl, target in seq:
                res = gw.arm_move(target, speed=0.35, timeout_s=25.0)
                print(f"  [home] {lbl}: {res}", flush=True)
                if not res.get("ok"):
                    ok_all = False
                    break
                if lbl == "wing_high" and abs(float(qw_cur[0])) > 0.03:
                    res_w = gw.waist_move([0.0, 0.0, 0.0], speed=0.30, timeout_s=20.0)
                    print(f"  [home] waist_zero: {res_w}", flush=True)
                    if not res_w.get("ok"):
                        ok_all = False
                        break
        else:
            ok_r = retract_to_rest(gw, "right", tz)
            ok_l = retract_to_rest(gw, "left", tz)
            ok_all = bool(ok_r and ok_l)
            st = gw.state()
            q_cur = np.asarray(st["arm_q"], dtype=float)
            q_rest = np.asarray(REST_ARM_14, dtype=float)
            max_diff = float(np.max(np.abs(q_cur - q_rest)))
            if ok_all and max_diff > 0.02:
                print(f"[home] Fine-settling all 14 joints to exact rest (max_diff={max_diff:.3f} rad)...")
                res = gw.arm_move(REST_ARM_14, speed=0.25, timeout_s=20.0)
                print(f"[home] arm_move REST_ARM_14: {res}")
                ok_all = bool(res.get("ok"))

        q_rest = np.asarray(REST_ARM_14, dtype=float)
        st2 = gw.state()
        q_fin = np.asarray(st2["arm_q"], dtype=float)
        fin_diff = float(np.max(np.abs(q_fin - q_rest)))
        hold_res = gw.arm_hold()
        print(f"[home] Done! ok={ok_all}, final_max_err={fin_diff:.3f} rad ({math.degrees(fin_diff):.1f} deg), arm_hold={hold_res}")
    except KeyboardInterrupt:
        print("\n[home] 2nd Ctrl+C received -> FREEZING current pose immediately via arm_hold!")
        try:
            gw.arm_hold()
        except Exception as e:
            print(f"[home] WARNING arm_hold failed: {e}")
        return False
    except Exception as e:
        print(f"\n[home] WARNING return-home error: {e} -> holding pose.")
        try:
            gw.arm_hold()
        except Exception:
            pass
        return False
    return ok_all


def _check_dual_sequence(
    chk: Optional[EnvCollisionChecker],
    q_start: np.ndarray,
    seq: Tuple[Tuple[str, List[float]], ...],
) -> Tuple[bool, str]:
    if chk is None:
        return True, "no_env_map"
    prev = np.asarray(q_start, dtype=float)
    for lbl, target in seq:
        nxt = np.asarray(target, dtype=float)
        for side, sl in (("left", slice(0, 7)), ("right", slice(7, 14))):
            ok, reason = chk.check_segment(side, prev[sl], nxt[sl])
            if not ok:
                return False, f"{lbl}:{side}:{reason}"
        prev = nxt
    return True, "ok"


def _wrist_and_tip(side: str, q7: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    p_wr, R_wr, _ = forward_kinematics(side, np.asarray(q7, dtype=float))
    p_tip = p_wr + R_wr @ np.array([0.20, 0.0, 0.0], dtype=float)
    return p_wr, p_tip


def _extended_tip(side: str, q7: np.ndarray, length_m: float = 0.28) -> np.ndarray:
    """Tip position including a held object protruding past the 20 cm RH56DFQ fingertips."""
    p_wr, R_wr, _ = forward_kinematics(side, np.asarray(q7, dtype=float))
    return p_wr + R_wr @ np.array([float(length_m), 0.0, 0.0], dtype=float)


def _move_leader_direct(
    gw: GatewayClient,
    target_14: List[float],
    label: str = "leader-move",
    speed: float = 0.35,
    env_map: Optional[dict] = None,
    tol_rad: float = 0.06,
) -> bool:
    """Move Leader G1 straight to target_14 without imaginary table wing-sweep or detour to REST.

    Enforces joint limits, torso self-collision (sampled on alpha in [0.15, 1.0]), and
    dual-arm clearance >= 0.12 m (sampled on alpha in [0.10, 1.0]). If the straight line
    would graze the torso or the other arm, inserts one shoulder-abducted midpoint.
    Always ends with arm_hold(); never calls arm_release() or hand_cmd().
    """
    tgt = np.asarray(target_14, dtype=float)
    if tgt.shape != (14,):
        print(f"[{label}] ABORT: target must have 14 elements, got {tgt.shape}")
        return False
    if np.any(tgt < LO - 1e-4) or np.any(tgt > HI + 1e-4):
        print(f"[{label}] ABORT: target violates joint limits.")
        return False

    torso_box = [-0.12, 0.10, -0.115, 0.115, -0.45, 0.40]
    if env_map is not None and isinstance(env_map.get("torso_box"), list):
        torso_box = list(env_map["torso_box"])
    chk = EnvCollisionChecker({"torso_box": torso_box}, safety_margin=0.02, check_voxels=False)

    def _check_leader_seg(q0: np.ndarray, q1: np.ndarray) -> Tuple[bool, str]:
        for alpha in np.linspace(0.15, 1.0, 18):
            qa = (1.0 - alpha) * q0 + alpha * q1
            for side, sl in (("left", slice(0, 7)), ("right", slice(7, 14))):
                ok_c, _, why = chk.check_config(side, qa[sl])
                if not ok_c:
                    return False, f"a={alpha:.2f}:{side}:{why}"
        for alpha in np.linspace(0.10, 1.0, 19):
            qa = (1.0 - alpha) * q0 + alpha * q1
            if not chk.check_dual_clearance(qa[:7], qa[7:]):
                return False, f"a={alpha:.2f}:dual_clearance"
        return True, "ok"

    ok_all = True
    try:
        st = gw.state()
        if not st.get("lowstate_valid") or not st.get("motion_enabled"):
            print(f"[{label}] ERROR: invalid Leader state (lowstate={st.get('lowstate_valid')}, motion={st.get('motion_enabled')})")
            return False
        q_cur = np.asarray(st["arm_q"], dtype=float)
        max_diff = float(np.max(np.abs(q_cur - tgt)))
        if max_diff <= tol_rad:
            hold_res = gw.arm_hold()
            print(f"[{label}] Already at target (max_diff={math.degrees(max_diff):.1f} deg) -> arm_hold={hold_res}")
            return bool(hold_res.get("ok", True))

        gw.arm_hold()
        ok_dir, reason_dir = _check_leader_seg(q_cur, tgt)
        if ok_dir:
            seq: List[Tuple[str, np.ndarray]] = [(label, tgt)]
            print(f"[{label}] Direct path clear (max_diff={math.degrees(max_diff):.1f} deg) -> moving straight to target...")
        else:
            q_mid = np.array([
                tgt[0],  0.55, 0.0, tgt[3],  0.0, 0.0, 0.0,
                tgt[7], -0.55, 0.0, tgt[10], 0.0, 0.0, 0.0,
            ], dtype=float)
            q_mid = np.clip(q_mid, LO, HI)
            ok_m1, r1 = _check_leader_seg(q_cur, q_mid)
            ok_m2, r2 = _check_leader_seg(q_mid, tgt)
            if not (ok_m1 and ok_m2):
                q_oh = np.asarray(READY_OVER_HIGH_14, dtype=float)
                ok_oh1, roh1 = _check_leader_seg(q_cur, q_oh)
                ok_oh2, roh2 = _check_leader_seg(q_oh, tgt)
                if ok_oh1 and ok_oh2:
                    seq = [("over_high", q_oh), (label, tgt)]
                    print(f"[{label}] Direct ({reason_dir}) & abduct_mid ({r1}/{r2}) tight -> over_high midpoint -> target...")
                else:
                    print(f"[{label}] ABORT: direct ({reason_dir}), abduct_mid ({r1}/{r2}), and over_high ({roh1}/{roh2}) rejected.")
                    gw.arm_hold()
                    return False
            else:
                seq = [("abduct_mid", q_mid), (label, tgt)]
                print(f"[{label}] Direct path tight ({reason_dir}) -> single abducted midpoint -> target...")

        for step_lbl, q_goal in seq:
            res = gw.arm_move([float(x) for x in q_goal], speed=speed, timeout_s=20.0)
            print(f"  [{label}] {step_lbl}: {res}", flush=True)
            if not res.get("ok"):
                ok_all = False
                break
        hold_res = gw.arm_hold()
        print(f"[{label}] Done! ok={ok_all}, arm_hold={hold_res}", flush=True)
    except KeyboardInterrupt:
        print(f"\n[{label}] Ctrl+C received -> FREEZING current Leader pose via arm_hold!")
        try:
            gw.arm_hold()
        except Exception as e:
            print(f"[{label}] WARNING arm_hold failed: {e}")
        return False
    except Exception as e:
        print(f"\n[{label}] WARNING error: {e} -> holding Leader pose.")
        try:
            gw.arm_hold()
        except Exception:
            pass
        return False
    return ok_all


def _move_to_chest_ready(
    gw: GatewayClient,
    tz: float,
    open_hands: bool = False,
    env_map: Optional[dict] = None,
) -> bool:
    """Safely move both arms around the table sides to chest-front starting stance.

    Always accounts for the full 20 cm RH56DFQ hand length (plus extra held-object
    clearance) and validates EVERY segment against EnvCollisionChecker before sending
    arm_move. Never calls arm_release().
    """
    ok_all = True
    try:
        gw.arm_hold()
        if env_map is None and Path(DEFAULT_ENV_MAP).exists():
            env_map = load_env_map(Path(DEFAULT_ENV_MAP))
        chk = EnvCollisionChecker(env_map, safety_margin=0.04) if env_map is not None else None
        chk_relaxed = EnvCollisionChecker(env_map, safety_margin=0.025) if env_map is not None else None

        st = gw.state()
        q_cur = np.asarray(st["arm_q"], dtype=float)
        wr_l, tip_l = _wrist_and_tip("left", q_cur[:7])
        wr_r, tip_r = _wrist_and_tip("right", q_cur[7:])
        tip28_l = _extended_tip("left", q_cur[:7], 0.28)
        tip28_r = _extended_tip("right", q_cur[7:], 0.28)

        wing_seq: Tuple[Tuple[str, List[float]], ...] = (
            ("wing_out", READY_WING_OUT_14),
            ("wing_high", READY_WING_HIGH_14),
            ("over_high", READY_OVER_HIGH_14),
            ("chest_ready", READY_ARM_14),
        )
        direct_seq: Tuple[Tuple[str, List[float]], ...] = (("chest_ready", READY_ARM_14),)
        over_seq: Tuple[Tuple[str, List[float]], ...] = (
            ("over_high", READY_OVER_HIGH_14),
            ("chest_ready", READY_ARM_14),
        )

        active_chk = chk
        # Case 1: direct straight path is verified collision-free
        ok_dir, dir_reason = _check_dual_sequence(chk, q_cur, direct_seq)
        if ok_dir and chk is not None:
            print(
                f"\n[ready] Direct path verified safe (L_tip={np.round(tip_l,3).tolist()}, "
                f"R_tip={np.round(tip_r,3).tolist()}) -> chest_ready"
            )
            seq = direct_seq
        # Case 2: both fingertips (including held object) are behind the table front edge
        elif max(float(tip_l[0]), float(tip_r[0])) < 0.20 and max(float(tip28_l[0]), float(tip28_r[0])) < 0.16:
            print(
                f"\n[ready] Fingertips behind table (L_t28_x={tip28_l[0]:+.3f}, R_t28_x={tip28_r[0]:+.3f}) "
                "-> verified extra-clearance wide wing-sweep around table..."
            )
            seq = wing_seq
        # Case 3: currently over/near table — try high lift if collision-free, else retract first
        else:
            ok_ov, ov_reason = _check_dual_sequence(chk, q_cur, over_seq)
            if not ok_ov:
                ok_ov_rel, _ = _check_dual_sequence(chk_relaxed, q_cur, over_seq)
                if ok_ov_rel:
                    ok_ov = True
                    active_chk = chk_relaxed
            if ok_ov and min(float(wr_l[2]), float(wr_r[2])) >= float(tz) - 0.01:
                print(
                    f"\n[ready] Wrists above table (L_tip={np.round(tip_l,3).tolist()}, "
                    f"R_tip={np.round(tip_r,3).tolist()}) -> high lift -> chest_ready"
                )
                seq = over_seq
            else:
                print(
                    f"\n[ready] Arms near/below table front edge (direct={dir_reason}, over={ov_reason}; "
                    f"L_tip={np.round(tip_l,3).tolist()}, R_tip={np.round(tip_r,3).tolist()}) "
                    "-> retracting safely to rest first, then wing-sweep!"
                )
                if not (retract_to_rest(gw, "right", tz) and retract_to_rest(gw, "left", tz)):
                    print("[ready] ABORT: safe retract_to_rest failed -> holding pose.")
                    gw.arm_hold()
                    return False
                q_cur = np.asarray(gw.state()["arm_q"], dtype=float)
                seq = wing_seq

        ok_seq, seq_reason = _check_dual_sequence(active_chk, q_cur, seq)
        if not ok_seq:
            ok_rel, _ = _check_dual_sequence(chk_relaxed, q_cur, seq)
            if ok_rel:
                ok_seq = True
            else:
                print(f"[ready] ABORT BEFORE MOVE — collision checker rejected path: {seq_reason}")
                gw.arm_hold()
                return False

        for lbl, target in seq:
            res = gw.arm_move(target, speed=0.25, timeout_s=20.0)
            print(f"  [ready] {lbl}: {res}")
            if not res.get("ok"):
                ok_all = False
                break
        if ok_all and open_hands:
            gw.hand_cmd(np.concatenate([HAND_OPEN_6, HAND_OPEN_6]).tolist())
        hold_res = gw.arm_hold()
        print(f"[ready] Done! ok={ok_all}, arm_hold={hold_res}")
    except KeyboardInterrupt:
        print("\n[ready] 2nd Ctrl+C received -> FREEZING current pose immediately via arm_hold!")
        try:
            gw.arm_hold()
        except Exception as e:
            print(f"[ready] WARNING arm_hold failed: {e}")
        return False
    except Exception as e:
        print(f"\n[ready] WARNING error: {e} -> holding pose.")
        try:
            gw.arm_hold()
        except Exception:
            pass
        return False
    return ok_all


def _signed(value: int, bits: int) -> int:
    value &= (1 << bits) - 1
    return value - (1 << bits) if value & (1 << (bits - 1)) else value


def _crc16_dxl(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = (((crc << 1) ^ 0x8005) & 0xFFFF) if (crc & 0x8000) else ((crc << 1) & 0xFFFF)
    return crc


def _make_pkt(dxl_id: int, inst: int, params: bytes = b"") -> bytes:
    plen = len(params) + 3
    hdr = bytes([0xFF, 0xFF, 0xFD, 0x00, dxl_id, plen & 0xFF, (plen >> 8) & 0xFF, inst]) + params
    return hdr + struct.pack("<H", _crc16_dxl(hdr))


def detect_openrb_port(requested: Optional[str] = None) -> str:
    if requested:
        return requested
    ports = list(list_ports.comports())
    for p in ports:
        hwid = (p.hwid or "").upper()
        if OPENRB_VID_PID in hwid:
            return p.device
    if not IS_WIN:
        for pat in ("/dev/serial/by-id/*OpenRB*", "/dev/serial/by-id/*ROBOTIS*", "/dev/ttyACM*"):
            matches = sorted(glob.glob(pat))
            if matches:
                return matches[0]
    for p in ports:
        desc = p.description or ""
        if "USB" in desc.upper() and "蓝牙" not in desc and "BLUETOOTH" not in desc.upper():
            return p.device
    raise RuntimeError("No OpenRB-150 USB serial port found. Check USB cable or pass --port COMx / /dev/ttyACMx.")


class XL330Bus:
    """Minimal pure-pyserial Dynamixel Protocol 2.0 owner for 14 XL330 servos."""

    def __init__(self, port: str, baudrate: int, ids: List[int]):
        self.port_name = port
        self.baudrate = int(baudrate)
        self.ids = list(ids)
        self.ser = serial.Serial(port, baudrate=self.baudrate, timeout=0.006)
        try:
            time.sleep(0.45)  # Allow OpenRB-150 USB bridge to apply baudrate
            self.ser.reset_input_buffer()
            self.identity = self.prepare()
        except BaseException:
            if self.ser.is_open:
                self.ser.close()
            raise

    def close(self) -> None:
        if self.ser and self.ser.is_open:
            self.ser.close()

    def _read_status_packets(self, expected_count: int, timeout_s: float) -> Dict[int, Tuple[int, bytes]]:
        t0 = time.perf_counter()
        buf = bytearray()
        out: Dict[int, Tuple[int, bytes]] = {}
        while len(out) < expected_count and (time.perf_counter() - t0) < timeout_s:
            waiting = self.ser.in_waiting
            chunk = self.ser.read(waiting or 1)
            if not chunk:
                continue
            buf.extend(chunk)
            while True:
                idx = buf.find(b"\xFF\xFF\xFD\x00")
                if idx < 0:
                    if len(buf) > 3:
                        del buf[:-3]
                    break
                if idx > 0:
                    del buf[:idx]
                if len(buf) < 9:
                    break
                plen = buf[5] | (buf[6] << 8)
                total = 7 + plen
                if len(buf) < total:
                    break
                pkt = bytes(buf[:total])
                del buf[:total]
                if _crc16_dxl(pkt[:-2]) == struct.unpack_from("<H", pkt, total - 2)[0] and pkt[7] == 0x55:
                    out[pkt[4]] = (pkt[8], pkt[9:-2])
        return out

    def _read1(self, dxl_id: int, addr: int) -> int:
        self.ser.reset_input_buffer()
        self.ser.write(_make_pkt(dxl_id, 0x02, struct.pack("<HH", addr, 1)))
        pkts = self._read_status_packets(1, 0.06)
        if dxl_id not in pkts or len(pkts[dxl_id][1]) != 1:
            raise RuntimeError(f"Failed to read addr {addr} on XL330 ID {dxl_id}")
        err, data = pkts[dxl_id]
        if err & 0x7F:
            raise RuntimeError(f"XL330 ID {dxl_id} hardware error byte: 0x{err:02X}")
        return int(data[0])

    def _torque_off(self, dxl_id: int) -> None:
        self.ser.write(_make_pkt(dxl_id, 0x03, struct.pack("<HB", 64, 0)))
        time.sleep(0.04)
        self.ser.reset_input_buffer()
        if self._read1(dxl_id, 64) != 0:
            raise RuntimeError(f"Torque OFF verification failed on XL330 ID {dxl_id}")

    def prepare(self) -> Dict[int, dict]:
        info: Dict[int, dict] = {}
        for dxl_id in self.ids:
            self.ser.reset_input_buffer()
            self.ser.write(_make_pkt(dxl_id, 0x01))
            pkts = self._read_status_packets(1, 0.06)
            if dxl_id not in pkts or len(pkts[dxl_id][1]) < 3:
                raise RuntimeError(f"Ping failed for XL330 ID {dxl_id} on {self.port_name}")
            err, data = pkts[dxl_id]
            model = struct.unpack_from("<H", data, 0)[0]
            fw = int(data[2])
            if model != 1200:
                raise RuntimeError(f"ID {dxl_id}: expected XL330-M288 (model 1200), got {model}")
            tq = self._read1(dxl_id, 64)
            if tq != 0:
                self._torque_off(dxl_id)
                tq = 0
            info[dxl_id] = {"model": model, "fw": fw, "torque": tq, "err": err}
        self._sync_read_pkt = _make_pkt(0xFE, 0x82, struct.pack("<HH", 132, 4) + bytes(self.ids))
        return info

    def sync_read_positions(self, timeout_s: float = 0.035) -> Optional[List[int]]:
        self.ser.reset_input_buffer()
        self.ser.write(self._sync_read_pkt)
        pkts = self._read_status_packets(len(self.ids), timeout_s)
        if len(pkts) != len(self.ids):
            return None
        ticks: List[int] = []
        for dxl_id in self.ids:
            err, data = pkts[dxl_id]
            if len(data) != 4 or (err & 0x7F):
                return None
            ticks.append(struct.unpack_from("<i", data, 0)[0])
        return ticks


class AngleUnwrapper:
    """Continuous multi-turn encoder unwrap anchored within half-turn of zero_tick."""

    def __init__(self, joints: List[dict], glitch_rad: float = 0.45):
        self.joints = joints
        self.glitch_rad = float(glitch_rad)
        self.prev_raw: Optional[List[int]] = None
        self.counts: Optional[List[int]] = None

    def rezero_at(self, raw_ticks: List[int]) -> None:
        for j, r in zip(self.joints, raw_ticks):
            j["zero_tick"] = int(r)
        self.prev_raw = list(raw_ticks)
        self.counts = [0] * len(self.joints)

    def resync(self, raw_ticks: List[int]) -> Optional[np.ndarray]:
        """Re-anchor unwrapper to live ticks (safe only while NOT actively following)."""
        self.prev_raw = None
        self.counts = None
        return self.convert(raw_ticks)

    def convert(self, raw_ticks: List[int]) -> Optional[np.ndarray]:
        if len(raw_ticks) != len(self.joints):
            return None
        if self.prev_raw is None or self.counts is None:
            counts = [
                ((int(r) - int(j["zero_tick"]) + 2048) % TICKS_PER_REV) - 2048
                for r, j in zip(raw_ticks, self.joints)
            ]
        else:
            # Single-turn readings may cross 4095/0. Keep multi-turn values intact.
            deltas = [
                (r - p + 2048) % TICKS_PER_REV - 2048
                if 0 <= r < TICKS_PER_REV and 0 <= p < TICKS_PER_REV
                else _signed(int(r) - int(p), 32)
                for r, p in zip(raw_ticks, self.prev_raw)
            ]
            max_step_rad = max(abs(d) for d in deltas) * TAU / TICKS_PER_REV
            if max_step_rad > self.glitch_rad:
                return None
            counts = [c + d for c, d in zip(self.counts, deltas)]
        self.prev_raw = list(raw_ticks)
        self.counts = counts
        return np.array(
            [int(j["sign"]) * c * TAU / TICKS_PER_REV for c, j in zip(counts, self.joints)],
            dtype=float,
        )


def _apply_flip_ids(joints: List[dict], flip_ids_str: str) -> None:
    if not flip_ids_str.strip():
        return
    flips = {int(tok.strip()) for tok in flip_ids_str.split(",") if tok.strip()}
    for j in joints:
        if int(j["id"]) in flips:
            j["sign"] = -int(j["sign"])


def _load_or_default_config(path: Path, flip_ids_str: str = "") -> dict:
    if path.exists():
        cfg = json.loads(path.read_text(encoding="utf-8"))
        joints = cfg.get("joints", [])
        if len(joints) == 14:
            _apply_flip_ids(joints, flip_ids_str)
            cfg["joints"] = joints
            return cfg
    joints = [dict(j, zero_tick=0) for j in DEFAULT_JOINTS]
    _apply_flip_ids(joints, flip_ids_str)
    return {"port": None, "baudrate": DEFAULT_BAUD, "joints": joints}


def _fmt_deg(rad_vec: np.ndarray) -> Tuple[str, str]:
    deg = np.degrees(rad_vec)
    l_s = " ".join(f"{x:+5.1f}" for x in deg[:7])
    r_s = " ".join(f"{x:+5.1f}" for x in deg[7:])
    return l_s, r_s


def cmd_zero(bus: XL330Bus, zero_path: Path, flip_ids_str: str) -> int:
    samples: List[List[int]] = []
    t0 = time.perf_counter()
    while len(samples) < 10 and (time.perf_counter() - t0) < 3.0:
        ticks = bus.sync_read_positions()
        if ticks is not None:
            samples.append(ticks)
        time.sleep(0.02)
    if len(samples) < 10:
        print(f"ERROR: Only got {len(samples)}/10 valid SyncRead frames during zero capture.")
        return 1
    arr = np.asarray(samples, dtype=np.int64)
    spreads = np.ptp(arr, axis=0)
    max_spread = int(np.max(spreads))
    if max_spread > 10:
        print(f"ERROR: Exoskeleton moved during zero capture (max spread={max_spread} ticks > 10). Hold still and retry.")
        return 1
    medians = [int(round(float(np.median(arr[:, i])))) for i in range(14)]
    joints = [dict(j, zero_tick=medians[i]) for i, j in enumerate(DEFAULT_JOINTS)]
    _apply_flip_ids(joints, flip_ids_str)
    cfg = {
        "port": bus.port_name,
        "baudrate": bus.baudrate,
        "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "signs_flipped_20261226": True,
        "samples": len(samples),
        "max_spread_ticks": max_spread,
        "joints": joints,
    }
    zero_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"[zero] Saved 14/14 XL330 zero pose to {zero_path} (port={bus.port_name}, max_spread={max_spread} ticks)")
    for i, j in enumerate(joints):
        print(f"  [{i:2d}] ID {j['id']:2d} {j['name']:22s} sign={j['sign']:+d} zero_tick={j['zero_tick']:5d} spread={int(spreads[i])}")
    return 0


def cmd_probe(bus: XL330Bus, cfg: dict, seconds: float) -> int:
    unwrap = AngleUnwrapper(cfg["joints"])
    print(f"[probe] Read-only 14xXL330 angle monitor on {bus.port_name} (Ctrl+C or Q to quit)")
    t_start = time.perf_counter()
    last_print = 0.0
    n_ok = 0
    n_drop = 0
    try:
        with _KeyboardPoller() as kb:
            while True:
                if seconds > 0 and (time.perf_counter() - t_start) >= seconds:
                    break
                k = kb.poll()
                if k and k.lower() == "q":
                    break
                ticks = bus.sync_read_positions()
                if ticks is None:
                    n_drop += 1
                    continue
                rad = unwrap.convert(ticks)
                if rad is None:
                    n_drop += 1
                    continue
                n_ok += 1
                now = time.perf_counter()
                if now - last_print >= 0.25:
                    l_s, r_s = _fmt_deg(rad)
                    print(f"\rL(deg):[{l_s}] | R(deg):[{r_s}] | ok={n_ok} drop={n_drop}   ", end="", flush=True)
                    last_print = now
                time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    print(f"\n[probe] Done. ok={n_ok}, drop={n_drop}")
    return 0


def cmd_shadow(bus: XL330Bus, gw: GatewayClient, cfg: dict, scale: float, seconds: float) -> int:
    st = gw.state()
    if not st.get("lowstate_valid"):
        print("ERROR: G1 lowstate is not valid/fresh.")
        return 1
    q_g1_base = np.asarray(st["arm_q"], dtype=float).copy()
    unwrap = AngleUnwrapper(cfg["joints"])
    exo_base: Optional[np.ndarray] = None
    print(f"[shadow] NO motion commands sent. scale={scale:.2f} (Ctrl+C or Q to quit)")
    t_start = time.perf_counter()
    last_print = 0.0
    n_ok = 0
    n_drop = 0
    oob_hits = 0
    try:
        with _KeyboardPoller() as kb:
            while True:
                if seconds > 0 and (time.perf_counter() - t_start) >= seconds:
                    break
                k = kb.poll()
                if k and k.lower() == "q":
                    break
                ticks = bus.sync_read_positions()
                if ticks is None:
                    n_drop += 1
                    continue
                rad = unwrap.convert(ticks)
                if rad is None:
                    n_drop += 1
                    continue
                if exo_base is None:
                    exo_base = rad.copy()
                    l0, r0 = _fmt_deg(exo_base)
                    print(f"[shadow] exo_start_deg L:[{l0}] | R:[{r0}]")
                delta = scale * (rad - exo_base)
                raw_goal = q_g1_base + delta
                if np.any((raw_goal < LO) | (raw_goal > HI)):
                    oob_hits += 1
                n_ok += 1
                now = time.perf_counter()
                if now - last_print >= 0.30:
                    l_s, r_s = _fmt_deg(delta)
                    print(f"\rDELTA(deg) L:[{l_s}] | R:[{r_s}] | max={np.degrees(np.max(np.abs(delta))):4.1f}d oob={oob_hits}   ", end="", flush=True)
                    last_print = now
                time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    print(f"\n[shadow] Done. ok={n_ok}, drop={n_drop}, oob_hits={oob_hits}")
    return 0


def cmd_live(
    bus: XL330Bus,
    gw: GatewayClient,
    cfg: dict,
    *,
    host: str,
    gateway_port: int,
    scale: float,
    max_vel: float,
    alpha: float,
    auto_engage: bool,
    seconds: float,
    tz: float,
    return_home: bool,
    voice_backend: str,
    vosk_model: Optional[str],
    record_dir: Path,
    task_id: str,
    use_camera: bool,
    one_shot: bool,
    use_tts: bool,
    left_wrist: str = "",
    right_wrist: str = "",
    camera_hz: float = 10.0,
    wrist_width: int = 1280,
    wrist_height: int = 720,
    wrist_fps: int = 30,
    move_ready: bool = False,
    keep_following_on_stop: bool = False,
    prealign_gap_mm: float = 25.0,
    prealign_rand_mm: float = 0.0,
    prealign_rand_deg: float = 0.0,
    prealign_detector: str = "geom",
    prealign_mode: Optional[str] = None,
    env_map: Optional[dict] = None,
) -> int:
    st0 = gw.state()
    if not st0.get("lowstate_valid"):
        print("ERROR: G1 lowstate is not valid/fresh.")
        return 1
    if not st0.get("motion_enabled"):
        print("ERROR: G1 arm bridge is in READ-ONLY mode (motion_enabled=False).")
        return 1

    if move_ready:
        if not _move_to_chest_ready(gw, tz, open_hands=False, env_map=env_map):
            print("ERROR: Failed to move arms safely to chest-ready pose.")
            return 1
        st0 = gw.state()

    unwrap = AngleUnwrapper(cfg["joints"])
    init_ticks = None
    for _ in range(10):
        init_ticks = bus.sync_read_positions()
        if init_ticks is not None:
            break
    if init_ticks is None:
        print("ERROR: Failed to read initial exoskeleton frame.")
        return 1
    exo_rad = unwrap.convert(init_ticks)
    if exo_rad is None:
        print("ERROR: Failed to convert initial exoskeleton frame.")
        return 1

    q_g1_meas = np.asarray(st0["arm_q"], dtype=float).copy()
    qw_lock = np.asarray(st0["waist_q"], dtype=float).copy()
    qw_lock[1] = 0.0
    qw_lock[2] = 0.0
    hand_12 = np.asarray(st0.get("hand_q", [0.5] * 12), dtype=float).copy()
    if hand_12.shape != (12,) or np.any(~np.isfinite(hand_12)):
        hand_12 = np.concatenate([HAND_OPEN_6, HAND_OPEN_6])
    hand_12 = np.clip(hand_12, 0.0, 1.0)
    h_open, h_left_close, h_right_close = _load_hand_poses(DEFAULT_HAND_PROFILE)
    if DEFAULT_HAND_PROFILE.is_file():
        print(
            f"[hand] Loaded saved grasp profile: {DEFAULT_HAND_PROFILE} "
            f"(L={np.round(h_left_close, 3).tolist()}, R={np.round(h_right_close, 3).tolist()})",
            flush=True,
        )
    hand_ctrl = HandRampController(
        hand_12,
        max_step=0.04,
        open_6=h_open,
        left_close_6=h_left_close,
        right_close_6=h_right_close,
        overtravel=0.09,
    )
    grip_mon = GripFirmnessMonitor()
    grip_last_state = {"left": "OPEN", "right": "OPEN"}
    grip_pending_report = {"left": False, "right": False}
    grip_settle_at = {"left": 0.0, "right": 0.0}
    grip_loose_since = {"left": 0.0, "right": 0.0}
    last_hand_q = hand_12.copy()
    last_hand_frc: dict = st0.get("hand_frc_raw") if isinstance(st0.get("hand_frc_raw"), dict) else {}

    exo_base = exo_rad.copy()
    q_g1_base = q_g1_meas.copy()
    q_cmd = q_g1_meas.copy()
    following = bool(auto_engage)

    recorder: Optional[EpisodeRecorder] = None
    cam_grabber: Optional[MultiViewAsyncGrabber] = None
    ep_step = 0
    episodes_saved: List[dict] = []
    lw_parsed = parse_wrist_spec(left_wrist, "left_wrist")
    rw_parsed = parse_wrist_spec(right_wrist, "right_wrist")
    planned_views: List[str] = []
    if use_camera:
        planned_views.append("front")
    if lw_parsed is not None:
        planned_views.append("left_wrist")
    if rw_parsed is not None:
        planned_views.append("right_wrist")

    speaker = VoiceSpeaker(enabled=use_tts)
    listener = VoiceListener(backend=voice_backend, vosk_model=vosk_model, speaker=speaker)
    voice_ok = listener.start(wait_ready_s=10.0) if voice_backend != "off" else False
    wrist_pool = PersistentWristPool(
        left_wrist=left_wrist,
        right_wrist=right_wrist,
        width=wrist_width,
        height=wrist_height,
        fps=wrist_fps,
    )
    if wrist_pool.resolved_devices:
        print(
            f"[cam] Pre-opened persistent wrist cameras (zero-stall [S]): {wrist_pool.resolved_devices}",
            flush=True,
        )

    def _reclutch() -> None:
        nonlocal q_g1_meas, qw_lock, q_g1_base, q_cmd, exo_base
        st_r = gw.state()
        q_g1_meas = np.asarray(st_r["arm_q"], dtype=float).copy()
        qw_lock = np.asarray(st_r["waist_q"], dtype=float).copy()
        qw_lock[1] = 0.0
        qw_lock[2] = 0.0
        q_g1_base = q_g1_meas.copy()
        q_cmd = q_g1_meas.copy()
        exo_base = exo_rad.copy()

    def _start_recording() -> None:
        nonlocal recorder, cam_grabber, ep_step, following
        if recorder is not None:
            return
        if not following:
            _reclutch()
            gw.arm_hold()
            following = True
        recorder = EpisodeRecorder(
            record_dir,
            meta={
                "task_id": task_id,
                "scale": scale,
                "max_vel": max_vel,
                "alpha": alpha,
                "exo_port": bus.port_name,
                "signs": [int(j["sign"]) for j in cfg["joints"]],
                "zero_ticks": [int(j["zero_tick"]) for j in cfg["joints"]],
                "camera_enabled": bool(planned_views),
                "camera_views": list(planned_views),
                "camera_hz": float(camera_hz),
                "left_wrist": left_wrist or "off",
                "right_wrist": right_wrist or "off",
                "voice_backend": listener.active_backend,
            },
        )
        ep_step = 0
        if planned_views:
            cam_grabber = MultiViewAsyncGrabber(
                recorder.frames_dir,
                host=host,
                port=gateway_port,
                use_front=use_camera,
                left_wrist=left_wrist,
                right_wrist=right_wrist,
                hz=camera_hz,
                wrist_width=wrist_width,
                wrist_height=wrist_height,
                wrist_fps=wrist_fps,
                shared_readers=wrist_pool.readers,
                shared_resolved=wrist_pool.resolved_devices,
            )
            print(
                f"[cam] Active views: {cam_grabber.active_views()} @ {camera_hz:.1f} Hz | "
                f"resolved={cam_grabber.resolved_devices}",
                flush=True,
            )
        loose_sides = [s for s in ("left", "right") if grip_last_state.get(s) == "LOOSE"]
        if loose_sides:
            print(f"\n[grip] WARNING: starting record with LOOSE grip on {loose_sides}!", flush=True)
            speaker.say("注意，手部未夹紧")
        print(f"\n[record] STARTED (#{len(episodes_saved) + 1}) -> {recorder.ep_dir}", flush=True)
        speaker.say("收到，开始采集")

    def _stop_recording(do_home: bool) -> dict:
        nonlocal recorder, cam_grabber, following
        cam_counts = {"front": 0, "left_wrist": 0, "right_wrist": 0}
        if cam_grabber is not None:
            cam_counts = cam_grabber.close()
            cam_grabber = None
        summary = {}
        if recorder is not None:
            summary = recorder.close(rgb_count=cam_counts["front"], camera_counts=cam_counts)
            episodes_saved.append(summary)
            print(
                f"\n[record] SAVED (#{len(episodes_saved)}) -> {summary['episode_dir']} "
                f"(steps={summary['steps']}, dur={summary['duration_s']}s, "
                f"hz={summary['avg_hz']}, rgb={summary['rgb_frames']}, "
                f"lw={summary['left_wrist_frames']}, rw={summary['right_wrist_frames']})",
                flush=True,
            )
            recorder = None
        if do_home and return_home:
            following = False
            speaker.say("收到，停止采集，正在保存并回原位")
            _safe_return_home(gw, tz, env_map=env_map)
        elif do_home and keep_following_on_stop and (not one_shot):
            following = True
            speaker.say("收到，已保存，继续保持跟随")
            print(
                "[live] MODE A -> STILL FOLLOWING (hands locked). Pull out, set next start pose, "
                "press [S] for next episode ([SPACE] pause, [1/2] toggle hands).",
                flush=True,
            )
        else:
            following = False
            speaker.say("收到，停止采集，已保存")
            gw.arm_hold()
        return summary

    print(
        f"[live] Ready! scale={scale:.2f} max_vel={max_vel:.2f} rad/s alpha={alpha:.2f} "
        f"return_home={return_home} mode_a={keep_following_on_stop} one_shot={one_shot}"
    )
    print(f"[live] Voice backend: {listener.active_backend} (ok={voice_ok}) | Say: '开始采集' / '停止采集' / '开始跟随' / '停止跟随' / '回到原位' / '退出程序'")
    print("[live] Hotkeys: [P] prealign | [G] chest-ready | [1] L-hand toggle | [2] R-hand toggle | [0] both open | [S] start/stop rec | [SPACE] follow/hold | [Z] re-zero | [R] home | [Q/Ctrl+C] exit")
    print(f"[live] Waist locked at yaw={math.degrees(qw_lock[0]):+.1f} deg (roll/pitch=0). NEVER drops arms.")

    if following:
        gw.arm_hold()
        print("[live] STATE -> FOLLOWING (1:1 relative from current pose)")
    else:
        print("[live] STATE -> STANDBY/HOLD (say '开始采集' or press [S] / [SPACE])")
        if voice_ok:
            speaker.say("系统就绪，请说开始采集")

    t_start = time.perf_counter()
    last_print = 0.0
    n_steps = 0
    n_drop = 0
    fault_msg = None
    max_abs_delta_deg = 0.0
    quit_now = False
    already_homed = False
    fresh_ticks = bus.sync_read_positions()
    if fresh_ticks is not None:
        fresh_rad = unwrap.resync(fresh_ticks)
        if fresh_rad is not None:
            exo_rad = fresh_rad
            exo_base = exo_rad.copy()
    last_valid = time.monotonic()

    try:
        with _KeyboardPoller() as kb:
            while not quit_now:
                t0 = time.perf_counter()
                if seconds > 0 and (t0 - t_start) >= seconds:
                    break

                # Poll both voice and keyboard events
                actions: List[str] = []
                vev = listener.poll()
                if vev is not None:
                    vcmd, vraw, vconf = vev
                    print(f"\n[voice] heard '{vraw}' (conf={vconf:.2f}) -> {vcmd}", flush=True)
                    actions.append(vcmd)
                k = kb.poll()
                if k is not None:
                    kl = k.lower()
                    if kl == "q":
                        actions.append("quit")
                    elif kl == "s":
                        actions.append("stop_record" if recorder is not None else "start_record")
                    elif k == " ":
                        actions.append("pause" if following else "resume")
                    elif kl == "z":
                        actions.append("rezero")
                    elif kl == "r":
                        actions.append("home")
                    elif kl == "g":
                        actions.append("ready")
                    elif kl == "p":
                        actions.append("prealign")
                    elif k == "1":
                        actions.append("left_toggle")
                    elif k == "2":
                        actions.append("right_toggle")
                    elif k == "0":
                        actions.append("both_open")

                for act in actions:
                    if act in ("start_record", "resume") and time.monotonic() - last_valid > 0.15:
                        print("\n[live] 等待外骨骼数据恢复后再开始", flush=True)
                        continue
                    if act == "quit":
                        print("\n[live] Quit requested.")
                        quit_now = True
                        break
                    elif act == "start_record":
                        _start_recording()
                    elif act == "stop_record":
                        if recorder is not None:
                            _stop_recording(do_home=True)
                            already_homed = True
                            if one_shot:
                                quit_now = True
                                break
                            if following:
                                print("[live] STATE -> FOLLOWING (say '开始采集' or press [S] for next episode; '停止跟随'/[SPACE] to hold)")
                            else:
                                print("[live] STATE -> STANDBY/HOLD (say '开始采集' or press [S] for next episode, or '退出程序'/[Q])")
                        else:
                            print("\n[record] Not currently recording.")
                    elif act == "pause":
                        following = False
                        gw.arm_hold()
                        print("\n[live] STATE -> HOLD (stopped following, pose locked safely)")
                        speaker.say("已停止跟随")
                    elif act == "resume":
                        _reclutch()
                        following = True
                        print("\n[live] STATE -> FOLLOWING (re-clutched smoothly at current pose)")
                        speaker.say("开始跟随")
                    elif act == "rezero":
                        t_z = bus.sync_read_positions()
                        if t_z is not None:
                            unwrap.rezero_at(t_z)
                            exo_rad = np.zeros(14, dtype=float)
                            _reclutch()
                            print("\n[live] RE-ZEROED at current exoskeleton pose & re-clutched!")
                    elif act == "home":
                        following = False
                        if recorder is not None:
                            _stop_recording(do_home=False)
                        _safe_return_home(gw, tz, env_map=env_map)
                        already_homed = True
                        print("[live] STATE -> HOLD (press SPACE or say '开始采集' to resume)")
                    elif act == "ready":
                        if recorder is not None:
                            print("\n[live] Stop recording [S] before moving to chest-ready pose.", flush=True)
                        else:
                            following = False
                            _move_to_chest_ready(gw, tz, open_hands=False, env_map=env_map)
                            _reclutch()
                            print("[live] At chest-ready pose (HOLD). Press [SPACE] to follow or [1/2] to toggle hands.")
                    elif act == "prealign":
                        if recorder is not None:
                            print("\n[live] Stop recording [S] before auto pre-align.", flush=True)
                        else:
                            following = False
                            gw.arm_hold()
                            root_dir = str(SCRIPT_DIR.parent)
                            if root_dir not in sys.path:
                                sys.path.insert(0, root_dir)
                            try:
                                from g1_rua.vla_prealign_reset import PrealignConfig, _grab_rw_from_pool, config_from_mode, run_prealign
                                pa_label = prealign_mode if prealign_mode else f"det={prealign_detector}"
                                print(
                                    f"\n[live] Running auto pre-align ({pa_label}, gap={prealign_gap_mm:.1f}mm, "
                                    f"rand={prealign_rand_mm:.1f}mm/{prealign_rand_deg:.1f}deg)...",
                                    flush=True,
                                )
                                speaker.say("正在自动预对准")
                                pa_cfg = (
                                    config_from_mode(
                                        prealign_mode,
                                        gap_mm=prealign_gap_mm,
                                        rand_pos_mm=prealign_rand_mm,
                                        rand_ang_deg=prealign_rand_deg,
                                    )
                                    if prealign_mode
                                    else PrealignConfig(
                                        target_gap_mm=prealign_gap_mm,
                                        rand_pos_mm=prealign_rand_mm,
                                        rand_ang_deg=prealign_rand_deg,
                                        detector=prealign_detector,
                                    )
                                )
                                res_pa = run_prealign(
                                    gw,
                                    env_map=env_map,
                                    cfg=pa_cfg,
                                    get_right_wrist_bgr=(lambda: _grab_rw_from_pool(wrist_pool)) if wrist_pool.readers else None,
                                )
                                gw.arm_hold()
                                _reclutch()
                                if res_pa.ok:
                                    print(f"[live] Auto pre-align OK: {res_pa.message}", flush=True)
                                    speaker.say("自动预对准完成，可以开始采集")
                                else:
                                    print(f"[live] Auto pre-align NOT finished ({res_pa.status}): {res_pa.message}", flush=True)
                                    speaker.say("自动预对准未完成，已保持当前位置")
                            except Exception as exc:
                                print(f"\n[live] Auto pre-align unavailable: {exc}", flush=True)
                                speaker.say("自动预对准模块不可用")
                    elif act == "left_toggle":
                        closed = hand_ctrl.toggle_left()
                        grip_pending_report["left"] = closed
                        grip_settle_at["left"] = time.monotonic() + 0.4
                        print(f"\n[live] Left hand -> {'CLOSING (FIRM)' if closed else 'OPENING'}")
                    elif act == "right_toggle":
                        closed = hand_ctrl.toggle_right()
                        grip_pending_report["right"] = closed
                        grip_settle_at["right"] = time.monotonic() + 0.4
                        print(f"\n[live] Right hand -> {'CLOSING (FIRM)' if closed else 'OPENING'}")
                    elif act == "both_open":
                        hand_ctrl.open_both()
                        grip_pending_report["left"] = False
                        grip_pending_report["right"] = False
                        print("\n[live] BOTH hands -> OPENING")
                    elif act == "left_open":
                        hand_ctrl.set_left(False)
                        grip_pending_report["left"] = False
                        print("\n[live] Left hand -> OPENING")
                    elif act == "left_close":
                        hand_ctrl.set_left(True)
                        grip_pending_report["left"] = True
                        grip_settle_at["left"] = time.monotonic() + 0.4
                        print("\n[live] Left hand -> CLOSING (FIRM)")
                    elif act == "right_open":
                        hand_ctrl.set_right(False)
                        grip_pending_report["right"] = False
                        print("\n[live] Right hand -> OPENING")
                    elif act == "right_close":
                        hand_ctrl.set_right(True)
                        grip_pending_report["right"] = True
                        grip_settle_at["right"] = time.monotonic() + 0.4
                        print("\n[live] Right hand -> CLOSING (FIRM)")

                if quit_now:
                    break

                ticks = bus.sync_read_positions()
                if ticks is None:
                    rad_new = None
                else:
                    rad_new = unwrap.convert(ticks)
                    if rad_new is None and not following:
                        # Safe in HOLD/STANDBY: user is putting on or adjusting the exoskeleton freely
                        rad_new = unwrap.resync(ticks)
                if rad_new is None:
                    n_drop += 1
                    if following and (time.monotonic() - last_valid > 0.5):
                        print("\n[live] WARNING: 外骨骼读数中断或角度跳变 >0.5s -> 已安全停止跟随并锁定姿态 (HOLD)", flush=True)
                        if recorder is not None:
                            _stop_recording(do_home=False)
                        following = False
                        gw.arm_hold()
                        speaker.say("外骨骼读数异常，已停止跟随")
                    continue
                last_valid = time.monotonic()
                exo_rad = rad_new

                if following:
                    delta = scale * (exo_rad - exo_base)
                    max_abs_delta_deg = max(max_abs_delta_deg, float(np.degrees(np.max(np.abs(delta)))))
                    q_goal = np.clip(q_g1_base + delta, LO, HI)
                    q_filt = q_cmd + alpha * (q_goal - q_cmd)
                    q_cmd = np.clip(q_filt, q_cmd - 0.12, q_cmd + 0.12)
                    q_cmd = np.clip(q_cmd, LO, HI)

                    hq_cmd = hand_ctrl.step()[0].tolist() if hand_ctrl.active else None
                    resp = gw.servo_step(
                        q_cmd.tolist(),
                        qw_lock.tolist(),
                        hand_12=hq_cmd,
                        max_arm_vel=max_vel,
                        max_waist_vel=0.15,
                        timeout_ms=500,
                    )
                    if not resp.get("ok") or resp.get("servo_fault"):
                        fault_msg = resp.get("servo_fault") or resp.get("error") or str(resp)
                        print(f"\n[live] SERVO FAULT -> holding pose safely: {fault_msg}")
                        break
                    q_g1_meas = np.asarray(resp["arm_q"], dtype=float)
                    if resp.get("hand_q") is not None:
                        last_hand_q = np.asarray(resp["hand_q"], dtype=float)
                    if isinstance(resp.get("hand_frc_raw"), dict):
                        last_hand_frc = resp["hand_frc_raw"]
                    n_steps += 1
                    already_homed = False

                    if recorder is not None:
                        if cam_grabber is not None:
                            latest_views = cam_grabber.latest_all()
                            rgb_rel, rgb_tns = latest_views.get("front", (None, None))
                            lw_rel, lw_tns = latest_views.get("left_wrist", (None, None))
                            rw_rel, rw_tns = latest_views.get("right_wrist", (None, None))
                        else:
                            rgb_rel, rgb_tns = (None, None)
                            lw_rel, lw_tns = (None, None)
                            rw_rel, rw_tns = (None, None)
                        arm_dq = np.asarray(resp["arm_dq"], dtype=float) if resp.get("arm_dq") is not None else None
                        arm_tau = np.asarray(resp["arm_tau"], dtype=float) if resp.get("arm_tau") is not None else None
                        wq = np.asarray(resp.get("waist_q", qw_lock), dtype=float)
                        hq = np.asarray(resp["hand_q"], dtype=float) if resp.get("hand_q") is not None else None
                        recorder.write_step(
                            step=ep_step,
                            exo_ticks=ticks,
                            exo_rad=exo_rad,
                            exo_delta_rad=delta,
                            arm_cmd=q_cmd,
                            arm_q=q_g1_meas,
                            arm_dq=arm_dq,
                            arm_tau=arm_tau,
                            waist_q=wq,
                            hand_q=hq,
                            hand_ang_raw=resp.get("hand_ang_raw"),
                            hand_frc_raw=resp.get("hand_frc_raw"),
                            rgb_frame=rgb_rel,
                            rgb_t_ns=rgb_tns,
                            left_wrist_frame=lw_rel,
                            left_wrist_t_ns=lw_tns,
                            right_wrist_frame=rw_rel,
                            right_wrist_t_ns=rw_tns,
                        )
                        ep_step += 1
                elif hand_ctrl.is_moving():
                    hq_cmd = hand_ctrl.step()[0].tolist()
                    try:
                        gw.hand_cmd(hq_cmd)
                    except Exception as e:
                        print(f"\n[live] WARNING hand_cmd failed: {e}", flush=True)

                now_m = time.monotonic()
                moving_now = hand_ctrl.is_moving()
                for _side, _sl, _closed in (("left", slice(6, 12), hand_ctrl.left_closed), ("right", slice(0, 6), hand_ctrl.right_closed)):
                    _st = grip_mon.evaluate(
                        _side, _closed, moving_now, hand_ctrl.cur[_sl],
                        last_hand_q[_sl].tolist() if last_hand_q.shape == (12,) else None,
                        last_hand_frc.get(_side) if isinstance(last_hand_frc, dict) else None,
                    )
                    if grip_pending_report[_side] and (not moving_now) and now_m >= grip_settle_at[_side]:
                        grip_pending_report[_side] = False
                        print(f"\n[grip] {_st.message}", flush=True)
                        if _st.state == "FIRM":
                            speaker.say("左手已夹紧" if _side == "left" else "右手已夹紧")
                        else:
                            speaker.say("警告，左手未夹紧" if _side == "left" else "警告，右手未夹紧")
                    if grip_last_state[_side] == "FIRM" and _st.state == "LOOSE" and _closed and (not moving_now):
                        if grip_loose_since[_side] == 0.0:
                            grip_loose_since[_side] = now_m
                        elif now_m - grip_loose_since[_side] > 0.4:
                            grip_loose_since[_side] = now_m + 3.0
                            print(f"\n[grip] WARNING: {_st.message}", flush=True)
                            speaker.say("注意，工件可能松动")
                    else:
                        grip_loose_since[_side] = 0.0
                    grip_last_state[_side] = _st.state

                now = time.perf_counter()
                if now - last_print >= 0.35:
                    hz = n_steps / max(now - t_start, 1e-3)
                    mode_tag = "REC   " if recorder is not None else ("FOLLOW" if following else "HOLD  ")
                    delta_d = np.degrees(scale * (exo_rad - exo_base))
                    err_d = float(np.degrees(np.max(np.abs(q_g1_meas - q_cmd))))
                    if cam_grabber is not None:
                        cc = cam_grabber.counts()
                        rgb_n, lw_n, rw_n = cc["front"], cc["left_wrist"], cc["right_wrist"]
                    else:
                        rgb_n, lw_n, rw_n = 0, 0, 0
                    l_st = grip_last_state["left"] if hand_ctrl.left_closed else "OPEN"
                    r_st = grip_last_state["right"] if hand_ctrl.right_closed else "OPEN"
                    print(
                        f"\r[{mode_tag}] ep#{len(episodes_saved)} L:{l_st:<5s} R:{r_st:<5s} hz={hz:4.1f} n={n_steps:4d} "
                        f"ep_n={ep_step:4d} rgb={rgb_n:3d} lw={lw_n:3d} rw={rw_n:3d} "
                        f"drop={n_drop:2d} max_d={np.max(np.abs(delta_d)):4.1f}d err={err_d:3.1f}d   ",
                        end="",
                        flush=True,
                    )
                    last_print = now

                el = time.perf_counter() - t0
                if el < 0.025:
                    time.sleep(0.025 - el)
    except KeyboardInterrupt:
        print("\n[live] Ctrl+C received.")
    finally:
        if recorder is not None:
            _stop_recording(do_home=False)
        if return_home and (not already_homed) and (n_steps > 0 or following):
            _safe_return_home(gw, tz, env_map=env_map)
        elif n_steps > 0 or following or episodes_saved or auto_engage:
            try:
                gw.arm_hold()
            except Exception:
                pass
        wrist_pool.close()
        listener.close()
        speaker.close()
        elapsed = max(time.perf_counter() - t_start, 1e-3)
        print(
            f"\n[live] Summary: steps={n_steps}, hz={n_steps/elapsed:.1f}, drop={n_drop}, "
            f"episodes={len(episodes_saved)}, max_delta={max_abs_delta_deg:.1f} deg, fault={fault_msg}"
        )
    return 1 if fault_msg else 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("zero", "probe", "shadow", "live", "home", "ready", "voice-test"), default="probe")
    p.add_argument("--port", default=None, help="OpenRB-150 port (COMx or /dev/ttyACMx; auto-detected if omitted).")
    p.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    p.add_argument("--zero-file", default=str(DEFAULT_ZERO_FILE))
    p.add_argument("--env-map", default=str(DEFAULT_ENV_MAP))
    p.add_argument("--host", default="192.168.123.164")
    p.add_argument("--gateway-port", type=int, default=18556)
    p.add_argument("--scale", type=float, default=1.0, help="Joint angle ratio (1.0 = exact 1:1).")
    p.add_argument("--max-vel", type=float, default=0.45, help="Max G1 arm joint velocity rad/s (<=0.45).")
    p.add_argument("--alpha", type=float, default=0.60, help="EMA smoothing factor (0..1).")
    p.add_argument("--flip-ids", default="", help="Comma-separated XL330 IDs to invert sign, e.g. '13,6'.")
    p.add_argument("--auto-engage", action="store_true", help="Start live mode in FOLLOW state immediately.")
    p.add_argument("--move-ready", action="store_true", help="Compatibility flag (auto-ready is now ON by default in --mode live).")
    p.add_argument("--no-move-ready", action="store_true", help="Skip automatic lift to wide chest-ready stance on live startup.")
    p.add_argument("--prealign-gap-mm", type=float, default=25.0, help="Target tip-to-face gap (mm) for [P] auto pre-align.")
    p.add_argument("--prealign-rand-mm", type=float, default=0.0, help="Optional domain randomization radius (mm) for [P] auto pre-align.")
    p.add_argument("--prealign-rand-deg", type=float, default=0.0, help="Optional domain randomization angle (deg) for [P] auto pre-align.")
    p.add_argument("--prealign-detector", choices=("geom", "qwen"), default="geom", help="Visual detector backend for [P] auto pre-align.")
    p.add_argument("--prealign-mode", choices=("geom", "qwen", "qwen-fast"), default=None, help="Unified pre-align mode selector (overrides --prealign-detector).")
    p.add_argument("--pause-on-stop", action="store_true", help="Mode B: hold arms on stop (default with --no-return-home is Mode A keep-following).")
    p.add_argument("--no-return-home", action="store_true", help="Disable automatic return-to-rest on stop/exit.")
    p.add_argument("--voice", choices=("auto", "sapi", "vosk", "off"), default="auto")
    p.add_argument("--vosk-model", default=None, help="Path to Ubuntu offline Chinese Vosk model folder.")
    p.add_argument("--record-dir", default=str(DEFAULT_RUNS), help="Directory to store teleop_ep_* episodes.")
    p.add_argument("--task", default="usb_insertion", help="Task ID written to episode manifest.json.")
    p.add_argument("--no-camera", action="store_true", help="Disable async D435i RGB frame recording.")
    p.add_argument("--left-wrist", default="", help="Left wrist camera: auto, hm2131, vidpid:XXXX:YYYY, name:..., gateway, index, Linux path, or off.")
    p.add_argument("--right-wrist", default="", help="Right wrist camera: auto, gw200, vidpid:XXXX:YYYY, name:..., gateway, index, Linux path, or off.")
    p.add_argument("--camera-hz", type=float, default=10.0, help="Async multi-view image recording rate (Hz).")
    p.add_argument("--wrist-width", type=int, default=1280, help="Local wrist camera width.")
    p.add_argument("--wrist-height", type=int, default=720, help="Local wrist camera height.")
    p.add_argument("--wrist-fps", type=int, default=30, help="Local wrist camera target FPS.")
    p.add_argument("--one-shot", action="store_true", help="Exit cleanly after 1 start->stop recorded episode.")
    p.add_argument("--no-tts", action="store_true", help="Disable spoken TTS confirmations.")
    p.add_argument("--seconds", type=float, default=0.0, help="Optional run duration (0 = run until Q/Ctrl+C/voice).")
    args = p.parse_args()

    max_vel = float(np.clip(args.max_vel, 0.04, 0.45))
    alpha = float(np.clip(args.alpha, 0.1, 1.0))
    scale = float(np.clip(args.scale, 0.1, 1.5))

    if args.mode == "voice-test":
        sp = VoiceSpeaker(enabled=(not args.no_tts))
        vl = VoiceListener(backend=args.voice, vosk_model=args.vosk_model, speaker=sp)
        try:
            ok = vl.start(wait_ready_s=8.0)
            if not ok:
                return 1
            print("[voice-test] Say '开始采集' / '停止采集' / '开始跟随' / '停止跟随' / '回到原位' (Ctrl+C to exit)")
            t0 = time.perf_counter()
            while True:
                if args.seconds > 0 and (time.perf_counter() - t0) >= args.seconds:
                    break
                ev = vl.poll()
                if ev is not None:
                    cmd, raw, conf = ev
                    print(f"[voice-test] CMD={cmd} raw='{raw}' conf={conf:.2f}", flush=True)
                    sp.say(f"收到 {raw}")
                time.sleep(0.05)
        except KeyboardInterrupt:
            pass
        finally:
            vl.close()
            sp.close()
        return 0

    env_path = Path(args.env_map)
    env_map = load_env_map(env_path) if env_path.exists() else None
    tz = float(env_map["table_slab"]["z_top"]) if env_map is not None else 0.0

    if args.mode == "home":
        gw = GatewayClient(args.host, args.gateway_port)
        try:
            return 0 if _safe_return_home(gw, tz, env_map=env_map) else 1
        finally:
            gw.close()

    if args.mode == "ready":
        gw = GatewayClient(args.host, args.gateway_port)
        try:
            return 0 if _move_to_chest_ready(gw, tz, open_hands=False, env_map=env_map) else 1
        finally:
            gw.close()

    port = detect_openrb_port(args.port)
    ids = [int(j["id"]) for j in DEFAULT_JOINTS]
    bus = XL330Bus(port, args.baud, ids)
    zero_path = Path(args.zero_file)
    try:
        print(f"[exo] Connected {len(bus.identity)}/14 XL330 (model=1200, torque=0) on {bus.port_name} @ {bus.baudrate} bps")
        if args.mode == "zero":
            return cmd_zero(bus, zero_path, args.flip_ids)

        cfg = _load_or_default_config(zero_path, args.flip_ids)
        if args.mode == "probe":
            return cmd_probe(bus, cfg, args.seconds)

        gw = GatewayClient(args.host, args.gateway_port)
        try:
            if args.mode == "shadow":
                return cmd_shadow(bus, gw, cfg, scale, args.seconds)
            return cmd_live(
                bus,
                gw,
                cfg,
                host=args.host,
                gateway_port=args.gateway_port,
                scale=scale,
                max_vel=max_vel,
                alpha=alpha,
                auto_engage=args.auto_engage,
                seconds=args.seconds,
                tz=tz,
                return_home=(not args.no_return_home),
                voice_backend=args.voice,
                vosk_model=args.vosk_model,
                record_dir=Path(args.record_dir),
                task_id=args.task,
                use_camera=(not args.no_camera),
                one_shot=args.one_shot,
                use_tts=(not args.no_tts),
                left_wrist=args.left_wrist,
                right_wrist=args.right_wrist,
                camera_hz=args.camera_hz,
                wrist_width=args.wrist_width,
                wrist_height=args.wrist_height,
                wrist_fps=args.wrist_fps,
                move_ready=(not args.no_move_ready),
                keep_following_on_stop=(args.no_return_home and (not args.pause_on_stop) and (not args.one_shot)),
                prealign_gap_mm=args.prealign_gap_mm,
                prealign_rand_mm=args.prealign_rand_mm,
                prealign_rand_deg=args.prealign_rand_deg,
                prealign_detector=args.prealign_detector,
                prealign_mode=args.prealign_mode,
                env_map=env_map,
            )
        finally:
            gw.close()
    finally:
        bus.close()


if __name__ == "__main__":
    raise SystemExit(main())
