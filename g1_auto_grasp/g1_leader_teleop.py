#!/usr/bin/env python3
"""Isomorphic 1:1 Dual-G1 Leader-Follower teleoperation & 3-view data collector.

Reads 14-DoF arm_q from a second Unitree G1 (Leader) over Wi-Fi (read-only gateway,
port 18557) and streams relative 1:1 servo commands to the primary Follower G1
over Ethernet (motion-enabled gateway, port 18556).

Advantages over exoskeleton teleop:
  - ZERO joint sign ambiguity or FK/IK error (identical G1-29 kinematics).
  - Clean Follower D435i & wrist camera views (human stands by Leader G1).
  - True Follower arm_tau & hand_frc_raw contact signals.

Safety invariants:
  - Leader G1 is strictly READ-ONLY (never sends motion commands to Leader).
  - Moving Leader arms freely while Follower is in HOLD/STANDBY never faults.
  - While FOLLOWING, a single-step jump > 0.45 rad or poll stall > 0.5 s safely
    stops recording, locks Follower with arm_hold(), and alerts via TTS.
  - Never calls arm_release().
"""

import argparse
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env_map import load_env_map
from exo_teleop_win import (
    DEFAULT_ENV_MAP,
    DEFAULT_HAND_PROFILE,
    DEFAULT_RUNS,
    EpisodeRecorder,
    HAND_OPEN_6,
    HI,
    LO,
    READY_ARM_14,
    REST_ARM_14,
    HandRampController,
    _KeyboardPoller,
    _load_hand_poses,
    _move_leader_direct,
    _move_to_chest_ready,
    _safe_return_home,
)
from gateway_client import GatewayClient
from grip_monitor import GripFirmnessMonitor
from voice_control import VoiceListener, VoiceSpeaker
from wrist_camera import MultiViewAsyncGrabber, PersistentWristPool, parse_wrist_spec

DEFAULT_LEADER_CONFIG = SCRIPT_DIR / "leader_g1.json"


def load_leader_config(path: Path = DEFAULT_LEADER_CONFIG) -> dict:
    p = Path(path)
    if not p.is_file():
        return {"leader_host": "", "leader_port": 18557}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw
    except Exception:
        pass
    return {"leader_host": "", "leader_port": 18557}


class LeaderArmTracker:
    """Tracks 14-DoF Leader arm_q with relative clutching and jump protection."""

    def __init__(self, glitch_rad: float = 0.45):
        self.glitch_rad = float(glitch_rad)
        self.leader_q: Optional[np.ndarray] = None
        self.leader_base: Optional[np.ndarray] = None
        self.follower_base: Optional[np.ndarray] = None
        self.q_cmd: Optional[np.ndarray] = None

    def update(self, raw_q_14: Optional[List[float]], following: bool) -> Optional[np.ndarray]:
        """Accept a new Leader arm_q sample. Rejects single-step jumps only while following."""
        if not isinstance(raw_q_14, list) or len(raw_q_14) != 14:
            return None
        q = np.asarray(raw_q_14, dtype=float)
        if not np.all(np.isfinite(q)):
            return None
        if following and self.leader_q is not None:
            if float(np.max(np.abs(q - self.leader_q))) > self.glitch_rad:
                return None
        self.leader_q = q.copy()
        return self.leader_q.copy()

    def reclutch(self, follower_q_meas: np.ndarray) -> None:
        """Anchor zero-delta following at the current Leader & Follower poses."""
        fm = np.asarray(follower_q_meas, dtype=float).copy()
        self.follower_base = fm.copy()
        self.q_cmd = fm.copy()
        if self.leader_q is not None:
            self.leader_base = self.leader_q.copy()

    def compute_cmd(
        self,
        scale: float = 1.0,
        alpha: float = 0.60,
        max_step_rad: float = 0.12,
        lock_left_arm: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (q_cmd, delta_rad) for the current Leader pose."""
        if self.leader_q is None or self.leader_base is None or self.follower_base is None or self.q_cmd is None:
            raise RuntimeError("LeaderArmTracker is not clutched yet.")
        delta = float(scale) * (self.leader_q - self.leader_base)
        if lock_left_arm:
            delta[0:7] = 0.0
        q_goal = np.clip(self.follower_base + delta, LO, HI)
        if lock_left_arm:
            q_goal[0:7] = self.q_cmd[0:7]
        q_filt = self.q_cmd + float(alpha) * (q_goal - self.q_cmd)
        nxt = np.clip(np.clip(q_filt, self.q_cmd - max_step_rad, self.q_cmd + max_step_rad), LO, HI)
        if lock_left_arm:
            nxt[0:7] = self.q_cmd[0:7]
        self.q_cmd = nxt
        return self.q_cmd.copy(), delta


class AsyncLeaderPoller:
    """Background read-only /state poller so Leader Wi-Fi RTT overlaps Follower servo RTT."""

    def __init__(
        self,
        leader_host: str,
        leader_port: int = 18557,
        timeout_s: float = 1.0,
        poll_fn: Optional[Callable[[], dict]] = None,
        poll_interval_s: float = 0.002,
    ):
        self.leader_host = str(leader_host)
        self.leader_port = int(leader_port)
        self.timeout_s = float(timeout_s)
        self._poll_fn = poll_fn
        self._poll_interval_s = max(0.0, float(poll_interval_s))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest_q: Optional[List[float]] = None
        self._latest_ts: float = 0.0
        self._seq: int = 0
        self.n_err: int = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        client: Optional[GatewayClient] = None
        try:
            if self._poll_fn is None:
                client = GatewayClient(self.leader_host, self.leader_port, timeout_s=self.timeout_s)
            while not self._stop.is_set():
                try:
                    st = self._poll_fn() if self._poll_fn is not None else client.state()
                    arm_q = st.get("arm_q") if (isinstance(st, dict) and st.get("lowstate_valid")) else None
                    if isinstance(arm_q, list) and len(arm_q) == 14:
                        q_copy = list(arm_q)
                        ts = time.monotonic()
                        with self._lock:
                            self._latest_q = q_copy
                            self._latest_ts = ts
                            self._seq += 1
                        if self._poll_interval_s > 0.0:
                            self._stop.wait(self._poll_interval_s)
                        continue
                    self.n_err += 1
                except Exception:
                    self.n_err += 1
                self._stop.wait(0.005)
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass

    def latest(self) -> Tuple[Optional[List[float]], float, int]:
        with self._lock:
            return (list(self._latest_q) if self._latest_q is not None else None), self._latest_ts, self._seq

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None


class WristPreviewWindow:
    """Lightweight background OpenCV microscope view of both wrist cameras."""

    def __init__(self, readers: Dict[str, object], title: str = "G1 Wrist Microscope [V=2x zoom]"):
        self.readers = readers
        self.title = title
        self.zoom_2x = False
        self.hud_text = ""
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        if self.readers:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def _decode_tile(self, name: str, label: str, w: int = 640, h: int = 360) -> np.ndarray:
        tile = np.zeros((h, w, 3), dtype=np.uint8)
        rdr = self.readers.get(name)
        img = None
        if rdr is not None and hasattr(rdr, "latest_jpeg"):
            try:
                snap = rdr.latest_jpeg()
                if snap and snap[0]:
                    img = cv2.imdecode(np.frombuffer(snap[0], dtype=np.uint8), cv2.IMREAD_COLOR)
            except Exception:
                img = None
        if img is not None:
            if self.zoom_2x:
                ih, iw = img.shape[:2]
                cw, ch = iw // 2, ih // 2
                x0, y0 = (iw - cw) // 2, (ih - ch) // 2
                img = img[y0 : y0 + ch, x0 : x0 + cw]
            tile = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            cv2.putText(tile, f"{label}: NO FRAME", (20, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 120, 255), 2)
        # Subtle green alignment crosshairs
        cx, cy = w // 2, h // 2
        cv2.line(tile, (cx - 28, cy), (cx + 28, cy), (0, 255, 0), 1)
        cv2.line(tile, (cx, cy - 28), (cx, cy + 28), (0, 255, 0), 1)
        cv2.circle(tile, (cx, cy), 4, (0, 255, 0), 1)
        z_tag = " [2x]" if self.zoom_2x else ""
        cv2.putText(tile, f"{label}{z_tag}", (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 180), 2)
        return tile

    def _run(self) -> None:
        try:
            cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.title, 1280, 390)
            while not self._stop.is_set():
                left_tile = self._decode_tile("left_wrist", "LEFT (HM2131)")
                right_tile = self._decode_tile("right_wrist", "RIGHT (GW200)")
                canvas = np.zeros((396, 1280, 3), dtype=np.uint8)
                canvas[36:, :640] = left_tile
                canvas[36:, 640:] = right_tile
                cv2.putText(
                    canvas,
                    self.hud_text or "G1 Dual-Wrist Microscope",
                    (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (240, 240, 240),
                    2,
                )
                cv2.imshow(self.title, canvas)
                cv2.waitKey(30)
                time.sleep(0.035)
        except Exception as exc:
            print(f"\n[preview] WARNING: wrist preview disabled ({exc})", flush=True)
        finally:
            try:
                cv2.destroyWindow(self.title)
            except Exception:
                pass

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None


def _fmt_deg_7(q7: np.ndarray) -> str:
    return " ".join(f"{math.degrees(float(x)):+5.1f}" for x in q7)


def cmd_probe(leader_gw: GatewayClient, seconds: float) -> int:
    """Read-only probe of Leader G1 Wi-Fi /state stream rate, RTT, and live angles."""
    print(f"[leader-probe] Polling Leader G1 {leader_gw.base} (READ-ONLY)...", flush=True)
    t0 = time.perf_counter()
    last_print = 0.0
    n_ok = 0
    n_err = 0
    rtts_ms: List[float] = []
    try:
        while True:
            ts = time.perf_counter()
            if seconds > 0 and (ts - t0) >= seconds:
                break
            try:
                st = leader_gw.state()
                rtt_ms = (time.perf_counter() - ts) * 1000.0
                if st.get("lowstate_valid") and isinstance(st.get("arm_q"), list) and len(st["arm_q"]) == 14:
                    n_ok += 1
                    rtts_ms.append(rtt_ms)
                    q = np.asarray(st["arm_q"], dtype=float)
                    if ts - last_print >= 0.30:
                        hz = n_ok / max(ts - t0, 1e-3)
                        print(
                            f"\r[probe] hz={hz:4.1f} rtt={rtt_ms:4.1f}ms | "
                            f"L:[{_fmt_deg_7(q[:7])}] | R:[{_fmt_deg_7(q[7:])}]   ",
                            end="",
                            flush=True,
                        )
                        last_print = ts
                else:
                    n_err += 1
            except Exception:
                n_err += 1
            el = time.perf_counter() - ts
            if el < 0.025:
                time.sleep(0.025 - el)
    except KeyboardInterrupt:
        pass
    dur = max(time.perf_counter() - t0, 1e-3)
    avg_rtt = float(np.mean(rtts_ms)) if rtts_ms else float("nan")
    p95_rtt = float(np.percentile(rtts_ms, 95)) if rtts_ms else float("nan")
    print(
        f"\n[leader-probe] Summary: ok={n_ok} err={n_err} dur={dur:.2f}s "
        f"hz={n_ok/dur:.1f} avg_rtt={avg_rtt:.1f}ms p95_rtt={p95_rtt:.1f}ms"
    )
    return 0 if n_ok > 0 else 1


def _sync_leader_hands(leader_gw: GatewayClient, left_6: np.ndarray, right_6: np.ndarray) -> bool:
    """Smoothly move Leader G1 hands to match Follower grasp shape (gentle, no overtravel)."""
    try:
        st = leader_gw.state()
        if not st.get("motion_enabled") or not st.get("hand_valid"):
            return False
        hq = st.get("hand_q")
        if not isinstance(hq, list) or len(hq) != 12:
            return False
        cur = np.clip(np.asarray(hq, dtype=float), 0.0, 1.0)
        goal = np.clip(np.concatenate([np.asarray(right_6, dtype=float), np.asarray(left_6, dtype=float)]), 0.0, 1.0)
        diff = float(np.max(np.abs(goal - cur)))
        n_steps = max(1, int(np.ceil(diff / 0.04)))
        for k in range(1, n_steps + 1):
            a = k / float(n_steps)
            leader_gw.hand_cmd(((1.0 - a) * cur + a * goal).tolist())
            if k < n_steps:
                time.sleep(0.04)
        return True
    except Exception as exc:
        print(f"[dual-g1] WARNING: failed to sync Leader hand shape: {exc}", flush=True)
        return False


def cmd_live(
    leader_gw: GatewayClient,
    follower_gw: GatewayClient,
    *,
    leader_host: str,
    leader_port: int = 18557,
    follower_host: str,
    follower_port: int,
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
    left_wrist: str = "auto",
    right_wrist: str = "auto",
    camera_hz: float = 10.0,
    wrist_width: int = 1280,
    wrist_height: int = 720,
    wrist_fps: int = 30,
    move_ready: bool = True,
    keep_following_on_stop: bool = True,
    leader_readonly: bool = False,
    grav_scale: float = 0.98,
    kd_arm: float = 0.25,
    kd_wrist: float = 0.12,
    micro_scale: float = 0.55,
    enable_preview: bool = True,
    auto_teach: bool = False,
    prealign_gap_mm: float = 25.0,
    prealign_rand_mm: float = 0.0,
    prealign_rand_deg: float = 0.0,
    prealign_detector: str = "geom",
    prealign_mode: Optional[str] = None,
    env_map: Optional[dict] = None,
) -> int:
    # 1. Pre-flight check Leader & Follower
    st_l0 = leader_gw.state()
    if not st_l0.get("lowstate_valid") or not isinstance(st_l0.get("arm_q"), list) or len(st_l0["arm_q"]) != 14:
        print(f"ERROR: Leader G1 lowstate not valid at {leader_gw.base}: {st_l0}")
        return 1
    st_f0 = follower_gw.state()
    if not st_f0.get("lowstate_valid"):
        print(f"ERROR: Follower G1 lowstate not valid at {follower_gw.base}.")
        return 1
    if not st_f0.get("motion_enabled"):
        print(f"ERROR: Follower G1 is READ-ONLY (motion_enabled=False) at {follower_gw.base}.")
        return 1

    h_open, h_left_close, h_right_close = _load_hand_poses(DEFAULT_HAND_PROFILE)
    if DEFAULT_HAND_PROFILE.is_file():
        print(
            f"[hand] Loaded saved grasp profile: {DEFAULT_HAND_PROFILE} "
            f"(L={np.round(h_left_close, 3).tolist()}, R={np.round(h_right_close, 3).tolist()})",
            flush=True,
        )

    if move_ready:
        if not _move_to_chest_ready(follower_gw, tz, open_hands=False, env_map=env_map):
            print("ERROR: Failed to move Follower arms safely to chest-ready stance.")
            return 1
        st_f0 = follower_gw.state()

    leader_can_move = bool((not leader_readonly) and st_l0.get("motion_enabled"))
    leader_teach_on = False
    if leader_can_move:
        if move_ready:
            print("[dual-g1] Moving Leader G1 directly to chest-ready stance (no detour to rest)...", flush=True)
            ok_lr = _move_leader_direct(leader_gw, READY_ARM_14, label="leader-ready", speed=0.35, env_map=env_map)
            if not ok_lr:
                print("[dual-g1] WARNING: Leader arm_move failed (is Leader still in zero-torque mode? Switch Leader to Standing Lock!). Continuing read-only.", flush=True)
                leader_can_move = False
        if leader_can_move:
            if _sync_leader_hands(leader_gw, h_left_close, h_right_close):
                print("[dual-g1] Leader hands matched to Follower grasp shape.", flush=True)
            if auto_teach:
                t_res = leader_gw.arm_teach(grav_scale=grav_scale, kd_arm=kd_arm, kd_wrist=kd_wrist)
                if t_res.get("ok"):
                    leader_teach_on = True
                    print(f"[dual-g1] Leader gravity-comp TEACH MODE ON (grav={grav_scale:.2f}, kd={kd_arm:.2f}/{kd_wrist:.2f}, waist locked)!", flush=True)
                else:
                    print(f"[dual-g1] WARNING: Leader /arm/teach failed ({t_res}). Falling back to hold/read-only.", flush=True)
            else:
                leader_gw.arm_hold()
                leader_teach_on = False
                print("[dual-g1] Leader LOCKED at chest-ready (no sag!). Hold Leader arms, then press [T] or say '主手松弛' for gravity-comp teach.", flush=True)
        st_l0 = leader_gw.state()

    q_f_meas = np.asarray(st_f0["arm_q"], dtype=float).copy()
    qw_lock = np.asarray(st_f0["waist_q"], dtype=float).copy()
    qw_lock[1] = 0.0
    qw_lock[2] = 0.0

    hand_12 = np.asarray(st_f0.get("hand_q", [0.5] * 12), dtype=float).copy()
    if hand_12.shape != (12,) or np.any(~np.isfinite(hand_12)):
        hand_12 = np.concatenate([HAND_OPEN_6, HAND_OPEN_6])
    hand_12 = np.clip(hand_12, 0.0, 1.0)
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
    last_hand_frc: dict = st_f0.get("hand_frc_raw") if isinstance(st_f0.get("hand_frc_raw"), dict) else {}

    tracker = LeaderArmTracker(glitch_rad=0.45)
    tracker.update(st_l0["arm_q"], following=False)
    tracker.reclutch(q_f_meas)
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
    preview_win = WristPreviewWindow(wrist_pool.readers) if (enable_preview and wrist_pool.readers) else None
    micro_mode = False
    lock_left_arm = False

    def _reclutch() -> None:
        nonlocal q_f_meas, qw_lock
        st_r = follower_gw.state()
        q_f_meas = np.asarray(st_r["arm_q"], dtype=float).copy()
        qw_lock = np.asarray(st_r["waist_q"], dtype=float).copy()
        qw_lock[1] = 0.0
        qw_lock[2] = 0.0
        tracker.reclutch(q_f_meas)

    def _ensure_leader_teach(lock_left: bool = False) -> bool:
        nonlocal leader_teach_on
        if not leader_can_move:
            return False
        t_res = leader_gw.arm_teach(
            grav_scale=grav_scale,
            kd_arm=kd_arm,
            kd_wrist=kd_wrist,
            lock_left=lock_left,
        )
        leader_teach_on = bool(t_res.get("ok"))
        print(
            f"\n[dual-g1] Leader TEACH (grav={grav_scale:.2f}, kd={kd_arm:.2f}/{kd_wrist:.2f}, "
            f"lock_left={lock_left}) -> {t_res}",
            flush=True,
        )
        return leader_teach_on

    def _start_recording() -> None:
        nonlocal recorder, cam_grabber, ep_step, following
        if recorder is not None:
            return
        if leader_can_move and not leader_teach_on:
            _ensure_leader_teach(lock_left=lock_left_arm)
        if not following:
            _reclutch()
            follower_gw.arm_hold()
            following = True
        recorder = EpisodeRecorder(
            record_dir,
            meta={
                "task_id": task_id,
                "teleop_source": "g1_leader",
                "leader_host": leader_host,
                "follower_host": follower_host,
                "scale": scale,
                "max_vel": max_vel,
                "alpha": alpha,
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
                host=follower_host,
                port=follower_port,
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
            lock_left_arm = False
            speaker.say("收到，停止采集，正在保存并双机回原位")
            _safe_return_home(follower_gw, tz, env_map=env_map)
            if leader_can_move:
                _move_leader_direct(leader_gw, REST_ARM_14, label="leader-home", speed=0.35, env_map=env_map)
                leader_teach_on = False
        elif do_home and keep_following_on_stop and (not one_shot):
            following = True
            speaker.say("收到，已保存，继续保持跟随")
            print(
                "[dual-g1] MODE A -> STILL FOLLOWING (hands locked). Pull out, set next start pose, "
                "say '开始采集' or press [S] ('停止跟随'/[SPACE] to hold).",
                flush=True,
            )
        else:
            following = False
            speaker.say("收到，停止采集，已保存")
            follower_gw.arm_hold()
        return summary

    def _home_both_robots() -> None:
        nonlocal following, lock_left_arm, leader_teach_on, already_homed
        following = False
        lock_left_arm = False
        if recorder is not None:
            _stop_recording(do_home=False)
        _safe_return_home(follower_gw, tz, env_map=env_map)
        if leader_can_move:
            _move_leader_direct(leader_gw, REST_ARM_14, label="leader-home", speed=0.35, env_map=env_map)
            leader_teach_on = False
        try:
            st_l_sync = leader_gw.state()
            if st_l_sync.get("lowstate_valid"):
                tracker.update(st_l_sync.get("arm_q"), following=False)
        except Exception:
            pass
        _reclutch()
        already_homed = True
        print("[dual-g1] BOTH robots homed & locked (STATE -> HOLD).", flush=True)
        speaker.say("双机已安全回到原位并锁定")

    def _ready_both_robots() -> None:
        nonlocal following, lock_left_arm, leader_teach_on
        following = False
        lock_left_arm = False
        _move_to_chest_ready(follower_gw, tz, open_hands=False, env_map=env_map)
        if leader_can_move:
            _move_leader_direct(leader_gw, READY_ARM_14, label="leader-ready", speed=0.35, env_map=env_map)
            leader_teach_on = False
        try:
            st_l_sync = leader_gw.state()
            if st_l_sync.get("lowstate_valid"):
                tracker.update(st_l_sync.get("arm_q"), following=False)
        except Exception:
            pass
        _reclutch()
        print("[dual-g1] BOTH robots at chest-ready pose (HOLD).", flush=True)
        speaker.say("双机已回到预备位置")

    def _prealign_follower() -> None:
        nonlocal following, lock_left_arm, leader_teach_on, q_f_meas
        if recorder is not None:
            print("\n[dual-g1] Stop recording [S] before auto pre-align.", flush=True)
            return
        following = False
        lock_left_arm = False
        follower_gw.arm_hold()
        root_dir = str(SCRIPT_DIR.parent)
        if root_dir not in sys.path:
            sys.path.insert(0, root_dir)
        try:
            from g1_rua.vla_prealign_reset import PrealignConfig, _grab_rw_from_pool, config_from_mode, run_prealign
        except Exception as exc:
            print(f"\n[dual-g1] Auto pre-align unavailable: {exc}", flush=True)
            speaker.say("自动预对准模块不可用")
            return
        pa_label = prealign_mode if prealign_mode else f"det={prealign_detector}"
        print(
            f"\n[dual-g1] Running auto pre-align ({pa_label}, gap={prealign_gap_mm:.1f}mm, "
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
        res = run_prealign(
            follower_gw,
            env_map=env_map,
            cfg=pa_cfg,
            get_right_wrist_bgr=(lambda: _grab_rw_from_pool(wrist_pool)) if wrist_pool.readers else None,
        )
        try:
            st_f_after = follower_gw.state()
            if isinstance(st_f_after.get("arm_q"), list) and len(st_f_after["arm_q"]) == 14:
                q_f_meas = np.asarray(st_f_after["arm_q"], dtype=float)
        except Exception:
            pass
        leader_synced: Optional[bool] = None
        if leader_can_move and res.ok and isinstance(res.q14_final, list) and len(res.q14_final) == 14:
            try:
                moved_l = _move_leader_direct(
                    leader_gw,
                    res.q14_final,
                    label="leader-prealign",
                    speed=0.30,
                    env_map=env_map,
                    tol_rad=0.025,
                )
                leader_synced = bool(moved_l)
                if moved_l:
                    leader_teach_on = False
            except Exception as exc:
                leader_synced = False
                print(f"[dual-g1] WARNING: leader sync after pre-align failed: {exc}", flush=True)
        try:
            st_l_sync = leader_gw.state()
            if st_l_sync.get("lowstate_valid"):
                if isinstance(st_l_sync.get("arm_q"), list) and len(st_l_sync["arm_q"]) == 14 and res.ok and isinstance(res.q14_final, list) and len(res.q14_final) == 14:
                    max_diff_deg = max(abs(float(a) - float(b)) for a, b in zip(st_l_sync["arm_q"], res.q14_final)) * 180.0 / math.pi
                    print(f"[dual-g1] Leader synced to Follower pre-align pose (max_diff={max_diff_deg:.2f} deg)", flush=True)
                tracker.update(st_l_sync.get("arm_q"), following=False)
        except Exception:
            pass
        _reclutch()
        if res.ok and leader_synced is False:
            print(f"[dual-g1] WARNING: Follower pre-align OK ({res.message}), but Leader sync FAILED!", flush=True)
            speaker.say("从手预对准完成，但主臂同步失败，请先核对主臂位置")
        elif res.ok:
            print(f"[dual-g1] Auto pre-align OK: {res.message}", flush=True)
            speaker.say("自动预对准完成，可以开始采集")
        else:
            print(f"[dual-g1] Auto pre-align NOT finished ({res.status}): {res.message}", flush=True)
            speaker.say("自动预对准未完成，已保持当前位置")

    # Re-sync fresh Leader frame right after voice/camera startup
    try:
        st_l_fresh = leader_gw.state()
        if st_l_fresh.get("lowstate_valid"):
            tracker.update(st_l_fresh.get("arm_q"), following=False)
            tracker.reclutch(q_f_meas)
    except Exception:
        pass

    print(
        f"[dual-g1] Ready! Leader={leader_gw.base} (teach={'ON' if leader_teach_on else 'OFF'}, grav={grav_scale:.2f}, kd={kd_arm:.2f}/{kd_wrist:.2f}) "
        f"-> Follower={follower_gw.base} | scale={scale:.2f} micro={micro_scale:.2f}x mode_a={keep_following_on_stop}"
    )
    print(f"[dual-g1] Voice: {listener.active_backend} (ok={voice_ok}) | Say: '开始采集' / '停止采集' / '开始跟随' / '停止跟随' / '回到原位' / '双机复位' / '预备位置' / '自动对准' / '主手松弛' / '微调模式' / '正常模式' / '左手锁定' / '固定左臂' / '释放左臂' / '放大视野'")
    print(f"[dual-g1] Hotkeys: [P] auto pre-align | [T] leader teach/hold | [M] micro {micro_scale:.2f}x | [[]/[]] tune micro | [L] park+lock L-arm | [V] 2x zoom | [1/2/0] hands | [S] rec | [SPACE] follow/hold | [Z] re-clutch | [R] dual home | [G] dual ready | [Q] exit")

    if following:
        follower_gw.arm_hold()
        if leader_can_move and not leader_teach_on:
            _ensure_leader_teach(lock_left=lock_left_arm)
        print("[dual-g1] STATE -> FOLLOWING (1:1 isomorphic Leader->Follower)")
    else:
        print("[dual-g1] STATE -> STANDBY/HOLD (say '开始跟随' / '开始采集' or press [SPACE] / [S])")
        if voice_ok:
            speaker.say("双机就绪，说开始跟随或按空格即可直接操作主臂")

    t_start = time.perf_counter()
    last_print = 0.0
    n_steps = 0
    n_drop = 0
    fault_msg = None
    max_abs_delta_deg = 0.0
    quit_now = False
    already_homed = False
    last_valid = time.monotonic()
    last_seq = -1
    leader_poller = AsyncLeaderPoller(leader_host, leader_port)

    try:
        with _KeyboardPoller() as kb:
            while not quit_now:
                t0 = time.perf_counter()
                if seconds > 0 and (t0 - t_start) >= seconds:
                    break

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
                    elif kl == "t":
                        actions.append("leader_hold" if leader_teach_on else "leader_teach")
                    elif kl == "m":
                        actions.append("micro_off" if micro_mode else "micro_on")
                    elif k == "[":
                        actions.append("micro_down")
                    elif k == "]":
                        actions.append("micro_up")
                    elif kl == "l":
                        actions.append("unlock_left" if lock_left_arm else "lock_left")
                    elif kl == "v":
                        actions.append("zoom_toggle")
                    elif k == "1":
                        actions.append("left_toggle")
                    elif k == "2":
                        actions.append("right_toggle")
                    elif k == "0":
                        actions.append("both_open")

                for act in actions:
                    if act in ("start_record", "resume") and time.monotonic() - last_valid > 0.25:
                        print("\n[dual-g1] 等待主手 G1 Wi-Fi 数据恢复后再开始", flush=True)
                        continue
                    if act == "quit":
                        print("\n[dual-g1] Quit requested.")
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
                                print("[dual-g1] STATE -> FOLLOWING (say '开始采集'/[S] for next episode; '停止跟随'/[SPACE] to hold)")
                            else:
                                print("[dual-g1] STATE -> STANDBY/HOLD (say '开始采集'/[S] for next episode, or '退出程序'/[Q])")
                        else:
                            print("\n[record] Not currently recording.")
                    elif act == "pause":
                        following = False
                        follower_gw.arm_hold()
                        print("\n[dual-g1] STATE -> HOLD (stopped following, Follower locked safely)")
                        speaker.say("已停止跟随")
                    elif act == "resume":
                        if leader_can_move and not leader_teach_on:
                            _ensure_leader_teach(lock_left=lock_left_arm)
                        _reclutch()
                        following = True
                        print("\n[dual-g1] STATE -> FOLLOWING (re-clutched smoothly at current pose)")
                        speaker.say("开始跟随")
                    elif act == "rezero":
                        _reclutch()
                        print("\n[dual-g1] RE-CLUTCHED at current Leader & Follower poses!")
                    elif act == "home":
                        _home_both_robots()
                    elif act == "ready":
                        if recorder is not None:
                            print("\n[dual-g1] Stop recording [S] before moving to chest-ready pose.", flush=True)
                        else:
                            _ready_both_robots()
                    elif act == "prealign":
                        _prealign_follower()
                    elif act == "left_toggle":
                        closed = hand_ctrl.toggle_left()
                        grip_pending_report["left"] = closed
                        grip_settle_at["left"] = time.monotonic() + 0.4
                        print(f"\n[dual-g1] Left hand -> {'CLOSING (FIRM)' if closed else 'OPENING'}")
                    elif act == "right_toggle":
                        closed = hand_ctrl.toggle_right()
                        grip_pending_report["right"] = closed
                        grip_settle_at["right"] = time.monotonic() + 0.4
                        print(f"\n[dual-g1] Right hand -> {'CLOSING (FIRM)' if closed else 'OPENING'}")
                    elif act == "both_open":
                        hand_ctrl.open_both()
                        grip_pending_report["left"] = False
                        grip_pending_report["right"] = False
                        print("\n[dual-g1] BOTH hands -> OPENING")
                    elif act == "left_open":
                        hand_ctrl.set_left(False)
                        grip_pending_report["left"] = False
                        print("\n[dual-g1] Left hand -> OPENING")
                    elif act == "left_close":
                        hand_ctrl.set_left(True)
                        grip_pending_report["left"] = True
                        grip_settle_at["left"] = time.monotonic() + 0.4
                        print("\n[dual-g1] Left hand -> CLOSING (FIRM)")
                    elif act == "right_open":
                        hand_ctrl.set_right(False)
                        grip_pending_report["right"] = False
                        print("\n[dual-g1] Right hand -> OPENING")
                    elif act == "right_close":
                        hand_ctrl.set_right(True)
                        grip_pending_report["right"] = True
                        grip_settle_at["right"] = time.monotonic() + 0.4
                        print("\n[dual-g1] Right hand -> CLOSING (FIRM)")
                    elif act == "leader_teach":
                        if not leader_can_move:
                            print("\n[dual-g1] Leader teach unavailable (read-only or not standing-locked).", flush=True)
                        else:
                            ok_t = _ensure_leader_teach(lock_left=lock_left_arm)
                            speaker.say("主手已进入示教模式" if ok_t else "主手示教切换失败")
                    elif act == "leader_hold":
                        if not leader_can_move:
                            print("\n[dual-g1] Leader hold unavailable (read-only).", flush=True)
                        else:
                            h_res = leader_gw.arm_hold()
                            leader_teach_on = False
                            print(f"\n[dual-g1] Leader HOLD -> {h_res}", flush=True)
                            speaker.say("主手已锁定")
                    elif act == "micro_on":
                        micro_mode = True
                        _reclutch()
                        print(f"\n[dual-g1] MICRO GEAR ON ({micro_scale:.2f}x, re-clutched smoothly!)", flush=True)
                        speaker.say("已进入微调模式")
                    elif act == "micro_off":
                        micro_mode = False
                        _reclutch()
                        print(f"\n[dual-g1] MICRO GEAR OFF ({scale:.2f}x, re-clutched smoothly!)", flush=True)
                        speaker.say("已切回正常模式")
                    elif act == "micro_down":
                        micro_scale = round(max(0.20, micro_scale - 0.05), 2)
                        if micro_mode:
                            _reclutch()
                            print(f"\n[dual-g1] MICRO GEAR -> {micro_scale:.2f}x (active, re-clutched smoothly!)", flush=True)
                        else:
                            print(f"\n[dual-g1] MICRO GEAR preset -> {micro_scale:.2f}x (press [M] to engage)", flush=True)
                    elif act == "micro_up":
                        micro_scale = round(min(0.90, micro_scale + 0.05), 2)
                        if micro_mode:
                            _reclutch()
                            print(f"\n[dual-g1] MICRO GEAR -> {micro_scale:.2f}x (active, re-clutched smoothly!)", flush=True)
                        else:
                            print(f"\n[dual-g1] MICRO GEAR preset -> {micro_scale:.2f}x (press [M] to engage)", flush=True)
                    elif act == "lock_left":
                        lock_left_arm = True
                        if leader_can_move:
                            print("\n[dual-g1] LEFT ARM LOCKED -> parking Leader left arm down & rigidly locking it out of the way!", flush=True)
                            speaker.say("已锁住从手左臂，主手左臂正在收下避让")
                            try:
                                st_lk = leader_gw.state()
                                q_cur_l = np.asarray(st_lk["arm_q"], dtype=float).copy()
                                park_14 = q_cur_l.copy()
                                park_14[0:7] = np.asarray(REST_ARM_14[0:7], dtype=float)
                                leader_gw.arm_move(park_14.tolist(), speed=0.25, timeout_s=15.0)
                                _ensure_leader_teach(lock_left=True)
                            except Exception as exc:
                                print(f"\n[dual-g1] WARNING: failed to park/lock Leader left arm: {exc}", flush=True)
                            _reclutch()
                        else:
                            print("\n[dual-g1] LEFT ARM LOCKED (socket held still while right arm aligns!)", flush=True)
                            speaker.say("已锁住左臂")
                    elif act == "unlock_left":
                        lock_left_arm = False
                        if leader_can_move and leader_teach_on:
                            _ensure_leader_teach(lock_left=False)
                        _reclutch()
                        print("\n[dual-g1] LEFT ARM UNLOCKED (re-clutched smoothly!)", flush=True)
                        speaker.say("已解锁左臂")
                    elif act == "zoom_toggle":
                        if preview_win is not None:
                            preview_win.zoom_2x = not preview_win.zoom_2x
                            print(f"\n[preview] Zoom -> {'2x CENTER' if preview_win.zoom_2x else '1x FULL'}", flush=True)

                if quit_now:
                    break

                # Read latest sample from concurrent background Leader G1 poller
                raw_l, sample_ts, seq = leader_poller.latest()
                if seq != last_seq and raw_l is not None:
                    last_seq = seq
                    q_l = tracker.update(raw_l, following=following)
                    if q_l is None:
                        n_drop += 1
                        if following and (time.monotonic() - last_valid > 0.5):
                            print("\n[dual-g1] WARNING: 主手读数中断或角度跳变 >0.5s -> 已安全停止跟随并锁定从手 (HOLD)", flush=True)
                            if recorder is not None:
                                _stop_recording(do_home=False)
                            following = False
                            follower_gw.arm_hold()
                            speaker.say("主手读数异常，已停止跟随")
                        continue
                    last_valid = sample_ts
                else:
                    if tracker.leader_q is None or (time.monotonic() - last_valid > 0.5):
                        n_drop += 1
                        if following and (time.monotonic() - last_valid > 0.5):
                            print("\n[dual-g1] WARNING: 主手读数中断或角度跳变 >0.5s -> 已安全停止跟随并锁定从手 (HOLD)", flush=True)
                            if recorder is not None:
                                _stop_recording(do_home=False)
                            following = False
                            follower_gw.arm_hold()
                            speaker.say("主手读数异常，已停止跟随")
                        continue
                    q_l = tracker.leader_q.copy()

                if following:
                    active_scale = micro_scale if micro_mode else scale
                    q_cmd, delta = tracker.compute_cmd(
                        scale=active_scale,
                        alpha=alpha,
                        max_step_rad=0.12,
                        lock_left_arm=lock_left_arm,
                    )
                    max_abs_delta_deg = max(max_abs_delta_deg, float(np.degrees(np.max(np.abs(delta)))))
                    hq_cmd = hand_ctrl.step()[0].tolist() if hand_ctrl.active else None
                    resp = follower_gw.servo_step(
                        q_cmd.tolist(),
                        qw_lock.tolist(),
                        hand_12=hq_cmd,
                        max_arm_vel=max_vel,
                        max_waist_vel=0.15,
                        timeout_ms=500,
                    )
                    if not resp.get("ok") or resp.get("servo_fault"):
                        fault_msg = resp.get("servo_fault") or resp.get("error") or str(resp)
                        print(f"\n[dual-g1] SERVO FAULT -> holding pose safely: {fault_msg}")
                        break
                    q_f_meas = np.asarray(resp["arm_q"], dtype=float)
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
                            exo_ticks=[0] * 14,
                            exo_rad=q_l,
                            exo_delta_rad=delta,
                            arm_cmd=q_cmd,
                            arm_q=q_f_meas,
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
                        follower_gw.hand_cmd(hq_cmd)
                    except Exception as e:
                        print(f"\n[dual-g1] WARNING hand_cmd failed: {e}", flush=True)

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
                    if tracker.leader_base is not None and tracker.q_cmd is not None:
                        active_scale_disp = micro_scale if micro_mode else scale
                        delta_d = np.degrees(active_scale_disp * (q_l - tracker.leader_base))
                        err_d = float(np.degrees(np.max(np.abs(q_f_meas - tracker.q_cmd))))
                    else:
                        delta_d = np.zeros(14)
                        err_d = 0.0
                    if cam_grabber is not None:
                        cc = cam_grabber.counts()
                        rgb_n, lw_n, rw_n = cc["front"], cc["left_wrist"], cc["right_wrist"]
                    else:
                        rgb_n, lw_n, rw_n = 0, 0, 0
                    l_st = grip_last_state["left"] if hand_ctrl.left_closed else "OPEN"
                    r_st = grip_last_state["right"] if hand_ctrl.right_closed else "OPEN"
                    t_tag = "TCH" if leader_teach_on else "LCK"
                    s_tag = f"{micro_scale:.2f}x" if micro_mode else f"{scale:.2f}x"
                    la_tag = "L_FIX" if lock_left_arm else "DUAL "
                    if preview_win is not None:
                        preview_win.hud_text = (
                            f"{mode_tag.strip()} | SCALE:{s_tag} | {la_tag.strip()} | "
                            f"M:{t_tag} | GRIP L:{l_st} R:{r_st} | ep#{len(episodes_saved)} ({ep_step})"
                        )
                    print(
                        f"\r[{mode_tag}] ep#{len(episodes_saved)} M:{t_tag} {s_tag} {la_tag} L:{l_st:<5s} R:{r_st:<5s} hz={hz:4.1f} n={n_steps:4d} "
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
        print("\n[dual-g1] Ctrl+C received.")
    finally:
        if recorder is not None:
            _stop_recording(do_home=False)
        if return_home and (not already_homed) and (n_steps > 0 or following):
            _safe_return_home(follower_gw, tz, env_map=env_map)
        elif n_steps > 0 or following or episodes_saved or auto_engage:
            try:
                follower_gw.arm_hold()
            except Exception:
                pass
        if leader_can_move and leader_teach_on:
            try:
                leader_gw.arm_hold()
            except Exception:
                pass
        leader_poller.close()
        if preview_win is not None:
            preview_win.close()
        wrist_pool.close()
        listener.close()
        speaker.close()
        elapsed = max(time.perf_counter() - t_start, 1e-3)
        print(
            f"\n[dual-g1] Summary: steps={n_steps}, hz={n_steps/elapsed:.1f}, drop={n_drop}, "
            f"episodes={len(episodes_saved)}, max_delta={max_abs_delta_deg:.1f} deg, fault={fault_msg}"
        )
    return 1 if fault_msg else 0


def main() -> int:
    cfg = load_leader_config()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("probe", "live"), default="probe")
    p.add_argument("--leader-host", default=cfg.get("leader_host", ""))
    p.add_argument("--leader-port", type=int, default=int(cfg.get("leader_port", 18557)))
    p.add_argument("--host", default="192.168.123.164", help="Follower G1 PC2 IP.")
    p.add_argument("--gateway-port", type=int, default=18556, help="Follower G1 gateway port.")
    p.add_argument("--env-map", default=str(DEFAULT_ENV_MAP))
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--max-vel", type=float, default=0.45)
    p.add_argument("--alpha", type=float, default=0.60)
    p.add_argument("--auto-engage", action="store_true")
    p.add_argument("--no-move-ready", action="store_true")
    p.add_argument("--pause-on-stop", action="store_true")
    p.add_argument("--no-return-home", action="store_true")
    p.add_argument("--leader-readonly", action="store_true", help="Do not move/teach Leader G1 on startup.")
    p.add_argument("--grav-scale", type=float, default=0.98, help="Leader gravity compensation fraction [0..1.05].")
    p.add_argument("--kd-arm", type=float, default=0.25, help="Leader teach shoulder/elbow damping.")
    p.add_argument("--kd-wrist", type=float, default=0.12, help="Leader teach wrist damping.")
    p.add_argument("--micro-scale", type=float, default=0.55, help="Precision micro-gear scale toggled by [M] (live tune with [/]).")
    p.add_argument("--prealign-gap-mm", type=float, default=25.0, help="Target tip-to-face gap (mm) for [P] auto pre-align.")
    p.add_argument("--prealign-rand-mm", type=float, default=0.0, help="Optional domain randomization radius (mm) for [P] auto pre-align.")
    p.add_argument("--prealign-rand-deg", type=float, default=0.0, help="Optional domain randomization angle (deg) for [P] auto pre-align.")
    p.add_argument("--prealign-detector", choices=("geom", "qwen"), default="geom", help="Visual detector backend for [P] auto pre-align.")
    p.add_argument("--prealign-mode", choices=("geom", "qwen", "qwen-fast"), default=None, help="Unified pre-align mode selector (overrides --prealign-detector).")
    p.add_argument("--no-preview", action="store_true", help="Disable live dual-wrist microscope window.")
    p.add_argument("--auto-teach", action="store_true", help="Enter Leader gravity-comp teach mode immediately on startup.")
    p.add_argument("--voice", choices=("auto", "sapi", "vosk", "off"), default="auto")
    p.add_argument("--vosk-model", default=None)
    p.add_argument("--record-dir", default=str(DEFAULT_RUNS))
    p.add_argument("--task", default="usb_insertion")
    p.add_argument("--no-camera", action="store_true")
    p.add_argument("--left-wrist", default="auto")
    p.add_argument("--right-wrist", default="auto")
    p.add_argument("--camera-hz", type=float, default=10.0)
    p.add_argument("--wrist-width", type=int, default=1280)
    p.add_argument("--wrist-height", type=int, default=720)
    p.add_argument("--wrist-fps", type=int, default=30)
    p.add_argument("--one-shot", action="store_true")
    p.add_argument("--no-tts", action="store_true")
    p.add_argument("--seconds", type=float, default=0.0)
    args = p.parse_args()

    if not args.leader_host:
        print(f"ERROR: Missing --leader-host (and no leader_host in {DEFAULT_LEADER_CONFIG}).")
        return 1

    leader_gw = GatewayClient(args.leader_host, args.leader_port, timeout_s=1.5)
    try:
        if args.mode == "probe":
            return cmd_probe(leader_gw, args.seconds)

        env_path = Path(args.env_map)
        env_map = load_env_map(env_path) if env_path.exists() else None
        tz = float(env_map["table_slab"]["z_top"]) if env_map is not None else 0.0
        follower_gw = GatewayClient(args.host, args.gateway_port, timeout_s=2.5)
        try:
            max_vel = float(np.clip(args.max_vel, 0.04, 0.45))
            alpha = float(np.clip(args.alpha, 0.1, 1.0))
            scale = float(np.clip(args.scale, 0.1, 1.5))
            return_home = not args.no_return_home
            keep_following = bool(args.no_return_home and (not args.pause_on_stop))
            return cmd_live(
                leader_gw,
                follower_gw,
                leader_host=args.leader_host,
                leader_port=args.leader_port,
                follower_host=args.host,
                follower_port=args.gateway_port,
                scale=scale,
                max_vel=max_vel,
                alpha=alpha,
                auto_engage=args.auto_engage,
                seconds=args.seconds,
                tz=tz,
                return_home=return_home,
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
                keep_following_on_stop=keep_following,
                leader_readonly=args.leader_readonly,
                grav_scale=float(np.clip(args.grav_scale, 0.0, 1.05)),
                kd_arm=float(np.clip(args.kd_arm, 0.15, 5.0)),
                kd_wrist=float(np.clip(args.kd_wrist, 0.08, 2.5)),
                micro_scale=float(np.clip(args.micro_scale, 0.05, 1.0)),
                enable_preview=(not args.no_preview),
                auto_teach=args.auto_teach,
                prealign_gap_mm=args.prealign_gap_mm,
                prealign_rand_mm=args.prealign_rand_mm,
                prealign_rand_deg=args.prealign_rand_deg,
                prealign_detector=args.prealign_detector,
                prealign_mode=args.prealign_mode,
                env_map=env_map,
            )
        finally:
            follower_gw.close()
    finally:
        leader_gw.close()


if __name__ == "__main__":
    raise SystemExit(main())
