#!/usr/bin/env python3
"""Zero-install PC2 HTTP gateway for autonomous USB grasping.

Uses ONLY Python 3 stdlib http.server + PC2's preinstalled pyrealsense2/cv2/numpy.
Talks to local C++ g1_arm_bridge on 127.0.0.1:18555 for DDS state/control.
"""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Dict, Optional, Tuple, Union
from urllib.parse import parse_qs, urlparse
import zlib

_STOP = False


def _on_signal(_signum, _frame):
    global _STOP
    _STOP = True


def query_arm_bridge(port: int, obj: dict, timeout_s: float = 25.0) -> dict:
    payload = (json.dumps(obj) + "\n").encode("utf-8")
    with socket.create_connection(("127.0.0.1", port), timeout=timeout_s) as sock:
        sock.settimeout(timeout_s)
        sock.sendall(payload)
        buf = bytearray()
        while b"\n" not in buf:
            chunk = sock.recv(8192)
            if not chunk:
                break
            buf.extend(chunk)
    line = buf.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
    if not line:
        return {"ok": False, "error": "empty reply from g1_arm_bridge"}
    return json.loads(line)


def read_last_force_csv(path: str):
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    try:
        size = p.stat().st_size
        if size <= 0:
            return None
        with p.open("rb") as f:
            seek_pos = max(0, size - 1024)
            f.seek(seek_pos)
            chunk = f.read().decode("utf-8", errors="ignore")
        lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
        if not lines:
            return None
        # If we seeked into the middle of the file, drop the possibly partial first line
        if seek_pos > 0 and len(lines) >= 2:
            lines = lines[1:]
        last = lines[-1]
        if last.startswith("ts") or last.startswith("time"):
            return None
        cols = last.split(",")
        if len(cols) < 28:
            return None
        return {
            "right": {"ang": [int(x) for x in cols[2:8]], "frc": [int(x) for x in cols[14:20]]},
            "left": {"ang": [int(x) for x in cols[8:14]], "frc": [int(x) for x in cols[20:26]]},
        }
    except Exception:
        return None


def _stop_videohub_just_in_time() -> None:
    """Stop Unitree videohub_pc4 immediately before opening RealSense.

    Unitree master_service auto-respawns videohub_pc4 within ~1-2 s, so we do
    all slow Python imports first and stop it right before pipe.start(cfg).
    """
    sudo_flag = "-A" if os.environ.get("SUDO_ASKPASS") else "-n"
    subprocess.run(
        ["sudo", sudo_flag, "pkill", "-x", "videohub_pc4"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(20):
        res = subprocess.run(
            ["pgrep", "-x", "videohub_pc4"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode != 0:
            break
        time.sleep(0.05)


class RealSenseCamera:
    def __init__(self, width: int = 640, height: int = 480, fps: int = 30, stop_videohub: bool = False):
        import numpy as np
        import pyrealsense2 as rs

        self.np = np
        self.rs = rs
        self.lock = threading.Lock()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)

        if stop_videohub:
            _stop_videohub_just_in_time()

        self.pipe = rs.pipeline()
        profile = self.pipe.start(cfg)
        self.align = rs.align(rs.stream.color)
        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = float(depth_sensor.get_depth_scale())
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intrinsics = {
            "width": int(intr.width),
            "height": int(intr.height),
            "fx": float(intr.fx),
            "fy": float(intr.fy),
            "ppx": float(intr.ppx),
            "ppy": float(intr.ppy),
        }
        # Warm up auto-exposure briefly
        for _ in range(5):
            self.pipe.wait_for_frames(1500)

    def capture(self) -> dict:
        import cv2

        with self.lock:
            frames = self.pipe.wait_for_frames(2000)
            aligned = self.align.process(frames)
            color = aligned.get_color_frame()
            depth = aligned.get_depth_frame()
            if not color or not depth:
                raise RuntimeError("Missing aligned color or depth frame")
            mono_ns = time.monotonic_ns()
            rgb_img = self.np.asanyarray(color.get_data())
            depth_img = self.np.asanyarray(depth.get_data()).astype(self.np.uint16)

        ok, jpg = cv2.imencode(".jpg", rgb_img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        depth_comp = zlib.compress(depth_img.tobytes(), level=1)
        return {
            "ok": True,
            "timestamp_ns": mono_ns,
            "depth_scale": self.depth_scale,
            "intrinsics": self.intrinsics,
            "rgb_jpeg_b64": base64.b64encode(jpg.tobytes()).decode("ascii"),
            "depth_z16_zlib_b64": base64.b64encode(depth_comp).decode("ascii"),
        }

    def capture_rgb_only(self, quality: int = 88) -> dict:
        import cv2

        q = max(30, min(98, int(quality)))
        with self.lock:
            frames = self.pipe.wait_for_frames(2000)
            color = frames.get_color_frame()
            if not color:
                raise RuntimeError("Missing color frame")
            mono_ns = time.monotonic_ns()
            rgb_img = self.np.asanyarray(color.get_data())

        h, w = rgb_img.shape[:2]
        ok, jpg = cv2.imencode(".jpg", rgb_img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return {
            "ok": True,
            "name": "front",
            "timestamp_ns": mono_ns,
            "width": int(w),
            "height": int(h),
            "rgb_jpeg_b64": base64.b64encode(jpg.tobytes()).decode("ascii"),
        }

    def close(self):
        try:
            self.pipe.stop()
        except Exception:
            pass


class UVCWristCamera:
    """Background-drained USB UVC camera reader for hand-back cameras (HM2131 / GW200)."""

    def __init__(
        self,
        name: str,
        device: Union[int, str],
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        jpeg_quality: int = 85,
        exposure: Optional[float] = None,
    ):
        import cv2

        self.cv2 = cv2
        self.name = str(name)
        if isinstance(device, str) and device.isdigit():
            self.device = int(device)  # type: Union[int, str]
        else:
            self.device = device
        self.target_width = int(width)
        self.target_height = int(height)
        self.target_fps = int(fps)
        self.jpeg_quality = max(30, min(98, int(jpeg_quality)))
        self.exposure = exposure

        cap = None
        if sys.platform.startswith("linux") and hasattr(cv2, "CAP_V4L2"):
            cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap.release()
                cap = None
        if cap is None:
            cap = cv2.VideoCapture(self.device)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError("Failed to open UVC wrist camera '%s' (%r)" % (self.name, self.device))
        self.cap = cap

        for prop, val in (
            (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")),
            (cv2.CAP_PROP_FRAME_WIDTH, self.target_width),
            (cv2.CAP_PROP_FRAME_HEIGHT, self.target_height),
            (cv2.CAP_PROP_FPS, self.target_fps),
            (cv2.CAP_PROP_BUFFERSIZE, 1),
        ):
            try:
                self.cap.set(prop, val)
            except Exception:
                pass
        if self.exposure is not None:
            try:
                self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1.0)
                self.cap.set(cv2.CAP_PROP_EXPOSURE, float(self.exposure))
            except Exception:
                pass

        self.actual_width = int(round(float(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)))
        self.actual_height = int(round(float(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)))

        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._latest_frame = None
        self._latest_ts_ns = 0
        self._frame_seq = 0
        self._fps_t0 = time.monotonic()
        self._fps_n = 0
        self._actual_fps = 0.0
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while not self._stop.is_set():
            try:
                ok, frame = self.cap.read()
            except Exception:
                ok, frame = False, None
            if not ok or frame is None:
                self._stop.wait(0.01)
                continue
            now_ns = time.monotonic_ns()
            now_m = time.monotonic()
            h, w = frame.shape[:2]
            with self._lock:
                self._latest_frame = frame
                self._latest_ts_ns = now_ns
                self._frame_seq += 1
                self.actual_width = int(w)
                self.actual_height = int(h)
                self._fps_n += 1
                dt = now_m - self._fps_t0
                if dt >= 1.0:
                    self._actual_fps = self._fps_n / dt
                    self._fps_n = 0
                    self._fps_t0 = now_m
            self._ready.set()

    def status(self) -> dict:
        with self._lock:
            has_frame = self._latest_frame is not None
            ts_ns = self._latest_ts_ns
            seq = self._frame_seq
            w = self.actual_width
            h = self.actual_height
            fps = self._actual_fps
        age_ms = round((time.monotonic_ns() - ts_ns) / 1e6, 1) if has_frame else None
        return {
            "name": self.name,
            "device": str(self.device),
            "width": int(w),
            "height": int(h),
            "target_fps": int(self.target_fps),
            "actual_fps": round(float(fps), 1),
            "frame_seq": int(seq),
            "has_frame": bool(has_frame),
            "age_ms": age_ms,
        }

    def capture_jpeg(self, quality: Optional[int] = None) -> dict:
        if not self._ready.is_set():
            self._ready.wait(timeout=1.0)
        with self._lock:
            if self._latest_frame is None:
                raise RuntimeError("No frame received yet from wrist camera '%s'" % self.name)
            frame = self._latest_frame.copy()
            t_ns = int(self._latest_ts_ns)
            seq = int(self._frame_seq)
            fps = float(self._actual_fps)
        q = self.jpeg_quality if quality is None else max(30, min(98, int(quality)))
        h, w = frame.shape[:2]
        ok, jpg = self.cv2.imencode(".jpg", frame, [int(self.cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            raise RuntimeError("JPEG encode failed for wrist camera '%s'" % self.name)
        return {
            "ok": True,
            "name": self.name,
            "device": str(self.device),
            "timestamp_ns": t_ns,
            "frame_seq": seq,
            "width": int(w),
            "height": int(h),
            "actual_fps": round(fps, 1),
            "rgb_jpeg_b64": base64.b64encode(jpg.tobytes()).decode("ascii"),
        }

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        try:
            self.cap.release()
        except Exception:
            pass


_WRIST_ALIASES = {
    "left": "left_wrist",
    "left_wrist": "left_wrist",
    "right": "right_wrist",
    "right_wrist": "right_wrist",
}


def make_handler(cam, bridge_port: int, force_log: str, wrist_cams: Optional[Dict[str, object]] = None):
    wrist_map = dict(wrist_cams or {})

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass  # keep console clean

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self):
            try:
                parsed = urlparse(self.path)
                path = parsed.path
                if path == "/health":
                    st = query_arm_bridge(bridge_port, {"cmd": "ping"}, timeout_s=3.0)
                    wrist_status = {k: v.status() for k, v in wrist_map.items()}
                    return self._send_json(
                        200,
                        {"ok": True, "camera": cam is not None, "bridge": st, "wrist_cameras": wrist_status},
                    )
                if path == "/state":
                    st = query_arm_bridge(bridge_port, {"cmd": "state"}, timeout_s=3.0)
                    f = read_last_force_csv(force_log)
                    if f:
                        st["hand_ang_raw"] = {"right": f["right"]["ang"], "left": f["left"]["ang"]}
                        st["hand_frc_raw"] = {"right": f["right"]["frc"], "left": f["left"]["frc"]}
                    return self._send_json(200, st)
                if path == "/rgbd":
                    if cam is None:
                        return self._send_json(503, {"ok": False, "error": "camera disabled"})
                    return self._send_json(200, cam.capture())
                if path.startswith("/wrist/"):
                    raw_side = path[len("/wrist/"):].strip().lower()
                    canon = _WRIST_ALIASES.get(raw_side)
                    if canon is None:
                        return self._send_json(404, {"ok": False, "error": "unknown wrist side '%s'" % raw_side})
                    wcam = wrist_map.get(canon)
                    if wcam is None:
                        return self._send_json(503, {"ok": False, "error": "wrist camera '%s' not configured" % canon})
                    qs = parse_qs(parsed.query)
                    q_param = int(qs.get("quality", ["85"])[0]) if "quality" in qs else None
                    return self._send_json(200, wcam.capture_jpeg(quality=q_param))
                if path == "/cameras":
                    qs = parse_qs(parsed.query)
                    q_val = max(30, min(98, int(qs.get("quality", ["85"])[0])))
                    if "views" in qs and qs["views"][0].strip():
                        requested = [tok.strip().lower() for tok in qs["views"][0].split(",") if tok.strip()]
                    else:
                        requested = []
                        if cam is not None:
                            requested.append("front")
                        for wk in ("left_wrist", "right_wrist"):
                            if wk in wrist_map:
                                requested.append(wk)
                    views_out = {}  # type: Dict[str, dict]
                    missing = []
                    errors = {}  # type: Dict[str, str]
                    for v in requested:
                        canon = _WRIST_ALIASES.get(v, v)
                        if canon == "front":
                            if cam is None:
                                missing.append("front")
                                continue
                            try:
                                if hasattr(cam, "capture_rgb_only"):
                                    views_out["front"] = cam.capture_rgb_only(quality=q_val)
                                else:
                                    full = cam.capture()
                                    views_out["front"] = {
                                        "ok": True,
                                        "name": "front",
                                        "timestamp_ns": full.get("timestamp_ns", time.monotonic_ns()),
                                        "rgb_jpeg_b64": full.get("rgb_jpeg_b64"),
                                    }
                            except Exception as exc:
                                errors["front"] = "%s: %s" % (type(exc).__name__, exc)
                                missing.append("front")
                        elif canon in ("left_wrist", "right_wrist"):
                            wcam = wrist_map.get(canon)
                            if wcam is None:
                                missing.append(canon)
                                continue
                            try:
                                views_out[canon] = wcam.capture_jpeg(quality=q_val)
                            except Exception as exc:
                                errors[canon] = "%s: %s" % (type(exc).__name__, exc)
                                missing.append(canon)
                        else:
                            errors[v] = "unknown view"
                            missing.append(v)
                    return self._send_json(
                        200,
                        {
                            "ok": True,
                            "timestamp_ns": time.monotonic_ns(),
                            "views": views_out,
                            "missing": missing,
                            "errors": errors,
                        },
                    )
                if path == "/lidar":
                    qs = parse_qs(parsed.query)
                    frames = max(1, min(20, int(qs.get("frames", ["5"])[0])))
                    timeout = max(0.5, min(10.0, float(qs.get("timeout", ["3.0"])[0])))
                    script = Path(__file__).resolve().parent / "lidar_snapshot.py"
                    cmd = (
                        "source /opt/ros/foxy/setup.bash >/dev/null 2>&1 && "
                        "source ~/cyclonedds_ws/install/setup.bash >/dev/null 2>&1 && "
                        "export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp && "
                        "export CYCLONEDDS_URI=~/cyclonedds_ws/cyclonedds.xml && "
                        "export LD_LIBRARY_PATH=/usr/local/lib:${LD_LIBRARY_PATH:-} && "
                        "python3 %s --frames %d --timeout %.2f" % (script, frames, timeout)
                    )
                    proc = subprocess.run(
                        ["bash", "-lc", cmd],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        timeout=timeout + 8.0,
                        universal_newlines=True,
                    )
                    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
                    if not lines:
                        return self._send_json(500, {
                            "ok": False,
                            "error": "lidar_snapshot produced no JSON (rc=%d): %s" % (proc.returncode, proc.stderr[-300:]),
                        })
                    obj = json.loads(lines[-1])
                    return self._send_json(200 if obj.get("ok") else 500, obj)
                return self._send_json(404, {"ok": False, "error": "not found"})
            except Exception as e:
                return self._send_json(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})

        def do_POST(self):
            try:
                body = self._read_json()
                if self.path == "/servo/step":
                    res = query_arm_bridge(bridge_port, {"cmd": "servo_step", **body}, timeout_s=3.0)
                    f = read_last_force_csv(force_log)
                    if f:
                        res["hand_ang_raw"] = {"right": f["right"]["ang"], "left": f["left"]["ang"]}
                        res["hand_frc_raw"] = {"right": f["right"]["frc"], "left": f["left"]["frc"]}
                    code = 200 if res.get("ok") else 403 if "disabled" in str(res.get("error", "")) else 400
                    return self._send_json(code, res)
                mapping = {
                    "/arm/move": {"cmd": "arm_move", **body},
                    "/arm/hold": {"cmd": "arm_hold"},
                    "/arm/teach": {"cmd": "arm_teach", **body},
                    "/arm/release": {"cmd": "arm_release"},
                    "/waist/move": {"cmd": "waist_move", **body},
                    "/hand/cmd": {"cmd": "hand_cmd", **body},
                    "/hand/release_writer": {"cmd": "hand_release_writer"},
                    "/stop": {"cmd": "stop"},
                }
                if self.path not in mapping:
                    return self._send_json(404, {"ok": False, "error": "not found"})
                res = query_arm_bridge(bridge_port, mapping[self.path], timeout_s=25.0)
                code = 200 if res.get("ok") else 403 if "disabled" in str(res.get("error", "")) else 400
                return self._send_json(code, res)
            except Exception as e:
                return self._send_json(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})

    return Handler


def main() -> int:
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bind", default="0.0.0.0")
    p.add_argument("--port", type=int, default=18556)
    p.add_argument("--bridge-port", type=int, default=18555)
    p.add_argument("--force-log", default="")
    p.add_argument("--no-camera", action="store_true")
    p.add_argument("--stop-videohub", action="store_true", help="Stop Unitree videohub_pc4 just-in-time before pipe.start()")
    p.add_argument("--left-wrist-dev", default="", help="Left hand-back UVC device path or index (e.g. /dev/cam_hand_left)")
    p.add_argument("--right-wrist-dev", default="", help="Right hand-back UVC device path or index (e.g. /dev/cam_hand_right)")
    p.add_argument("--wrist-width", type=int, default=1280)
    p.add_argument("--wrist-height", type=int, default=720)
    p.add_argument("--wrist-fps", type=int, default=30)
    p.add_argument("--wrist-jpeg-quality", type=int, default=85)
    p.add_argument("--wrist-exposure", type=float, default=None)
    p.add_argument("--require-wrist", action="store_true", help="Exit if a requested wrist camera fails to open")
    p.add_argument("--seconds", type=float, default=0.0)
    args = p.parse_args()

    cam = None
    if not args.no_camera:
        try:
            cam = RealSenseCamera(640, 480, 30, stop_videohub=args.stop_videohub)
        except RuntimeError as exc:
            msg = str(exc).lower()
            if any(k in msg for k in ("busy", "vidioc_s_fmt", "already opened")):
                print("[gateway] D435i busy/race (%s) -> exit 75 for fresh-process retry." % exc, flush=True)
                return 75
            raise
        print(f"[gateway] D435i aligned RGB-D ready: {cam.intrinsics} scale={cam.depth_scale}", flush=True)

    wrist_cams = {}  # type: Dict[str, UVCWristCamera]
    for wname, wdev in (("left_wrist", args.left_wrist_dev), ("right_wrist", args.right_wrist_dev)):
        wdev = str(wdev or "").strip()
        if not wdev:
            continue
        try:
            wcam = UVCWristCamera(
                name=wname,
                device=wdev,
                width=args.wrist_width,
                height=args.wrist_height,
                fps=args.wrist_fps,
                jpeg_quality=args.wrist_jpeg_quality,
                exposure=args.wrist_exposure,
            )
            wrist_cams[wname] = wcam
            print("[gateway] Wrist camera ready: %s -> %s (%dx%d target %d fps)" % (
                wname, wdev, wcam.actual_width, wcam.actual_height, args.wrist_fps
            ), flush=True)
        except Exception as exc:
            if args.require_wrist:
                if cam is not None:
                    cam.close()
                for opened in wrist_cams.values():
                    opened.close()
                raise
            print("[gateway] WARNING: failed to open %s (%s): %s" % (wname, wdev, exc), flush=True)

    srv = ThreadingHTTPServer((args.bind, args.port), make_handler(cam, args.bridge_port, args.force_log, wrist_cams=wrist_cams))
    srv.timeout = 0.25
    print(f"[gateway] Listening on http://{args.bind}:{args.port} (bridge 127.0.0.1:{args.bridge_port})", flush=True)
    t0 = time.monotonic()
    try:
        while not _STOP:
            if args.seconds > 0 and (time.monotonic() - t0) >= args.seconds:
                break
            srv.handle_request()
    finally:
        srv.server_close()
        for wcam in wrist_cams.values():
            wcam.close()
        if cam is not None:
            cam.close()
        print("[gateway] Clean exit.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
