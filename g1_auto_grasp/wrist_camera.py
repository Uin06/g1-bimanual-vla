#!/usr/bin/env python3
"""Multi-view hand-back / wrist UVC camera support (HM2131 now, GW200 later).

Supports:
  - PC2 onboard USB cameras served by g1_grasp_gateway.py (/cameras, /wrist/<side>)
  - Local workstation USB cameras (Windows / Ubuntu) via OpenCV UVC capture
  - Mixed mode (e.g., front from PC2 gateway + left_wrist from local USB)
  - Automatic fallback to legacy /rgbd when talking to an older PC2 gateway

Benchtop HM2131 / GW200 CLI utilities:
  python wrist_camera.py --probe
  python wrist_camera.py --snapshot 0 --out runs/hm2131_focus --label 12cm --width 1920 --height 1080 --fps 30
  python wrist_camera.py --gateway-check --host 192.168.123.164 --port 18556
"""

import argparse
import base64
import ctypes
import glob
import json
from pathlib import Path
import re
import sys
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple, Union
import uuid

import cv2
import numpy as np
import requests

VIEW_ORDER = ("front", "left_wrist", "right_wrist")
_VIEW_PREFIX = {
    "front": "rgb",
    "left_wrist": "left_wrist",
    "right_wrist": "right_wrist",
}

# Verified USB VID:PID mapping on user's lab cameras (2026-12-29):
#   Integrated Camera = 174F:246A (never auto-select as a wrist camera)
#   HM2131 (left)     = 1BCF:2281 ("USB 2.0 Camera")
#   GW200  (right)    = 05A3:9230 ("HD USB Camera")
KNOWN_WRIST_VIDPID = {
    "hm2131": "1BCF:2281",
    "left_wrist": "1BCF:2281",
    "gw200": "05A3:9230",
    "right_wrist": "05A3:9230",
}

_VIDPID_RE = re.compile(r"vid_([0-9a-f]{4})&pid_([0-9a-f]{4})", re.IGNORECASE)


def _extract_vid_pid(text: str) -> str:
    m = _VIDPID_RE.search(text or "")
    if not m:
        return ""
    return "%s:%s" % (m.group(1).upper(), m.group(2).upper())


def enumerate_windows_msmf_cameras() -> List[Dict[str, object]]:
    """Enumerate Windows Media Foundation capture devices matching OpenCV CAP_MSMF indices.

    Zero extra dependencies (uses ctypes ole32/mfplat/mf). Returns [] on non-Windows or error.
    """
    if not sys.platform.startswith("win"):
        return []
    out = []  # type: List[Dict[str, object]]
    co_init = False
    mf_started = False
    attrs = ctypes.c_void_p()
    pp_devices = ctypes.POINTER(ctypes.c_void_p)()
    count = ctypes.c_uint(0)
    ole32 = None
    mfplat = None

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", ctypes.c_uint32),
            ("Data2", ctypes.c_uint16),
            ("Data3", ctypes.c_uint16),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    def _mk_guid(s: str) -> _GUID:
        u = uuid.UUID(s)
        g = _GUID()
        g.Data1, g.Data2, g.Data3 = u.fields[0], u.fields[1], u.fields[2]
        for idx, b in enumerate(u.bytes[8:]):
            g.Data4[idx] = b
        return g

    def _release(ptr: ctypes.c_void_p) -> None:
        if ptr and ptr.value:
            vt = ctypes.cast(ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            rel_fn = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vt[2])
            rel_fn(ptr)

    try:
        import ctypes.wintypes as wt

        ole32 = ctypes.oledll.ole32
        mfplat = ctypes.oledll.mfplat
        mf = ctypes.oledll.mf
        ole32.CoInitializeEx(None, 0)
        co_init = True
        mfplat.MFStartup(0x00020070, 0)
        mf_started = True

        g_src_type = _mk_guid("c60ac5fe-252a-478f-a0ef-bc8fa5f7cad3")
        g_vidcap = _mk_guid("8ac3587a-4ae7-42d8-99e0-0a6013eef90f")
        g_name = _mk_guid("60d0e559-52f8-4fa2-bbce-acdb34a8ec01")
        g_link = _mk_guid("58f0aad8-22bf-4f8a-bb3d-d2c4978c6e2f")

        if mfplat.MFCreateAttributes(ctypes.byref(attrs), 1) != 0:
            return []
        vt_a = ctypes.cast(ctypes.cast(attrs, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        set_guid = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(_GUID))(vt_a[24])
        set_guid(attrs, ctypes.byref(g_src_type), ctypes.byref(g_vidcap))

        if mf.MFEnumDeviceSources(attrs, ctypes.byref(pp_devices), ctypes.byref(count)) != 0:
            return []

        def _get_str(dev_ptr: ctypes.c_void_p, guid: _GUID) -> str:
            vt_d = ctypes.cast(ctypes.cast(dev_ptr, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            # IMFAttributes::GetAllocatedString is vtable index 13
            get_alloc = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_GUID),
                ctypes.POINTER(ctypes.c_wchar_p), ctypes.POINTER(wt.UINT),
            )(vt_d[13])
            s_ptr = ctypes.c_wchar_p()
            ln = wt.UINT(0)
            hr = get_alloc(dev_ptr, ctypes.byref(guid), ctypes.byref(s_ptr), ctypes.byref(ln))
            if hr == 0 and s_ptr.value:
                val = str(s_ptr.value)
                ole32.CoTaskMemFree(s_ptr)
                return val
            return ""

        for i in range(int(count.value)):
            dev = ctypes.c_void_p(pp_devices[i])
            try:
                name = _get_str(dev, g_name)
                link = _get_str(dev, g_link)
                out.append({
                    "index": i,
                    "name": name,
                    "link": link,
                    "vid_pid": _extract_vid_pid(link),
                })
            finally:
                _release(dev)
        if pp_devices:
            ole32.CoTaskMemFree(pp_devices)
    except Exception:
        return []
    finally:
        try:
            _release(attrs)
        except Exception:
            pass
        if mf_started and mfplat is not None:
            try:
                mfplat.MFShutdown()
            except Exception:
                pass
        if co_init and ole32 is not None:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass
    return out


def parse_wrist_spec(spec: Optional[str], default_view: str) -> Optional[Dict[str, object]]:
    """Parse CLI wrist camera spec into a normalized source dictionary.

    Accepted forms:
      - None, "", "off", "none", "false" -> None
      - "auto"                           -> auto-detect local HM2131/GW200 by VID:PID (or /dev/cam_hand_*)
      - "hm2131", "gw200"                -> {"source": "vidpid", "vid_pid": "..."}
      - "vidpid:XXXX:YYYY"               -> {"source": "vidpid", "vid_pid": "XXXX:YYYY"}
      - "name:<substr>"                  -> {"source": "name", "pattern": "<substr>"}
      - "gateway", "gw", "remote"        -> {"source": "gateway", "remote_view": default_view}
      - "gateway:<view>"                 -> {"source": "gateway", "remote_view": <view>}
      - "local:<dev>"                    -> {"source": "local", "device": int or str}
      - "0", "1", ...                    -> {"source": "local", "device": int}
      - "/dev/cam_hand_left", ...        -> {"source": "local", "device": str}
    """
    if spec is None:
        return None
    s = str(spec).strip()
    if not s or s.lower() in ("off", "none", "false", "0-off"):
        return None
    low = s.lower()
    if low == "auto":
        return {"source": "auto", "view": default_view, "vid_pid": KNOWN_WRIST_VIDPID.get(default_view, "")}
    if low in ("hm2131", "gw200"):
        return {"source": "vidpid", "vid_pid": KNOWN_WRIST_VIDPID[low]}
    if low.startswith("vidpid:"):
        vp = s.split(":", 1)[1].strip().upper()
        if not vp:
            return None
        return {"source": "vidpid", "vid_pid": vp}
    if low.startswith("name:"):
        pat = s.split(":", 1)[1].strip()
        if not pat:
            return None
        return {"source": "name", "pattern": pat}
    if low in ("gateway", "gw", "remote"):
        return {"source": "gateway", "remote_view": default_view}
    if low.startswith("gateway:"):
        rv = s.split(":", 1)[1].strip().lower() or default_view
        return {"source": "gateway", "remote_view": rv}
    if low.startswith("local:"):
        raw = s.split(":", 1)[1].strip()
        if not raw:
            return None
        dev = int(raw) if raw.isdigit() else raw  # type: Union[int, str]
        return {"source": "local", "device": dev}
    if s.isdigit():
        return {"source": "local", "device": int(s)}
    return {"source": "local", "device": s}


def resolve_local_spec(
    spec: Dict[str, object],
    msmf_list: Optional[List[Dict[str, object]]] = None,
    platform_str: Optional[str] = None,
) -> Optional[Union[int, str]]:
    """Resolve a parsed local/auto/vidpid/name spec into a concrete OpenCV device index or path."""
    src = spec.get("source")
    if src == "local":
        return spec.get("device")  # type: ignore[return-value]
    plat = (platform_str or sys.platform).lower()
    if src in ("auto", "vidpid"):
        want_vp = str(spec.get("vid_pid") or "").upper()
        if plat.startswith("win"):
            devs = enumerate_windows_msmf_cameras() if msmf_list is None else msmf_list
            if want_vp:
                for entry in devs:
                    if str(entry.get("vid_pid") or "").upper() == want_vp:
                        return int(entry["index"])  # type: ignore[arg-type]
            return None
        if src == "auto" and plat.startswith("linux"):
            view = str(spec.get("view") or "")
            candidate = "/dev/cam_hand_left" if view == "left_wrist" else (
                "/dev/cam_hand_right" if view == "right_wrist" else ""
            )
            if candidate and Path(candidate).exists():
                return candidate
        return None
    if src == "name":
        pat = str(spec.get("pattern") or "").lower()
        if plat.startswith("win") and pat:
            devs = enumerate_windows_msmf_cameras() if msmf_list is None else msmf_list
            for entry in devs:
                if pat in str(entry.get("name") or "").lower():
                    return int(entry["index"])  # type: ignore[arg-type]
        return None
    return None


def compute_sharpness(bgr_img: np.ndarray, center_frac: float = 0.5) -> float:
    """Compute Laplacian variance sharpness score on the central crop of an image."""
    if bgr_img is None or bgr_img.size == 0:
        return 0.0
    h, w = bgr_img.shape[:2]
    frac = max(0.1, min(1.0, float(center_frac)))
    cw = max(16, int(round(w * frac)))
    ch = max(16, int(round(h * frac)))
    x0 = max(0, (w - cw) // 2)
    y0 = max(0, (h - ch) // 2)
    crop = bgr_img[y0:y0 + ch, x0:x0 + cw]
    if crop.ndim == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _open_capture(device: Union[int, str]) -> cv2.VideoCapture:
    cap = None
    if sys.platform.startswith("win"):
        # Prefer CAP_MSMF on Windows: verified 29.7-29.9 fps MJPG on HM2131 & GW200
        # (CAP_DSHOW falls back to YUY2 at 4.9-10.0 fps on GW200).
        for backend in ("CAP_MSMF", "CAP_DSHOW"):
            if hasattr(cv2, backend):
                cap = cv2.VideoCapture(device, getattr(cv2, backend))
                if cap.isOpened():
                    break
                cap.release()
                cap = None
    elif sys.platform.startswith("linux") and hasattr(cv2, "CAP_V4L2"):
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = None
    if cap is None:
        cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Failed to open UVC camera %r" % (device,))
    return cap


def _configure_capture(
    cap: cv2.VideoCapture,
    width: int,
    height: int,
    fps: int,
    exposure: Optional[float] = None,
) -> None:
    for prop, val in (
        (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")),
        (cv2.CAP_PROP_FRAME_WIDTH, int(width)),
        (cv2.CAP_PROP_FRAME_HEIGHT, int(height)),
        (cv2.CAP_PROP_FPS, int(fps)),
        (cv2.CAP_PROP_BUFFERSIZE, 1),
    ):
        try:
            cap.set(prop, val)
        except Exception:
            pass
    if exposure is not None:
        try:
            # Windows DSHOW often uses 0.25 for manual; Linux V4L2 uses 1 for manual.
            ae_manual = 0.25 if sys.platform.startswith("win") else 1.0
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, ae_manual)
            cap.set(cv2.CAP_PROP_EXPOSURE, float(exposure))
        except Exception:
            pass


class LocalUVCReader:
    """Cross-platform background-threaded UVC camera reader."""

    def __init__(
        self,
        name: str,
        device: Union[int, str],
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        exposure: Optional[float] = None,
    ):
        self.name = str(name)
        self.device = device
        self.target_width = int(width)
        self.target_height = int(height)
        self.target_fps = int(fps)
        self.cap = _open_capture(device)
        _configure_capture(self.cap, self.target_width, self.target_height, self.target_fps, exposure=exposure)

        self.actual_width = int(round(float(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)))
        self.actual_height = int(round(float(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest_frame = None  # type: Optional[np.ndarray]
        self._latest_ts_ns = 0
        self._frame_seq = 0
        self._fps_t0 = time.monotonic()
        self._fps_n = 0
        self._actual_fps = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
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

    def latest_jpeg(
        self,
        quality: int = 85,
        after_seq: int = 0,
    ) -> Optional[Tuple[bytes, int, dict]]:
        with self._lock:
            if self._latest_frame is None or self._frame_seq <= after_seq:
                return None
            frame = self._latest_frame.copy()
            t_ns = int(self._latest_ts_ns)
            seq = int(self._frame_seq)
            fps = float(self._actual_fps)
        q = max(30, min(98, int(quality)))
        ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            return None
        h, w = frame.shape[:2]
        return jpg.tobytes(), t_ns, {
            "frame_seq": seq,
            "width": int(w),
            "height": int(h),
            "actual_fps": round(fps, 1),
        }

    def status(self) -> dict:
        with self._lock:
            return {
                "name": self.name,
                "device": str(self.device),
                "width": int(self.actual_width),
                "height": int(self.actual_height),
                "target_fps": int(self.target_fps),
                "actual_fps": round(float(self._actual_fps), 1),
                "frame_seq": int(self._frame_seq),
                "has_frame": self._latest_frame is not None,
            }

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        try:
            self.cap.release()
        except Exception:
            pass


class PersistentWristPool:
    """Keeps local UVC wrist cameras open across episodes for zero-stall [S] start/stop."""

    def __init__(
        self,
        *,
        left_wrist: Optional[str] = None,
        right_wrist: Optional[str] = None,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        local_reader_factory: Optional[Callable[..., object]] = None,
        msmf_list: Optional[List[Dict[str, object]]] = None,
    ):
        self.readers = {}  # type: Dict[str, object]
        self.resolved_devices = {}  # type: Dict[str, str]
        self.open_errors = {}  # type: Dict[str, str]

        msmf_cache = (
            msmf_list
            if msmf_list is not None
            else (enumerate_windows_msmf_cameras() if sys.platform.startswith("win") else None)
        )
        factory = local_reader_factory or LocalUVCReader

        for view, raw_spec in (("left_wrist", left_wrist), ("right_wrist", right_wrist)):
            spec = parse_wrist_spec(raw_spec, view)
            if spec is None or spec.get("source") == "gateway":
                continue
            dev = resolve_local_spec(spec, msmf_list=msmf_cache)
            if dev is None:
                if spec["source"] == "auto":
                    print("[cam] auto %s: not detected locally (skipped)" % view, flush=True)
                else:
                    msg = "Camera spec %r not found" % (spec,)
                    self.open_errors[view] = msg
                    print("[cam] WARNING: %s -> %s" % (view, msg), flush=True)
                continue
            try:
                reader = factory(
                    name=view,
                    device=dev,
                    width=int(width),
                    height=int(height),
                    fps=int(fps),
                )
                self.readers[view] = reader
                label = str(dev)
                if msmf_cache and isinstance(dev, int):
                    for e in msmf_cache:
                        if int(e.get("index", -1)) == dev:
                            label = "%d (%s %s)" % (dev, e.get("vid_pid") or "", e.get("name") or "")
                            break
                self.resolved_devices[view] = label
            except Exception as exc:
                self.open_errors[view] = "%s: %s" % (type(exc).__name__, exc)
                print("[cam] WARNING: failed to open %s (%r): %s" % (view, dev, exc), flush=True)

    def close(self) -> None:
        for reader in list(self.readers.values()):
            try:
                reader.close()
            except Exception:
                pass
        self.readers.clear()


class MultiViewAsyncGrabber:
    """Asynchronously captures front + optional left_wrist/right_wrist JPEGs to disk."""

    def __init__(
        self,
        frames_dir: Path,
        *,
        host: str = "192.168.123.164",
        port: int = 18556,
        use_front: bool = True,
        left_wrist: Optional[str] = None,
        right_wrist: Optional[str] = None,
        hz: float = 10.0,
        wrist_width: int = 1280,
        wrist_height: int = 720,
        wrist_fps: int = 30,
        jpeg_quality: int = 85,
        local_reader_factory: Optional[Callable[..., object]] = None,
        shared_readers: Optional[Dict[str, object]] = None,
        shared_resolved: Optional[Dict[str, str]] = None,
    ):
        self.frames_dir = Path(frames_dir)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.base_url = "http://%s:%d" % (host, int(port))
        self.use_front = bool(use_front)
        self.interval_s = 1.0 / max(0.5, float(hz))
        self.jpeg_quality = max(30, min(98, int(jpeg_quality)))
        self._use_legacy_rgbd = False

        self._specs = {
            "left_wrist": parse_wrist_spec(left_wrist, "left_wrist"),
            "right_wrist": parse_wrist_spec(right_wrist, "right_wrist"),
        }
        self._gateway_map = {}  # type: Dict[str, str]
        if self.use_front:
            self._gateway_map["front"] = "front"

        self._local_readers = {}  # type: Dict[str, object]
        self._borrowed_views = set()  # type: set
        self._local_last_seq = {}  # type: Dict[str, int]
        self.resolved_devices = {}  # type: Dict[str, str]
        self.open_errors = {}  # type: Dict[str, str]

        shared_map = dict(shared_readers or {})
        shared_labels = dict(shared_resolved or {})
        need_msmf = (
            sys.platform.startswith("win")
            and any(
                (v not in shared_map) and (self._specs[v] is not None) and (self._specs[v]["source"] != "gateway")
                for v in ("left_wrist", "right_wrist")
            )
        )
        msmf_cache = enumerate_windows_msmf_cameras() if need_msmf else None
        factory = local_reader_factory or LocalUVCReader
        for view in ("left_wrist", "right_wrist"):
            spec = self._specs[view]
            if spec is None:
                continue
            if spec["source"] == "gateway":
                self._gateway_map[view] = str(spec["remote_view"])
                self.resolved_devices[view] = "gateway:%s" % spec["remote_view"]
            elif view in shared_map:
                self._local_readers[view] = shared_map[view]
                self._borrowed_views.add(view)
                self._local_last_seq[view] = 0
                self.resolved_devices[view] = shared_labels.get(view, "shared:%s" % view)
            elif shared_readers is not None:
                # Persistent pool already attempted to open all local views; skip absent cameras with zero stall.
                continue
            elif spec["source"] in ("local", "auto", "vidpid", "name"):
                dev = resolve_local_spec(spec, msmf_list=msmf_cache)
                if dev is None:
                    if spec["source"] == "auto":
                        print("[cam] auto %s: not detected locally (skipped)" % view, flush=True)
                    else:
                        msg = "Camera spec %r not found" % (spec,)
                        self.open_errors[view] = msg
                        print("[cam] WARNING: %s -> %s" % (view, msg), flush=True)
                    continue
                try:
                    reader = factory(
                        name=view,
                        device=dev,
                        width=int(wrist_width),
                        height=int(wrist_height),
                        fps=int(wrist_fps),
                    )
                    self._local_readers[view] = reader
                    self._local_last_seq[view] = 0
                    label = str(dev)
                    if msmf_cache and isinstance(dev, int):
                        for e in msmf_cache:
                            if int(e.get("index", -1)) == dev:
                                label = "%d (%s %s)" % (dev, e.get("vid_pid") or "", e.get("name") or "")
                                break
                    self.resolved_devices[view] = label
                except Exception as exc:
                    self.open_errors[view] = "%s: %s" % (type(exc).__name__, exc)
                    print("[cam] WARNING: failed to open %s (%r): %s" % (view, dev, exc), flush=True)

        self._lock = threading.Lock()
        self._latest = {
            "front": (None, None),
            "left_wrist": (None, None),
            "right_wrist": (None, None),
        }  # type: Dict[str, Tuple[Optional[str], Optional[int]]]
        self._counts = {
            "front": 0,
            "left_wrist": 0,
            "right_wrist": 0,
        }  # type: Dict[str, int]
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def active_views(self) -> List[str]:
        out = []  # type: List[str]
        for v in VIEW_ORDER:
            if v in self._gateway_map or v in self._local_readers:
                out.append(v)
        return out

    def latest(self, view: str = "front") -> Tuple[Optional[str], Optional[int]]:
        with self._lock:
            return self._latest.get(view, (None, None))

    def latest_all(self) -> Dict[str, Tuple[Optional[str], Optional[int]]]:
        with self._lock:
            return dict(self._latest)

    def counts(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._counts)

    def _save_jpeg(self, view: str, jpg_bytes: bytes, t_ns: int) -> None:
        prefix = _VIEW_PREFIX.get(view, view)
        with self._lock:
            idx = self._counts.get(view, 0)
            rel = "frames/%s_%06d.jpg" % (prefix, idx)
            out_p = self.frames_dir / ("%s_%06d.jpg" % (prefix, idx))
            out_p.write_bytes(jpg_bytes)
            self._counts[view] = idx + 1
            self._latest[view] = (rel, int(t_ns))

    def _poll_gateway(self, sess: requests.Session) -> None:
        if not self._gateway_map:
            return
        if self._use_legacy_rgbd:
            if "front" not in self._gateway_map:
                return
            r = sess.get(self.base_url + "/rgbd", timeout=3.0)
            if r.status_code == 200:
                meta = r.json()
                b64 = meta.get("rgb_jpeg_b64")
                if b64:
                    self._save_jpeg("front", base64.b64decode(b64), time.monotonic_ns())
            return

        remote_views = []  # type: List[str]
        for rv in self._gateway_map.values():
            if rv not in remote_views:
                remote_views.append(rv)
        r = sess.get(
            self.base_url + "/cameras",
            params={"views": ",".join(remote_views), "quality": str(self.jpeg_quality)},
            timeout=3.0,
        )
        if r.status_code == 404:
            self._use_legacy_rgbd = True
            print("[cam] Gateway lacks /cameras (404); falling back to legacy /rgbd for front view.", flush=True)
            if "front" in self._gateway_map:
                r2 = sess.get(self.base_url + "/rgbd", timeout=3.0)
                if r2.status_code == 200:
                    meta = r2.json()
                    b64 = meta.get("rgb_jpeg_b64")
                    if b64:
                        self._save_jpeg("front", base64.b64decode(b64), time.monotonic_ns())
            return
        if r.status_code != 200:
            return
        payload = r.json()
        views_data = payload.get("views") or {}
        now_ns = time.monotonic_ns()
        for local_view, remote_view in self._gateway_map.items():
            entry = views_data.get(remote_view)
            if not entry:
                continue
            b64 = entry.get("rgb_jpeg_b64")
            if b64:
                self._save_jpeg(local_view, base64.b64decode(b64), now_ns)

    def _poll_local(self) -> None:
        for view, reader in self._local_readers.items():
            try:
                last_seq = self._local_last_seq.get(view, 0)
                res = reader.latest_jpeg(quality=self.jpeg_quality, after_seq=last_seq)
                if res is None:
                    continue
                jpg_bytes, t_ns, meta = res
                self._local_last_seq[view] = int(meta.get("frame_seq", last_seq + 1))
                self._save_jpeg(view, jpg_bytes, int(t_ns))
            except Exception:
                pass

    def _run(self) -> None:
        sess = requests.Session()
        sess.trust_env = False
        try:
            while not self._stop.is_set():
                t0 = time.perf_counter()
                try:
                    self._poll_gateway(sess)
                except Exception:
                    pass
                self._poll_local()
                rem = self.interval_s - (time.perf_counter() - t0)
                if rem > 0:
                    self._stop.wait(timeout=rem)
        finally:
            sess.close()

    def close(self) -> Dict[str, int]:
        self._stop.set()
        self._thread.join(timeout=2.5)
        for view, reader in self._local_readers.items():
            if view in self._borrowed_views:
                continue
            try:
                reader.close()
            except Exception:
                pass
        return self.counts()


def _probe_devices(width: int, height: int, fps: int, max_index: int = 7) -> int:
    msmf_map = {}  # type: Dict[int, Dict[str, object]]
    if sys.platform.startswith("win"):
        msmf_list = enumerate_windows_msmf_cameras()
        for entry in msmf_list:
            msmf_map[int(entry["index"])] = entry
        candidates = list(msmf_map.keys()) if msmf_map else list(range(max_index + 1))  # type: List[Union[int, str]]
    else:
        candidates = list(range(max_index + 1))
        if sys.platform.startswith("linux"):
            candidates.extend(sorted(glob.glob("/dev/cam_hand_*")))
    found = []
    for dev in candidates:
        try:
            cap = _open_capture(dev)
        except Exception:
            continue
        try:
            _configure_capture(cap, width, height, fps)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            t0 = time.perf_counter()
            n = 1
            while (time.perf_counter() - t0) < 1.0:
                ok2, f2 = cap.read()
                if ok2 and f2 is not None:
                    n += 1
                    frame = f2
            dt = max(time.perf_counter() - t0, 1e-3)
            sharp = compute_sharpness(frame)
            ae_val = cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)
            exp_val = cap.get(cv2.CAP_PROP_EXPOSURE)
            wb_val = cap.get(cv2.CAP_PROP_AUTO_WB) if hasattr(cv2, "CAP_PROP_AUTO_WB") else None
            meta = msmf_map.get(dev, {}) if isinstance(dev, int) else {}
            info = {
                "device": str(dev),
                "name": str(meta.get("name") or ""),
                "vid_pid": str(meta.get("vid_pid") or ""),
                "width": int(w),
                "height": int(h),
                "measured_fps": round(n / dt, 1),
                "center_sharpness": round(sharp, 1),
                "auto_exposure": ae_val,
                "exposure": exp_val,
                "auto_wb": wb_val,
            }
            found.append(info)
            extra = (" [%s %s]" % (info["vid_pid"], info["name"])) if (info["vid_pid"] or info["name"]) else ""
            print(
                "[probe] dev=%-18s %dx%d fps=%.1f sharp=%.1f ae=%s exp=%s wb=%s%s"
                % (
                    info["device"],
                    info["width"],
                    info["height"],
                    info["measured_fps"],
                    info["center_sharpness"],
                    info["auto_exposure"],
                    info["exposure"],
                    info["auto_wb"],
                    extra,
                )
            )
        finally:
            cap.release()
    if not found:
        print("[probe] No readable UVC cameras found.")
        return 1
    return 0


def _snapshot_device(
    device_str: str,
    out_dir: Path,
    label: str,
    width: int,
    height: int,
    fps: int,
    exposure: Optional[float],
    warmup: int = 10,
) -> int:
    low = device_str.strip().lower()
    if low == "auto:left":
        spec = parse_wrist_spec("auto", "left_wrist")
    elif low == "auto:right":
        spec = parse_wrist_spec("auto", "right_wrist")
    else:
        spec = parse_wrist_spec(device_str, "left_wrist")
    if spec is None:
        print(json.dumps({"ok": False, "error": "invalid device spec: %r" % (device_str,)}, ensure_ascii=False))
        return 1
    dev = resolve_local_spec(spec)
    if dev is None:
        print(json.dumps({"ok": False, "error": "camera not found for spec: %r" % (device_str,)}, ensure_ascii=False))
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = _open_capture(dev)
    try:
        _configure_capture(cap, width, height, fps, exposure=exposure)
        frame = None
        for _ in range(max(1, int(warmup))):
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
        if frame is None:
            print(json.dumps({"ok": False, "error": "no frame captured"}, ensure_ascii=False))
            return 1
        h, w = frame.shape[:2]
        sharp = compute_sharpness(frame, center_frac=0.5)
        raw_path = out_dir / ("%s_raw.jpg" % label)
        chk_path = out_dir / ("%s_check.jpg" % label)
        cv2.imwrite(str(raw_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        vis = frame.copy()
        cw = int(round(w * 0.5))
        ch = int(round(h * 0.5))
        x0 = (w - cw) // 2
        y0 = (h - ch) // 2
        cv2.rectangle(vis, (x0, y0), (x0 + cw, y0 + ch), (0, 255, 0), 2)
        cv2.drawMarker(vis, (w // 2, h // 2), (0, 255, 255), cv2.MARKER_CROSS, 30, 2)
        txt = "%s | %dx%d | sharpness=%.1f" % (label, w, h, sharp)
        cv2.putText(vis, txt, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
        cv2.putText(vis, txt, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.imwrite(str(chk_path), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        print(json.dumps({
            "ok": True,
            "device": str(dev),
            "label": label,
            "width": int(w),
            "height": int(h),
            "sharpness_score": round(sharp, 2),
            "raw_path": str(raw_path),
            "check_path": str(chk_path),
        }, ensure_ascii=False, indent=2))
        return 0
    finally:
        cap.release()


def _gateway_check(host: str, port: int) -> int:
    base = "http://%s:%d" % (host, int(port))
    sess = requests.Session()
    sess.trust_env = False
    try:
        health = sess.get(base + "/health", timeout=5.0).json()
        cams = sess.get(base + "/cameras", timeout=5.0).json()
    finally:
        sess.close()
    summary = {
        "ok": bool(health.get("ok") and cams.get("ok")),
        "front_camera": health.get("camera"),
        "wrist_cameras": health.get("wrist_cameras", {}),
        "missing": cams.get("missing", []),
        "errors": cams.get("errors", {}),
        "views_received": {
            k: {
                "width": v.get("width"),
                "height": v.get("height"),
                "b64_len": len(v.get("rgb_jpeg_b64") or ""),
            }
            for k, v in (cams.get("views") or {}).items()
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["ok"] else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe", action="store_true", help="Scan local UVC cameras and report resolution/FPS/sharpness.")
    mode.add_argument("--snapshot", default=None, help="Capture focus-check snapshot from local device index or path.")
    mode.add_argument("--gateway-check", action="store_true", help="Verify PC2 gateway /health and /cameras endpoints.")
    p.add_argument("--out", default="runs/wrist_check", help="Output directory for --snapshot.")
    p.add_argument("--label", default="snap", help="Filename label for --snapshot (e.g. 12cm).")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--exposure", type=float, default=None)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--host", default="192.168.123.164")
    p.add_argument("--port", type=int, default=18556)
    args = p.parse_args()

    if args.probe:
        return _probe_devices(args.width, args.height, args.fps)
    if args.snapshot is not None:
        return _snapshot_device(
            args.snapshot,
            Path(args.out),
            args.label,
            args.width,
            args.height,
            args.fps,
            args.exposure,
            warmup=args.warmup,
        )
    return _gateway_check(args.host, args.port)


if __name__ == "__main__":
    raise SystemExit(main())
