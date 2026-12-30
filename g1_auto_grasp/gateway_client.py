"""Thin HTTP client for PC2's g1_grasp_gateway.py (port 18556)."""

import base64
from typing import Dict, List, Optional, Tuple
import zlib

import cv2
import numpy as np
import requests

from table_geometry import decode_depth_z16


class GatewayClient:
    def __init__(self, host: str = "192.168.123.164", port: int = 18556, timeout_s: float = 15.0):
        self.base = f"http://{host}:{port}"
        self.timeout_s = timeout_s
        self.session = requests.Session()
        self.session.trust_env = False

    def close(self) -> None:
        self.session.close()

    def health(self) -> dict:
        r = self.session.get(f"{self.base}/health", timeout=self.timeout_s)
        r.raise_for_status()
        return r.json()

    def state(self) -> dict:
        r = self.session.get(f"{self.base}/state", timeout=self.timeout_s)
        r.raise_for_status()
        return r.json()

    def rgbd(self) -> Tuple[np.ndarray, np.ndarray, dict, dict]:
        r = self.session.get(f"{self.base}/rgbd", timeout=self.timeout_s)
        r.raise_for_status()
        meta = r.json()
        jpg = base64.b64decode(meta["rgb_jpeg_b64"])
        rgb = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if rgb is None:
            raise RuntimeError("Failed to decode RGB JPEG from gateway")
        intr = meta["intrinsics"]
        depth_m = decode_depth_z16(
            meta["depth_z16_zlib_b64"],
            int(intr["width"]),
            int(intr["height"]),
            float(meta["depth_scale"]),
        )
        return rgb, depth_m, intr, meta

    def wrist_rgb(self, view: str = "left_wrist", quality: Optional[int] = None) -> Tuple[np.ndarray, dict]:
        params = {"quality": int(quality)} if quality is not None else None
        r = self.session.get(f"{self.base}/wrist/{view}", params=params, timeout=self.timeout_s)
        r.raise_for_status()
        meta = r.json()
        jpg = base64.b64decode(meta["rgb_jpeg_b64"])
        img = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to decode wrist JPEG ({view}) from gateway")
        return img, meta

    def cameras(self, views: Optional[List[str]] = None, quality: int = 85) -> dict:
        params = {"quality": int(quality)}  # type: Dict[str, object]
        if views:
            params["views"] = ",".join(views)
        r = self.session.get(f"{self.base}/cameras", params=params, timeout=self.timeout_s)
        r.raise_for_status()
        return r.json()

    def arm_move(self, target_14: List[float], speed: float = 0.20, timeout_s: float = 20.0) -> dict:
        r = self.session.post(
            f"{self.base}/arm/move",
            json={"target": [float(x) for x in target_14], "speed": float(speed)},
            timeout=timeout_s,
        )
        return r.json() if r.content else {"ok": False, "status": r.status_code}

    def servo_step(
        self,
        arm_14: List[float],
        waist_3: List[float],
        hand_12: Optional[List[float]] = None,
        max_arm_vel: float = 0.30,
        max_waist_vel: float = 0.22,
        timeout_ms: int = 350,
        timeout_s: float = 3.0,
    ) -> dict:
        payload = {
            "arm": [float(x) for x in arm_14],
            "waist": [float(x) for x in waist_3],
            "max_arm_vel": float(max_arm_vel),
            "max_waist_vel": float(max_waist_vel),
            "timeout_ms": int(timeout_ms),
        }
        if hand_12 is not None:
            payload["hand"] = [float(x) for x in hand_12]
        r = self.session.post(f"{self.base}/servo/step", json=payload, timeout=timeout_s)
        return r.json() if r.content else {"ok": False, "status": r.status_code}

    def arm_hold(self) -> dict:
        r = self.session.post(f"{self.base}/arm/hold", json={}, timeout=self.timeout_s)
        return r.json() if r.content else {"ok": False, "status": r.status_code}

    def arm_teach(
        self,
        grav_scale: float = 0.98,
        kd_arm: float = 0.25,
        kd_wrist: float = 0.12,
        lock_left: bool = False,
        lock_right: bool = False,
    ) -> dict:
        r = self.session.post(
            f"{self.base}/arm/teach",
            json={
                "grav_scale": float(grav_scale),
                "kd_arm": float(kd_arm),
                "kd_wrist": float(kd_wrist),
                "lock_left": bool(lock_left),
                "lock_right": bool(lock_right),
            },
            timeout=self.timeout_s,
        )
        return r.json() if r.content else {"ok": False, "status": r.status_code}

    def arm_release(self) -> dict:
        r = self.session.post(f"{self.base}/arm/release", json={}, timeout=self.timeout_s)
        return r.json()

    def waist_move(self, target_3: List[float], speed: float = 0.22, timeout_s: float = 25.0) -> dict:
        r = self.session.post(
            f"{self.base}/waist/move",
            json={"target": [float(x) for x in target_3], "speed": float(speed)},
            timeout=timeout_s,
        )
        return r.json() if r.content else {"ok": False, "status": r.status_code}

    def lidar(self, frames: int = 5, timeout_s: float = 4.0) -> Tuple[np.ndarray, dict]:
        r = self.session.get(
            f"{self.base}/lidar",
            params={"frames": int(frames), "timeout": float(timeout_s)},
            timeout=timeout_s + 12.0,
        )
        meta = r.json() if r.content else {"ok": False, "status": r.status_code}
        if not meta.get("ok"):
            raise RuntimeError(f"Gateway /lidar failed: {meta}")
        raw = zlib.decompress(base64.b64decode(meta["points_f32_zlib_b64"]))
        pts = np.frombuffer(raw, dtype=np.float32).reshape((-1, 3)).astype(np.float64)
        return pts, meta

    def hand_cmd(self, wire_q_12: List[float]) -> dict:
        r = self.session.post(
            f"{self.base}/hand/cmd",
            json={"q": [float(x) for x in wire_q_12]},
            timeout=self.timeout_s,
        )
        return r.json()

    def hand_release_writer(self) -> dict:
        r = self.session.post(f"{self.base}/hand/release_writer", json={}, timeout=self.timeout_s)
        return r.json()

    def stop(self) -> dict:
        r = self.session.post(f"{self.base}/stop", json={}, timeout=self.timeout_s)
        return r.json()
