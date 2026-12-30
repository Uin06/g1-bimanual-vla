"""Offline unit tests for multi-view wrist camera support (HM2131 / GW200)."""

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import cv2
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
ONBOARD_DIR = ROOT.parent / "g1_onboard_tools"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import exo_teleop_win as et
from gateway_client import GatewayClient
import wrist_camera as wc


def _make_jpeg_bytes(color_bgr, size=(64, 48)):
    img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    img[:, :] = color_bgr
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    assert ok
    return buf.tobytes()


def _load_gateway_module():
    gw_path = ONBOARD_DIR / "g1_grasp_gateway.py"
    spec = importlib.util.spec_from_file_location("g1_grasp_gateway_testmod", str(gw_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _MockFrontCam:
    def __init__(self):
        self._jpg_b64 = base64.b64encode(_make_jpeg_bytes((20, 120, 220))).decode("ascii")

    def capture(self):
        return {
            "ok": True,
            "timestamp_ns": time.monotonic_ns(),
            "depth_scale": 0.001,
            "intrinsics": {"width": 64, "height": 48, "fx": 60.0, "fy": 60.0, "ppx": 32.0, "ppy": 24.0},
            "rgb_jpeg_b64": self._jpg_b64,
            "depth_z16_zlib_b64": "",
        }

    def capture_rgb_only(self, quality=88):
        return {
            "ok": True,
            "name": "front",
            "timestamp_ns": time.monotonic_ns(),
            "width": 64,
            "height": 48,
            "rgb_jpeg_b64": self._jpg_b64,
        }


class _MockWristCam:
    def __init__(self, name, color_bgr):
        self.name = name
        self._jpg_b64 = base64.b64encode(_make_jpeg_bytes(color_bgr)).decode("ascii")
        self._seq = 0

    def status(self):
        return {
            "name": self.name,
            "device": "/dev/cam_hand_left",
            "width": 64,
            "height": 48,
            "target_fps": 30,
            "actual_fps": 30.0,
            "frame_seq": self._seq,
            "has_frame": True,
            "age_ms": 5.0,
        }

    def capture_jpeg(self, quality=None):
        self._seq += 1
        return {
            "ok": True,
            "name": self.name,
            "device": "/dev/cam_hand_left",
            "timestamp_ns": time.monotonic_ns(),
            "frame_seq": self._seq,
            "width": 64,
            "height": 48,
            "actual_fps": 30.0,
            "rgb_jpeg_b64": self._jpg_b64,
        }


class _FakeLocalReader:
    def __init__(self, name, device, width, height, fps):
        self.name = name
        self.device = device
        self._seq = 0
        self._jpg = _make_jpeg_bytes((200, 80, 40))
        self.closed = False

    def latest_jpeg(self, quality=85, after_seq=0):
        self._seq += 1
        if self._seq <= after_seq:
            return None
        return self._jpg, time.monotonic_ns(), {
            "frame_seq": self._seq,
            "width": 64,
            "height": 48,
            "actual_fps": 30.0,
        }

    def close(self):
        self.closed = True


class _LegacyRgbdHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    jpg_b64 = base64.b64encode(_make_jpeg_bytes((50, 200, 50))).decode("ascii")

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path.startswith("/rgbd"):
            raw = json.dumps({"ok": True, "rgb_jpeg_b64": self.jpg_b64}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        raw = json.dumps({"ok": False, "error": "not found"}).encode("utf-8")
        self.send_response(404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class TestWristCamera(unittest.TestCase):
    def test_parse_wrist_spec(self):
        self.assertIsNone(wc.parse_wrist_spec(None, "left_wrist"))
        self.assertIsNone(wc.parse_wrist_spec("", "left_wrist"))
        self.assertIsNone(wc.parse_wrist_spec("off", "left_wrist"))
        self.assertIsNone(wc.parse_wrist_spec("NONE", "right_wrist"))
        self.assertEqual(
            wc.parse_wrist_spec("gateway", "left_wrist"),
            {"source": "gateway", "remote_view": "left_wrist"},
        )
        self.assertEqual(
            wc.parse_wrist_spec("gateway:left_wrist", "right_wrist"),
            {"source": "gateway", "remote_view": "left_wrist"},
        )
        self.assertEqual(
            wc.parse_wrist_spec("0", "left_wrist"),
            {"source": "local", "device": 0},
        )
        self.assertEqual(
            wc.parse_wrist_spec("local:2", "right_wrist"),
            {"source": "local", "device": 2},
        )
        self.assertEqual(
            wc.parse_wrist_spec("/dev/cam_hand_left", "left_wrist"),
            {"source": "local", "device": "/dev/cam_hand_left"},
        )
        self.assertEqual(
            wc.parse_wrist_spec("local:/dev/video6", "left_wrist"),
            {"source": "local", "device": "/dev/video6"},
        )

    def test_sharpness_metric_distinguishes_blur(self):
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        for y in range(0, 240, 16):
            for x in range(0, 320, 16):
                if ((x // 16) + (y // 16)) % 2 == 0:
                    img[y:y + 16, x:x + 16] = 255
        blurred = cv2.GaussianBlur(img, (21, 21), 5.0)
        s_sharp = wc.compute_sharpness(img)
        s_blur = wc.compute_sharpness(blurred)
        self.assertGreater(s_sharp, s_blur * 10.0)

    def test_gateway_handler_multiview_and_missing_right(self):
        gw_mod = _load_gateway_module()
        handler_cls = gw_mod.make_handler(
            cam=_MockFrontCam(),
            bridge_port=18555,
            force_log="",
            wrist_cams={"left_wrist": _MockWristCam("left_wrist", (0, 255, 0))},
        )
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with mock.patch.object(gw_mod, "query_arm_bridge", return_value={"ok": True, "motion_enabled": False}):
                base = "http://127.0.0.1:%d" % port
                health = requests.get(base + "/health", timeout=3.0).json()
                self.assertTrue(health["ok"])
                self.assertTrue(health["camera"])
                self.assertIn("left_wrist", health["wrist_cameras"])
                self.assertNotIn("right_wrist", health["wrist_cameras"])

                for side in ("left", "left_wrist"):
                    r = requests.get(base + "/wrist/" + side, timeout=3.0)
                    self.assertEqual(r.status_code, 200)
                    payload = r.json()
                    self.assertTrue(payload["ok"])
                    raw = base64.b64decode(payload["rgb_jpeg_b64"])
                    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                    self.assertIsNotNone(img)
                    self.assertEqual(img.shape[:2], (48, 64))

                r_miss = requests.get(base + "/wrist/right", timeout=3.0)
                self.assertEqual(r_miss.status_code, 503)
                self.assertFalse(r_miss.json()["ok"])

                cams = requests.get(base + "/cameras?views=front,left_wrist,right_wrist", timeout=3.0).json()
                self.assertTrue(cams["ok"])
                self.assertIn("front", cams["views"])
                self.assertIn("left_wrist", cams["views"])
                self.assertNotIn("right_wrist", cams["views"])
                self.assertEqual(cams["missing"], ["right_wrist"])

                cli = GatewayClient("127.0.0.1", port)
                try:
                    w_img, w_meta = cli.wrist_rgb("left_wrist")
                    self.assertEqual(w_img.shape[:2], (48, 64))
                    self.assertEqual(w_meta["name"], "left_wrist")
                    c_res = cli.cameras(["front", "left_wrist"])
                    self.assertIn("front", c_res["views"])
                    self.assertIn("left_wrist", c_res["views"])
                finally:
                    cli.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_multiview_grabber_gateway_and_mixed_local(self):
        gw_mod = _load_gateway_module()
        handler_cls = gw_mod.make_handler(
            cam=_MockFrontCam(),
            bridge_port=18555,
            force_log="",
            wrist_cams={"left_wrist": _MockWristCam("left_wrist", (0, 200, 100))},
        )
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                # 1) Gateway front + gateway left_wrist
                g1 = wc.MultiViewAsyncGrabber(
                    Path(tmp) / "gw",
                    host="127.0.0.1",
                    port=port,
                    use_front=True,
                    left_wrist="gateway",
                    hz=20.0,
                )
                time.sleep(0.25)
                c1 = g1.close()
                self.assertEqual(g1.active_views(), ["front", "left_wrist"])
                self.assertGreaterEqual(c1["front"], 1)
                self.assertGreaterEqual(c1["left_wrist"], 1)
                self.assertEqual(c1["right_wrist"], 0)
                self.assertTrue((Path(tmp) / "gw" / "rgb_000000.jpg").is_file())
                self.assertTrue((Path(tmp) / "gw" / "left_wrist_000000.jpg").is_file())

                # 2) Mixed: gateway front + local fake left_wrist
                created = []

                def _factory(**kwargs):
                    r = _FakeLocalReader(**kwargs)
                    created.append(r)
                    return r

                g2 = wc.MultiViewAsyncGrabber(
                    Path(tmp) / "mixed",
                    host="127.0.0.1",
                    port=port,
                    use_front=True,
                    left_wrist="0",
                    hz=20.0,
                    local_reader_factory=_factory,
                )
                time.sleep(0.25)
                c2 = g2.close()
                self.assertEqual(len(created), 1)
                self.assertTrue(created[0].closed)
                self.assertGreaterEqual(c2["front"], 1)
                self.assertGreaterEqual(c2["left_wrist"], 1)
                self.assertTrue((Path(tmp) / "mixed" / "left_wrist_000000.jpg").is_file())
        finally:
            srv.shutdown()
            srv.server_close()

    def test_multiview_grabber_legacy_rgbd_fallback(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _LegacyRgbdHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                g = wc.MultiViewAsyncGrabber(
                    Path(tmp) / "legacy",
                    host="127.0.0.1",
                    port=port,
                    use_front=True,
                    left_wrist="gateway",
                    hz=20.0,
                )
                time.sleep(0.25)
                counts = g.close()
                self.assertTrue(g._use_legacy_rgbd)
                self.assertGreaterEqual(counts["front"], 1)
                self.assertEqual(counts["left_wrist"], 0)
                self.assertTrue((Path(tmp) / "legacy" / "rgb_000000.jpg").is_file())
        finally:
            srv.shutdown()
            srv.server_close()

    def test_episode_recorder_multiview_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = et.EpisodeRecorder(
                Path(tmp),
                {"task_id": "usb_insertion", "camera_views": ["front", "left_wrist"]},
            )
            rec.write_step(
                step=0,
                exo_ticks=[2000] * 14,
                exo_rad=np.zeros(14),
                exo_delta_rad=np.zeros(14),
                arm_cmd=np.zeros(14),
                arm_q=np.zeros(14),
                arm_dq=np.zeros(14),
                arm_tau=np.zeros(14),
                waist_q=np.zeros(3),
                hand_q=np.full(12, 0.5),
                hand_ang_raw=None,
                hand_frc_raw=None,
                rgb_frame="frames/rgb_000000.jpg",
                rgb_t_ns=100,
                left_wrist_frame="frames/left_wrist_000000.jpg",
                left_wrist_t_ns=105,
                right_wrist_frame=None,
                right_wrist_t_ns=None,
            )
            summary = rec.close(camera_counts={"front": 3, "left_wrist": 4, "right_wrist": 0})
            ep_dir = Path(summary["episode_dir"])
            manifest = json.loads((ep_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["camera_views"], ["front", "left_wrist"])
            self.assertEqual(summary["rgb_frames"], 3)
            self.assertEqual(summary["left_wrist_frames"], 4)
            self.assertEqual(summary["right_wrist_frames"], 0)
            self.assertEqual(summary["camera_counts"], {"front": 3, "left_wrist": 4, "right_wrist": 0})
            row = json.loads((ep_dir / "events.jsonl").read_text(encoding="utf-8").strip())
            self.assertEqual(row["left_wrist_frame"], "frames/left_wrist_000000.jpg")
            self.assertEqual(row["left_wrist_t_ns"], 105)
            self.assertIsNone(row["right_wrist_frame"])
            self.assertIsNone(row["right_wrist_t_ns"])

    def test_auto_and_vidpid_resolution_skips_integrated_webcam(self):
        self.assertEqual(
            wc.parse_wrist_spec("auto", "left_wrist"),
            {"source": "auto", "view": "left_wrist", "vid_pid": "1BCF:2281"},
        )
        self.assertEqual(
            wc.parse_wrist_spec("hm2131", "left_wrist"),
            {"source": "vidpid", "vid_pid": "1BCF:2281"},
        )
        self.assertEqual(
            wc.parse_wrist_spec("gw200", "right_wrist"),
            {"source": "vidpid", "vid_pid": "05A3:9230"},
        )
        self.assertEqual(
            wc.parse_wrist_spec("vidpid:1bcf:2281", "left_wrist"),
            {"source": "vidpid", "vid_pid": "1BCF:2281"},
        )
        self.assertEqual(
            wc.parse_wrist_spec("name:HD USB", "right_wrist"),
            {"source": "name", "pattern": "HD USB"},
        )
        mock_msmf = [
            {"index": 0, "name": "Integrated Camera", "vid_pid": "174F:246A"},
            {"index": 1, "name": "USB 2.0 Camera", "vid_pid": "1BCF:2281"},
            {"index": 2, "name": "HD USB Camera", "vid_pid": "05A3:9230"},
        ]
        self.assertEqual(
            wc.resolve_local_spec(wc.parse_wrist_spec("auto", "left_wrist"), msmf_list=mock_msmf, platform_str="win32"),
            1,
        )
        self.assertEqual(
            wc.resolve_local_spec(wc.parse_wrist_spec("auto", "right_wrist"), msmf_list=mock_msmf, platform_str="win32"),
            2,
        )
        self.assertEqual(
            wc.resolve_local_spec(wc.parse_wrist_spec("name:HD USB", "right_wrist"), msmf_list=mock_msmf, platform_str="win32"),
            2,
        )
        # Missing camera returns None (never falls back to Integrated Camera index 0)
        self.assertIsNone(
            wc.resolve_local_spec(wc.parse_wrist_spec("vidpid:DEAD:BEEF", "right_wrist"), msmf_list=mock_msmf, platform_str="win32")
        )
        self.assertIsNone(
            wc.resolve_local_spec(wc.parse_wrist_spec("auto", "right_wrist"), msmf_list=mock_msmf[:1], platform_str="win32")
        )

    def test_persistent_wrist_pool_borrowed_readers_survive_episodes(self):
        created = []

        def _factory(**kwargs):
            r = _FakeLocalReader(**kwargs)
            created.append(r)
            return r

        mock_msmf = [
            {"index": 0, "name": "Integrated Camera", "vid_pid": "174F:246A"},
            {"index": 1, "name": "USB 2.0 Camera", "vid_pid": "1BCF:2281"},
        ]
        pool = wc.PersistentWristPool(
            left_wrist="auto",
            right_wrist="auto",
            width=64,
            height=48,
            fps=30,
            local_reader_factory=_factory,
            msmf_list=mock_msmf,
        )
        self.assertEqual(len(created), 1)
        self.assertIn("left_wrist", pool.readers)
        self.assertNotIn("right_wrist", pool.readers)
        with tempfile.TemporaryDirectory() as tmp:
            for ep in ("ep1", "ep2"):
                g = wc.MultiViewAsyncGrabber(
                    Path(tmp) / ep,
                    use_front=False,
                    left_wrist="auto",
                    right_wrist="auto",
                    hz=30.0,
                    shared_readers=pool.readers,
                    shared_resolved=pool.resolved_devices,
                )
                time.sleep(0.15)
                cnt = g.close()
                self.assertGreaterEqual(cnt["left_wrist"], 1)
                self.assertEqual(cnt["right_wrist"], 0)
                self.assertFalse(created[0].closed)
        self.assertEqual(len(created), 1)
        pool.close()
        self.assertTrue(created[0].closed)


if __name__ == "__main__":
    unittest.main()
