"""Offline unit tests for LAN proxy bypass and review_episodes web reviewer."""

from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

import cv2
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gateway_client import GatewayClient
import review_episodes as re_mod


def _write_dummy_jpg(path: Path, color_bgr):
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    img[:, :] = color_bgr
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    assert ok
    path.write_bytes(buf.tobytes())


def _create_synthetic_episode(runs_dir: Path, name: str = "teleop_ep_20261226_150000") -> Path:
    ep_dir = runs_dir / name
    fdir = ep_dir / "frames"
    fdir.mkdir(parents=True, exist_ok=True)
    _write_dummy_jpg(fdir / "rgb_000000.jpg", (40, 120, 220))
    _write_dummy_jpg(fdir / "left_wrist_000000.jpg", (40, 200, 80))

    (ep_dir / "manifest.json").write_text(
        json.dumps({"format": "g1_exo_teleop_v1", "camera_views": ["front", "left_wrist"]}),
        encoding="utf-8",
    )
    (ep_dir / "summary.json").write_text(
        json.dumps({"steps": 10, "duration_s": 0.45, "avg_hz": 22.22, "outcome": "unlabeled"}),
        encoding="utf-8",
    )
    lines = []
    for i in range(10):
        # First 2 and last 2 steps stationary; middle steps moving
        if i < 2:
            val = 0.0
        elif i < 8:
            val = (i - 1) * 0.02
        else:
            val = 0.12
        q = [val] + [0.0] * 13
        cmd = [val + 0.0174533] + [0.0] * 13  # ~1.0 deg tracking error
        lines.append(json.dumps({
            "step": i,
            "t_ns": i * 50_000_000,
            "t_rel_s": round(i * 0.05, 4),
            "arm_cmd": cmd,
            "arm_q": q,
            "arm_dq": [0.0] * 14,
            "arm_tau": [0.25 if i == 5 else 0.0] + [0.0] * 13,
            "waist_q": [0.0, 0.0, 0.0],
            "hand_q": [0.5] * 12,
            "rgb_frame": "frames/rgb_000000.jpg",
            "left_wrist_frame": "frames/left_wrist_000000.jpg",
            "right_wrist_frame": None,
        }))
    (ep_dir / "events.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ep_dir


class TestReviewAndProxy(unittest.TestCase):
    def test_gateway_client_bypasses_system_proxy(self):
        cli = GatewayClient("192.168.123.164", 18556)
        try:
            self.assertFalse(cli.session.trust_env)
        finally:
            cli.close()

    def test_inspect_episode_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep_dir = _create_synthetic_episode(Path(tmp))
            rep = re_mod.inspect_episode(ep_dir)
            self.assertEqual(rep["steps"], 10)
            self.assertAlmostEqual(rep["duration_s"], 0.45, places=3)
            self.assertGreater(rep["avg_hz"], 20.0)
            self.assertAlmostEqual(rep["max_track_err_deg"], 1.0, places=1)
            self.assertAlmostEqual(rep["max_abs_tau"], 0.25, places=3)
            self.assertEqual(rep["camera_counts"], {"front": 1, "left_wrist": 1, "right_wrist": 0})
            self.assertEqual(rep["active_span_s"], [0.1, 0.35])
            self.assertEqual(rep["outcome"], "unlabeled")

    def test_review_server_endpoints_and_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            ep_dir = _create_synthetic_episode(runs_dir)
            (runs_dir / "secret.txt").write_text("top-secret", encoding="utf-8")

            srv = ThreadingHTTPServer(("127.0.0.1", 0), re_mod.make_handler(runs_dir))
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            sess = requests.Session()
            sess.trust_env = False
            try:
                base = "http://127.0.0.1:%d" % port
                r_home = sess.get(base + "/", timeout=3.0)
                self.assertEqual(r_home.status_code, 200)
                self.assertIn("text/html", r_home.headers.get("Content-Type", ""))

                r_list = sess.get(base + "/api/episodes", timeout=3.0)
                self.assertEqual(r_list.status_code, 200)
                eps = r_list.json()
                self.assertEqual(len(eps), 1)
                self.assertEqual(eps[0]["name"], ep_dir.name)

                r_ep = sess.get(base + "/api/episode/" + ep_dir.name, timeout=3.0)
                self.assertEqual(r_ep.status_code, 200)
                data = r_ep.json()
                self.assertEqual(data["total_steps"], 10)
                self.assertEqual(len(data["timeline"]["t_rel_s"]), 10)

                r_img = sess.get(base + "/files/" + ep_dir.name + "/frames/rgb_000000.jpg", timeout=3.0)
                self.assertEqual(r_img.status_code, 200)
                self.assertEqual(r_img.headers.get("Content-Type"), "image/jpeg")

                r_trav = sess.get(base + "/files/" + ep_dir.name + "/%2e%2e/secret.txt", timeout=3.0)
                self.assertIn(r_trav.status_code, (403, 404))

                r_post = sess.post(
                    base + "/api/episode/" + ep_dir.name + "/review",
                    json={"outcome": "success", "trim_start_s": 0.1, "trim_end_s": 0.4, "notes": "good"},
                    timeout=3.0,
                )
                self.assertEqual(r_post.status_code, 200)
                self.assertTrue((ep_dir / "review.json").is_file())
                saved = json.loads((ep_dir / "review.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["outcome"], "success")
                self.assertEqual(saved["trim_start_s"], 0.1)
                self.assertEqual(saved["trim_end_s"], 0.4)
                self.assertEqual(saved["notes"], "good")

                eps2 = sess.get(base + "/api/episodes", timeout=3.0).json()
                self.assertEqual(eps2[0]["outcome"], "success")
            finally:
                sess.close()
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
