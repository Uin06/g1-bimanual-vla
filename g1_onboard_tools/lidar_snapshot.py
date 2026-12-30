#!/usr/bin/env python3
"""Read-only Livox MID-360 PointCloud2 snapshot tool for PC2 (ROS 2 Foxy + numpy 1.17.4).

Subscribes to /utlidar/cloud_livox_mid360 with BEST_EFFORT + VOLATILE QoS,
aggregates --frames messages within --timeout seconds, filters finite points
in [min_r, max_r] meters, voxel-downsamples at 0.02 m, and prints a single JSON line.
"""

import argparse
import base64
import json
import sys
import time
import zlib

import numpy as np


def _extract_xyz(msg):
    """Extract (N, 3) float32 XYZ from sensor_msgs/PointCloud2 using field offsets."""
    offsets = {}
    for f in msg.fields:
        if f.name in ("x", "y", "z"):
            offsets[f.name] = (int(f.offset), int(f.datatype))
    if len(offsets) != 3:
        return np.zeros((0, 3), dtype=np.float32)

    step = int(msg.point_step)
    data = bytes(msg.data)
    n_pts = len(data) // step if step > 0 else 0
    if n_pts <= 0:
        return np.zeros((0, 3), dtype=np.float32)

    buf = np.frombuffer(data[: n_pts * step], dtype=np.uint8).reshape((n_pts, step))
    endian = ">" if msg.is_bigendian else "<"
    cols = []
    for axis in ("x", "y", "z"):
        off, dtype_code = offsets[axis]
        # PointField.FLOAT32 == 7
        if dtype_code == 7:
            arr = buf[:, off : off + 4].copy().view(endian + "f4").reshape(-1)
        else:
            arr = buf[:, off : off + 8].copy().view(endian + "f8").reshape(-1).astype(np.float32)
        cols.append(arr)
    return np.stack(cols, axis=1).astype(np.float32)


def _voxel_downsample(pts, voxel_size):
    if pts.shape[0] == 0:
        return pts
    keys = np.floor(pts / float(voxel_size)).astype(np.int32)
    # numpy 1.17 compatible unique row indices
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[idx]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--topic", default="/utlidar/cloud_livox_mid360")
    p.add_argument("--frames", type=int, default=5)
    p.add_argument("--timeout", type=float, default=3.0)
    p.add_argument("--min-r", type=float, default=0.15)
    p.add_argument("--max-r", type=float, default=2.20)
    p.add_argument("--voxel", type=float, default=0.02)
    args = p.parse_args()

    try:
        import rclpy
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import PointCloud2
    except Exception as e:
        print(json.dumps({"ok": False, "error": "ROS2 import failed: %s" % e}))
        return 1

    rclpy.init(args=None)
    node = rclpy.create_node("g1_lidar_snapshot")
    qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
        history=HistoryPolicy.KEEP_LAST,
        depth=5,
    )

    chunks = []
    state = {"frame_id": "", "frames": 0}

    def cb(msg):
        if state["frames"] >= args.frames:
            return
        if not state["frame_id"]:
            state["frame_id"] = str(msg.header.frame_id)
        pts = _extract_xyz(msg)
        if pts.shape[0] > 0:
            finite = np.all(np.isfinite(pts), axis=1)
            pts = pts[finite]
            if pts.shape[0] > 0:
                r = np.linalg.norm(pts, axis=1)
                pts = pts[(r >= args.min_r) & (r <= args.max_r)]
                if pts.shape[0] > 0:
                    chunks.append(pts)
        state["frames"] += 1

    sub = node.create_subscription(PointCloud2, args.topic, cb, qos)
    t0 = time.monotonic()
    try:
        while state["frames"] < args.frames and (time.monotonic() - t0) < args.timeout:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_subscription(sub)
        node.destroy_node()
        rclpy.shutdown()

    if state["frames"] == 0 or len(chunks) == 0:
        print(json.dumps({
            "ok": False,
            "error": "No valid PointCloud2 frames received from %s within %.1fs (frames=%d)"
            % (args.topic, args.timeout, state["frames"]),
        }))
        return 2

    all_pts = np.concatenate(chunks, axis=0).astype(np.float32)
    ds = _voxel_downsample(all_pts, args.voxel).astype(np.float32)
    raw = ds.tobytes()
    b64 = base64.b64encode(zlib.compress(raw, level=1)).decode("ascii")
    print(json.dumps({
        "ok": True,
        "topic": args.topic,
        "frame_id": state["frame_id"],
        "frames": state["frames"],
        "raw_count": int(all_pts.shape[0]),
        "count": int(ds.shape[0]),
        "points_f32_zlib_b64": b64,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
