#!/usr/bin/env python3
"""D435i -> ZMQ PUB JPEG server compatible with G1_Inspire/vla/netcam.py.

Uses PC2's preinstalled libzmq.so.5 via ctypes (zero pip/apt installs required),
pyrealsense2 for RGB capture, and cv2 for JPEG encoding.

Wire format (matches G1_Inspire/vla/netcam.py GX01):
  struct.pack("<4sQQQ", b"GX01", src_wall_ns, device_mono_ns, seq) + jpeg_bytes
"""

import argparse
import ctypes
import ctypes.util
import signal
import struct
import sys
import time

GX01_HEADER = struct.Struct("<4sQQQ")
ZMQ_PUB = 1
ZMQ_SUB = 2
ZMQ_SUBSCRIBE = 6
ZMQ_LINGER = 17
ZMQ_SNDHWM = 23
ZMQ_RCVTIMEO = 27
ZMQ_MAXMSGSIZE = 22

_STOP = False


def _on_signal(_signum, _frame):
    global _STOP
    _STOP = True


class LibZmq:
    def __init__(self):
        candidates = (
            "/lib/aarch64-linux-gnu/libzmq.so.5",
            "/usr/lib/aarch64-linux-gnu/libzmq.so.5",
            ctypes.util.find_library("zmq") or "",
            "libzmq.so.5",
            "libzmq.so",
        )
        lib = None
        last_err = None
        for c in candidates:
            if not c:
                continue
            try:
                lib = ctypes.CDLL(c)
                self.path = c
                break
            except OSError as e:
                last_err = e
        if lib is None:
            raise RuntimeError(f"Failed to load libzmq: {last_err}")
        self.lib = lib

        lib.zmq_ctx_new.restype = ctypes.c_void_p
        lib.zmq_ctx_new.argtypes = []
        lib.zmq_ctx_term.restype = ctypes.c_int
        lib.zmq_ctx_term.argtypes = [ctypes.c_void_p]

        lib.zmq_socket.restype = ctypes.c_void_p
        lib.zmq_socket.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.zmq_close.restype = ctypes.c_int
        lib.zmq_close.argtypes = [ctypes.c_void_p]

        lib.zmq_setsockopt.restype = ctypes.c_int
        lib.zmq_setsockopt.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]

        lib.zmq_bind.restype = ctypes.c_int
        lib.zmq_bind.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.zmq_connect.restype = ctypes.c_int
        lib.zmq_connect.argtypes = [ctypes.c_void_p, ctypes.c_char_p]

        lib.zmq_send.restype = ctypes.c_int
        lib.zmq_send.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        lib.zmq_recv.restype = ctypes.c_int
        lib.zmq_recv.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]

        lib.zmq_errno.restype = ctypes.c_int
        lib.zmq_errno.argtypes = []
        lib.zmq_strerror.restype = ctypes.c_char_p
        lib.zmq_strerror.argtypes = [ctypes.c_int]

    def err(self) -> str:
        code = self.lib.zmq_errno()
        msg = self.lib.zmq_strerror(code)
        return f"errno={code} ({msg.decode(errors='replace') if msg else ''})"

    def set_int_opt(self, sock, opt: int, val: int):
        v = ctypes.c_int(val)
        if self.lib.zmq_setsockopt(sock, opt, ctypes.byref(v), ctypes.sizeof(v)) != 0:
            raise RuntimeError(f"zmq_setsockopt({opt}) failed: {self.err()}")


def cmd_serve(args) -> int:
    import cv2
    import numpy as np
    import pyrealsense2 as rs

    zmq = LibZmq()
    ctx = zmq.lib.zmq_ctx_new()
    if not ctx:
        raise RuntimeError("zmq_ctx_new failed")
    sock = zmq.lib.zmq_socket(ctx, ZMQ_PUB)
    if not sock:
        zmq.lib.zmq_ctx_term(ctx)
        raise RuntimeError(f"zmq_socket failed: {zmq.err()}")

    pipe = rs.pipeline()
    started = False
    sent = 0
    t_start = time.monotonic()
    try:
        zmq.set_int_opt(sock, ZMQ_LINGER, 0)
        zmq.set_int_opt(sock, ZMQ_SNDHWM, 1)
        endpoint = f"tcp://{args.bind}".encode("utf-8")
        if zmq.lib.zmq_bind(sock, endpoint) != 0:
            raise RuntimeError(f"zmq_bind({args.bind}) failed: {zmq.err()}")

        cfg = rs.config()
        if args.serial:
            cfg.enable_device(args.serial)
        cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
        pipe.start(cfg)
        started = True
        print(
            f"[d435i_zmq] Publishing GX01 JPEG on tcp://{args.bind} "
            f"({args.width}x{args.height} @ {args.fps} fps, quality={args.quality}, lib={zmq.path})",
            flush=True,
        )

        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(args.quality)]
        t_start = time.monotonic()
        last_log = t_start
        while not _STOP:
            if args.seconds > 0 and (time.monotonic() - t_start) >= args.seconds:
                break
            frames = pipe.wait_for_frames(1500)
            color = frames.get_color_frame()
            if not color:
                continue
            mono_ns = time.monotonic_ns()
            wall_ns = time.time_ns()
            img = np.asanyarray(color.get_data())
            ok, buf = cv2.imencode(".jpg", img, encode_params)
            if not ok:
                raise RuntimeError("cv2.imencode('.jpg') failed")
            payload = GX01_HEADER.pack(b"GX01", wall_ns, mono_ns, sent) + buf.tobytes()
            rc = zmq.lib.zmq_send(sock, payload, len(payload), 0)
            if rc < 0:
                raise RuntimeError(f"zmq_send failed: {zmq.err()}")
            sent += 1
            now = time.monotonic()
            if now - last_log >= 2.0:
                hz = sent / (now - t_start) if now > t_start else 0.0
                print(
                    f"[d435i_zmq] seq={sent} last_bytes={len(payload)} avg_hz={hz:.1f}",
                    flush=True,
                )
                last_log = now
    finally:
        if started:
            try:
                pipe.stop()
            except Exception:
                pass
        zmq.lib.zmq_close(sock)
        zmq.lib.zmq_ctx_term(ctx)
        elapsed = time.monotonic() - t_start
        hz = sent / elapsed if elapsed > 0 else 0.0
        print(f"[d435i_zmq] Clean exit. sent={sent} elapsed={elapsed:.2f}s avg_hz={hz:.1f}", flush=True)
    return 0


def cmd_probe(args) -> int:
    """Self-test subscriber (compatible with GX01 header) using libzmq.so.5."""
    zmq = LibZmq()
    ctx = zmq.lib.zmq_ctx_new()
    sock = zmq.lib.zmq_socket(ctx, ZMQ_SUB)
    try:
        zmq.set_int_opt(sock, ZMQ_LINGER, 0)
        zmq.set_int_opt(sock, ZMQ_RCVTIMEO, 1500)
        empty = ctypes.c_char_p(b"")
        zmq.lib.zmq_setsockopt(sock, ZMQ_SUBSCRIBE, empty, 0)
        endpoint = f"tcp://{args.address}".encode("utf-8")
        if zmq.lib.zmq_connect(sock, endpoint) != 0:
            raise RuntimeError(f"zmq_connect({args.address}) failed: {zmq.err()}")
        buf = ctypes.create_string_buffer(2 * 1024 * 1024)
        deadline = time.monotonic() + args.seconds
        got = 0
        t0 = None
        last_info = ""
        while not _STOP and time.monotonic() < deadline:
            n = zmq.lib.zmq_recv(sock, buf, len(buf), 0)
            if n < 0:
                continue
            if t0 is None:
                t0 = time.monotonic()
            data = buf.raw[:n]
            if data[:4] != b"GX01":
                raise RuntimeError(f"unexpected header: {data[:4]!r}")
            _, src_ns, mono_ns, seq = GX01_HEADER.unpack_from(data)
            jpg = data[GX01_HEADER.size :]
            if not (jpg.startswith(b"\xff\xd8") and jpg.endswith(b"\xff\xd9")):
                raise RuntimeError("received invalid JPEG framing")
            got += 1
            last_info = f"seq={seq} jpg_bytes={len(jpg)} src_ns={src_ns} mono_ns={mono_ns}"
        elapsed = (time.monotonic() - t0) if t0 is not None else args.seconds
        hz = (got - 1) / elapsed if got > 1 and elapsed > 0 else 0.0
        print(f"[probe] received={got} hz={hz:.1f} last=({last_info})", flush=True)
        return 0 if got > 0 else 2
    finally:
        zmq.lib.zmq_close(sock)
        zmq.lib.zmq_ctx_term(ctx)


def main() -> int:
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("serve", help="Serve D435i RGB JPEG frames over ZMQ PUB (GX01)")
    sp.add_argument("--bind", default="0.0.0.0:55555")
    sp.add_argument("--width", type=int, default=640)
    sp.add_argument("--height", type=int, default=480)
    sp.add_argument("--fps", type=int, default=30)
    sp.add_argument("--quality", type=int, default=90)
    sp.add_argument("--serial", default="")
    sp.add_argument("--seconds", type=float, default=0.0, help="0 = run until Ctrl+C")
    sp.set_defaults(func=cmd_serve)

    pp = sub.add_parser("probe", help="Verify GX01 JPEG stream via libzmq SUB")
    pp.add_argument("address", nargs="?", default="127.0.0.1:55555")
    pp.add_argument("--seconds", type=float, default=4.0)
    pp.set_defaults(func=cmd_probe)

    args = p.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
