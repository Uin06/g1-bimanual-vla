#!/usr/bin/env python3
"""Strictly read-only RH56DFQ serial inspection tool (stdlib-only, no pyserial).

Only sends Inspire read-register requests (opcode 0x11) for:
  - ANGLE_ACT (0x060A, 6 x int16)
  - FORCE_ACT (0x062E, 6 x int16)
Contains NO write opcodes or set-register commands.
"""

import argparse
import glob
import os
from pathlib import Path
import signal
import struct
import sys
import time
from typing import List, Optional, Tuple

try:
    import select
    import termios
    _HAS_POSIX_SERIAL = True
except ImportError:
    select = None  # type: ignore
    termios = None  # type: ignore
    _HAS_POSIX_SERIAL = False

REQ_HDR = b"\xEB\x90"
RESP_HDR = b"\x90\xEB"
READ_OPCODE = 0x11
REG_ANGLE_ACT = 0x060A
REG_FORCE_ACT = 0x062E
REG_BYTES = 12
RESP_LEN = 20
RESP_LEN_FIELD = 0x0F

FINGER_NAMES = (
    "pinky",
    "ring",
    "middle",
    "index",
    "thumb_bend",
    "thumb_rotation",
)

_STOP = False


def _on_signal(_signum, _frame):
    global _STOP
    _STOP = True


def checksum_low8(data: bytes) -> int:
    return sum(data) & 0xFF


def build_read_request(hand_id: int, reg_addr: int, reg_bytes: int = REG_BYTES) -> bytes:
    """Build a 9-byte read-register request: [EB 90 id 04 11 addr_lo addr_hi reg_bytes csum]."""
    if not (1 <= hand_id <= 254):
        raise ValueError(f"invalid hand_id: {hand_id}")
    if not (0 <= reg_addr <= 0xFFFF):
        raise ValueError(f"invalid reg_addr: {reg_addr:#x}")
    if not (1 <= reg_bytes <= 0xFF):
        raise ValueError(f"invalid reg_bytes: {reg_bytes}")
    body = bytes([hand_id, 0x04, READ_OPCODE, reg_addr & 0xFF, (reg_addr >> 8) & 0xFF, reg_bytes])
    return REQ_HDR + body + bytes([checksum_low8(body)])


def parse_read_response(
    buf: bytes,
    expected_id: int,
    expected_addr: int,
) -> Optional[Tuple[Tuple[int, ...], int]]:
    """Scan buf for a valid 20-byte read response.

    Returns ((v0..v5), consumed_bytes) or None if no valid frame is present.
    """
    n = len(buf)
    if n < RESP_LEN:
        return None
    addr_lo = expected_addr & 0xFF
    addr_hi = (expected_addr >> 8) & 0xFF
    idx = 0
    while idx + RESP_LEN <= n:
        pos = buf.find(RESP_HDR, idx)
        if pos < 0 or pos + RESP_LEN > n:
            return None
        frame = buf[pos : pos + RESP_LEN]
        if (
            frame[2] == expected_id
            and frame[3] == RESP_LEN_FIELD
            and frame[4] == READ_OPCODE
            and frame[5] == addr_lo
            and frame[6] == addr_hi
            and frame[19] == checksum_low8(frame[2:19])
        ):
            vals = struct.unpack_from("<6h", frame, 7)
            return vals, pos + RESP_LEN
        idx = pos + 1
    return None


def read_ftdi_latency_timer(port: str) -> Optional[int]:
    real = os.path.realpath(port)
    base = os.path.basename(real)
    sys_path = Path("/sys/bus/usb-serial/devices") / base / "latency_timer"
    try:
        return int(sys_path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def find_by_path_symlink(port: str) -> Optional[str]:
    target = os.path.realpath(port)
    for link in sorted(glob.glob("/dev/serial/by-path/*")):
        if os.path.realpath(link) == target:
            return link
    return None


class ReadOnlySerial:
    def __init__(self, port: str, baud: int = 115200):
        if not _HAS_POSIX_SERIAL:
            raise RuntimeError("POSIX termios/select is required (run this on Linux).")
        self.port = port
        self.fd = -1
        baud_map = {
            9600: termios.B9600,
            19200: termios.B19200,
            38400: termios.B38400,
            57600: termios.B57600,
            115200: termios.B115200,
            230400: termios.B230400,
        }
        if baud not in baud_map:
            raise ValueError(f"unsupported baud: {baud}")
        speed = baud_map[baud]

        flags = os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK
        self.fd = os.open(port, flags)
        try:
            attrs = termios.tcgetattr(self.fd)
            # Raw 8N1, no flow control
            attrs[0] &= ~(
                termios.IGNBRK
                | termios.BRKINT
                | termios.PARMRK
                | termios.ISTRIP
                | termios.INLCR
                | termios.IGNCR
                | termios.ICRNL
                | termios.IXON
                | termios.IXOFF
                | termios.IXANY
            )
            attrs[1] &= ~termios.OPOST
            attrs[2] &= ~(termios.CSIZE | termios.PARENB | termios.CSTOPB)
            attrs[2] |= termios.CS8 | termios.CREAD | termios.CLOCAL
            if hasattr(termios, "CRTSCTS"):
                attrs[2] &= ~termios.CRTSCTS
            attrs[3] &= ~(
                termios.ECHO
                | termios.ECHONL
                | termios.ICANON
                | termios.ISIG
                | termios.IEXTEN
            )
            attrs[4] = speed
            attrs[5] = speed
            attrs[6][termios.VMIN] = 0
            attrs[6][termios.VTIME] = 0
            termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
            termios.tcflush(self.fd, termios.TCIOFLUSH)
        except Exception:
            self.close()
            raise

    def close(self):
        if self.fd >= 0:
            try:
                os.close(self.fd)
            finally:
                self.fd = -1

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def read_register_6x16(
        self,
        hand_id: int,
        reg_addr: int,
        timeout_ms: int = 60,
    ) -> Tuple[Optional[Tuple[int, ...]], float]:
        req = build_read_request(hand_id, reg_addr, REG_BYTES)
        t0 = time.monotonic()
        deadline = t0 + timeout_ms / 1000.0
        termios.tcflush(self.fd, termios.TCIFLUSH)

        sent = 0
        while sent < len(req):
            try:
                n = os.write(self.fd, req[sent:])
                sent += n
            except BlockingIOError:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None, (time.monotonic() - t0) * 1000.0
                select.select([], [self.fd], [], rem)

        buf = bytearray()
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return None, (time.monotonic() - t0) * 1000.0
            rlist, _, _ = select.select([self.fd], [], [], rem)
            if not rlist:
                return None, (time.monotonic() - t0) * 1000.0
            try:
                chunk = os.read(self.fd, 128)
            except BlockingIOError:
                continue
            if not chunk:
                continue
            buf.extend(chunk)
            parsed = parse_read_response(bytes(buf), hand_id, reg_addr)
            if parsed is not None:
                vals, _ = parsed
                return vals, (time.monotonic() - t0) * 1000.0
            if len(buf) > 128:
                del buf[: -(RESP_LEN - 1)]


def cmd_ports(_args) -> int:
    print("=== /dev/ttyUSB* ===")
    usb_ports = sorted(glob.glob("/dev/ttyUSB*"))
    if not usb_ports:
        print("  (none)")
    for p in usb_ports:
        rw = f"r={os.access(p, os.R_OK)} w={os.access(p, os.W_OK)}"
        lat = read_ftdi_latency_timer(p)
        lat_s = f"{lat} ms" if lat is not None else "n/a"
        by_path = find_by_path_symlink(p) or "(no by-path link)"
        print(f"  {p}  [{rw}]  latency_timer={lat_s}  by-path={by_path}")

    for label, pattern in (
        ("=== /dev/serial/by-id/* ===", "/dev/serial/by-id/*"),
        ("=== /dev/serial/by-path/* ===", "/dev/serial/by-path/*"),
    ):
        print(label)
        links = sorted(glob.glob(pattern))
        if not links:
            print("  (none)")
        for ln in links:
            print(f"  {ln} -> {os.path.realpath(ln)}")
    return 0


def cmd_bench(args) -> int:
    if not _HAS_POSIX_SERIAL:
        print("ERROR: bench must run on Linux.", file=sys.stderr)
        return 1
    for port in args.ports:
        lat = read_ftdi_latency_timer(port)
        real = os.path.realpath(port)
        base = os.path.basename(real)
        print(f"\n=== Benchmark {port} (-> {real}) | id={args.id} | latency_timer={lat} ms ===")
        if lat is not None and lat > 1:
            print(f"  TIP: reduce FTDI latency timer with:")
            print(f"       echo 1 | sudo tee /sys/bus/usb-serial/devices/{base}/latency_timer")
        rtts: List[float] = []
        last_ang = None
        last_frc = None
        ok_frc = 0
        with ReadOnlySerial(port, 115200) as ser:
            for _ in range(args.count):
                if _STOP:
                    break
                ang, rtt = ser.read_register_6x16(args.id, REG_ANGLE_ACT, args.timeout_ms)
                if ang is not None:
                    rtts.append(rtt)
                    last_ang = ang
                if args.with_force:
                    frc, _ = ser.read_register_6x16(args.id, REG_FORCE_ACT, args.timeout_ms)
                    if frc is not None:
                        ok_frc += 1
                        last_frc = frc
        total = args.count
        ok = len(rtts)
        if not rtts:
            print(f"  ANG: 0/{total} (no response)")
            continue
        rtts_sorted = sorted(rtts)
        avg = sum(rtts) / ok
        p99 = rtts_sorted[min(ok - 1, int(0.99 * ok))]
        hz = 1000.0 / avg if avg > 0 else 0.0
        print(
            f"  ANG: {ok}/{total} | min={rtts_sorted[0]:.2f} ms  avg={avg:.2f} ms "
            f"({hz:.1f} Hz)  p99={p99:.2f} ms  max={rtts_sorted[-1]:.2f} ms"
        )
        print(f"  last ANG={last_ang}")
        if args.with_force:
            print(f"  FRC: {ok_frc}/{total} | last FRC={last_frc}")
    return 0


def cmd_identify(args) -> int:
    if not _HAS_POSIX_SERIAL:
        print("ERROR: identify must run on Linux.", file=sys.stderr)
        return 1
    ports = [args.port_a, args.port_b]
    readers: List[ReadOnlySerial] = []
    baselines = []
    try:
        for port in ports:
            real = os.path.realpath(port)
            lat = read_ftdi_latency_timer(port)
            by_path = find_by_path_symlink(port)
            print(f"[open] {port} -> {real} | latency_timer={lat} ms | by-path={by_path}")
            r = ReadOnlySerial(port, 115200)
            readers.append(r)
            ang_samples = []
            frc_samples = []
            for _ in range(5):
                a, _ = r.read_register_6x16(args.id, REG_ANGLE_ACT, args.timeout_ms)
                f, _ = r.read_register_6x16(args.id, REG_FORCE_ACT, args.timeout_ms)
                if a is not None:
                    ang_samples.append(a)
                if f is not None:
                    frc_samples.append(f)
            if not ang_samples or not frc_samples:
                print(f"ERROR: failed to read baseline from {port}", file=sys.stderr)
                return 2
            base_a = tuple(round(sum(s[i] for s in ang_samples) / len(ang_samples)) for i in range(6))
            base_f = tuple(round(sum(s[i] for s in frc_samples) / len(frc_samples)) for i in range(6))
            baselines.append((base_a, base_f))
            print(f"  baseline ANG={base_a}  FRC={base_f}")

        print(
            "\nBaselines captured. Gently bend/press LEFT and RIGHT index/thumb fingers.\n"
            f"Thresholds: |dANG| >= {args.ang_thresh} or |dFRC| >= {args.frc_thresh}. Ctrl+C to stop.\n"
        )
        while not _STOP:
            for port, r, (base_a, base_f) in zip(ports, readers, baselines):
                a, _ = r.read_register_6x16(args.id, REG_ANGLE_ACT, args.timeout_ms)
                f, _ = r.read_register_6x16(args.id, REG_FORCE_ACT, args.timeout_ms)
                for i in range(6):
                    da = (a[i] - base_a[i]) if a is not None else 0
                    df = (f[i] - base_f[i]) if f is not None else 0
                    if abs(da) >= args.ang_thresh or abs(df) >= args.frc_thresh:
                        a_val = a[i] if a is not None else None
                        f_val = f[i] if f is not None else None
                        print(
                            f"  HIT {port} ch{i+1} ({FINGER_NAMES[i]}) "
                            f"ANG={a_val} (d={da:+d})  FRC={f_val} (d={df:+d})",
                            flush=True,
                        )
            time.sleep(0.05)

        print("\n=== Suggested udev inspection commands ===")
        for port in ports:
            real = os.path.realpath(port)
            print(f"  udevadm info -a -n {real} | grep -E 'KERNELS==|ATTRS\\{{serial\\}}|ATTRS\\{{idVendor\\}}|ATTRS\\{{idProduct\\}}' | head -n 15")
    finally:
        for r in readers:
            r.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_ports = sub.add_parser("ports", help="List ttyUSB/by-id/by-path, permissions, and latency_timer")
    sp_ports.set_defaults(func=cmd_ports)

    sp_id = sub.add_parser("identify", help="Live baseline + delta monitor for left/right hand press ID")
    sp_id.add_argument("--port-a", default="/dev/ttyUSB1")
    sp_id.add_argument("--port-b", default="/dev/ttyUSB2")
    sp_id.add_argument("--id", type=int, default=1)
    sp_id.add_argument("--timeout-ms", type=int, default=60)
    sp_id.add_argument("--ang-thresh", type=int, default=10)
    sp_id.add_argument("--frc-thresh", type=int, default=40)
    sp_id.set_defaults(func=cmd_identify)

    sp_b = sub.add_parser("bench", help="Measure read-only serial RTT/Hz and FTDI latency_timer")
    sp_b.add_argument("--ports", nargs="+", default=["/dev/ttyUSB1", "/dev/ttyUSB2"])
    sp_b.add_argument("--count", type=int, default=100)
    sp_b.add_argument("--id", type=int, default=1)
    sp_b.add_argument("--timeout-ms", type=int, default=60)
    sp_b.add_argument("--with-force", action="store_true")
    sp_b.set_defaults(func=cmd_bench)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    signal.signal(signal.SIGINT, _on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_signal)
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
