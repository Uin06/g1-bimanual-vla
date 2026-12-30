import pathlib
import struct
import subprocess
import sys
import unittest

TOOLS_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS_DIR))

import hands_readonly_check as hrc  # noqa: E402


def make_fake_response(hand_id: int, addr: int, vals) -> bytes:
    payload = struct.pack("<BBBH6h", hand_id, 0x0F, 0x11, addr, *vals)
    csum = hrc.checksum_low8(payload)
    return hrc.RESP_HDR + payload + bytes([csum])


class TestHandsReadonlyProtocol(unittest.TestCase):
    def test_build_request_frames(self):
        self.assertEqual(
            hrc.build_read_request(1, hrc.REG_ANGLE_ACT),
            bytes.fromhex("EB 90 01 04 11 0A 06 0C 32"),
        )
        self.assertEqual(
            hrc.build_read_request(1, hrc.REG_FORCE_ACT),
            bytes.fromhex("EB 90 01 04 11 2E 06 0C 56"),
        )

    def test_parse_real_readings(self):
        usb1_frc = (-4, 18, -3, 843, 925, 1563)
        usb2_frc = (-20, 68, 26, 533, 596, 1023)
        usb1_ang = (3, 0, 0, 146, 368, 230)

        for addr, vals in (
            (hrc.REG_FORCE_ACT, usb1_frc),
            (hrc.REG_FORCE_ACT, usb2_frc),
            (hrc.REG_ANGLE_ACT, usb1_ang),
        ):
            frame = make_fake_response(1, addr, vals)
            res = hrc.parse_read_response(frame, 1, addr)
            self.assertIsNotNone(res)
            parsed_vals, consumed = res
            self.assertEqual(parsed_vals, vals)
            self.assertEqual(consumed, hrc.RESP_LEN)

    def test_resync_and_rejection(self):
        sample = (10, 20, 30, 40, 50, 60)
        valid = make_fake_response(1, hrc.REG_ANGLE_ACT, sample)

        noisy = b"\xFF\x00\x90\x90\xEB\x09" + valid
        res = hrc.parse_read_response(noisy, 1, hrc.REG_ANGLE_ACT)
        self.assertIsNotNone(res)
        self.assertEqual(res[0], sample)
        self.assertEqual(res[1], 6 + hrc.RESP_LEN)

        # Bad checksum
        bad = bytearray(valid)
        bad[-1] ^= 0x01
        self.assertIsNone(hrc.parse_read_response(bytes(bad), 1, hrc.REG_ANGLE_ACT))

        # Wrong ID / addr / short buffer
        self.assertIsNone(hrc.parse_read_response(valid, 2, hrc.REG_ANGLE_ACT))
        self.assertIsNone(hrc.parse_read_response(valid, 1, hrc.REG_FORCE_ACT))
        self.assertIsNone(hrc.parse_read_response(valid[:-1], 1, hrc.REG_ANGLE_ACT))

    def test_cli_help_and_subcommands(self):
        script = str(TOOLS_DIR / "hands_readonly_check.py")
        proc = subprocess.run(
            [sys.executable, script, "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("ports", proc.stdout)
        self.assertIn("identify", proc.stdout)
        self.assertIn("bench", proc.stdout)

        for sub in ("ports", "identify", "bench"):
            p = subprocess.run(
                [sys.executable, script, sub, "--help"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(p.returncode, 0)

    def test_no_write_opcodes_present(self):
        src = (TOOLS_DIR / "hands_readonly_check.py").read_text(encoding="utf-8")
        # Ensure no Inspire write register addresses appear in code
        for forbidden in ("0x05CE", "0x05DA", "0x05F2"):
            self.assertNotIn(forbidden, src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
