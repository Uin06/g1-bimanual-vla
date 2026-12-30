"""Offline unit tests for flipped exoskeleton signs, voice commands, and EpisodeRecorder."""

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import exo_teleop_win as et
from voice_control import normalize_voice_command

# Original signs from G1_Inspire/src/openhomie_xl330/config/calibrated.yaml
ORIG_CALIB_SIGNS = {
    14:  1, 13: -1, 12: -1, 11:  1, 10:  1,  9:  1,  8:  1,
     7: -1,  6: -1,  5: -1,  4: -1,  3:  1,  2: -1,  1:  1,
}


class TestExoSignsAndVoice(unittest.TestCase):
    def test_all_14_signs_inverted(self):
        self.assertEqual(len(et.DEFAULT_JOINTS), 14)
        for j in et.DEFAULT_JOINTS:
            self.assertEqual(j["sign"], -ORIG_CALIB_SIGNS[j["id"]], f"ID {j['id']} not flipped")

        zero_path = ROOT / "exo_zero_win.json"
        cfg = json.loads(zero_path.read_text(encoding="utf-8"))
        self.assertTrue(cfg.get("signs_flipped_20261226"))
        self.assertEqual(len(cfg["joints"]), 14)
        for j in cfg["joints"]:
            self.assertEqual(j["sign"], -ORIG_CALIB_SIGNS[j["id"]], f"zero JSON ID {j['id']} not flipped")

    def test_voice_command_normalization(self):
        cases = {
            "开始采集": "start_record",
            "请开始采集。": "start_record",
            "开始录制": "start_record",
            "开始记录": "start_record",
            "开始收集": "start_record",
            "停止采集": "stop_record",
            "结束采集！": "stop_record",
            "停止录制": "stop_record",
            "停止记录": "stop_record",
            "停止收集": "stop_record",
            "停止跟随": "pause",
            "暂停跟随": "pause",
            "取消跟随": "pause",
            "开始跟随": "resume",
            "继续跟随": "resume",
            "恢复跟随": "resume",
            "回原位": "home",
            "回到原位": "home",
            "双机复位": "home",
            "双臂复位": "home",
            "机械臂复位": "home",
            "预备位置": "ready",
            "起跑位置": "ready",
            "回到预备位": "ready",
            "准备姿势": "ready",
            "左手张开": "left_open",
            "左手闭合": "left_close",
            "右手张开": "right_open",
            "右手闭合": "right_close",
            "主手松弛": "leader_teach",
            "主手示教": "leader_teach",
            "主手锁定": None,
            "微调模式": "micro_on",
            "精细模式": "micro_on",
            "正常模式": "micro_off",
            "锁住左手": "lock_left",
            "左手锁定": "lock_left",
            "固定左臂": "lock_left",
            "解锁左手": "unlock_left",
            "释放左臂": "unlock_left",
            "放大视野": "zoom_toggle",
            "退出程序": "quit",
            # Short ambiguous phrases must be ignored
            "开始": None,
            "停止": None,
            "结束": None,
            "暂停": None,
            "停一下": None,
            "继续": None,
            "恢复": None,
            "复位": None,
            "退出": None,
            "今天天气不错": None,
            "": None,
        }
        for phrase, expected in cases.items():
            self.assertEqual(normalize_voice_command(phrase), expected, f"phrase={phrase!r}")

    def test_episode_recorder_outputs_valid_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = et.EpisodeRecorder(Path(tmp), {"task_id": "usb_insertion", "scale": 1.0})
            for i in range(5):
                rec.write_step(
                    step=i,
                    exo_ticks=[2000] * 14,
                    exo_rad=np.zeros(14),
                    exo_delta_rad=np.full(14, 0.01 * i),
                    arm_cmd=np.full(14, 0.1 * i),
                    arm_q=np.full(14, 0.09 * i),
                    arm_dq=np.zeros(14),
                    arm_tau=np.zeros(14),
                    waist_q=np.zeros(3),
                    hand_q=np.full(12, 0.5),
                    hand_ang_raw=None,
                    hand_frc_raw=None,
                    rgb_frame=f"frames/rgb_{i:06d}.jpg" if i % 2 == 0 else None,
                    rgb_t_ns=i * 1000 if i % 2 == 0 else None,
                )
            summary = rec.close(rgb_count=3)
            ep_dir = Path(summary["episode_dir"])
            self.assertTrue((ep_dir / "events.jsonl").is_file())
            self.assertTrue((ep_dir / "manifest.json").is_file())
            self.assertTrue((ep_dir / "summary.json").is_file())
            lines = (ep_dir / "events.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 5)
            first = json.loads(lines[0])
            self.assertEqual(len(first["arm_q"]), 14)
            self.assertEqual(len(first["exo_delta_rad"]), 14)
            self.assertEqual(summary["steps"], 5)
            self.assertEqual(summary["rgb_frames"], 3)

    def test_angle_unwrapper_single_turn_wraparound(self):
        joints = [{"id": i + 1, "name": f"j{i}", "sign": 1, "zero_tick": 0} for i in range(14)]
        uw = et.AngleUnwrapper(joints, glitch_rad=0.45)
        r0 = uw.convert([4090] + [0] * 13)
        self.assertIsNotNone(r0)
        # Forward cross 4095 -> 0 (+11 ticks)
        r1 = uw.convert([5] + [0] * 13)
        self.assertIsNotNone(r1)
        expected_step = 11.0 * et.TAU / et.TICKS_PER_REV
        self.assertAlmostEqual(float(r1[0] - r0[0]), expected_step, places=6)
        # Backward cross 0 -> 4095 (-11 ticks)
        r2 = uw.convert([4090] + [0] * 13)
        self.assertIsNotNone(r2)
        self.assertAlmostEqual(float(r2[0] - r1[0]), -expected_step, places=6)
        # Genuine huge jump should still be rejected
        r_bad = uw.convert([2000] + [0] * 13)
        self.assertIsNone(r_bad)
        # Re-anchoring via resync() (used while HOLD/STANDBY) should recover cleanly
        r_sync = uw.resync([2000] + [0] * 13)
        self.assertIsNotNone(r_sync)
        r_next = uw.convert([2005] + [0] * 13)
        self.assertIsNotNone(r_next)
        self.assertAlmostEqual(float(r_next[0] - r_sync[0]), 5.0 * et.TAU / et.TICKS_PER_REV, places=6)

    def test_hand_ramp_controller_toggle_and_smooth_step(self):
        init = np.concatenate([et.HAND_OPEN_6, et.HAND_OPEN_6])
        hc = et.HandRampController(init, max_step=0.05)
        self.assertFalse(hc.left_closed)
        self.assertFalse(hc.right_closed)
        self.assertFalse(hc.active)

        self.assertTrue(hc.toggle_left())
        self.assertTrue(hc.is_moving())
        prev = init.copy()
        for _ in range(30):
            cur, moving = hc.step()
            self.assertLessEqual(float(np.max(np.abs(cur - prev))), 0.05 + 1e-6)
            prev = cur
            if not moving:
                break
        self.assertFalse(hc.is_moving())
        np.testing.assert_allclose(hc.cur[6:12], et.HAND_LEFT_CLOSE_6, atol=1e-4)
        np.testing.assert_allclose(hc.cur[0:6], et.HAND_OPEN_6, atol=1e-4)

        self.assertTrue(hc.toggle_right())
        for _ in range(30):
            _, moving = hc.step()
            if not moving:
                break
        np.testing.assert_allclose(hc.cur[0:6], et.HAND_RIGHT_CLOSE_6, atol=1e-4)

        hc.open_both()
        for _ in range(30):
            _, moving = hc.step()
            if not moving:
                break
        np.testing.assert_allclose(hc.cur[0:6], et.HAND_OPEN_6, atol=1e-4)
        np.testing.assert_allclose(hc.cur[6:12], et.HAND_OPEN_6, atol=1e-4)

    def test_chest_ready_waypoints_within_limits_and_high_clearance(self):
        from cc_ahc_grasp import DEFAULT_ENV_MAP
        from collision import EnvCollisionChecker
        from env_map import load_env_map
        from g1_kinematics import forward_kinematics

        waypoints = (
            ("REST_ARM_14", et.REST_ARM_14),
            ("READY_WING_OUT_14", et.READY_WING_OUT_14),
            ("READY_WING_HIGH_14", et.READY_WING_HIGH_14),
            ("READY_OVER_HIGH_14", et.READY_OVER_HIGH_14),
            ("READY_ARM_14", et.READY_ARM_14),
        )
        for lbl, pose in waypoints:
            arr = np.asarray(pose, dtype=float)
            self.assertEqual(arr.shape, (14,), lbl)
            self.assertTrue(np.all(arr >= et.LO), f"{lbl} below LO")
            self.assertTrue(np.all(arr <= et.HI), f"{lbl} above HI")

        env_map = load_env_map(DEFAULT_ENV_MAP)
        chk = EnvCollisionChecker(env_map, safety_margin=0.04)
        for i in range(len(waypoints) - 1):
            n0, q0 = waypoints[i]
            n1, q1 = waypoints[i + 1]
            a0, a1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
            for side, sl in (("left", slice(0, 7)), ("right", slice(7, 14))):
                ok, reason = chk.check_segment(side, a0[sl], a1[sl])
                self.assertTrue(ok, f"{side} {n0}->{n1} collided: {reason}")
            self.assertTrue(chk.check_dual_clearance(a1[:7], a1[7:]), f"dual collision at {n1}")

        # Verify >= 15 cm clearance for a 28 cm held-object tip along OVER_HIGH -> WING_HIGH -> WING_OUT -> REST
        from collision import _point_to_aabb_clearance
        tbox = env_map["table_slab"]["box"]
        retract_wps = (
            ("OVER_HIGH", et.READY_OVER_HIGH_14),
            ("WING_HIGH", et.READY_WING_HIGH_14),
            ("WING_OUT", et.READY_WING_OUT_14),
            ("REST", et.REST_ARM_14),
        )
        for i in range(len(retract_wps) - 1):
            n0, q0 = retract_wps[i]
            n1, q1 = retract_wps[i + 1]
            a0, a1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
            for alpha in np.linspace(0.0, 1.0, 25):
                qa = (1.0 - alpha) * a0 + alpha * a1
                for side, sl in (("left", slice(0, 7)), ("right", slice(7, 14))):
                    t28 = et._extended_tip(side, qa[sl], 0.28)
                    clr = _point_to_aabb_clearance(t28, tbox) - 0.055
                    self.assertGreaterEqual(
                        clr, 0.15,
                        f"{side} held-object 28cm tip too close on {n0}->{n1} (a={alpha:.2f}): clr={clr:.3f}m",
                    )

        pl, Rl, _ = forward_kinematics("left", np.asarray(et.READY_ARM_14[:7], dtype=float))
        pr, Rr, _ = forward_kinematics("right", np.asarray(et.READY_ARM_14[7:], dtype=float))
        tip_l = pl + Rl @ np.array([0.20, 0.0, 0.0])
        tip_r = pr + Rr @ np.array([0.20, 0.0, 0.0])
        self.assertGreater(float(pl[2]), 0.08)
        self.assertGreater(float(pr[2]), 0.08)
        self.assertGreater(float(tip_l[2]), 0.09)
        self.assertGreater(float(tip_r[2]), 0.09)
        self.assertGreater(float(pl[0]), 0.15)
        self.assertGreater(float(pr[0]), 0.15)
        self.assertLessEqual(float(pl[0]), 0.24)
        self.assertLessEqual(float(pr[0]), 0.24)

        # Operator-ergonomic chest-front ready stance (G1): elbows down, huge wrist margin, thumbs up
        from g1_kinematics import ARM_CHAIN, axis_angle_to_rot, make_transform, quat_to_rot, torso_from_d435_optical

        def _elbow_y(side: str, q7: np.ndarray) -> float:
            T = np.eye(4, dtype=float)
            for link, ang in list(zip(ARM_CHAIN[side], q7))[:4]:
                T = T @ make_transform(quat_to_rot(link.quat_wxyz), link.pos)
                T = T @ make_transform(axis_angle_to_rot(link.axis, float(ang)), np.zeros(3))
            return float(T[1, 3])

        q_arr = np.asarray(et.READY_ARM_14, dtype=float)
        # Human elbows-down posture: no flared chicken-wing shoulder roll
        self.assertLessEqual(abs(float(q_arr[1])), math.radians(30.0))
        self.assertLessEqual(abs(float(q_arr[8])), math.radians(30.0))
        min_lim_deg = float(np.degrees(np.min(np.minimum(q_arr - et.LO, et.HI - q_arr))))
        self.assertGreaterEqual(min_lim_deg, 35.0, f"min_lim_deg={min_lim_deg:.1f} too close to joint limit")

        pinch_l = pl + Rl @ np.array([0.15, 0.0, 0.0])
        pinch_r = pr + Rr @ np.array([0.15, 0.0, 0.0])
        wr_gap = abs(float(pl[1] - pr[1]))
        pinch_gap = abs(float(pinch_l[1] - pinch_r[1]))
        tip_gap = abs(float(tip_l[1] - tip_r[1]))
        elbow_gap = abs(_elbow_y("left", q_arr[:7]) - _elbow_y("right", q_arr[7:]))
        self.assertGreater(elbow_gap, wr_gap)
        self.assertGreater(wr_gap, pinch_gap)
        self.assertGreater(pinch_gap, tip_gap)
        self.assertTrue(0.18 <= pinch_gap <= 0.28, f"pinch_gap={pinch_gap:.3f}")
        self.assertTrue(0.10 <= tip_gap <= 0.22, f"tip_gap={tip_gap:.3f}")
        # Thumbs up (+Z), palms facing chest/inward (hand back +X > 0.65, |back_z| < 0.25)
        self.assertGreater(float(Rl[2, 2]), 0.90)
        self.assertGreater(float(Rr[2, 2]), 0.90)
        back_l = Rl[:, 1]
        back_r = -Rr[:, 1]
        self.assertGreater(float(back_l[0]), 0.65)
        self.assertGreater(float(back_r[0]), 0.65)
        self.assertLess(abs(float(back_l[2])), 0.25)
        self.assertLess(abs(float(back_r[2])), 0.25)

        # Verify both pinch centers project well inside head D435i 640x480 frame
        T_ot = np.linalg.inv(torso_from_d435_optical())
        fx, fy, cx, cy = 615.0, 615.0, 320.0, 240.0
        for p_pinch in (pinch_l, pinch_r):
            po = (T_ot @ np.append(p_pinch, 1.0))[:3]
            self.assertGreater(float(po[2]), 0.20)
            u = fx * float(po[0]) / float(po[2]) + cx
            v = fy * float(po[1]) / float(po[2]) + cy
            self.assertTrue(80.0 <= u <= 560.0, f"D435i u={u:.1f} out of center margin")
            self.assertTrue(120.0 <= v <= 360.0, f"D435i v={v:.1f} out of center margin")

    def test_sapi_recognizes_synthesized_mandarin_commands(self):
        import os
        import platform
        import subprocess
        import time
        from voice_control import VoiceListener

        if not platform.system().lower().startswith("win"):
            self.skipTest("Windows SAPI only")

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "cmds.wav"
            ps_path = Path(tmp) / "synth.ps1"
            ps_script = f"""$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$v = $s.GetInstalledVoices() | Where-Object {{ $_.VoiceInfo.Culture.Name -like 'zh*' }} | Select-Object -First 1
if (-not $v) {{ throw 'No zh-CN TTS voice installed' }}
$s.SelectVoice($v.VoiceInfo.Name)
$s.Rate = -1
$s.SetOutputToWaveFile('{str(wav_path).replace("'", "''")}')
$pb = New-Object System.Speech.Synthesis.PromptBuilder($v.VoiceInfo.Culture)
$pb.AppendBreak([TimeSpan]::FromMilliseconds(400))
foreach ($phrase in @('开始跟随', '开始采集', '停止采集', '停止跟随')) {{
    $pb.AppendText($phrase)
    $pb.AppendBreak([TimeSpan]::FromMilliseconds(1000))
}}
$s.Speak($pb)
$s.SetOutputToNull()
$s.Dispose()
"""
            ps_path.write_text(ps_script, encoding="utf-8-sig")
            res = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_path)],
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(res.returncode, 0, f"TTS synth failed: {res.stderr}")
            self.assertTrue(wav_path.is_file() and wav_path.stat().st_size > 1000)

            listener = VoiceListener(backend="sapi", wav_file=str(wav_path))
            try:
                ok = listener.start(wait_ready_s=10.0)
                self.assertTrue(ok, f"SAPI failed: {listener.failed_reason}")
                got = []
                deadline = time.monotonic() + 14.0
                while time.monotonic() < deadline and len(got) < 4:
                    ev = listener.poll()
                    if ev is not None:
                        got.append((ev[0], ev[1], ev[2]))
                    else:
                        time.sleep(0.05)
                cmds = [x[0] for x in got]
                self.assertEqual(cmds, ["resume", "start_record", "stop_record", "pause"], f"got={got}")
            finally:
                listener.close()


if __name__ == "__main__":
    unittest.main()
