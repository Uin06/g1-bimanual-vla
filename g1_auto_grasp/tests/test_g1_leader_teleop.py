import inspect
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from exo_teleop_win import EpisodeRecorder, READY_ARM_14, REST_ARM_14, _move_leader_direct
from g1_leader_teleop import AsyncLeaderPoller, LeaderArmTracker, cmd_live


class TestG1LeaderTeleop(unittest.TestCase):
    def test_isomorphic_1to1_delta_no_sign_flip(self):
        tr = LeaderArmTracker(glitch_rad=0.45)
        l0 = list(REST_ARM_14)
        f0 = np.asarray(READY_ARM_14, dtype=float)
        self.assertIsNotNone(tr.update(l0, following=False))
        tr.reclutch(f0)

        l1 = list(l0)
        l1[0] -= 0.12
        l1[7] += 0.15
        self.assertIsNotNone(tr.update(l1, following=True))
        q_cmd, delta = tr.compute_cmd(scale=1.0, alpha=1.0, max_step_rad=0.5)
        self.assertAlmostEqual(float(delta[0]), -0.12, places=6)
        self.assertAlmostEqual(float(delta[7]), +0.15, places=6)
        self.assertAlmostEqual(float(q_cmd[0] - f0[0]), -0.12, places=6)
        self.assertAlmostEqual(float(q_cmd[7] - f0[7]), +0.15, places=6)

    def test_hold_allows_free_leader_motion_and_reclutch_zero_jump(self):
        tr = LeaderArmTracker(glitch_rad=0.45)
        tr.update(REST_ARM_14, following=False)
        f0 = np.asarray(READY_ARM_14, dtype=float)
        tr.reclutch(f0)

        # Big swing while HOLD (following=False) must succeed cleanly
        q_big = list(READY_ARM_14)
        self.assertIsNotNone(tr.update(q_big, following=False))
        tr.reclutch(f0)
        q_cmd, delta = tr.compute_cmd(scale=1.0, alpha=1.0)
        np.testing.assert_allclose(delta, 0.0, atol=1e-7)
        np.testing.assert_allclose(q_cmd, f0, atol=1e-7)

    def test_follow_rejects_sudden_jump(self):
        tr = LeaderArmTracker(glitch_rad=0.45)
        tr.update(REST_ARM_14, following=False)
        tr.reclutch(np.asarray(READY_ARM_14, dtype=float))

        q_jump = list(REST_ARM_14)
        q_jump[3] += 0.80  # > 0.45 rad single-step jump
        self.assertIsNone(tr.update(q_jump, following=True))
        # Last valid leader_q must remain unchanged
        np.testing.assert_allclose(tr.leader_q, REST_ARM_14, atol=1e-7)

    def test_micro_gear_and_lock_left_arm(self):
        tr = LeaderArmTracker(glitch_rad=0.45)
        l0 = list(READY_ARM_14)
        f0 = np.asarray(READY_ARM_14, dtype=float)
        tr.update(l0, following=False)
        tr.reclutch(f0)

        l1 = list(l0)
        l1[0] -= 0.10  # left shoulder moves -0.10
        l1[7] += 0.10  # right shoulder moves +0.10
        self.assertIsNotNone(tr.update(l1, following=True))
        q_cmd, delta = tr.compute_cmd(scale=0.30, alpha=1.0, max_step_rad=0.5, lock_left_arm=True)
        # Left arm MUST stay frozen at f0[0:7]
        np.testing.assert_allclose(q_cmd[0:7], f0[0:7], atol=1e-7)
        np.testing.assert_allclose(delta[0:7], 0.0, atol=1e-7)
        # Right arm scales cleanly by 0.30x
        self.assertAlmostEqual(float(delta[7]), 0.03, places=6)
        self.assertAlmostEqual(float(q_cmd[7] - f0[7]), 0.03, places=6)

    def test_micro_gear_055_and_reclutch_zero_jump(self):
        tr = LeaderArmTracker(glitch_rad=0.45)
        l0 = list(READY_ARM_14)
        f0 = np.asarray(READY_ARM_14, dtype=float)
        tr.update(l0, following=False)
        tr.reclutch(f0)

        l1 = list(l0)
        l1[7] += 0.10
        self.assertIsNotNone(tr.update(l1, following=True))
        q_mid, delta = tr.compute_cmd(scale=0.55, alpha=1.0, max_step_rad=0.5)
        self.assertAlmostEqual(float(delta[7]), 0.055, places=6)
        self.assertAlmostEqual(float(q_mid[7] - f0[7]), 0.055, places=6)

        # Simulate live micro-scale adjustment ([ / ]): reclutch at current Follower cmd
        tr.reclutch(q_mid)
        q_after, delta_after = tr.compute_cmd(scale=0.60, alpha=1.0, max_step_rad=0.5)
        np.testing.assert_allclose(delta_after, 0.0, atol=1e-7)
        np.testing.assert_allclose(q_after, q_mid, atol=1e-7)

    def test_async_leader_poller_filters_invalid_and_closes_cleanly(self):
        samples = [
            {"lowstate_valid": False, "arm_q": list(REST_ARM_14)},
            {"lowstate_valid": True, "arm_q": [0.0] * 13},
            {"lowstate_valid": True, "arm_q": list(READY_ARM_14)},
        ]
        idx = {"i": 0}

        def fake_poll():
            i = idx["i"]
            idx["i"] = min(i + 1, len(samples) - 1)
            return samples[i]

        poller = AsyncLeaderPoller("127.0.0.1", 18557, poll_fn=fake_poll, poll_interval_s=0.005)
        try:
            deadline = time.monotonic() + 1.0
            got = (None, 0.0, 0)
            while time.monotonic() < deadline:
                got = poller.latest()
                if got[2] >= 1:
                    break
                time.sleep(0.01)
            raw_q, ts, seq = got
            self.assertIsNotNone(raw_q)
            self.assertGreaterEqual(seq, 1)
            self.assertGreater(ts, 0.0)
            np.testing.assert_allclose(raw_q, READY_ARM_14, atol=1e-7)
            self.assertGreaterEqual(poller.n_err, 2)
        finally:
            poller.close()
        self.assertIsNone(poller._thread)

    def test_default_micro_scale_is_055(self):
        sig = inspect.signature(cmd_live)
        self.assertAlmostEqual(float(sig.parameters["micro_scale"].default), 0.55, places=6)
        self.assertEqual(sig.parameters["leader_port"].default, 18557)
        src = (SCRIPT_DIR / "g1_leader_teleop.py").read_text(encoding="utf-8")
        self.assertIn('p.add_argument("--micro-scale", type=float, default=0.55', src)

    def test_cmd_live_smoke_accepts_leader_port_and_runs_cleanly(self):
        class _FakeGateway:
            def __init__(self, base: str, motion_enabled: bool):
                self.base = base
                self.motion_enabled = motion_enabled

            def state(self) -> dict:
                return {
                    "lowstate_valid": True,
                    "motion_enabled": self.motion_enabled,
                    "arm_q": list(READY_ARM_14),
                    "waist_q": [0.0, 0.0, 0.0],
                    "hand_q": [0.5] * 12,
                    "hand_valid": True,
                }

            def arm_hold(self) -> dict:
                return {"ok": True, "held": True}

            def hand_cmd(self, q) -> dict:
                return {"ok": True}

        created = []

        class _FakePoller:
            def __init__(self, host: str, port: int = 18557, **_kwargs):
                created.append((host, port))

            def latest(self):
                return list(READY_ARM_14), time.monotonic(), 1

            def close(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as td, patch("g1_leader_teleop.AsyncLeaderPoller", _FakePoller):
            rc = cmd_live(
                _FakeGateway("http://127.0.0.1:18557", False),
                _FakeGateway("http://127.0.0.1:18556", True),
                leader_host="127.0.0.1",
                leader_port=18559,
                follower_host="127.0.0.1",
                follower_port=18556,
                scale=1.0,
                max_vel=0.45,
                alpha=0.60,
                auto_engage=False,
                seconds=0.05,
                tz=0.0,
                return_home=False,
                voice_backend="off",
                vosk_model=None,
                record_dir=Path(td),
                task_id="usb_insertion",
                use_camera=False,
                one_shot=False,
                use_tts=False,
                left_wrist="off",
                right_wrist="off",
                move_ready=False,
                enable_preview=False,
                leader_readonly=True,
            )
        self.assertEqual(rc, 0)
        self.assertEqual(created, [("127.0.0.1", 18559)])

    def test_episode_format_compatible_with_reviewer(self):
        with tempfile.TemporaryDirectory() as td:
            rec = EpisodeRecorder(Path(td), {"task_id": "usb_insertion", "teleop_source": "g1_leader"})
            rec.write_step(
                step=0,
                exo_ticks=[0] * 14,
                exo_rad=np.asarray(READY_ARM_14),
                exo_delta_rad=np.zeros(14),
                arm_cmd=np.asarray(READY_ARM_14),
                arm_q=np.asarray(READY_ARM_14),
                arm_dq=np.zeros(14),
                arm_tau=np.zeros(14),
                waist_q=np.zeros(3),
                hand_q=np.full(12, 0.5),
                hand_ang_raw=None,
                hand_frc_raw=None,
            )
            summary = rec.close(rgb_count=0)
            ep_dir = Path(summary["episode_dir"])
            manifest = json.loads((ep_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest.get("teleop_source"), "g1_leader")
            self.assertTrue((ep_dir / "events.jsonl").is_file())

    def test_move_leader_direct_no_detour_to_rest(self):
        class _MockLeader:
            def __init__(self, arm_q):
                self.arm_q = list(arm_q)
                self.moves = []
                self.holds = 0

            def state(self):
                return {
                    "lowstate_valid": True,
                    "motion_enabled": True,
                    "arm_q": list(self.arm_q),
                }

            def arm_hold(self):
                self.holds += 1
                return {"ok": True, "held": True}

            def arm_move(self, tgt, speed=0.35, timeout_s=20.0):
                self.moves.append(list(tgt))
                self.arm_q = list(tgt)
                return {"ok": True, "reached": True}

        # From REST -> READY in 1 single direct move
        gw1 = _MockLeader(REST_ARM_14)
        self.assertTrue(_move_leader_direct(gw1, READY_ARM_14, label="leader-ready"))
        self.assertEqual(len(gw1.moves), 1)
        np.testing.assert_allclose(gw1.moves[0], READY_ARM_14, atol=1e-6)

        # From parked-left pose -> READY in 1 single direct move (no detour back to REST!)
        parked_l = list(REST_ARM_14[0:7]) + list(READY_ARM_14[7:14])
        gw2 = _MockLeader(parked_l)
        self.assertTrue(_move_leader_direct(gw2, READY_ARM_14, label="leader-ready"))
        self.assertEqual(len(gw2.moves), 1)
        np.testing.assert_allclose(gw2.moves[0], READY_ARM_14, atol=1e-6)

    def test_cmd_live_startup_direct_and_dual_home_ready_hotkeys(self):
        class _FakeGateway:
            def __init__(self, base: str, arm_q: list):
                self.base = base
                self.arm_q = list(arm_q)
                self.moves = []
                self.holds = 0

            def state(self) -> dict:
                return {
                    "lowstate_valid": True,
                    "motion_enabled": True,
                    "arm_q": list(self.arm_q),
                    "waist_q": [0.0, 0.0, 0.0],
                    "hand_q": [0.5] * 12,
                    "hand_valid": True,
                }

            def arm_hold(self) -> dict:
                self.holds += 1
                return {"ok": True, "held": True}

            def arm_teach(self, **_kwargs) -> dict:
                return {"ok": True, "teach": True}

            def arm_move(self, tgt, speed=0.35, timeout_s=20.0) -> dict:
                self.moves.append(list(tgt))
                self.arm_q = list(tgt)
                return {"ok": True, "reached": True}

            def hand_cmd(self, _q) -> dict:
                return {"ok": True}

        keys = ["l", "r", "g", "q"]

        class _FakeKb:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def poll(self):
                return keys.pop(0) if keys else None

        parked_l = list(REST_ARM_14[0:7]) + list(READY_ARM_14[7:14])
        leader = _FakeGateway("http://127.0.0.1:18557", parked_l)
        follower = _FakeGateway("http://127.0.0.1:18556", READY_ARM_14)

        class _FakePoller:
            def __init__(self, host: str, port: int = 18557, **_kwargs):
                pass

            def latest(self):
                return list(leader.arm_q), time.monotonic(), 1

            def close(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as td, \
             patch("g1_leader_teleop.AsyncLeaderPoller", _FakePoller), \
             patch("g1_leader_teleop._KeyboardPoller", _FakeKb):
            rc = cmd_live(
                leader,
                follower,
                leader_host="127.0.0.1",
                leader_port=18557,
                follower_host="127.0.0.1",
                follower_port=18556,
                scale=1.0,
                max_vel=0.45,
                alpha=0.60,
                auto_engage=False,
                seconds=5.0,
                tz=0.0,
                return_home=False,
                voice_backend="off",
                vosk_model=None,
                record_dir=Path(td),
                task_id="usb_insertion",
                use_camera=False,
                one_shot=False,
                use_tts=False,
                left_wrist="off",
                right_wrist="off",
                move_ready=True,
                enable_preview=False,
                leader_readonly=False,
            )
        self.assertEqual(rc, 0)
        # Leader moves: startup READY (1 direct move), [l] park L, [r] REST, [g] READY
        self.assertEqual(len(leader.moves), 4)
        np.testing.assert_allclose(leader.moves[0], READY_ARM_14, atol=1e-6)
        np.testing.assert_allclose(leader.moves[-2], REST_ARM_14, atol=1e-6)
        np.testing.assert_allclose(leader.moves[-1], READY_ARM_14, atol=1e-6)
        # Follower ended at READY after [r] -> [g]
        np.testing.assert_allclose(follower.arm_q, READY_ARM_14, atol=1e-6)
        self.assertTrue(any(np.allclose(m, REST_ARM_14, atol=1e-6) for m in follower.moves))


if __name__ == "__main__":
    unittest.main()
