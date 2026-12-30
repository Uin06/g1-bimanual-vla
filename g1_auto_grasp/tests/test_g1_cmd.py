import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env_map import load_env_map
from exo_teleop_win import DEFAULT_ENV_MAP, READY_ARM_14, REST_ARM_14
import g1_cmd


class _MockGateway:
    def __init__(self, arm_q, hand_q=None):
        self.arm_q = list(arm_q)
        self.hand_q = list(hand_q if hand_q is not None else [0.16, 0.10, 0.53, 0.60, 0.50, 0.17, 0.16, 0.52, 0.59, 0.64, 0.63, 0.10])
        self.moves = []
        self.holds = 0
        self.releases = 0
        self.hand_cmds = 0

    def state(self):
        return {
            "ok": True,
            "lowstate_valid": True,
            "motion_enabled": True,
            "arm_q": list(self.arm_q),
            "waist_q": [0.0, 0.0, 0.0],
            "hand_q": list(self.hand_q),
        }

    def arm_hold(self):
        self.holds += 1
        return {"ok": True, "held": True, "arm_weight": 1.0}

    def arm_release(self):
        self.releases += 1
        raise AssertionError("arm_release must NEVER be called!")

    def hand_cmd(self, _q):
        self.hand_cmds += 1
        raise AssertionError("hand_cmd must NEVER be called by arm commands!")

    def arm_move(self, target_14, speed=0.35, timeout_s=25.0):
        self.moves.append(list(target_14))
        self.arm_q = list(target_14)
        return {"ok": True, "reached": True}


class TestG1Cmd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env_map = load_env_map(Path(DEFAULT_ENV_MAP))

    def test_single_arm_ready_and_home_left(self):
        gw = _MockGateway(REST_ARM_14)
        self.assertTrue(g1_cmd.move_single_arm_ready(gw, "left", env_map=self.env_map))
        self.assertEqual(gw.hand_cmds, 0)
        self.assertEqual(gw.releases, 0)
        self.assertGreaterEqual(gw.holds, 2)
        np.testing.assert_allclose(gw.arm_q[0:7], READY_ARM_14[0:7], atol=1e-6)
        np.testing.assert_allclose(gw.arm_q[7:14], REST_ARM_14[7:14], atol=1e-6)

        self.assertTrue(g1_cmd.move_single_arm_home(gw, "left", env_map=self.env_map))
        self.assertEqual(gw.hand_cmds, 0)
        self.assertEqual(gw.releases, 0)
        np.testing.assert_allclose(gw.arm_q, REST_ARM_14, atol=1e-6)

    def test_single_arm_ready_and_home_right(self):
        gw = _MockGateway(REST_ARM_14)
        self.assertTrue(g1_cmd.move_single_arm_ready(gw, "right", env_map=self.env_map))
        self.assertEqual(gw.hand_cmds, 0)
        np.testing.assert_allclose(gw.arm_q[0:7], REST_ARM_14[0:7], atol=1e-6)
        np.testing.assert_allclose(gw.arm_q[7:14], READY_ARM_14[7:14], atol=1e-6)

        self.assertTrue(g1_cmd.move_single_arm_home(gw, "right", env_map=self.env_map))
        self.assertEqual(gw.hand_cmds, 0)
        np.testing.assert_allclose(gw.arm_q, REST_ARM_14, atol=1e-6)

    def test_smart_home_only_moves_raised_arm(self):
        arm_q = list(READY_ARM_14[0:7]) + list(REST_ARM_14[7:14])
        gw = _MockGateway(arm_q)
        self.assertTrue(g1_cmd.smart_home(gw, 0.0015, env_map=self.env_map))
        self.assertEqual(gw.hand_cmds, 0)
        self.assertEqual(gw.releases, 0)
        for mv in gw.moves:
            np.testing.assert_allclose(mv[7:14], REST_ARM_14[7:14], atol=1e-6)
        np.testing.assert_allclose(gw.arm_q, REST_ARM_14, atol=1e-6)

    def test_smart_home_already_rest_does_not_move(self):
        gw = _MockGateway(REST_ARM_14)
        self.assertTrue(g1_cmd.smart_home(gw, 0.0015, env_map=self.env_map))
        self.assertEqual(len(gw.moves), 0)
        self.assertEqual(gw.hand_cmds, 0)
        self.assertGreaterEqual(gw.holds, 1)

    def test_save_hand_profile_preserves_other_side(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "profile.json"
            gw1 = _MockGateway(REST_ARM_14, [0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96])
            g1_cmd.save_hand_profile_from_state(gw1, "right", p)
            d1 = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(d1["right_close"], [0.11, 0.12, 0.13, 0.14, 0.15, 0.16])

            gw2 = _MockGateway(REST_ARM_14, [0.81, 0.82, 0.83, 0.84, 0.85, 0.86, 0.21, 0.22, 0.23, 0.24, 0.25, 0.26])
            g1_cmd.save_hand_profile_from_state(gw2, "left", p)
            d2 = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(d2["right_close"], [0.11, 0.12, 0.13, 0.14, 0.15, 0.16])
            self.assertEqual(d2["left_close"], [0.21, 0.22, 0.23, 0.24, 0.25, 0.26])

            g1_cmd.save_hand_profile_from_state(gw2, "both", p)
            d3 = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(d3["right_close"], [0.81, 0.82, 0.83, 0.84, 0.85, 0.86])
            self.assertEqual(d3["left_close"], [0.21, 0.22, 0.23, 0.24, 0.25, 0.26])
            self.assertEqual(gw1.hand_cmds + gw2.hand_cmds, 0)

    def test_try_home_leader_direct_and_offline(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "leader_g1.json"
            cfg_path.write_text(json.dumps({"leader_host": "127.0.0.1", "leader_port": 18557}), encoding="utf-8")

            lgw = _MockGateway(READY_ARM_14)

            def fake_factory(_h, _p, timeout_s=2.5):
                return lgw

            res = g1_cmd.try_home_leader(
                env_map=self.env_map,
                leader_cfg_path=cfg_path,
                gateway_factory=fake_factory,
            )
            self.assertTrue(res)
            self.assertEqual(len(lgw.moves), 1)
            np.testing.assert_allclose(lgw.moves[0], REST_ARM_14, atol=1e-6)
            self.assertEqual(lgw.hand_cmds, 0)
            self.assertEqual(lgw.releases, 0)

            def offline_factory(_h, _p, timeout_s=2.5):
                raise ConnectionError("leader offline")

            res_off = g1_cmd.try_home_leader(
                env_map=self.env_map,
                leader_cfg_path=cfg_path,
                gateway_factory=offline_factory,
            )
            self.assertIsNone(res_off)


if __name__ == "__main__":
    unittest.main()
