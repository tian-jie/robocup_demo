"""Tests for NvN env + rules. Same code for 3 and 5."""

import os
import sys
import unittest
from pathlib import Path

import torch

_CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_CODE_ROOT))
os.chdir(_CODE_ROOT)

from tactics.env import TacticsEnv, load_cfg
from tactics.rules import RuleTactics, choose_pass_or_shoot, line_counts, kickoff_positions


def _env(n: int, num_envs: int = 4) -> TacticsEnv:
    cfg = load_cfg(str(Path(__file__).resolve().parent / "config.yaml"))
    cfg["env"]["num_envs"] = num_envs
    env = TacticsEnv(cfg, device="cpu", players_per_team=n)
    env.kickoff_active[:] = False
    return env


class LineCountsTest(unittest.TestCase):
    def test_counts_sum_to_field_players(self):
        for n_field in (1, 2, 4, 6, 10):
            c = line_counts(n_field)
            self.assertEqual(sum(c), n_field)
            self.assertTrue(all(x > 0 for x in c))


class EnvRulesTest(unittest.TestCase):
    def test_three_and_five_same_api(self):
        for n in (3, 5, 7, 11):
            env = _env(n)
            env.reset()
            self.assertEqual(env.n_players, 2 * n)
            self.assertEqual(tuple(env.pos.shape), (4, 2 * n, 2))
            self.assertTrue(torch.all(env.alive))
            env._update_lead()
            self.assertTrue(torch.all(env.lead[:, :n].sum(-1) == 1))
            self.assertTrue(torch.all(env.lead[:, n:].sum(-1) == 1))
            self.assertFalse(torch.any(env.lead[:, env.gk_a]))
            self.assertFalse(torch.any(env.lead[:, env.gk_b]))
            rules = RuleTactics()
            vel, yaw_r, shoot, pass_to, tgt = rules.act(env)
            self.assertEqual(tuple(vel.shape), (4, 2 * n, 2))
            self.assertEqual(tuple(tgt.shape), (4, 2 * n, 2))
            done, info = env.step(vel, yaw_r, shoot, pass_to)
            self.assertEqual(tuple(done.shape), (4,))
            self.assertEqual(tuple(info["lead"].shape), (4, 2 * n))
            self.assertEqual(tuple(info["alive"].shape), (4, 2 * n))
            self.assertTrue(torch.all(info["alive"]))

    def test_kickoff_batch_shape(self):
        pos, yaw = kickoff_positions(5, 7.0, 4.5, +1, 3, torch.device("cpu"))
        self.assertEqual(tuple(pos.shape), (3, 5, 2))
        self.assertEqual(tuple(yaw.shape), (3, 5))

    def test_lead_chases_ball(self):
        env = _env(3, 2)
        env.reset()
        env.kickoff_active[:] = False
        env.pos[:, 0] = torch.tensor([-2.0, 0.0])
        env.pos[:, 1] = torch.tensor([-4.0, 2.0])
        env.ball_pos[:] = torch.tensor([0.0, 0.0])
        env._update_lead()
        self.assertTrue(bool(env.lead[0, 0]))
        rules = RuleTactics()
        vel, yaw_r, shoot, pass_to, _ = rules.act(env)
        vel[:, 0, 0] = -1.0
        x0 = env.pos[0, 0, 0].item()
        env.step(vel, yaw_r, shoot, pass_to)
        self.assertGreater(env.pos[0, 0, 0].item(), x0)

    def test_reset_is_full_roster(self):
        env = _env(5, 3)
        env.alive[:] = False
        env.reset()
        self.assertTrue(torch.all(env.alive))

    def test_dead_slot_ignored_for_lead_pass_and_motion(self):
        env = _env(3, 1)
        env.reset()
        env.alive[0, 1] = False
        env.pos[0, 0] = torch.tensor([-3.0, 0.0])
        env.pos[0, 1] = torch.tensor([0.0, 0.0])
        env.ball_pos[0] = torch.tensor([0.1, 0.0])
        frozen = env.pos[0, 1].clone()
        env._update_lead()
        self.assertTrue(bool(env.lead[0, 0]))
        self.assertFalse(bool(env.lead[0, 1]))
        rules = RuleTactics()
        vel, yaw_r, shoot, pass_to, _ = rules.act(env)
        self.assertNotEqual(int(pass_to[0, 0].item()), 1)
        if not bool(shoot[0, 0]):
            tgt = int(pass_to[0, 0].item())
            self.assertTrue(bool(env.alive[0, tgt]))
        env.step(vel, yaw_r, shoot, pass_to)
        self.assertTrue(torch.allclose(env.pos[0, 1], frozen, atol=1e-5))

    def test_rule_avoids_clear_backward_pass(self):
        env = _env(3, 1)
        env.reset()
        env.pos[0, 0] = torch.tensor([-0.2, 0.0])
        env.pos[0, 1] = torch.tensor([-2.0, 0.0])
        env.pos[0, 2] = torch.tensor([-6.0, 0.0])
        env.pos[0, 3:] = torch.tensor([[3.0, -2.0], [3.0, 2.0], [6.0, 0.0]])
        env.ball_pos[0] = torch.tensor([-0.1, 0.0])
        env._update_lead()
        shoot, pass_to = choose_pass_or_shoot(env)
        self.assertTrue(bool(env.lead[0, 0]))
        self.assertTrue(bool(shoot[0, 0]))
        self.assertNotEqual(int(pass_to[0, 0].item()), 1)

    def test_pass_kick_respects_body_heading(self):
        env = _env(3, 1)
        env.reset()
        env.pos[0, 0] = torch.tensor([0.0, 0.0])
        env.pos[0, 1] = torch.tensor([2.0, 0.0])
        env.pos[0, 2] = torch.tensor([-5.5, 0.0])
        env.pos[0, 3:] = torch.tensor([[3.0, -2.0], [3.0, 2.0], [6.0, 0.0]])
        env.ball_pos[0] = torch.tensor([-0.1, 0.0])
        env.yaw[0, 0] = torch.pi
        env._update_lead()
        self.assertTrue(bool(env.lead[0, 0]))

        vel = torch.zeros(1, env.n_players, 2)
        yaw_r = torch.zeros(1, env.n_players)
        shoot = torch.zeros(1, env.n_players, dtype=torch.bool)
        pass_to = torch.zeros(1, env.n_players, dtype=torch.long)
        pass_to[0, 0] = 1

        _, info = env.step(vel, yaw_r, shoot, pass_to)
        self.assertFalse(bool(info["kick_pass"][0, 0]))

    def test_kickoff_opponent_kept_outside_two_meters(self):
        env = _env(3, 1)
        env.reset()
        env.kickoff_team[0] = 0
        env.kickoff_active[0] = True
        env.ball_pos[0] = torch.tensor([0.0, 0.0])
        env.pos[0, 3] = torch.tensor([0.3, 0.0])

        vel = torch.zeros(1, env.n_players, 2)
        yaw_r = torch.zeros(1, env.n_players)
        shoot = torch.zeros(1, env.n_players, dtype=torch.bool)
        pass_to = torch.zeros(1, env.n_players, dtype=torch.long)
        env.step(vel, yaw_r, shoot, pass_to)

        d = torch.linalg.norm(env.pos[0, 3] - env.ball_pos[0]).item()
        self.assertGreaterEqual(d, env.kickoff_opponent_min_ball_dist - 1e-4)

    def test_kickoff_clearance_released_after_kickoff_team_touch(self):
        env = _env(3, 1)
        env.reset()
        env.kickoff_team[0] = 0
        env.kickoff_active[0] = True
        env.ball_pos[0] = torch.tensor([0.0, 0.0])
        env.pos[0, 0] = torch.tensor([-0.1, 0.0])
        env.yaw[0, 0] = 0.0
        env._update_lead()

        vel = torch.zeros(1, env.n_players, 2)
        yaw_r = torch.zeros(1, env.n_players)
        shoot = torch.zeros(1, env.n_players, dtype=torch.bool)
        shoot[0, 0] = True
        pass_to = torch.zeros(1, env.n_players, dtype=torch.long)

        _, info = env.step(vel, yaw_r, shoot, pass_to)
        self.assertFalse(bool(info["kickoff_active"][0]))


if __name__ == "__main__":
    unittest.main()
