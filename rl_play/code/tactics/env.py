"""Vectorized 2D NvN football. Team size is config, not a separate codebase."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import yaml


def load_cfg(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


class TacticsEnv:
    def __init__(self, cfg: dict, device: str = "cpu", players_per_team: int = None):
        env_cfg = cfg["env"]
        self.cfg = cfg
        self.env_cfg = env_cfg
        self.device = torch.device(device)
        self.n = int(players_per_team or env_cfg["players_per_team"])
        if self.n < 2:
            raise ValueError("players_per_team must be >= 2 (1 GK + 1 field)")
        self.n_field = self.n - 1
        self.n_players = 2 * self.n
        self.gk_a = self.n - 1
        self.gk_b = 2 * self.n - 1
        self.num_envs = int(env_cfg["num_envs"])
        self.dt = float(env_cfg["dt"])
        self.max_steps = int(env_cfg["episode_length_s"] / self.dt)
        self.half_l = float(env_cfg["field_length"]) * 0.5
        self.half_w = float(env_cfg["field_width"]) * 0.5
        self.goal_half = float(env_cfg["goal_width"]) * 0.5
        self.goal_depth = float(env_cfg["goal_depth"])
        self.pen_l = float(env_cfg["penalty_length"])
        self.pr = float(env_cfg["player_radius"])
        self.br = float(env_cfg["ball_radius"])
        self.vx_lim = float(env_cfg["vx_limit"])
        self.vy_lim = float(env_cfg["vy_limit"])
        self.w_lim = float(env_cfg["yaw_rate_limit"])
        self.cmd_lag = float(env_cfg["command_lag"])
        self.ball_friction = float(env_cfg["ball_friction"])
        self.kick_speed = float(env_cfg["kick_speed"])
        self.kick_range = float(env_cfg["kick_range"])
        self.kick_facing = float(env_cfg["kick_facing_tol"])
        self.kick_target_facing = float(env_cfg.get("kick_target_facing_tol", env_cfg["kick_facing_tol"]))
        self.kickoff_opponent_min_ball_dist = float(env_cfg.get("kickoff_opponent_min_ball_dist", 2.0))
        self.kick_cd_steps = max(1, int(env_cfg["kick_cooldown_s"] / self.dt))

        e, d = self.num_envs, self.device
        p = self.n_players
        self.pos = torch.zeros(e, p, 2, device=d)
        self.yaw = torch.zeros(e, p, device=d)
        self.vel = torch.zeros(e, p, 2, device=d)
        self.yaw_rate = torch.zeros(e, p, device=d)
        self.ball_pos = torch.zeros(e, 2, device=d)
        self.ball_vel = torch.zeros(e, 2, device=d)
        self.steps = torch.zeros(e, dtype=torch.long, device=d)
        self.kick_cd = torch.zeros(e, p, dtype=torch.long, device=d)
        self.lead = torch.zeros(e, p, dtype=torch.bool, device=d)
        self.alive = torch.ones(e, p, dtype=torch.bool, device=d)
        self.kickoff_team = torch.zeros(e, dtype=torch.long, device=d)
        self.kickoff_active = torch.zeros(e, dtype=torch.bool, device=d)
        self.reset()

    def field_index(self, team: int) -> torch.Tensor:
        if team == 0:
            return torch.arange(self.n_field, device=self.device)
        return torch.arange(self.n, self.n + self.n_field, device=self.device)

    def reset(self, env_ids: torch.Tensor = None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        n = env_ids.numel()
        if n == 0:
            return
        from tactics.rules import kickoff_positions

        pos_a, yaw_a = kickoff_positions(self.n, self.half_l, self.half_w, +1, n, self.device)
        pos_b, yaw_b = kickoff_positions(self.n, self.half_l, self.half_w, -1, n, self.device)
        self.pos[env_ids] = torch.cat([pos_a, pos_b], dim=1)
        self.yaw[env_ids] = torch.cat([yaw_a, yaw_b], dim=1)
        self.vel[env_ids] = 0
        self.yaw_rate[env_ids] = 0
        self.ball_pos[env_ids] = 0.25 * torch.randn(n, 2, device=self.device)
        self.ball_vel[env_ids] = 0
        self.steps[env_ids] = 0
        self.kick_cd[env_ids] = 0
        self.alive[env_ids] = True
        self.kickoff_team[env_ids] = torch.randint(0, 2, (n,), device=self.device)
        self.kickoff_active[env_ids] = True
        self._clamp_players(env_ids)
        self._update_lead()
        self._enforce_kickoff_clearance(env_ids)

    def _update_lead(self):
        dist = torch.linalg.norm(self.pos - self.ball_pos.unsqueeze(1), dim=-1)
        dist = dist.clone()
        dist[:, self.gk_a] = 1e6
        dist[:, self.gk_b] = 1e6
        dist = torch.where(self.alive, dist, torch.full_like(dist, 1e6))
        lead_a = dist[:, : self.n].argmin(dim=-1)
        lead_b = dist[:, self.n :].argmin(dim=-1) + self.n
        self.lead.zero_()
        idx = torch.arange(self.num_envs, device=self.device)
        can_a = self.alive[idx, lead_a] & (lead_a != self.gk_a)
        can_b = self.alive[idx, lead_b] & (lead_b != self.gk_b)
        self.lead[idx[can_a], lead_a[can_a]] = True
        self.lead[idx[can_b], lead_b[can_b]] = True

    def _clamp_players(self, env_ids: torch.Tensor = None):
        pos = self.pos if env_ids is None else self.pos[env_ids]
        alive = self.alive if env_ids is None else self.alive[env_ids]
        clamped = pos.clone()
        clamped[..., 0] = pos[..., 0].clamp(-self.half_l + self.pr, self.half_l - self.pr)
        clamped[..., 1] = pos[..., 1].clamp(-self.half_w + self.pr, self.half_w - self.pr)
        clamped[:, self.gk_a, 0] = clamped[:, self.gk_a, 0].clamp(-self.half_l + self.pr, -self.half_l + self.pen_l)
        clamped[:, self.gk_b, 0] = clamped[:, self.gk_b, 0].clamp(self.half_l - self.pen_l, self.half_l - self.pr)
        pos = torch.where(alive.unsqueeze(-1), clamped, pos)
        if env_ids is None:
            self.pos = pos
            self.yaw = wrap_angle(self.yaw)
        else:
            self.pos[env_ids] = pos
            self.yaw[env_ids] = wrap_angle(self.yaw[env_ids])

    def step(
        self,
        vel_body: torch.Tensor,
        yaw_rate: torch.Tensor,
        shoot: torch.Tensor,
        pass_to: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """vel_body [E,P,2], yaw_rate [E,P], shoot [E,P] bool, pass_to [E,P] long global index."""
        self._update_lead()
        self._apply_motion(vel_body, yaw_rate)
        kick = self._apply_lead_kicks(shoot, pass_to)
        self._integrate_ball()
        self._update_kickoff_phase(kick)
        self._player_separation()
        self._enforce_kickoff_clearance()
        self._clamp_players()
        self.kick_cd = (self.kick_cd - 1).clamp(min=0)
        self.steps += 1
        goal_a, goal_b, oob = self._score_events()
        done = (self.steps >= self.max_steps) | goal_a | goal_b | oob
        info = {
            "goal_blue": goal_a.float(),
            "goal_red": goal_b.float(),
            "lead": self.lead.clone(),
            "alive": self.alive.clone(),
            "kickoff_team": self.kickoff_team.clone(),
            "kickoff_active": self.kickoff_active.clone(),
            "kick_shoot": kick["shoot"],
            "kick_pass": kick["pass"],
        }
        reset_ids = done.nonzero(as_tuple=False).squeeze(-1)
        if reset_ids.numel() > 0:
            self.reset(reset_ids)
        return done, info

    def _body_to_world(self, yaw: torch.Tensor, body_xy: torch.Tensor) -> torch.Tensor:
        c, s = torch.cos(yaw), torch.sin(yaw)
        vx = c * body_xy[..., 0] - s * body_xy[..., 1]
        vy = s * body_xy[..., 0] + c * body_xy[..., 1]
        return torch.stack([vx, vy], dim=-1)

    def _apply_motion(self, vel_body: torch.Tensor, yaw_rate: torch.Tensor):
        cmd_world = self._body_to_world(self.yaw, vel_body.clamp(-1, 1) * torch.tensor([self.vx_lim, self.vy_lim], device=self.device))
        cmd_w = yaw_rate.clamp(-1, 1) * self.w_lim
        to_ball = self.ball_pos.unsqueeze(1) - self.pos
        dist = torch.linalg.norm(to_ball, dim=-1).clamp(min=1e-6)
        chase_vel = (to_ball / dist.unsqueeze(-1)) * self.vx_lim
        chase_w = wrap_angle(torch.atan2(to_ball[..., 1], to_ball[..., 0]) - self.yaw).clamp(-self.w_lim, self.w_lim)
        lead = self.lead.unsqueeze(-1)
        desired_vel = torch.where(lead, chase_vel, cmd_world)
        desired_w = torch.where(self.lead, chase_w, cmd_w)
        alive = self.alive.unsqueeze(-1)
        desired_vel = torch.where(alive, desired_vel, torch.zeros_like(desired_vel))
        desired_w = torch.where(self.alive, desired_w, torch.zeros_like(desired_w))
        alpha = min(1.0, self.dt / max(self.cmd_lag, 1e-3))
        prev_pos = self.pos
        self.vel = self.vel + (desired_vel - self.vel) * alpha
        speed = torch.linalg.norm(self.vel, dim=-1, keepdim=True).clamp(min=1e-6)
        self.vel = self.vel * (self.vx_lim / speed).clamp(max=1.0)
        self.vel = torch.where(alive, self.vel, torch.zeros_like(self.vel))
        self.yaw_rate = (self.yaw_rate + (desired_w - self.yaw_rate) * alpha).clamp(-self.w_lim, self.w_lim)
        self.yaw_rate = torch.where(self.alive, self.yaw_rate, torch.zeros_like(self.yaw_rate))
        self.pos = prev_pos + self.vel * self.dt
        self.pos = torch.where(alive, self.pos, prev_pos)
        self.yaw = wrap_angle(self.yaw + self.yaw_rate * self.dt)

    def _update_kickoff_phase(self, kick: Dict[str, torch.Tensor]):
        if not self.kickoff_active.any():
            return
        idx = torch.arange(self.num_envs, device=self.device)
        team0_touched = (kick["shoot"][:, : self.n] | kick["pass"][:, : self.n]).any(dim=-1)
        team1_touched = (kick["shoot"][:, self.n :] | kick["pass"][:, self.n :]).any(dim=-1)

        dist = torch.linalg.norm(self.pos - self.ball_pos.unsqueeze(1), dim=-1)
        close = dist < (self.pr + self.br + 0.05)
        team0_close = (close[:, : self.n] & self.alive[:, : self.n]).any(dim=-1)
        team1_close = (close[:, self.n :] & self.alive[:, self.n :]).any(dim=-1)

        kickoff_touch = torch.where(self.kickoff_team == 0, team0_touched | team0_close, team1_touched | team1_close)
        self.kickoff_active = self.kickoff_active & (~kickoff_touch)

    def _enforce_kickoff_clearance(self, env_ids: torch.Tensor = None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        if env_ids.numel() == 0:
            return
        active = self.kickoff_active[env_ids]
        if not active.any():
            return

        pos = self.pos[env_ids]
        ball = self.ball_pos[env_ids]
        alive = self.alive[env_ids]
        team = self.kickoff_team[env_ids]
        radius = self.kickoff_opponent_min_ball_dist

        opp_mask = torch.zeros(env_ids.numel(), self.n_players, dtype=torch.bool, device=self.device)
        opp_mask[:, : self.n] = (team == 1).unsqueeze(-1)
        opp_mask[:, self.n :] = (team == 0).unsqueeze(-1)
        mask = active.unsqueeze(-1) & alive & opp_mask

        delta = pos - ball.unsqueeze(1)
        dist = torch.linalg.norm(delta, dim=-1).clamp(min=1e-6)
        inside = mask & (dist < radius)
        if not inside.any():
            return

        unit = delta / dist.unsqueeze(-1)
        push = (radius - dist).unsqueeze(-1) * unit
        pos = torch.where(inside.unsqueeze(-1), pos + push, pos)
        self.pos[env_ids] = pos

    def _apply_lead_kicks(self, shoot: torch.Tensor, pass_to: torch.Tensor) -> Dict[str, torch.Tensor]:
        shoot_flag = torch.zeros(self.num_envs, self.n_players, dtype=torch.bool, device=self.device)
        pass_flag = torch.zeros_like(shoot_flag)
        to_ball = self.ball_pos.unsqueeze(1) - self.pos
        dist = torch.linalg.norm(to_ball, dim=-1)
        facing = wrap_angle(torch.atan2(to_ball[..., 1], to_ball[..., 0]) - self.yaw).abs()
        can = self.lead & self.alive & (dist < self.kick_range) & (facing < self.kick_facing) & (self.kick_cd == 0)
        idx_n = torch.arange(self.num_envs, device=self.device)
        kick_dir_cos = torch.cos(torch.tensor(self.kick_target_facing, device=self.device))
        for p in range(self.n_players):
            mask = can[:, p]
            if not mask.any():
                continue
            do_shoot = mask & shoot[:, p]
            do_pass = mask & (~shoot[:, p])
            goal_x = self.half_l if p < self.n else -self.half_l
            heading = torch.stack([torch.cos(self.yaw[:, p]), torch.sin(self.yaw[:, p])], dim=-1)
            if do_shoot.any():
                goal = torch.zeros(int(do_shoot.sum()), 2, device=self.device)
                goal[:, 0] = goal_x
                shoot_d = goal - self.ball_pos[do_shoot]
                shoot_d = shoot_d / torch.linalg.norm(shoot_d, dim=-1, keepdim=True).clamp(min=1e-6)
                shoot_heading_ok = (shoot_d * heading[do_shoot]).sum(-1) > kick_dir_cos
                if not shoot_heading_ok.any():
                    do_shoot = do_shoot & False
                else:
                    keep_ids = do_shoot.nonzero(as_tuple=False).squeeze(-1)[shoot_heading_ok]
                    do_shoot = torch.zeros_like(do_shoot)
                    do_shoot[keep_ids] = True
                    d = goal[shoot_heading_ok] - self.ball_pos[do_shoot]
                    d = d / torch.linalg.norm(d, dim=-1, keepdim=True).clamp(min=1e-6)
                    self.ball_vel[do_shoot] = d * self.kick_speed
                    self.kick_cd[do_shoot, p] = self.kick_cd_steps
                    shoot_flag[do_shoot, p] = True
            if do_pass.any():
                tgt_i = pass_to[:, p].clamp(0, self.n_players - 1)
                do_pass = do_pass & self.alive[idx_n, tgt_i]
                if not do_pass.any():
                    continue
                tgt = self.pos[idx_n, tgt_i]
                pass_d_all = tgt - self.ball_pos
                pass_d_all = pass_d_all / torch.linalg.norm(pass_d_all, dim=-1, keepdim=True).clamp(min=1e-6)
                pass_heading_ok = (pass_d_all * heading).sum(-1) > kick_dir_cos
                do_pass = do_pass & pass_heading_ok
                if not do_pass.any():
                    continue
                d = tgt[do_pass] - self.ball_pos[do_pass]
                d = d / torch.linalg.norm(d, dim=-1, keepdim=True).clamp(min=1e-6)
                self.ball_vel[do_pass] = d * self.kick_speed
                self.kick_cd[do_pass, p] = self.kick_cd_steps
                pass_flag[do_pass, p] = True
        return {"shoot": shoot_flag, "pass": pass_flag}

    def _integrate_ball(self):
        self.ball_vel = self.ball_vel * (1.0 - self.ball_friction * self.dt)
        self.ball_pos = self.ball_pos + self.ball_vel * self.dt
        hit_y = self.ball_pos[:, 1].abs() > self.half_w
        self.ball_pos[:, 1] = self.ball_pos[:, 1].clamp(-self.half_w, self.half_w)
        self.ball_vel[hit_y, 1] *= -0.5
        gx0 = self.ball_pos[:, 0] < -self.half_l
        gx1 = self.ball_pos[:, 0] > self.half_l
        in_goal_y = self.ball_pos[:, 1].abs() < self.goal_half
        end_out = (gx0 | gx1) & (~in_goal_y)
        self.ball_pos[:, 0] = torch.where(end_out & gx0, torch.full_like(self.ball_pos[:, 0], -self.half_l), self.ball_pos[:, 0])
        self.ball_pos[:, 0] = torch.where(end_out & gx1, torch.full_like(self.ball_pos[:, 0], self.half_l), self.ball_pos[:, 0])
        self.ball_vel[end_out, 0] *= -0.3
        delta = self.ball_pos.unsqueeze(1) - self.pos
        dist = torch.linalg.norm(delta, dim=-1).clamp(min=1e-6)
        overlap = (self.pr + self.br - dist).clamp(min=0) * self.alive.float()
        nrm = delta / dist.unsqueeze(-1)
        self.ball_pos = self.ball_pos + (nrm * overlap.unsqueeze(-1)).sum(dim=1)

    def _player_separation(self):
        p = self.n_players
        for i in range(p):
            for j in range(i + 1, p):
                both = self.alive[:, i] & self.alive[:, j]
                dlt = self.pos[:, j] - self.pos[:, i]
                dist = torch.linalg.norm(dlt, dim=-1).clamp(min=1e-6)
                ov = (2 * self.pr - dist).clamp(min=0) * 0.5 * both.float()
                nrm = dlt / dist.unsqueeze(-1)
                self.pos[:, i] = self.pos[:, i] - nrm * ov.unsqueeze(-1)
                self.pos[:, j] = self.pos[:, j] + nrm * ov.unsqueeze(-1)

    def _score_events(self):
        x, y = self.ball_pos[:, 0], self.ball_pos[:, 1]
        in_y = y.abs() < self.goal_half
        goal_a = (x > self.half_l) & in_y
        goal_b = (x < -self.half_l) & in_y
        oob = ((x.abs() > self.half_l + self.goal_depth) | (y.abs() > self.half_w + 0.15)) & (~goal_a) & (~goal_b)
        return goal_a, goal_b, oob
