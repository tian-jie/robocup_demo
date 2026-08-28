"""Size-agnostic rule tactics: formation targets + pass-if-open else shoot."""

from __future__ import annotations

from typing import Tuple

import torch

from tactics.env import TacticsEnv, wrap_angle


def line_counts(n_field: int) -> list:
    """Players per line, back to front. Same rule for 3v3 … 11v11."""
    if n_field <= 0:
        return []
    n_lines = 1 if n_field <= 2 else (2 if n_field <= 4 else 3)
    base, rem = divmod(n_field, n_lines)
    counts = [base] * n_lines
    for i in range(rem):
        counts[i] += 1
    return [c for c in counts if c > 0]


def kickoff_positions(n: int, half_l: float, half_w: float, team_sign: int, batch: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Own-half kickoff. team_sign +1 is blue (left, faces +x)."""
    n_field = n - 1
    counts = line_counts(n_field)
    pos = torch.zeros(batch, n, 2, device=device)
    yaw = torch.zeros(batch, n, device=device)
    own_x = -team_sign * half_l
    # GK
    pos[:, n - 1, 0] = own_x + team_sign * 0.8
    yaw[:, n - 1] = 0.0 if team_sign > 0 else 3.14159265
    # Field lines from back to front in own half
    depth = 0.55 * half_l
    k = 0
    for li, cnt in enumerate(counts):
        frac = (li + 0.6) / max(len(counts), 1)
        x = own_x + team_sign * (0.9 + frac * depth)
        ys = torch.linspace(-0.55 * half_w, 0.55 * half_w, cnt, device=device) if cnt > 1 else torch.zeros(1, device=device)
        for y in ys:
            pos[:, k, 0] = x
            pos[:, k, 1] = y
            yaw[:, k] = 0.0 if team_sign > 0 else 3.14159265
            k += 1
    return pos, yaw


def formation_targets(env: TacticsEnv) -> torch.Tensor:
    """World-frame target for every player [E, P, 2]. Lead target is ignored (env chases ball)."""
    e, n, device = env.num_envs, env.n, env.device
    tgt = torch.zeros(e, env.n_players, 2, device=device)
    ball = env.ball_pos
    for team, sign, sl, gk in ((0, 1.0, slice(0, n), env.gk_a), (1, -1.0, slice(n, 2 * n), env.gk_b)):
        own_goal = torch.zeros(e, 2, device=device)
        own_goal[:, 0] = -sign * env.half_l
        v = ball - own_goal
        t = ((env.pos[:, gk] - own_goal) * v).sum(-1) / (v.pow(2).sum(-1) + 1e-6)
        t = t.clamp(0.15, 0.55)
        gk_tgt = own_goal + t.unsqueeze(-1) * v
        if sign > 0:
            gk_tgt[:, 0] = gk_tgt[:, 0].clamp(-env.half_l + 0.4, -env.half_l + env.pen_l)
        else:
            gk_tgt[:, 0] = gk_tgt[:, 0].clamp(env.half_l - env.pen_l, env.half_l - 0.4)
        tgt[:, gk] = torch.where(env.alive[:, gk].unsqueeze(-1), gk_tgt, tgt[:, gk])
        attack_x = ball[:, 0] * sign
        push = (0.35 + 0.25 * (attack_x / env.half_l).clamp(-1, 1)).unsqueeze(-1)
        for ei in range(e):
            field = [sl.start + j for j in range(env.n_field) if bool(env.alive[ei, sl.start + j])]
            counts_e = line_counts(len(field))
            k = 0
            for li, cnt in enumerate(counts_e):
                back = 0.22 + 0.55 * (li / max(len(counts_e) - 1, 1))
                x_home = -sign * env.half_l + sign * (back * 1.6 * env.half_l)
                x = (1 - push[ei, 0]) * x_home + push[ei, 0] * ball[ei, 0]
                x = float(x.clamp(-env.half_l + 1.0, env.half_l - 1.0))
                ys = torch.linspace(-0.7 * env.half_w, 0.7 * env.half_w, cnt, device=device) if cnt > 1 else torch.zeros(1, device=device)
                for y0 in ys:
                    y = 0.65 * y0 + 0.35 * ball[ei, 1]
                    y = y.clamp(-env.half_w + 0.4, env.half_w - 0.4)
                    tgt[ei, field[k], 0] = x
                    tgt[ei, field[k], 1] = y
                    k += 1
    return tgt


def _lane_clear(env: TacticsEnv, src: torch.Tensor, dst: torch.Tensor, opp: torch.Tensor, width: float, opp_alive: torch.Tensor = None) -> torch.Tensor:
    """src,dst [E,2], opp [E, n_opp, 2] -> [E] bool."""
    seg = dst - src
    seg_len = torch.linalg.norm(seg, dim=-1).clamp(min=1e-6)
    rel = opp - src.unsqueeze(1)
    t = (rel * seg.unsqueeze(1)).sum(-1) / (seg_len.square() + 1e-6).unsqueeze(-1)
    t = t.clamp(0, 1)
    closest = src.unsqueeze(1) + t.unsqueeze(-1) * seg.unsqueeze(1)
    d = torch.linalg.norm(opp - closest, dim=-1)
    if opp_alive is not None:
        d = torch.where(opp_alive, d, torch.full_like(d, 1e6))
    return (d.min(dim=-1).values > width) & (seg_len > 1.2)


def choose_pass_or_shoot(env: TacticsEnv) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns shoot [E,P] bool (True=shoot), pass_to [E,P] long."""
    e, p, n = env.num_envs, env.n_players, env.n
    device = env.device
    shoot = torch.ones(e, p, dtype=torch.bool, device=device)
    pass_to = torch.zeros(e, p, dtype=torch.long, device=device)
    cfg = env.cfg.get("rules", {})
    lane_w = float(cfg.get("pass_lane_width", 0.55))
    pass_min_forward_x = float(cfg.get("pass_min_forward_x", 0.2))
    shoot_x = float(cfg.get("shoot_when_attack_x", 0.55))
    opp_goal_a = torch.tensor([env.half_l, 0.0], device=device)
    opp_goal_b = torch.tensor([-env.half_l, 0.0], device=device)

    for team in (0, 1):
        sl = slice(0, n) if team == 0 else slice(n, 2 * n)
        opp_sl = slice(n, 2 * n) if team == 0 else slice(0, n)
        gk = env.gk_a if team == 0 else env.gk_b
        sign = 1.0 if team == 0 else -1.0
        opp_goal = opp_goal_a if team == 0 else opp_goal_b
        lead_local = env.lead[:, sl].float().argmax(dim=-1)
        lead = lead_local + sl.start
        idx = torch.arange(e, device=device)
        lead_pos = env.pos[idx, lead]
        attack_x = env.ball_pos[:, 0] * sign
        prefer_shoot = attack_x > shoot_x * env.half_l

        best_i = torch.full((e,), gk, dtype=torch.long, device=device)
        best_score = torch.full((e,), -1e6, device=device)
        for j in range(sl.start, sl.stop):
            if j == gk:
                continue
            mate = env.pos[:, j]
            forward = ((mate - lead_pos) * (opp_goal - lead_pos)).sum(-1)
            forward_x = (mate[:, 0] - lead_pos[:, 0]) * sign
            sep = torch.linalg.norm(mate - lead_pos, dim=-1)
            clear = _lane_clear(env, env.ball_pos, mate, env.pos[:, opp_sl], lane_w, env.alive[:, opp_sl])
            not_self = lead != j
            score = forward + 0.3 * sep
            score = torch.where(
                clear & not_self & env.alive[:, j] & (sep > 1.5) & (forward_x > pass_min_forward_x),
                score,
                torch.full_like(score, -1e6),
            )
            better = score > best_score
            best_score = torch.where(better, score, best_score)
            best_i = torch.where(better, torch.full((e,), j, device=device, dtype=torch.long), best_i)

        do_pass = (~prefer_shoot) & (best_score > -1e5)
        idx = torch.arange(e, device=device)
        shoot[idx, lead] = ~do_pass
        pass_to[idx, lead] = best_i
    return shoot, pass_to


def goto_targets(env: TacticsEnv, targets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Turn target points into body-frame velocity commands [E,P,2] and yaw_rate [E,P]."""
    delta = targets - env.pos
    dist = torch.linalg.norm(delta, dim=-1).clamp(min=1e-6)
    want_yaw = torch.atan2(delta[..., 1], delta[..., 0])
    yaw_err = wrap_angle(want_yaw - env.yaw)
    speed = (dist / 2.0).clamp(0, 1.0)
    vel_body = torch.zeros_like(delta)
    vel_body[..., 0] = speed
    yaw_rate = (yaw_err / env.w_lim).clamp(-1, 1)
    return vel_body, yaw_rate


class RuleTactics:
    def act(self, env: TacticsEnv):
        targets = formation_targets(env)
        vel_body, yaw_rate = goto_targets(env, targets)
        shoot, pass_to = choose_pass_or_shoot(env)
        return vel_body, yaw_rate, shoot, pass_to, targets
