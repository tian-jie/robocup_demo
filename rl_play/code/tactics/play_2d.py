"""2D viewer for NvN rule tactics."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

_CODE_ROOT = Path(__file__).resolve().parents[1]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from tactics.env import TacticsEnv, load_cfg
from tactics.rules import RuleTactics


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--players", type=int, default=None, help="Players per team (3/5/7/11). Same code path.")
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args()


def draw_field(ax, env: TacticsEnv):
    from matplotlib.patches import Circle, Rectangle

    hl, hw = env.half_l, env.half_w
    ax.set_xlim(-hl - 1.2, hl + 1.2)
    ax.set_ylim(-hw - 1.0, hw + 1.0)
    ax.set_aspect("equal")
    ax.set_facecolor("#3a8f3a")
    ax.set_title(f"{env.n}v{env.n} rule tactics  last jersey=GK  yellow=lead")
    ax.add_patch(Rectangle((-hl, -hw), 2 * hl, 2 * hw, fill=False, edgecolor="white", lw=2))
    ax.plot([0, 0], [-hw, hw], color="white", lw=1.2)
    ax.add_patch(Circle((0, 0), min(1.5, hw * 0.25), fill=False, edgecolor="white", lw=1.2))
    pw = float(env.env_cfg["penalty_width"])
    ax.add_patch(Rectangle((-hl, -pw / 2), env.pen_l, pw, fill=False, edgecolor="white", lw=1))
    ax.add_patch(Rectangle((hl - env.pen_l, -pw / 2), env.pen_l, pw, fill=False, edgecolor="white", lw=1))
    gh, gd = env.goal_half, env.goal_depth
    ax.add_patch(Rectangle((-hl - gd, -gh), gd, 2 * gh, fill=False, edgecolor="white", lw=3))
    ax.add_patch(Rectangle((hl, -gh), gd, 2 * gh, fill=False, edgecolor="white", lw=3))


def main():
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrow
    from matplotlib.animation import FuncAnimation

    args = parse_args()
    cfg = load_cfg(args.config or str(Path(__file__).resolve().parent / "config.yaml"))
    cfg["env"]["num_envs"] = 1
    env = TacticsEnv(cfg, device=args.device, players_per_team=args.players)
    rules = RuleTactics()
    env.reset()

    fig, ax = plt.subplots(figsize=(12, 8))
    draw_field(ax, env)
    n = env.n
    fs = 8 if n <= 5 else (6 if n <= 7 else 5)
    r = env.pr * (1.0 if n <= 5 else 0.75)
    circles, texts, arrows = [], [], [None] * env.n_players
    for i in range(env.n_players):
        team = 0 if i < n else 1
        jers = (i % n) + 1
        color = "navy" if team == 0 and jers == n else ("darkred" if team == 1 and jers == n else ("blue" if team == 0 else "red"))
        c = Circle((0, 0), r, color=color, zorder=5)
        ax.add_patch(c)
        circles.append(c)
        prefix = "B" if team == 0 else "R"
        t = ax.text(0, 0, f"{prefix}{jers}", ha="center", va="center", color="white", fontsize=fs, fontweight="bold", zorder=6)
        texts.append(t)
    ball = Circle((0, 0), env.br, color="orange", zorder=7)
    ax.add_patch(ball)
    lead_ring = Circle((0, 0), r + 0.12, fill=False, edgecolor="yellow", lw=2, zorder=8)
    ax.add_patch(lead_ring)
    intent = ax.text(-env.half_l, env.half_w + 0.35, "", color="white", fontsize=10)

    def step(_):
        vel, yaw_r, shoot, pass_to, _ = rules.act(env)
        _, info = env.step(vel, yaw_r, shoot, pass_to)
        pos = env.pos[0].detach().cpu().numpy()
        yaw = env.yaw[0].detach().cpu().numpy()
        bp = env.ball_pos[0].detach().cpu().numpy()
        lead = info["lead"][0].detach().cpu().numpy()
        alive = info["alive"][0].detach().cpu().numpy()
        for i in range(env.n_players):
            on = bool(alive[i])
            circles[i].set_visible(on)
            texts[i].set_visible(on)
            circles[i].center = (pos[i, 0], pos[i, 1])
            texts[i].set_position((pos[i, 0], pos[i, 1]))
            if arrows[i] is not None:
                arrows[i].remove()
                arrows[i] = None
            if not on:
                continue
            dx, dy = 0.4 * np.cos(yaw[i]), 0.4 * np.sin(yaw[i])
            arrows[i] = FancyArrow(pos[i, 0], pos[i, 1], dx, dy, width=0.03, color="white", zorder=4)
            ax.add_patch(arrows[i])
        ball.center = (bp[0], bp[1])
        if lead[:n].any():
            li = int(np.argmax(lead[:n]))
            lead_ring.set_visible(True)
            lead_ring.center = (pos[li, 0], pos[li, 1])
        else:
            lead_ring.set_visible(False)
        msg = "SHOOT" if info["kick_shoot"][0].any().item() else ("PASS" if info["kick_pass"][0].any().item() else "")
        intent.set_text(msg)
        return circles + texts + [ball, lead_ring, intent]

    anim = FuncAnimation(fig, step, interval=int(env.dt * 1000), blit=False)
    plt.show()
    return anim


if __name__ == "__main__":
    os.chdir(_CODE_ROOT)
    main()
