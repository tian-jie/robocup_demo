"""Portable observation contract for the T1 vision-kick policy.

This module is the shared spec for approach A (Python) and later B (C++).
Keep the layout, joint order, and default pose identical to rl_play/code/play_mujoco.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

NUM_OBS = 58
NUM_ACTIONS = 15
NUM_STACK = 50
POLICY_HZ = 50.0
CLIP_ACTIONS = 1.0
ACTION_SCALE = 1.0
BALL_DELAY_STEPS = 6

# MuJoCo actuator order in rl_play/code/resources/T1.xml
JOINT_NAMES: Tuple[str, ...] = (
    "Head_yaw",
    "Head_pitch",
    "Waist",
    "Left_Hip_Pitch",
    "Left_Hip_Roll",
    "Left_Hip_Yaw",
    "Left_Knee_Pitch",
    "Left_Ankle_Pitch",
    "Left_Ankle_Roll",
    "Right_Hip_Pitch",
    "Right_Hip_Roll",
    "Right_Hip_Yaw",
    "Right_Knee_Pitch",
    "Right_Ankle_Pitch",
    "Right_Ankle_Roll",
)

# Matches envs/T1.yaml init_state.default_joint_angles
_DEFAULT_BY_SUBSTRING = (
    ("Hip_Pitch", -0.2),
    ("Knee_Pitch", 0.4),
    ("Ankle_Pitch", -0.25),
)


def default_dof_pos() -> np.ndarray:
    pos = np.zeros(NUM_ACTIONS, dtype=np.float32)
    for i, name in enumerate(JOINT_NAMES):
        for key, value in _DEFAULT_BY_SUBSTRING:
            if key in name:
                pos[i] = value
                break
    return pos


def pd_gains() -> Tuple[np.ndarray, np.ndarray]:
    """Returns (kp, kd) for JOINT_NAMES. Matches envs/T1.yaml control gains."""
    kp = np.zeros(NUM_ACTIONS, dtype=np.float32)
    kd = np.zeros(NUM_ACTIONS, dtype=np.float32)
    for i, name in enumerate(JOINT_NAMES):
        if "Head" in name:
            kp[i], kd[i] = 50.0, 1.0
        elif "Waist" in name:
            kp[i], kd[i] = 200.0, 5.0
        elif "Ankle" in name:
            kp[i], kd[i] = 50.0, 1.0
        else:
            kp[i], kd[i] = 200.0, 5.0
    return kp, kd


def projected_gravity_from_rpy(roll: float, pitch: float, _yaw: float) -> np.ndarray:
    """Body-frame gravity direction from IMU RPY (roll, pitch, yaw)."""
    sp = np.sin(pitch)
    cp = np.cos(pitch)
    sr = np.sin(roll)
    cr = np.cos(roll)
    return np.array([-sp, sr * cp, cr * cp], dtype=np.float32)


def rotate_xy_to_robot(dx: float, dy: float, yaw: float) -> np.ndarray:
    """Field-frame (dx, dy) -> robot frame, same as play_mujoco.py."""
    c = np.cos(yaw)
    s = np.sin(yaw)
    return np.array([c * dx + s * dy, -s * dx + c * dy], dtype=np.float32)


@dataclass
class PolicyInputs:
    projected_gravity: np.ndarray
    base_ang_vel: np.ndarray
    relative_ball_xy: np.ndarray
    ball_in_view: float
    relative_goal_xy: np.ndarray
    base_yaw: float
    dof_pos: np.ndarray
    dof_vel: np.ndarray
    last_action: np.ndarray


def build_obs(inputs: PolicyInputs) -> np.ndarray:
    obs = np.zeros(NUM_OBS, dtype=np.float32)
    obs[0:3] = inputs.projected_gravity
    obs[3:6] = inputs.base_ang_vel
    obs[6:8] = inputs.relative_ball_xy
    obs[8] = inputs.ball_in_view
    obs[9:11] = inputs.relative_goal_xy
    obs[11] = np.cos(inputs.base_yaw)
    obs[12] = np.sin(inputs.base_yaw)
    obs[13:28] = inputs.dof_pos - default_dof_pos()
    obs[28:43] = inputs.dof_vel * 0.1
    obs[43:58] = inputs.last_action
    return obs


def extract_policy_dofs(
    serial_q: Sequence[float],
    serial_dq: Sequence[float],
    parallel_q: Sequence[float],
    parallel_dq: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Map Booster LowState arrays onto the 15 policy joints.

    Preferred layout used by this demo's brain: serial[0:2] = head yaw/pitch,
    parallel[0:13] = waist + legs in MuJoCo order.
    """
    q = np.zeros(NUM_ACTIONS, dtype=np.float32)
    dq = np.zeros(NUM_ACTIONS, dtype=np.float32)
    if len(serial_q) >= 2 and len(parallel_q) >= 13:
        q[0:2] = np.asarray(serial_q[:2], dtype=np.float32)
        dq[0:2] = np.asarray(serial_dq[:2], dtype=np.float32)
        q[2:15] = np.asarray(parallel_q[:13], dtype=np.float32)
        dq[2:15] = np.asarray(parallel_dq[:13], dtype=np.float32)
        return q, dq
    if len(parallel_q) >= NUM_ACTIONS:
        q[:] = np.asarray(parallel_q[:NUM_ACTIONS], dtype=np.float32)
        dq[:] = np.asarray(parallel_dq[:NUM_ACTIONS], dtype=np.float32)
        return q, dq
    combined_q = list(serial_q) + list(parallel_q)
    combined_dq = list(serial_dq) + list(parallel_dq)
    n = min(NUM_ACTIONS, len(combined_q))
    q[:n] = np.asarray(combined_q[:n], dtype=np.float32)
    dq[:n] = np.asarray(combined_dq[:n], dtype=np.float32)
    return q, dq


class ObsHistory:
    def __init__(self, ball_delay_steps: int = BALL_DELAY_STEPS):
        self.stacked = np.zeros((NUM_STACK, NUM_OBS), dtype=np.float32)
        self.ball_buffer = np.zeros((max(ball_delay_steps, 1), 3), dtype=np.float32)
        self.ball_delay_steps = max(ball_delay_steps, 1)
        self.initialized = False

    def reset(self) -> None:
        self.stacked[:] = 0.0
        self.ball_buffer[:] = 0.0
        self.initialized = False

    def push_ball(self, relative_xy: np.ndarray, in_view: float) -> np.ndarray:
        self.ball_buffer[1:] = self.ball_buffer[:-1]
        self.ball_buffer[0, 0:2] = relative_xy
        self.ball_buffer[0, 2] = in_view
        return self.ball_buffer[-1].copy()

    def push_obs(self, obs: np.ndarray) -> np.ndarray:
        if not self.initialized:
            self.stacked[:] = obs[np.newaxis, :]
            self.initialized = True
        else:
            self.stacked[1:] = self.stacked[:-1]
            self.stacked[0] = obs
        return self.stacked


def action_to_dof_targets(action: Iterable[float]) -> np.ndarray:
    clipped = np.clip(np.asarray(list(action), dtype=np.float32), -CLIP_ACTIONS, CLIP_ACTIONS)
    if clipped.shape[0] != NUM_ACTIONS:
        raise ValueError(f"expected {NUM_ACTIONS} actions, got {clipped.shape[0]}")
    return default_dof_pos() + ACTION_SCALE * clipped


def _self_check() -> None:
    obs = build_obs(
        PolicyInputs(
            projected_gravity=np.array([0, 0, -1], dtype=np.float32),
            base_ang_vel=np.zeros(3, dtype=np.float32),
            relative_ball_xy=np.array([1.0, 0.0], dtype=np.float32),
            ball_in_view=1.0,
            relative_goal_xy=np.array([7.0, 0.0], dtype=np.float32),
            base_yaw=0.0,
            dof_pos=default_dof_pos(),
            dof_vel=np.zeros(NUM_ACTIONS, dtype=np.float32),
            last_action=np.zeros(NUM_ACTIONS, dtype=np.float32),
        )
    )
    assert obs.shape == (NUM_OBS,)
    assert abs(float(obs[11]) - 1.0) < 1e-5
    assert abs(float(obs[8]) - 1.0) < 1e-5
    targets = action_to_dof_targets(np.zeros(NUM_ACTIONS))
    assert np.allclose(targets, default_dof_pos())
    q, dq = extract_policy_dofs([0.1, 0.2], [0, 0], list(range(13)), [0] * 13)
    assert abs(q[0] - 0.1) < 1e-6 and abs(q[2] - 0.0) < 1e-6 and abs(q[14] - 12) < 1e-6


if __name__ == "__main__":
    _self_check()
    print("obs_contract self-check ok")
