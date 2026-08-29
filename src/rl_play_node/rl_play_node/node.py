"""Python ROS2 runtime for the T1 rl_play policy (approach A)."""

from __future__ import annotations

import glob
import os
from typing import Optional

import numpy as np
import rclpy
from booster_interface.msg import LowCmd, LowState, MotorCmd
from geometry_msgs.msg import Point, Pose2D
from rclpy.node import Node
from std_msgs.msg import Bool, Float64MultiArray, String

from rl_play_node.obs_contract import (
    NUM_ACTIONS,
    POLICY_HZ,
    ObsHistory,
    PolicyInputs,
    action_to_dof_targets,
    build_obs,
    extract_policy_dofs,
    pd_gains,
    projected_gravity_from_rpy,
    rotate_xy_to_robot,
)
from rl_play_node.policy import PolicyRunner


def _suffix(robot_name: str) -> str:
    return f"/{robot_name}" if robot_name else ""


class RLPlayNode(Node):
    def __init__(self):
        super().__init__("rl_play_node")
        self.declare_parameter("robot_name", "")
        self.declare_parameter("checkpoint", "")
        self.declare_parameter("device", "cpu")
        self.declare_parameter("publish_low_cmd", True)
        self.declare_parameter("infer_when_disabled", False)
        self.declare_parameter("control_hz", POLICY_HZ)

        robot_name = self.get_parameter("robot_name").get_parameter_value().string_value
        suffix = _suffix(robot_name)
        checkpoint = self.get_parameter("checkpoint").get_parameter_value().string_value
        if not checkpoint:
            checkpoint = self._default_checkpoint()

        self.publish_low_cmd = self._as_bool("publish_low_cmd", True)
        self.infer_when_disabled = self._as_bool("infer_when_disabled", False)
        hz = float(self.get_parameter("control_hz").value)

        self.enabled = False
        self.ball_known = False
        self.field_length = 14.0
        self.robot_xyyaw = np.zeros(3, dtype=np.float32)
        self.ball_xy = np.zeros(2, dtype=np.float32)
        self.last_action = np.zeros(NUM_ACTIONS, dtype=np.float32)
        self.history = ObsHistory()
        self.kp, self.kd = pd_gains()
        self._last_serial_len = 0
        self._last_parallel_len = 0
        self._last_q = None
        self._last_dq = None
        self._last_rpy = np.zeros(3, dtype=np.float32)
        self._last_gyro = np.zeros(3, dtype=np.float32)
        self._have_low_state = False
        self._have_pose = False
        self.was_enabled = False

        try:
            self.policy = PolicyRunner(checkpoint, self.get_parameter("device").value)
            self.get_logger().info(f"Loaded rl_play checkpoint: {checkpoint}")
        except Exception as exc:
            self.policy = PolicyRunner(None)
            self.get_logger().error(f"Policy not loaded ({exc}); publishing zero actions")

        self.sub_enable = self.create_subscription(Bool, f"/booster_soccer/rl_play/enable{suffix}", self._on_enable, 10)
        self.sub_ball_known = self.create_subscription(Bool, f"/booster_soccer/ball_known{suffix}", self._on_ball_known, 10)
        self.sub_pose = self.create_subscription(Pose2D, f"/booster_soccer/robot_pose{suffix}", self._on_pose, 10)
        self.sub_ball = self.create_subscription(Point, f"/booster_soccer/ball_position{suffix}", self._on_ball, 10)
        self.sub_field = self.create_subscription(
            Float64MultiArray, f"/booster_soccer/field_dimensions{suffix}", self._on_field, 10
        )
        self.sub_low = self.create_subscription(LowState, f"/low_state{suffix}", self._on_low_state, 10)

        self.pub_cmd = self.create_publisher(LowCmd, f"/low_cmd{suffix}", 10)
        self.pub_status = self.create_publisher(String, f"/booster_soccer/rl_play/status{suffix}", 10)
        self.pub_obs = self.create_publisher(Float64MultiArray, f"/booster_soccer/rl_play/obs{suffix}", 10)

        self.timer = self.create_timer(1.0 / max(hz, 1.0), self._on_timer)
        self.get_logger().info(
            f"rl_play_node ready publish_low_cmd={self.publish_low_cmd} hz={hz} suffix='{suffix}'"
        )

    def _as_bool(self, name: str, default: bool) -> bool:
        try:
            value = self.get_parameter(name).value
        except Exception:
            return default
        if isinstance(value, bool):
            return value
        return str(value).lower() in ("1", "true", "yes", "on")

    def _default_checkpoint(self) -> str:
        roots = [os.getcwd(), os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 6)))]
        code_dirs = []
        for root in roots:
            cur = root
            for _ in range(8):
                code_dirs.append(os.path.join(cur, "rl_play", "code"))
                parent = os.path.dirname(cur)
                if parent == cur:
                    break
                cur = parent
        seen = set()
        for code_dir in code_dirs:
            if code_dir in seen:
                continue
            seen.add(code_dir)
            for sub in ("models", "logs"):
                root = os.path.join(code_dir, sub)
                preferred = os.path.join(root, "model.pth")
                if os.path.isfile(preferred):
                    return preferred
                hits = glob.glob(os.path.join(root, "**", "*.pth"), recursive=True)
                if hits:
                    return sorted(hits, key=os.path.getmtime)[-1]
        return os.path.join(os.getcwd(), "rl_play", "code", "models", "model.pth")

    def _on_enable(self, msg: Bool) -> None:
        self.enabled = bool(msg.data)

    def _on_ball_known(self, msg: Bool) -> None:
        self.ball_known = bool(msg.data)

    def _on_pose(self, msg: Pose2D) -> None:
        self.robot_xyyaw = np.array([msg.x, msg.y, msg.theta], dtype=np.float32)
        self._have_pose = True

    def _on_ball(self, msg: Point) -> None:
        self.ball_xy = np.array([msg.x, msg.y], dtype=np.float32)

    def _on_field(self, msg: Float64MultiArray) -> None:
        if msg.data:
            self.field_length = float(msg.data[0])

    def _on_low_state(self, msg: LowState) -> None:
        serial_q = [m.q for m in msg.motor_state_serial]
        serial_dq = [m.dq for m in msg.motor_state_serial]
        parallel_q = [m.q for m in msg.motor_state_parallel]
        parallel_dq = [m.dq for m in msg.motor_state_parallel]
        self._last_serial_len = len(serial_q)
        self._last_parallel_len = len(parallel_q)
        self._last_q, self._last_dq = extract_policy_dofs(serial_q, serial_dq, parallel_q, parallel_dq)
        if msg.imu_state.rpy:
            self._last_rpy = np.asarray(msg.imu_state.rpy, dtype=np.float32)
        if msg.imu_state.gyro:
            self._last_gyro = np.asarray(msg.imu_state.gyro, dtype=np.float32)
        self._have_low_state = True

    def _status(self, text: str) -> None:
        msg = String()
        msg.data = text
        self.pub_status.publish(msg)

    def _on_timer(self) -> None:
        if self.enabled and not self.was_enabled:
            self.history.reset()
            self.last_action[:] = 0.0
        self.was_enabled = self.enabled

        if not self.enabled and not self.infer_when_disabled:
            self._status("idle")
            return
        if not self._have_low_state or not self._have_pose:
            self._status("waiting_sensors")
            return

        yaw = float(self.robot_xyyaw[2])
        rel_ball = rotate_xy_to_robot(
            float(self.ball_xy[0] - self.robot_xyyaw[0]),
            float(self.ball_xy[1] - self.robot_xyyaw[1]),
            yaw,
        )
        goal_x = self.field_length / 2.0
        rel_goal = rotate_xy_to_robot(goal_x - float(self.robot_xyyaw[0]), 0.0 - float(self.robot_xyyaw[1]), yaw)
        delayed_ball = self.history.push_ball(rel_ball, 1.0 if self.ball_known else 0.0)

        obs = build_obs(
            PolicyInputs(
                projected_gravity=projected_gravity_from_rpy(
                    float(self._last_rpy[0]), float(self._last_rpy[1]), float(self._last_rpy[2])
                ),
                base_ang_vel=self._last_gyro,
                relative_ball_xy=delayed_ball[0:2],
                ball_in_view=float(delayed_ball[2]),
                relative_goal_xy=rel_goal,
                base_yaw=yaw,
                dof_pos=self._last_q,
                dof_vel=self._last_dq,
                last_action=self.last_action,
            )
        )
        stacked = self.history.push_obs(obs)
        action = self.policy.infer(obs, stacked)
        self.last_action = np.clip(action, -1.0, 1.0)

        obs_msg = Float64MultiArray()
        obs_msg.data = [float(x) for x in obs]
        self.pub_obs.publish(obs_msg)

        if self.enabled and self.publish_low_cmd and self.policy.model is not None:
            self._publish_low_cmd(action_to_dof_targets(self.last_action))
            self._status("running")
        elif self.enabled and self.policy.model is None:
            self._status("no_policy")
        elif self.enabled:
            self._status("running_no_cmd")
        else:
            self._status("infer_disabled")

    def _publish_low_cmd(self, q_des: np.ndarray) -> None:
        cmd = LowCmd()
        cmd.cmd_type = LowCmd.CMD_TYPE_PARALLEL
        n = self._last_serial_len + self._last_parallel_len
        if n <= 0:
            n = NUM_ACTIONS
        motors = []
        for i in range(n):
            m = MotorCmd()
            m.mode = 0
            if i < NUM_ACTIONS:
                m.q = float(q_des[i])
                m.dq = 0.0
                m.tau = 0.0
                m.kp = float(self.kp[i])
                m.kd = float(self.kd[i])
                m.weight = 1.0
            else:
                m.q = 0.0
                m.dq = 0.0
                m.tau = 0.0
                m.kp = 0.0
                m.kd = 0.0
                m.weight = 0.0
            motors.append(m)
        cmd.motor_cmd = motors
        self.pub_cmd.publish(cmd)


def main(args: Optional[list] = None) -> None:
    rclpy.init(args=args)
    node = RLPlayNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
