from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("robot_name", default_value=""),
            DeclareLaunchArgument("checkpoint", default_value=""),
            DeclareLaunchArgument("device", default_value="cpu"),
            DeclareLaunchArgument("publish_low_cmd", default_value="true"),
            DeclareLaunchArgument("sim", default_value="false"),
            Node(
                package="rl_play_node",
                executable="rl_play_node.py",
                output="screen",
                parameters=[
                    {
                        "robot_name": LaunchConfiguration("robot_name"),
                        "checkpoint": LaunchConfiguration("checkpoint"),
                        "device": LaunchConfiguration("device"),
                        "publish_low_cmd": LaunchConfiguration("publish_low_cmd"),
                        "use_sim_time": LaunchConfiguration("sim"),
                    }
                ],
            ),
        ]
    )
