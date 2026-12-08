"""Replay a recorded rosbag2 through the exact same inference_node (no live acquisition)."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory('quadruped_onboard')
    default_params = os.path.join(pkg_share, 'config', 'onboard_params.yaml')

    bag_path = LaunchConfiguration('bag_path')
    params_file = LaunchConfiguration('params_file')
    model_type = LaunchConfiguration('model_type')
    artifact_path = LaunchConfiguration('artifact_path')
    window_length = LaunchConfiguration('window_length')
    playback_rate = LaunchConfiguration('playback_rate')

    inference_node = Node(
        package='quadruped_onboard',
        executable='inference_node',
        name='inference_node',
        output='screen',
        parameters=[
            params_file,
            {
                'use_sim_time': True,
                'model_type': model_type,
                'artifact_path': artifact_path,
                'window_length': ParameterValue(window_length, value_type=int),
            },
        ],
    )

    # Slight delay so inference_node subscriptions are ready before bag playback starts
    bag_play = TimerAction(
        period=1.0,
        actions=[
            ExecuteProcess(
                cmd=[
                    'ros2', 'bag', 'play', bag_path,
                    '--clock',
                    '--rate', playback_rate,
                ],
                output='screen',
            )
        ],
    )

    return LaunchDescription([
        DeclareLaunchArgument('bag_path', description='Path to recorded rosbag2 directory'),
        DeclareLaunchArgument('params_file', default_value=default_params),
        DeclareLaunchArgument('model_type', default_value='placeholder', description='placeholder | artifact | custom'),
        DeclareLaunchArgument('artifact_path', default_value=''),
        DeclareLaunchArgument('window_length', default_value='50'),
        DeclareLaunchArgument('playback_rate', default_value='1.0'),
        inference_node,
        bag_play,
    ])
