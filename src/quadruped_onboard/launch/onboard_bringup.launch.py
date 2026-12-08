"""One-command launch for onboard telemetry acquisition, optional lidar, trial logging, and inference.

Design guarantees:
  - Lidar is controlled by `enable_lidar:=false|true`; disabling or unplugging lidar never affects
    chassis telemetry, IMU, or trial recording.
  - `inference_node` runs as an independent process; closing or crashing it never interrupts
    chassis acquisition or trial recording.
  - Defaults to `source_mode:=mock` and `model_type:=placeholder` for safe first-run verification.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _maybe_include_lidar(context, *args, **kwargs):
    if LaunchConfiguration('enable_lidar').perform(context).strip().lower() != 'true':
        return [LogInfo(msg='[onboard_bringup] Lidar disabled (enable_lidar:=false). Chassis/IMU/recording continue normally.')]

    lidar_pkg = LaunchConfiguration('lidar_launch_pkg').perform(context).strip()
    lidar_file = LaunchConfiguration('lidar_launch_file').perform(context).strip()
    try:
        share_dir = get_package_share_directory(lidar_pkg)
    except Exception as exc:
        return [LogInfo(
            msg=f'[onboard_bringup] Lidar package "{lidar_pkg}" not found ({exc}); continuing WITHOUT lidar.'
        )]

    candidates = [
        os.path.join(share_dir, 'launch_ROS2', lidar_file),
        os.path.join(share_dir, 'launch', lidar_file),
    ]
    for path in candidates:
        if os.path.exists(path):
            return [
                LogInfo(msg=f'[onboard_bringup] Starting lidar driver: {path}'),
                IncludeLaunchDescription(PythonLaunchDescriptionSource(path)),
            ]
    return [LogInfo(
        msg=f'[onboard_bringup] Lidar launch file "{lidar_file}" not found in {candidates}; continuing WITHOUT lidar.'
    )]


def generate_launch_description():
    pkg_share = get_package_share_directory('quadruped_onboard')
    default_params = os.path.join(pkg_share, 'config', 'onboard_params.yaml')

    params_file = LaunchConfiguration('params_file')
    use_sim_time = LaunchConfiguration('use_sim_time')
    source_mode = LaunchConfiguration('source_mode')
    serial_port = LaunchConfiguration('serial_port')
    baudrate = LaunchConfiguration('baudrate')
    mock_gait = LaunchConfiguration('mock_gait')
    mock_payload_kg = LaunchConfiguration('mock_payload_kg')
    mock_fault_mode = LaunchConfiguration('mock_fault_mode')
    mock_fault_severity = LaunchConfiguration('mock_fault_severity')

    enable_lidar = LaunchConfiguration('enable_lidar')
    enable_logger = LaunchConfiguration('enable_logger')
    auto_record = LaunchConfiguration('auto_record')
    output_root = LaunchConfiguration('output_root')
    trial_id = LaunchConfiguration('trial_id')
    operating_condition = LaunchConfiguration('operating_condition')
    record_duration_sec = LaunchConfiguration('record_duration_sec')
    record_rosbag2 = LaunchConfiguration('record_rosbag2')

    enable_inference = LaunchConfiguration('enable_inference')
    model_type = LaunchConfiguration('model_type')
    artifact_path = LaunchConfiguration('artifact_path')
    window_length = LaunchConfiguration('window_length')

    telemetry_node = Node(
        package='quadruped_onboard',
        executable='stm32_telemetry_node',
        name='stm32_telemetry_node',
        output='screen',
        parameters=[
            params_file,
            {
                'use_sim_time': ParameterValue(use_sim_time, value_type=bool),
                'source_mode': source_mode,
                'serial_port': serial_port,
                'baudrate': ParameterValue(baudrate, value_type=int),
                'mock_gait': mock_gait,
                'mock_payload_kg': ParameterValue(mock_payload_kg, value_type=float),
                'mock_fault_mode': mock_fault_mode,
                'mock_fault_severity': ParameterValue(mock_fault_severity, value_type=float),
            },
        ],
    )

    trial_logger_node = Node(
        package='quadruped_onboard',
        executable='trial_logger_node',
        name='trial_logger_node',
        condition=IfCondition(enable_logger),
        output='screen',
        parameters=[
            params_file,
            {
                'use_sim_time': ParameterValue(use_sim_time, value_type=bool),
                'output_root': output_root,
                'source_mode': source_mode,
                'auto_start': ParameterValue(auto_record, value_type=bool),
                'default_trial_id': trial_id,
                'default_gait_or_action': mock_gait,
                'default_payload_kg': ParameterValue(mock_payload_kg, value_type=float),
                'default_operating_condition': operating_condition,
                'max_duration_sec': ParameterValue(record_duration_sec, value_type=float),
                'record_rosbag2': ParameterValue(record_rosbag2, value_type=bool),
                'enable_lidar': ParameterValue(enable_lidar, value_type=bool),
            },
        ],
    )

    inference_node = Node(
        package='quadruped_onboard',
        executable='inference_node',
        name='inference_node',
        condition=IfCondition(enable_inference),
        output='screen',
        parameters=[
            params_file,
            {
                'use_sim_time': ParameterValue(use_sim_time, value_type=bool),
                'model_type': model_type,
                'artifact_path': artifact_path,
                'window_length': ParameterValue(window_length, value_type=int),
            },
        ],
    )

    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_params),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('source_mode', default_value='mock', description='mock or serial'),
        DeclareLaunchArgument('serial_port', default_value='/dev/ttyUSB0'),
        DeclareLaunchArgument('baudrate', default_value='460800'),
        DeclareLaunchArgument('mock_gait', default_value='mixed'),
        DeclareLaunchArgument('mock_payload_kg', default_value='2.0'),
        DeclareLaunchArgument('mock_fault_mode', default_value='none'),
        DeclareLaunchArgument('mock_fault_severity', default_value='0.0'),
        DeclareLaunchArgument('enable_lidar', default_value='false', description='Optional lidar driver toggle'),
        DeclareLaunchArgument('lidar_launch_pkg', default_value='livox_ros_driver2'),
        DeclareLaunchArgument('lidar_launch_file', default_value='msg_MID360_launch.py'),
        DeclareLaunchArgument('enable_logger', default_value='true'),
        DeclareLaunchArgument('auto_record', default_value='false', description='Auto-start trial recording on launch'),
        DeclareLaunchArgument('output_root', default_value='bags'),
        DeclareLaunchArgument('trial_id', default_value=''),
        DeclareLaunchArgument('operating_condition', default_value='normal'),
        DeclareLaunchArgument('record_duration_sec', default_value='0.0', description='0 = manual stop'),
        DeclareLaunchArgument('record_rosbag2', default_value='true'),
        DeclareLaunchArgument('enable_inference', default_value='true'),
        DeclareLaunchArgument('model_type', default_value='placeholder', description='placeholder | artifact | custom'),
        DeclareLaunchArgument('artifact_path', default_value=''),
        DeclareLaunchArgument('window_length', default_value='50'),
        OpaqueFunction(function=_maybe_include_lidar),
        telemetry_node,
        trial_logger_node,
        inference_node,
    ])
