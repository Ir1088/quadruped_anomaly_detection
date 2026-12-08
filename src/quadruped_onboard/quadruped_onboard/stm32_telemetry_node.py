"""ROS 2 chassis telemetry acquisition node supporting STM32 serial/USB and mock source.

Publishes:
  - /robot/command          (quadruped_telemetry_msgs/msg/RobotCommand)
  - /robot/joints           (quadruped_telemetry_msgs/msg/RobotJoints)
  - /robot/imu              (quadruped_telemetry_msgs/msg/RobotImu)
  - /robot/telemetry_status (quadruped_telemetry_msgs/msg/TelemetryStatus)
Optional standard visualization mirrors:
  - /robot/imu/raw          (sensor_msgs/msg/Imu)
  - /robot/joints/state     (sensor_msgs/msg/JointState)
"""

from __future__ import annotations

from collections import deque
import math
import time
from typing import Deque, List, Optional

from builtin_interfaces.msg import Time as RosTime
import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from sensor_msgs.msg import Imu as StdImu
from sensor_msgs.msg import JointState as StdJointState

from quadruped_onboard.mock_simulator import MockOperatingCondition, MockQuadrupedSimulator
from quadruped_onboard.protocol import (
    DEFAULT_JOINT_NAMES,
    Stm32Frame,
    Stm32ProtocolConfig,
    Stm32StreamParser,
)
from quadruped_telemetry_msgs.msg import (
    RobotCommand,
    RobotImu,
    RobotJoints,
    TelemetryStatus,
)

try:
    import serial  # type: ignore
except ImportError:
    serial = None


def _ns_to_ros_time(ns: int) -> RosTime:
    t = RosTime()
    t.sec = int(ns // 1_000_000_000)
    t.nanosec = int(ns % 1_000_000_000)
    return t


class Stm32TelemetryNode(Node):
    """Acquire STM32 serial or simulated telemetry and publish unified ROS 2 topics."""

    def __init__(self) -> None:
        super().__init__('stm32_telemetry_node')

        # Source & serial parameters
        self.declare_parameter('source_mode', 'mock')  # 'mock' or 'serial'
        self.declare_parameter('serial_port', '/dev/ttyUSB0')
        self.declare_parameter('baudrate', 460800)
        self.declare_parameter('serial_poll_hz', 200.0)
        self.declare_parameter('reconnect_interval_sec', 2.0)

        # Protocol & unit/axis configuration
        self.declare_parameter('joint_names', list(DEFAULT_JOINT_NAMES))
        self.declare_parameter('joint_wire_order', [0, 1, 2, 3, 4, 5, 6, 7])
        self.declare_parameter('joint_signs', [1.0] * 8)
        self.declare_parameter('joint_angle_scale', 1.0)
        self.declare_parameter('joint_velocity_scale', 1.0)
        self.declare_parameter('current_scale', 1.0)
        self.declare_parameter('imu_angle_scale', 1.0)
        self.declare_parameter('imu_gyro_scale', 1.0)
        self.declare_parameter('imu_accel_scale', 1.0)
        self.declare_parameter('imu_axis_signs', [1.0, 1.0, 1.0])
        self.declare_parameter('base_frame_id', 'base_link')
        self.declare_parameter('imu_frame_id', 'imu_link')
        self.declare_parameter('clock_source', 'stm32_tim')

        # Health monitoring & standard mirror options
        self.declare_parameter('stale_timeout_sec', 0.25)
        self.declare_parameter('disconnect_timeout_sec', 1.0)
        self.declare_parameter('status_rate_hz', 2.0)
        self.declare_parameter('publish_standard_mirrors', True)

        # Mock operating condition parameters (dynamically updateable via ros2 param set)
        self.declare_parameter('mock_rate_hz', 50.0)
        self.declare_parameter('mock_seed', 42)
        self.declare_parameter('mock_gait', 'mixed')
        self.declare_parameter('mock_payload_kg', 2.0)
        self.declare_parameter('mock_cmd_vx', 0.45)
        self.declare_parameter('mock_cmd_vy', 0.0)
        self.declare_parameter('mock_cmd_wz', 0.0)
        self.declare_parameter('mock_fault_mode', 'none')
        self.declare_parameter('mock_fault_severity', 0.0)
        self.declare_parameter('mock_drop_rate', 0.0)
        self.declare_parameter('mock_stale_joints', False)

        self.source_mode = str(self.get_parameter('source_mode').value).strip().lower()
        self.serial_port_path = str(self.get_parameter('serial_port').value)
        self.baudrate = int(self.get_parameter('baudrate').value)
        self.base_frame_id = str(self.get_parameter('base_frame_id').value)
        self.imu_frame_id = str(self.get_parameter('imu_frame_id').value)
        self.stale_timeout_sec = float(self.get_parameter('stale_timeout_sec').value)
        self.disconnect_timeout_sec = float(self.get_parameter('disconnect_timeout_sec').value)
        self.publish_standard_mirrors = bool(self.get_parameter('publish_standard_mirrors').value)

        self.protocol_cfg = Stm32ProtocolConfig(
            joint_names=[str(x) for x in self.get_parameter('joint_names').value],
            joint_wire_order=[int(x) for x in self.get_parameter('joint_wire_order').value],
            joint_signs=[float(x) for x in self.get_parameter('joint_signs').value],
            joint_angle_scale=float(self.get_parameter('joint_angle_scale').value),
            joint_velocity_scale=float(self.get_parameter('joint_velocity_scale').value),
            current_scale=float(self.get_parameter('current_scale').value),
            imu_angle_scale=float(self.get_parameter('imu_angle_scale').value),
            imu_gyro_scale=float(self.get_parameter('imu_gyro_scale').value),
            imu_accel_scale=float(self.get_parameter('imu_accel_scale').value),
            imu_axis_signs=[float(x) for x in self.get_parameter('imu_axis_signs').value],
            clock_source=str(self.get_parameter('clock_source').value),
        )
        self.protocol_cfg.validate()
        self.parser = Stm32StreamParser(self.protocol_cfg)

        # Publishers
        self.cmd_pub = self.create_publisher(RobotCommand, '/robot/command', 50)
        self.joints_pub = self.create_publisher(RobotJoints, '/robot/joints', 50)
        self.imu_pub = self.create_publisher(RobotImu, '/robot/imu', 50)
        self.status_pub = self.create_publisher(TelemetryStatus, '/robot/telemetry_status', 10)

        self.std_imu_pub = (
            self.create_publisher(StdImu, '/robot/imu/raw', 50)
            if self.publish_standard_mirrors else None
        )
        self.std_joints_pub = (
            self.create_publisher(StdJointState, '/robot/joints/state', 50)
            if self.publish_standard_mirrors else None
        )

        # State tracking
        self._serial_handle = None
        self._connected = False
        self._last_packet_mono: Optional[float] = None
        self._last_packet_ros = RosTime()
        self._last_cmd_update_ros = RosTime()
        self._last_joints_update_ros = RosTime()
        self._last_imu_update_ros = RosTime()
        self._rx_timestamps: Deque[float] = deque(maxlen=200)
        self._pub_timestamps: Deque[float] = deque(maxlen=200)
        self._host_minus_mcu_offset_us: int = 0
        self._mock_total_rx = 0
        self._mock_dropped = 0
        self._mock_last_seq: Optional[int] = None

        self._simulator: Optional[MockQuadrupedSimulator] = None
        if self.source_mode == 'mock':
            self._init_mock_mode()
        elif self.source_mode == 'serial':
            self._init_serial_mode()
        else:
            raise ValueError(f'Unsupported source_mode: {self.source_mode} (expected mock or serial)')

        status_hz = max(0.5, float(self.get_parameter('status_rate_hz').value))
        self.create_timer(1.0 / status_hz, self._publish_status)
        self.add_on_set_parameters_callback(self._on_param_update)

        self.get_logger().info(
            f'stm32_telemetry_node ready (source_mode={self.source_mode}, '
            f'joints={self.protocol_cfg.joint_names})'
        )

    def _init_mock_mode(self) -> None:
        cond = MockOperatingCondition(
            gait=str(self.get_parameter('mock_gait').value),
            payload_kg=float(self.get_parameter('mock_payload_kg').value),
            cmd_vx=float(self.get_parameter('mock_cmd_vx').value),
            cmd_vy=float(self.get_parameter('mock_cmd_vy').value),
            cmd_wz=float(self.get_parameter('mock_cmd_wz').value),
            fault_mode=str(self.get_parameter('mock_fault_mode').value),
            fault_severity=float(self.get_parameter('mock_fault_severity').value),
            drop_rate=float(self.get_parameter('mock_drop_rate').value),
            stale_joints=bool(self.get_parameter('mock_stale_joints').value),
        )
        rate_hz = max(1.0, float(self.get_parameter('mock_rate_hz').value))
        seed = int(self.get_parameter('mock_seed').value)
        self._simulator = MockQuadrupedSimulator(rate_hz=rate_hz, seed=seed, condition=cond)
        self._connected = True
        self.create_timer(1.0 / rate_hz, self._poll_mock)
        self.get_logger().info(
            f'Mock telemetry active @ {rate_hz:.1f} Hz (gait={cond.gait}, '
            f'payload={cond.payload_kg:.1f} kg, fault={cond.fault_mode}:{cond.fault_severity:.2f})'
        )

    def _init_serial_mode(self) -> None:
        if serial is None:
            self.get_logger().error('pyserial is not installed; serial mode cannot open ports.')
        self._try_open_serial()
        poll_hz = max(10.0, float(self.get_parameter('serial_poll_hz').value))
        reconnect_s = max(0.5, float(self.get_parameter('reconnect_interval_sec').value))
        self.create_timer(1.0 / poll_hz, self._poll_serial)
        self.create_timer(reconnect_s, self._try_open_serial)

    def _try_open_serial(self) -> None:
        if self._serial_handle is not None and getattr(self._serial_handle, 'is_open', False):
            return
        if serial is None:
            return
        try:
            self._serial_handle = serial.Serial(
                port=self.serial_port_path,
                baudrate=self.baudrate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=0.0,
            )
            self._connected = True
            self.get_logger().info(
                f'Opened STM32 serial port {self.serial_port_path} @ {self.baudrate} baud'
            )
        except Exception as exc:
            self._connected = False
            self._serial_handle = None
            self.get_logger().warn(
                f'Waiting for STM32 serial port {self.serial_port_path}: {exc}',
                throttle_duration_sec=5.0,
            )

    def _on_param_update(self, params) -> SetParametersResult:
        if self._simulator is not None:
            c = self._simulator.condition
            for p in params:
                if p.name == 'mock_gait':
                    c.gait = str(p.value)
                elif p.name == 'mock_payload_kg':
                    c.payload_kg = float(p.value)
                elif p.name == 'mock_cmd_vx':
                    c.cmd_vx = float(p.value)
                elif p.name == 'mock_cmd_vy':
                    c.cmd_vy = float(p.value)
                elif p.name == 'mock_cmd_wz':
                    c.cmd_wz = float(p.value)
                elif p.name == 'mock_fault_mode':
                    c.fault_mode = str(p.value)
                elif p.name == 'mock_fault_severity':
                    c.fault_severity = float(p.value)
                elif p.name == 'mock_drop_rate':
                    c.drop_rate = float(p.value)
                elif p.name == 'mock_stale_joints':
                    c.stale_joints = bool(p.value)
        return SetParametersResult(successful=True)

    def _poll_mock(self) -> None:
        if self._simulator is None:
            return
        frame = self._simulator.step()
        if frame is None:
            return
        self._mock_total_rx += 1
        if self._mock_last_seq is not None:
            delta = (frame.frame_seq - ((self._mock_last_seq + 1) & 0xFFFFFFFF)) & 0xFFFFFFFF
            if 0 < delta < 100000:
                self._mock_dropped += delta
        self._mock_last_seq = frame.frame_seq
        self._publish_frame(frame)

    def _poll_serial(self) -> None:
        if self._serial_handle is None or not self._serial_handle.is_open:
            return
        try:
            waiting = int(self._serial_handle.in_waiting)
            if waiting <= 0:
                return
            chunk = self._serial_handle.read(min(waiting, 4096))
            if not chunk:
                return
            for frame in self.parser.feed(chunk):
                self._publish_frame(frame)
        except Exception as exc:
            self.get_logger().error(f'Serial read error on {self.serial_port_path}: {exc}')
            self._connected = False
            try:
                self._serial_handle.close()
            except Exception:
                pass
            self._serial_handle = None

    def _publish_frame(self, frame: Stm32Frame) -> None:
        now_ros = self.get_clock().now().to_msg()
        now_ns = now_ros.sec * 1_000_000_000 + now_ros.nanosec
        now_mono = time.monotonic()

        self._last_packet_mono = now_mono
        self._last_packet_ros = now_ros
        self._rx_timestamps.append(now_mono)
        self._pub_timestamps.append(now_mono)
        self._host_minus_mcu_offset_us = int((now_ns // 1000) - int(frame.mcu_stamp_us))

        if frame.cmd_new and frame.cmd_valid:
            self._last_cmd_update_ros = now_ros
        if frame.joints_new and frame.joints_valid:
            self._last_joints_update_ros = now_ros
        if frame.imu_new and frame.imu_valid:
            self._last_imu_update_ros = now_ros

        joint_names = list(self.protocol_cfg.joint_names)

        # 1. /robot/command
        cmd_msg = RobotCommand()
        cmd_msg.header.stamp = now_ros
        cmd_msg.header.frame_id = self.base_frame_id
        cmd_msg.host_recv_stamp = now_ros
        cmd_msg.mcu_stamp_us = int(frame.mcu_stamp_us)
        cmd_msg.frame_seq = int(frame.frame_seq)
        cmd_msg.clock_source = frame.clock_source
        cmd_msg.mode = int(frame.mode)
        cmd_msg.mode_name = frame.mode_name
        cmd_msg.action_id = int(frame.action_id)
        cmd_msg.speed_level = int(frame.speed_level)
        cmd_msg.cmd_vx = float(frame.cmd_vx)
        cmd_msg.cmd_vy = float(frame.cmd_vy)
        cmd_msg.cmd_wz = float(frame.cmd_wz)
        cmd_msg.joint_names = joint_names
        cmd_msg.target_position_rad = [float(v) for v in frame.target_position_rad]
        cmd_msg.is_new_frame = bool(frame.cmd_new)
        cmd_msg.data_valid = bool(frame.cmd_valid)
        cmd_msg.last_true_update_stamp = self._last_cmd_update_ros
        self.cmd_pub.publish(cmd_msg)

        # 2. /robot/joints (explicitly feedback_current_a, torque_estimated=False)
        j_msg = RobotJoints()
        j_msg.header.stamp = now_ros
        j_msg.header.frame_id = self.base_frame_id
        j_msg.host_recv_stamp = now_ros
        j_msg.mcu_stamp_us = int(frame.mcu_stamp_us)
        j_msg.frame_seq = int(frame.frame_seq)
        j_msg.clock_source = frame.clock_source
        j_msg.joint_names = joint_names
        j_msg.position_rad = [float(v) for v in frame.position_rad]
        j_msg.velocity_rad_s = [float(v) for v in frame.velocity_rad_s]
        j_msg.feedback_current_a = [float(v) for v in frame.feedback_current_a]
        j_msg.joint_valid = [bool(v) for v in frame.joint_valid]
        j_msg.torque_estimated = False
        j_msg.estimated_torque_nm = [float('nan')] * 8
        j_msg.is_new_frame = bool(frame.joints_new)
        j_msg.data_valid = bool(frame.joints_valid)
        j_msg.last_true_update_stamp = self._last_joints_update_ros
        self.joints_pub.publish(j_msg)

        # 3. /robot/imu
        qx, qy, qz, qw = frame.orientation_xyzw
        imu_msg = RobotImu()
        imu_msg.header.stamp = now_ros
        imu_msg.header.frame_id = self.imu_frame_id
        imu_msg.host_recv_stamp = now_ros
        imu_msg.mcu_stamp_us = int(frame.mcu_stamp_us)
        imu_msg.frame_seq = int(frame.frame_seq)
        imu_msg.clock_source = frame.clock_source
        imu_msg.orientation.x = float(qx)
        imu_msg.orientation.y = float(qy)
        imu_msg.orientation.z = float(qz)
        imu_msg.orientation.w = float(qw)
        imu_msg.roll_rad = float(frame.roll_rad)
        imu_msg.pitch_rad = float(frame.pitch_rad)
        imu_msg.yaw_rad = float(frame.yaw_rad)
        imu_msg.angular_velocity_rad_s.x = float(frame.gyro_rad_s[0])
        imu_msg.angular_velocity_rad_s.y = float(frame.gyro_rad_s[1])
        imu_msg.angular_velocity_rad_s.z = float(frame.gyro_rad_s[2])
        imu_msg.linear_acceleration_m_s2.x = float(frame.accel_m_s2[0])
        imu_msg.linear_acceleration_m_s2.y = float(frame.accel_m_s2[1])
        imu_msg.linear_acceleration_m_s2.z = float(frame.accel_m_s2[2])
        imu_msg.is_new_frame = bool(frame.imu_new)
        imu_msg.data_valid = bool(frame.imu_valid)
        imu_msg.last_true_update_stamp = self._last_imu_update_ros
        self.imu_pub.publish(imu_msg)

        # Optional standard ROS 2 visualization mirrors
        if self.std_imu_pub is not None:
            s_imu = StdImu()
            s_imu.header = imu_msg.header
            s_imu.orientation = imu_msg.orientation
            s_imu.angular_velocity = imu_msg.angular_velocity_rad_s
            s_imu.linear_acceleration = imu_msg.linear_acceleration_m_s2
            self.std_imu_pub.publish(s_imu)

        if self.std_joints_pub is not None:
            s_js = StdJointState()
            s_js.header = j_msg.header
            s_js.name = list(joint_names)
            s_js.position = [float(v) for v in frame.position_rad]
            s_js.velocity = [float(v) for v in frame.velocity_rad_s]
            # Leave effort empty so feedback current is never confused with joint torque
            s_js.effort = []
            self.std_joints_pub.publish(s_js)

    @staticmethod
    def _estimate_rate(ts: Deque[float], now_mono: float, window_sec: float = 2.0) -> float:
        while ts and (now_mono - ts[0]) > window_sec:
            ts.popleft()
        if len(ts) < 2:
            return 0.0
        span = ts[-1] - ts[0]
        return float((len(ts) - 1) / span) if span > 1e-6 else 0.0

    def _publish_status(self) -> None:
        now_ros = self.get_clock().now().to_msg()
        now_mono = time.monotonic()

        dt_last = (
            float(now_mono - self._last_packet_mono)
            if self._last_packet_mono is not None else float('inf')
        )
        stale = dt_last > self.stale_timeout_sec
        connected = self._connected and (dt_last <= self.disconnect_timeout_sec)

        msg = TelemetryStatus()
        msg.header.stamp = now_ros
        msg.header.frame_id = self.base_frame_id
        msg.source_mode = self.source_mode
        msg.connected = bool(connected)
        msg.stale = bool(stale)
        msg.rx_rate_hz = self._estimate_rate(self._rx_timestamps, now_mono)
        msg.publish_rate_hz = self._estimate_rate(self._pub_timestamps, now_mono)
        msg.last_packet_stamp = self._last_packet_ros
        msg.time_since_last_packet_sec = float(dt_last) if math.isfinite(dt_last) else -1.0

        if self.source_mode == 'mock':
            msg.total_frames_rx = int(self._mock_total_rx)
            msg.dropped_frame_count = int(self._mock_dropped)
            msg.crc_error_count = 0
            msg.parse_error_count = 0
            msg.last_frame_seq = int(self._mock_last_seq or 0)
        else:
            msg.total_frames_rx = int(self.parser.total_frames_rx)
            msg.dropped_frame_count = int(self.parser.dropped_frame_count)
            msg.crc_error_count = int(self.parser.crc_error_count)
            msg.parse_error_count = int(self.parser.parse_error_count)
            msg.last_frame_seq = int(self.parser.last_frame_seq or 0)

        msg.host_minus_mcu_offset_us = int(self._host_minus_mcu_offset_us)
        if not connected:
            msg.status_message = 'DISCONNECTED'
        elif stale:
            msg.status_message = 'STALE'
        else:
            msg.status_message = 'OK'
        self.status_pub.publish(msg)

    def destroy_node(self) -> bool:
        if self._serial_handle is not None:
            try:
                self._serial_handle.close()
            except Exception:
                pass
        return super().destroy_node()


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = Stm32TelemetryNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
