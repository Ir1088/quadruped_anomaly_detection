"""Independent ROS 2 posture anomaly inference node.

Subscribes ONLY to chassis & IMU telemetry (/robot/command, /robot/joints, /robot/imu),
so it runs identically in live onboard acquisition AND in rosbag2 offline replay.

Features:
  - Strictly causal sliding window of length L with boolean validity mask (L, D).
  - Automatic stream-gap reset & warmup before producing ready scores.
  - Replaceable predict(window, mask) backend:
      * 'placeholder' (v1 default): explicitly marks "UNLOADED" / "未加载模型" and
        strictly forbids alarms (alarm_active=False) while verifying the full dataflow.
      * 'artifact': deploys an offline-trained pure-NumPy model (.npz + .json).
      * 'custom': dynamically loads any user class "module.path:ClassName".
  - Completely decoupled from telemetry acquisition and rosbag2 trial recording.
"""

from __future__ import annotations

import math
from typing import List, Optional

from builtin_interfaces.msg import Time as RosTime
import numpy as np
import rclpy
from rclpy.node import Node

from quadruped_onboard.models import BaseAnomalyModel, load_anomaly_model
from quadruped_onboard.window_builder import CausalWindowBuffer, TelemetrySample
from quadruped_telemetry_msgs.msg import (
    AnomalyDiagnosis,
    RobotCommand,
    RobotImu,
    RobotJoints,
)


def _stamp_to_sec(stamp: RosTime) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


class InferenceNode(Node):
    """Subscribes to /robot/command, /robot/joints, /robot/imu and publishes /diagnostics/anomaly."""

    def __init__(self) -> None:
        super().__init__('inference_node')

        self.declare_parameter('window_length', 50)
        self.declare_parameter('eval_rate_hz', 50.0)
        self.declare_parameter('stale_timeout_sec', 0.25)
        self.declare_parameter('gap_reset_sec', 0.75)
        self.declare_parameter('min_valid_ratio', 0.6)

        # Model selection (defaults strictly to unloaded placeholder per v1 spec)
        self.declare_parameter('model_type', 'placeholder')  # placeholder | artifact | custom
        self.declare_parameter('artifact_path', '')
        self.declare_parameter('custom_model_class', '')
        self.declare_parameter('threshold_override', -1.0)
        self.declare_parameter('alarm_debounce_count', 3)

        self.declare_parameter('command_topic', '/robot/command')
        self.declare_parameter('joints_topic', '/robot/joints')
        self.declare_parameter('imu_topic', '/robot/imu')
        self.declare_parameter('output_topic', '/diagnostics/anomaly')

        window_length = int(self.get_parameter('window_length').value)
        eval_rate_hz = max(1.0, float(self.get_parameter('eval_rate_hz').value))
        stale_timeout_sec = float(self.get_parameter('stale_timeout_sec').value)
        gap_reset_sec = float(self.get_parameter('gap_reset_sec').value)
        min_valid_ratio = float(self.get_parameter('min_valid_ratio').value)

        self.model_type = str(self.get_parameter('model_type').value).strip().lower()
        artifact_path = str(self.get_parameter('artifact_path').value).strip()
        custom_class = str(self.get_parameter('custom_model_class').value).strip()
        thr_override_raw = float(self.get_parameter('threshold_override').value)
        thr_override = thr_override_raw if thr_override_raw > 0.0 else None
        debounce = int(self.get_parameter('alarm_debounce_count').value)

        self.model: BaseAnomalyModel = load_anomaly_model(
            model_type=self.model_type,
            artifact_path=artifact_path,
            custom_class=custom_class,
            threshold_override=thr_override,
            alarm_debounce_count=debounce,
        )

        self.window_buffer = CausalWindowBuffer(
            window_length=window_length,
            stale_timeout_sec=stale_timeout_sec,
            gap_reset_sec=gap_reset_sec,
            min_valid_ratio=min_valid_ratio,
        )

        # Latest causal observations (never peek ahead; only updated on callback arrival)
        self._latest_cmd: Optional[RobotCommand] = None
        self._latest_cmd_time_sec: Optional[float] = None
        self._latest_joints: Optional[RobotJoints] = None
        self._latest_joints_time_sec: Optional[float] = None
        self._latest_imu: Optional[RobotImu] = None
        self._latest_imu_time_sec: Optional[float] = None
        self._has_any_msg = False

        cmd_topic = str(self.get_parameter('command_topic').value)
        joints_topic = str(self.get_parameter('joints_topic').value)
        imu_topic = str(self.get_parameter('imu_topic').value)
        out_topic = str(self.get_parameter('output_topic').value)

        self.create_subscription(RobotCommand, cmd_topic, self._on_cmd, 50)
        self.create_subscription(RobotJoints, joints_topic, self._on_joints, 50)
        self.create_subscription(RobotImu, imu_topic, self._on_imu, 50)
        self.diag_pub = self.create_publisher(AnomalyDiagnosis, out_topic, 20)

        self.create_timer(1.0 / eval_rate_hz, self._on_eval_timer)

        # Guardrails: warn loudly if online window_length or eval_rate_hz mismatches trained model
        exp_L = getattr(self.model, 'expected_window_length', None)
        if exp_L is not None and int(exp_L) != window_length:
            self.get_logger().warn(
                f'Window length mismatch! Model expects L={exp_L}, but inference_node has window_length={window_length}.'
            )
        exp_hz = getattr(self.model, 'expected_sample_rate_hz', None)
        if exp_hz is not None and exp_hz > 0.0 and abs(eval_rate_hz - exp_hz) / exp_hz > 0.10:
            self.get_logger().warn(
                f'Sample rate mismatch! Model was trained at {exp_hz:.1f} Hz, but inference_node runs at '
                f'{eval_rate_hz:.1f} Hz. Align eval_rate_hz to avoid temporal feature scale drift!'
            )

        self.get_logger().info(
            f'inference_node ready (model_type={self.model_type}, model={self.model.name}@{self.model.version}, '
            f'L={window_length}, eval_rate={eval_rate_hz:.1f} Hz)'
        )

    def _msg_time_sec(self, stamp: RosTime) -> float:
        t = _stamp_to_sec(stamp)
        if t <= 0.0:
            return _stamp_to_sec(self.get_clock().now().to_msg())
        return t

    def _channel_fresh_time_sec(
        self,
        header_stamp: RosTime,
        last_true_update_stamp: RosTime,
        is_new_frame: bool,
    ) -> float:
        """Prefer last_true_update_stamp so frozen async channels (is_new_frame=False) age out properly."""
        true_t = _stamp_to_sec(last_true_update_stamp)
        if true_t > 0.0:
            return true_t
        if not is_new_frame:
            return 0.0
        return self._msg_time_sec(header_stamp)

    def _on_cmd(self, msg: RobotCommand) -> None:
        self._has_any_msg = True
        self._latest_cmd = msg
        self._latest_cmd_time_sec = self._channel_fresh_time_sec(
            msg.header.stamp, msg.last_true_update_stamp, bool(msg.is_new_frame)
        )

    def _on_joints(self, msg: RobotJoints) -> None:
        self._has_any_msg = True
        self._latest_joints = msg
        self._latest_joints_time_sec = self._channel_fresh_time_sec(
            msg.header.stamp, msg.last_true_update_stamp, bool(msg.is_new_frame)
        )

    def _on_imu(self, msg: RobotImu) -> None:
        self._has_any_msg = True
        self._latest_imu = msg
        self._latest_imu_time_sec = self._channel_fresh_time_sec(
            msg.header.stamp, msg.last_true_update_stamp, bool(msg.is_new_frame)
        )

    def _current_eval_stamp(self) -> tuple[RosTime, float]:
        now_msg = self.get_clock().now().to_msg()
        now_sec = _stamp_to_sec(now_msg)
        # In bag replay without --clock, fallback to latest received telemetry timestamp
        if now_sec <= 0.0:
            candidates = [
                t for t in (
                    self._latest_cmd_time_sec,
                    self._latest_joints_time_sec,
                    self._latest_imu_time_sec,
                ) if t is not None
            ]
            if candidates:
                t_max = max(candidates)
                fallback = RosTime()
                fallback.sec = int(t_max)
                fallback.nanosec = int((t_max - int(t_max)) * 1e9)
                return fallback, t_max
        return now_msg, now_sec

    def _build_sample(self, eval_time_sec: float) -> TelemetrySample:
        sample = TelemetrySample(eval_time_sec=eval_time_sec)
        if self._latest_cmd is not None:
            c = self._latest_cmd
            sample.cmd_time_sec = self._latest_cmd_time_sec
            sample.cmd_valid = bool(c.data_valid)
            sample.cmd_mode = float(c.mode)
            sample.cmd_vx = float(c.cmd_vx)
            sample.cmd_vy = float(c.cmd_vy)
            sample.cmd_wz = float(c.cmd_wz)
            sample.target_position_rad = np.asarray(c.target_position_rad, dtype=np.float32)

        if self._latest_joints is not None:
            j = self._latest_joints
            sample.joints_time_sec = self._latest_joints_time_sec
            sample.joints_valid = bool(j.data_valid)
            sample.joint_valid_mask = np.asarray(j.joint_valid, dtype=bool)
            sample.position_rad = np.asarray(j.position_rad, dtype=np.float32)
            sample.velocity_rad_s = np.asarray(j.velocity_rad_s, dtype=np.float32)
            sample.feedback_current_a = np.asarray(j.feedback_current_a, dtype=np.float32)

        if self._latest_imu is not None:
            im = self._latest_imu
            sample.imu_time_sec = self._latest_imu_time_sec
            sample.imu_valid = bool(im.data_valid)
            sample.roll_rad = float(im.roll_rad)
            sample.pitch_rad = float(im.pitch_rad)
            sample.yaw_rad = float(im.yaw_rad)
            sample.gyro_rad_s = np.array(
                [im.angular_velocity_rad_s.x, im.angular_velocity_rad_s.y, im.angular_velocity_rad_s.z],
                dtype=np.float32,
            )
            sample.accel_m_s2 = np.array(
                [im.linear_acceleration_m_s2.x, im.linear_acceleration_m_s2.y, im.linear_acceleration_m_s2.z],
                dtype=np.float32,
            )
        return sample

    def _on_eval_timer(self) -> None:
        if not self._has_any_msg:
            return
        eval_stamp, eval_time_sec = self._current_eval_stamp()
        sample = self._build_sample(eval_time_sec)
        snap = self.window_buffer.push(sample)

        if snap.reset_reason and hasattr(self.model, 'reset_state'):
            self.model.reset_state()

        diag = AnomalyDiagnosis()
        diag.header.stamp = eval_stamp
        diag.header.frame_id = 'base_link'
        diag.eval_stamp = eval_stamp
        diag.model_name = str(self.model.name)
        diag.model_version = str(self.model.version)
        diag.window_length = int(snap.window_length)
        diag.valid_steps = int(snap.valid_steps)
        diag.valid_ratio = float(snap.valid_ratio)
        diag.tracking_error_rms_rad = float(snap.tracking_error_rms_rad)
        diag.yaw_rate_deficit_rad_s = float(snap.yaw_rate_deficit_rad_s)
        diag.tilt_angle_rad = float(snap.tilt_angle_rad)
        diag.current_rms_a = float(snap.current_rms_a)

        # Placeholder model strictly stays UNLOADED / 未加载模型 and never alarms
        if self.model_type == 'placeholder':
            res = self.model.predict(snap.window, snap.mask)
            diag.model_state = 'UNLOADED'
            diag.model_state_label = '未加载模型'
            diag.anomaly_score = float('nan')
            diag.alarm_threshold = float('nan')
            diag.alarm_active = False
            status_note = '数据断流/陈旧' if snap.is_stale else (
                '窗口已就绪' if snap.is_warmed_up else f'窗口预热中({snap.valid_steps}/{snap.window_length})'
            )
            diag.detail = f'{res.detail}; {status_note}'
        elif snap.is_stale:
            if hasattr(self.model, 'reset_state'):
                self.model.reset_state()
            diag.model_state = 'STALE'
            diag.model_state_label = '数据断流/陈旧'
            diag.anomaly_score = float('nan')
            diag.alarm_threshold = float(getattr(self.model, 'threshold', float('nan')))
            diag.alarm_active = False
            diag.detail = 'Waiting for fresh chassis/IMU telemetry'
        elif not snap.is_warmed_up:
            if hasattr(self.model, 'reset_state'):
                self.model.reset_state()
            diag.model_state = 'WARMING_UP'
            diag.model_state_label = '窗口预热中'
            diag.anomaly_score = float('nan')
            diag.alarm_threshold = float(getattr(self.model, 'threshold', float('nan')))
            diag.alarm_active = False
            diag.detail = f'Warming up window: {snap.valid_steps}/{snap.window_length} valid steps'
        else:
            res = self.model.predict(snap.window, snap.mask)
            diag.model_state = str(res.model_state)
            diag.model_state_label = str(res.model_state_label)
            diag.anomaly_score = float(res.score) if math.isfinite(res.score) else float('nan')
            diag.alarm_threshold = float(res.threshold) if math.isfinite(res.threshold) else float('nan')
            diag.alarm_active = bool(res.alarm_active) if diag.model_state == 'READY' else False
            diag.detail = str(res.detail)

        self.diag_pub.publish(diag)


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = InferenceNode()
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
