#!/usr/bin/env python3
"""Real-time terminal dashboard for chassis telemetry, joint target/actual, IMU, and anomaly diagnosis."""

from __future__ import annotations

import math
from typing import Optional

import rclpy
from rclpy.node import Node

from quadruped_telemetry_msgs.msg import (
    AnomalyDiagnosis,
    RobotCommand,
    RobotImu,
    RobotJoints,
    TelemetryStatus,
)


class LiveMonitorNode(Node):
    def __init__(self) -> None:
        super().__init__('telemetry_live_monitor')
        self._cmd: Optional[RobotCommand] = None
        self._joints: Optional[RobotJoints] = None
        self._imu: Optional[RobotImu] = None
        self._status: Optional[TelemetryStatus] = None
        self._diag: Optional[AnomalyDiagnosis] = None

        self.create_subscription(RobotCommand, '/robot/command', self._on_cmd, 20)
        self.create_subscription(RobotJoints, '/robot/joints', self._on_joints, 20)
        self.create_subscription(RobotImu, '/robot/imu', self._on_imu, 20)
        self.create_subscription(TelemetryStatus, '/robot/telemetry_status', self._on_status, 10)
        self.create_subscription(AnomalyDiagnosis, '/diagnostics/anomaly', self._on_diag, 10)
        self.create_timer(0.5, self._render)

    def _on_cmd(self, msg: RobotCommand) -> None:
        self._cmd = msg

    def _on_joints(self, msg: RobotJoints) -> None:
        self._joints = msg

    def _on_imu(self, msg: RobotImu) -> None:
        self._imu = msg

    def _on_status(self, msg: TelemetryStatus) -> None:
        self._status = msg

    def _on_diag(self, msg: AnomalyDiagnosis) -> None:
        self._diag = msg

    def _render(self) -> None:
        lines = ['=' * 78, ' 四足机器人机载遥测与姿态异常监测（实时终端看板）', '=' * 78]
        if self._status is not None:
            s = self._status
            lines.append(
                f'[链路] mode={s.source_mode} state={s.status_message} conn={s.connected} stale={s.stale} '
                f'pub={s.publish_rate_hz:.1f}Hz last_pkt={s.time_since_last_packet_sec:.3f}s '
                f'rx={s.total_frames_rx} drop={s.dropped_frame_count} crc_err={s.crc_error_count}'
            )
        else:
            lines.append('[链路] 等待 /robot/telemetry_status ...')

        if self._cmd is not None:
            c = self._cmd
            lines.append(
                f'[指令] seq={c.frame_seq} mode={c.mode_name} '
                f'vx={c.cmd_vx:+.2f} vy={c.cmd_vy:+.2f} wz={c.cmd_wz:+.2f} '
                f'target_q={[round(x, 2) for x in c.target_position_rad]}'
            )

        if self._joints is not None:
            j = self._joints
            lines.append(f'[关节] actual_q={[round(x, 2) for x in j.position_rad]}')
            lines.append(f'       currentA={[round(x, 2) for x in j.feedback_current_a]} (反馈电流, torque_est={j.torque_estimated})')

        if self._imu is not None:
            im = self._imu
            lines.append(
                f'[IMU ] rpy=({math.degrees(im.roll_rad):+.1f}, {math.degrees(im.pitch_rad):+.1f}, {math.degrees(im.yaw_rad):+.1f}) deg '
                f'wz={im.angular_velocity_rad_s.z:+.2f} rad/s '
                f'acc=({im.linear_acceleration_m_s2.x:+.2f}, {im.linear_acceleration_m_s2.y:+.2f}, {im.linear_acceleration_m_s2.z:+.2f})'
            )

        if self._diag is not None:
            d = self._diag
            score_str = 'NaN' if math.isnan(d.anomaly_score) else f'{d.anomaly_score:.3f}'
            lines.append(
                f'[推理] state={d.model_state}({d.model_state_label}) model={d.model_name} '
                f'score={score_str} alarm={d.alarm_active} win={d.valid_steps}/{d.window_length} '
                f'errRMS={d.tracking_error_rms_rad:.3f}rad yawDef={d.yaw_rate_deficit_rad_s:.2f} tilt={math.degrees(d.tilt_angle_rad):.1f}deg'
            )
        else:
            lines.append('[推理] 等待 /diagnostics/anomaly ...')

        print('\n'.join(lines), flush=True)


def main() -> None:
    rclpy.init()
    node = LiveMonitorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
