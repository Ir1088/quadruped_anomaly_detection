"""Per-trial telemetry collector, rosbag2 recorder, and offline dataset packer node.

Collects lower-level chassis telemetry (/robot/command, /robot/joints, /robot/imu,
/robot/telemetry_status), experiment events (/experiment/event), optional anomaly diagnostics,
and optional raw lidar topics into per-trial folders containing:
  1. rosbag2/            - Raw ROS 2 bag recording preserving original messages & timestamps
  2. trial_manifest.json - Trial ID, gait/action, payload, config version, topics, clock sources, events
  3. telemetry_log.jsonl - Streaming JSONL log readable on any PC without ROS 2 installed
  4. packed_dataset.npz  - Aligned (T, D) features + (T, D) validity masks ready for offline ML training

Completely decoupled from inference_node and lidar: lidar disconnect or inference crash never interrupts recording.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
from typing import Any, Dict, List, Optional

from builtin_interfaces.msg import Time as RosTime
import numpy as np
import rclpy
from rclpy.node import Node

from quadruped_onboard.window_builder import (
    FEATURE_NAMES,
    TelemetrySample,
    sample_to_vector_and_mask,
)
from quadruped_telemetry_msgs.msg import (
    AnomalyDiagnosis,
    ExperimentEvent,
    RobotCommand,
    RobotImu,
    RobotJoints,
    TelemetryStatus,
)
from quadruped_telemetry_msgs.srv import StartTrial, StopTrial


def _ros_time_to_sec(stamp: RosTime) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


class TrialLoggerNode(Node):
    """Records per-trial rosbag2 + manifest + packed offline ML dataset."""

    def __init__(self) -> None:
        super().__init__('trial_logger_node')

        self.declare_parameter('output_root', 'bags')
        self.declare_parameter('source_mode', 'mock')
        self.declare_parameter('config_version', 'v0.1.0')
        self.declare_parameter('auto_start', False)
        self.declare_parameter('default_trial_id', '')
        self.declare_parameter('default_gait_or_action', 'mixed')
        self.declare_parameter('default_payload_kg', 0.0)
        self.declare_parameter('default_operating_condition', 'normal')
        self.declare_parameter('default_note', '')
        self.declare_parameter('max_duration_sec', 0.0)
        self.declare_parameter('record_rosbag2', True)
        self.declare_parameter('enable_lidar', False)
        self.declare_parameter('lidar_topics', ['/livox/lidar', '/livox/imu'])
        self.declare_parameter('extra_topics', ['/robot/imu/raw', '/robot/joints/state'])
        self.declare_parameter('pack_rate_hz', 50.0)
        self.declare_parameter('stale_timeout_sec', 0.25)

        self.output_root = Path(str(self.get_parameter('output_root').value)).expanduser().resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.source_mode = str(self.get_parameter('source_mode').value)
        self.config_version = str(self.get_parameter('config_version').value)
        self.record_rosbag2 = bool(self.get_parameter('record_rosbag2').value)
        self.enable_lidar = bool(self.get_parameter('enable_lidar').value)
        self.lidar_topics = [str(t) for t in self.get_parameter('lidar_topics').value if str(t)]
        self.extra_topics = [str(t) for t in self.get_parameter('extra_topics').value if str(t)]
        self.stale_timeout_sec = float(self.get_parameter('stale_timeout_sec').value)
        self.max_duration_sec = float(self.get_parameter('max_duration_sec').value)

        # Active trial state
        self._active = False
        self._trial_id = ''
        self._trial_dir: Optional[Path] = None
        self._manifest: Dict[str, Any] = {}
        self._jsonl_fp = None
        self._bag_proc: Optional[subprocess.Popen] = None
        self._trial_start_mono: Optional[float] = None

        # Latest cached messages for synchronous packed dataset sampling
        self._latest_cmd: Optional[RobotCommand] = None
        self._latest_cmd_sec: Optional[float] = None
        self._latest_joints: Optional[RobotJoints] = None
        self._latest_joints_sec: Optional[float] = None
        self._latest_imu: Optional[RobotImu] = None
        self._latest_imu_sec: Optional[float] = None
        self._last_mcu_stamp_us: int = 0
        self._last_frame_seq: int = 0
        self._last_clock_offset_us: int = 0

        # Buffered arrays for packed_dataset.npz
        self._pack_times: List[float] = []
        self._pack_mcu_us: List[int] = []
        self._pack_seqs: List[int] = []
        self._pack_offsets_us: List[int] = []
        self._pack_vecs: List[np.ndarray] = []
        self._pack_masks: List[np.ndarray] = []
        self._events: List[Dict[str, Any]] = []
        self._msg_counts: Dict[str, int] = {}
        self._clock_sources: Dict[str, str] = {}

        # Subscriptions
        self.create_subscription(RobotCommand, '/robot/command', self._on_cmd, 100)
        self.create_subscription(RobotJoints, '/robot/joints', self._on_joints, 100)
        self.create_subscription(RobotImu, '/robot/imu', self._on_imu, 100)
        self.create_subscription(TelemetryStatus, '/robot/telemetry_status', self._on_status, 20)
        self.create_subscription(ExperimentEvent, '/experiment/event', self._on_event, 50)
        self.create_subscription(AnomalyDiagnosis, '/diagnostics/anomaly', self._on_diag, 50)

        # Services for explicit start/stop per trial
        self.create_service(StartTrial, '/trial_logger/start', self._srv_start)
        self.create_service(StopTrial, '/trial_logger/stop', self._srv_stop)

        pack_hz = max(1.0, float(self.get_parameter('pack_rate_hz').value))
        self.create_timer(1.0 / pack_hz, self._on_pack_timer)
        self.create_timer(0.5, self._check_duration_limit)

        if bool(self.get_parameter('auto_start').value):
            self.start_trial(
                trial_id=str(self.get_parameter('default_trial_id').value),
                gait_or_action=str(self.get_parameter('default_gait_or_action').value),
                payload_kg=float(self.get_parameter('default_payload_kg').value),
                operating_condition=str(self.get_parameter('default_operating_condition').value),
                note=str(self.get_parameter('default_note').value),
            )

        self.get_logger().info(
            f'trial_logger_node ready (output_root={self.output_root}, '
            f'record_rosbag2={self.record_rosbag2}, enable_lidar={self.enable_lidar})'
        )

    def _build_topic_list(self) -> List[str]:
        topics = [
            '/robot/command',
            '/robot/joints',
            '/robot/imu',
            '/robot/telemetry_status',
            '/experiment/event',
            '/diagnostics/anomaly',
        ]
        topics.extend(self.extra_topics)
        if self.enable_lidar:
            topics.extend(self.lidar_topics)
        # Preserve order, deduplicate
        seen = set()
        unique = []
        for t in topics:
            if t not in seen:
                seen.add(t)
                unique.append(t)
        return unique

    def start_trial(
        self,
        trial_id: str = '',
        gait_or_action: str = 'mixed',
        payload_kg: float = 0.0,
        operating_condition: str = 'normal',
        note: str = '',
    ) -> tuple[bool, str, str, str]:
        if self._active:
            return False, self._trial_id, str(self._trial_dir or ''), 'A trial is already active; stop it first.'

        ts_tag = datetime.now().strftime('%Y%m%d_%H%M%S')
        prefix = 'sim' if self.source_mode == 'mock' else 'real'
        clean_id = trial_id.strip() or f'trial_{prefix}_{ts_tag}'
        trial_dir = self.output_root / clean_id
        if trial_dir.exists():
            clean_id = f'{clean_id}_{ts_tag}'
            trial_dir = self.output_root / clean_id
        trial_dir.mkdir(parents=True, exist_ok=True)

        topics = self._build_topic_list()
        self._trial_id = clean_id
        self._trial_dir = trial_dir
        self._trial_start_mono = time.monotonic()
        self._pack_times.clear()
        self._pack_mcu_us.clear()
        self._pack_seqs.clear()
        self._pack_offsets_us.clear()
        self._pack_vecs.clear()
        self._pack_masks.clear()
        self._events.clear()
        self._msg_counts = {
            '/robot/command': 0,
            '/robot/joints': 0,
            '/robot/imu': 0,
            '/robot/telemetry_status': 0,
            '/experiment/event': 0,
            '/diagnostics/anomaly': 0,
        }
        self._clock_sources = {'host': 'ros_system_clock'}

        self._manifest = {
            'trial_id': clean_id,
            'source_mode': self.source_mode,
            'data_origin_tag': '模拟(mock)' if self.source_mode == 'mock' else '实机(real)',
            'gait_or_action': gait_or_action,
            'payload_kg': float(payload_kg),
            'operating_condition': operating_condition,
            'config_version': self.config_version,
            'note': note,
            'enable_lidar': self.enable_lidar,
            'recorded_topics': topics,
            'feature_names': list(FEATURE_NAMES),
            'start_time_utc': datetime.now(timezone.utc).isoformat(),
            'start_host_monotonic_ns': time.monotonic_ns(),
            'end_time_utc': '',
            'duration_sec': 0.0,
            'clock_sources': self._clock_sources,
            'message_counts': self._msg_counts,
            'events': self._events,
            'rosbag2_path': '',
            'jsonl_log_path': str(trial_dir / 'telemetry_log.jsonl'),
            'packed_dataset_path': str(trial_dir / 'packed_dataset.npz'),
        }

        self._jsonl_fp = open(trial_dir / 'telemetry_log.jsonl', 'w', encoding='utf-8')

        if self.record_rosbag2 and shutil.which('ros2') is not None:
            bag_dir = trial_dir / 'rosbag2'
            cmd = ['ros2', 'bag', 'record', '-o', str(bag_dir)] + topics
            try:
                self._bag_proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    preexec_fn=os.setsid,
                )
                self._manifest['rosbag2_path'] = str(bag_dir)
                self.get_logger().info(f'Started rosbag2 recording into {bag_dir}')
            except Exception as exc:
                self.get_logger().warn(f'Failed to launch ros2 bag record: {exc}')
                self._bag_proc = None
        elif self.record_rosbag2:
            self.get_logger().warn('ros2 CLI not found in PATH; recording JSONL + NPZ only.')

        self._write_manifest()
        self._active = True
        self.get_logger().info(
            f'Trial recording STARTED: id={clean_id}, gait={gait_or_action}, '
            f'payload={payload_kg:.1f}kg, dir={trial_dir}'
        )
        return True, clean_id, str(trial_dir), 'Trial recording started.'

    def stop_trial(self, note: str = '') -> tuple[bool, str, str, str]:
        if not self._active:
            return False, '', '', 'No active trial recording.'

        self._active = False
        trial_id = self._trial_id
        trial_dir = self._trial_dir

        # Gracefully stop rosbag2 subprocess with SIGINT so metadata.yaml flushes properly
        if self._bag_proc is not None:
            try:
                os.killpg(os.getpgid(self._bag_proc.pid), signal.SIGINT)
                self._bag_proc.wait(timeout=8.0)
            except Exception:
                try:
                    os.killpg(os.getpgid(self._bag_proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            self._bag_proc = None

        if self._jsonl_fp is not None:
            try:
                self._jsonl_fp.flush()
                self._jsonl_fp.close()
            except Exception:
                pass
            self._jsonl_fp = None

        # Save packed offline dataset (.npz)
        if trial_dir is not None:
            self._save_packed_dataset(trial_dir / 'packed_dataset.npz')

        duration = (
            float(time.monotonic() - self._trial_start_mono)
            if self._trial_start_mono is not None else 0.0
        )
        self._manifest['end_time_utc'] = datetime.now(timezone.utc).isoformat()
        self._manifest['duration_sec'] = round(duration, 3)
        if note:
            self._manifest['stop_note'] = note
        self._manifest['clock_sources'] = dict(self._clock_sources)
        self._manifest['message_counts'] = dict(self._msg_counts)
        self._manifest['packed_samples'] = len(self._pack_times)
        self._manifest['events'] = list(self._events)
        self._write_manifest()

        self.get_logger().info(
            f'Trial recording STOPPED: id={trial_id}, duration={duration:.1f}s, '
            f'packed_samples={len(self._pack_times)}, events={len(self._events)}, dir={trial_dir}'
        )
        return True, trial_id, str(trial_dir or ''), 'Trial recording stopped and packed.'

    def _save_packed_dataset(self, path: Path) -> None:
        if self._pack_vecs:
            features = np.stack(self._pack_vecs, axis=0).astype(np.float32)
            masks = np.stack(self._pack_masks, axis=0).astype(bool)
            eval_times = np.asarray(self._pack_times, dtype=np.float64)
            mcu_stamps_us = np.asarray(self._pack_mcu_us, dtype=np.uint64)
            frame_seqs = np.asarray(self._pack_seqs, dtype=np.uint32)
            offsets_us = np.asarray(self._pack_offsets_us, dtype=np.int64)
        else:
            features = np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
            masks = np.zeros((0, len(FEATURE_NAMES)), dtype=bool)
            eval_times = np.zeros((0,), dtype=np.float64)
            mcu_stamps_us = np.zeros((0,), dtype=np.uint64)
            frame_seqs = np.zeros((0,), dtype=np.uint32)
            offsets_us = np.zeros((0,), dtype=np.int64)

        np.savez_compressed(
            path,
            eval_times=eval_times,
            features=features,
            masks=masks,
            mcu_stamps_us=mcu_stamps_us,
            frame_seqs=frame_seqs,
            host_minus_mcu_offset_us=offsets_us,
            feature_names=np.asarray(FEATURE_NAMES),
            events_json=np.asarray(json.dumps(self._events, ensure_ascii=False)),
        )

    def _write_manifest(self) -> None:
        if self._trial_dir is None:
            return
        (self._trial_dir / 'trial_manifest.json').write_text(
            json.dumps(self._manifest, indent=2, ensure_ascii=False),
            encoding='utf-8',
        )

    def _append_jsonl(self, topic: str, payload: Dict[str, Any]) -> None:
        if not self._active or self._jsonl_fp is None:
            return
        record = {'topic': topic, 'host_monotonic_ns': time.monotonic_ns(), **payload}
        self._jsonl_fp.write(json.dumps(record, ensure_ascii=False) + '\n')
        self._msg_counts[topic] = self._msg_counts.get(topic, 0) + 1

    def _srv_start(self, req: StartTrial.Request, resp: StartTrial.Response) -> StartTrial.Response:
        ok, tid, tdir, msg = self.start_trial(
            trial_id=req.trial_id,
            gait_or_action=req.gait_or_action or 'mixed',
            payload_kg=float(req.payload_kg),
            operating_condition=req.operating_condition or 'normal',
            note=req.note,
        )
        resp.success = ok
        resp.trial_id = tid
        resp.trial_dir = tdir
        resp.message = msg
        return resp

    def _srv_stop(self, req: StopTrial.Request, resp: StopTrial.Response) -> StopTrial.Response:
        ok, tid, tdir, msg = self.stop_trial(note=req.note)
        resp.success = ok
        resp.trial_id = tid
        resp.trial_dir = tdir
        resp.message = msg
        return resp

    @staticmethod
    def _channel_fresh_time(header_stamp: RosTime, last_true_update_stamp: RosTime, is_new_frame: bool) -> float:
        true_t = _ros_time_to_sec(last_true_update_stamp)
        if true_t > 0.0:
            return true_t
        if not is_new_frame:
            return 0.0
        return _ros_time_to_sec(header_stamp)

    def _on_cmd(self, msg: RobotCommand) -> None:
        t = _ros_time_to_sec(msg.header.stamp)
        fresh_t = self._channel_fresh_time(msg.header.stamp, msg.last_true_update_stamp, bool(msg.is_new_frame))
        self._latest_cmd = msg
        self._latest_cmd_sec = fresh_t
        self._last_mcu_stamp_us = int(msg.mcu_stamp_us)
        self._last_frame_seq = int(msg.frame_seq)
        if self._active:
            self._clock_sources['/robot/command'] = msg.clock_source
            self._append_jsonl('/robot/command', {
                'stamp_sec': t,
                'last_true_update_sec': fresh_t,
                'mcu_stamp_us': int(msg.mcu_stamp_us),
                'frame_seq': int(msg.frame_seq),
                'clock_source': msg.clock_source,
                'mode': int(msg.mode),
                'mode_name': msg.mode_name,
                'cmd_vx': float(msg.cmd_vx),
                'cmd_vy': float(msg.cmd_vy),
                'cmd_wz': float(msg.cmd_wz),
                'target_position_rad': [float(x) for x in msg.target_position_rad],
                'is_new_frame': bool(msg.is_new_frame),
                'data_valid': bool(msg.data_valid),
            })

    def _on_joints(self, msg: RobotJoints) -> None:
        t = _ros_time_to_sec(msg.header.stamp)
        fresh_t = self._channel_fresh_time(msg.header.stamp, msg.last_true_update_stamp, bool(msg.is_new_frame))
        self._latest_joints = msg
        self._latest_joints_sec = fresh_t
        self._last_mcu_stamp_us = int(msg.mcu_stamp_us)
        self._last_frame_seq = int(msg.frame_seq)
        if self._active:
            self._clock_sources['/robot/joints'] = msg.clock_source
            self._append_jsonl('/robot/joints', {
                'stamp_sec': t,
                'last_true_update_sec': fresh_t,
                'mcu_stamp_us': int(msg.mcu_stamp_us),
                'frame_seq': int(msg.frame_seq),
                'clock_source': msg.clock_source,
                'position_rad': [float(x) for x in msg.position_rad],
                'velocity_rad_s': [float(x) for x in msg.velocity_rad_s],
                'feedback_current_a': [float(x) for x in msg.feedback_current_a],
                'joint_valid': [bool(x) for x in msg.joint_valid],
                'torque_estimated': bool(msg.torque_estimated),
                'is_new_frame': bool(msg.is_new_frame),
                'data_valid': bool(msg.data_valid),
            })

    def _on_imu(self, msg: RobotImu) -> None:
        t = _ros_time_to_sec(msg.header.stamp)
        fresh_t = self._channel_fresh_time(msg.header.stamp, msg.last_true_update_stamp, bool(msg.is_new_frame))
        self._latest_imu = msg
        self._latest_imu_sec = fresh_t
        if self._active:
            self._clock_sources['/robot/imu'] = msg.clock_source
            self._append_jsonl('/robot/imu', {
                'stamp_sec': t,
                'last_true_update_sec': fresh_t,
                'mcu_stamp_us': int(msg.mcu_stamp_us),
                'frame_seq': int(msg.frame_seq),
                'clock_source': msg.clock_source,
                'roll_rad': float(msg.roll_rad),
                'pitch_rad': float(msg.pitch_rad),
                'yaw_rad': float(msg.yaw_rad),
                'gyro_rad_s': [
                    float(msg.angular_velocity_rad_s.x),
                    float(msg.angular_velocity_rad_s.y),
                    float(msg.angular_velocity_rad_s.z),
                ],
                'accel_m_s2': [
                    float(msg.linear_acceleration_m_s2.x),
                    float(msg.linear_acceleration_m_s2.y),
                    float(msg.linear_acceleration_m_s2.z),
                ],
                'is_new_frame': bool(msg.is_new_frame),
                'data_valid': bool(msg.data_valid),
            })

    def _on_status(self, msg: TelemetryStatus) -> None:
        self._last_clock_offset_us = int(msg.host_minus_mcu_offset_us)
        if self._active:
            self._append_jsonl('/robot/telemetry_status', {
                'stamp_sec': _ros_time_to_sec(msg.header.stamp),
                'connected': bool(msg.connected),
                'stale': bool(msg.stale),
                'publish_rate_hz': float(msg.publish_rate_hz),
                'dropped_frame_count': int(msg.dropped_frame_count),
                'host_minus_mcu_offset_us': int(msg.host_minus_mcu_offset_us),
                'status_message': msg.status_message,
            })

    def _on_event(self, msg: ExperimentEvent) -> None:
        ev = {
            'stamp_sec': _ros_time_to_sec(msg.header.stamp),
            'trial_id': msg.trial_id or self._trial_id,
            'event_type': msg.event_type,
            'label': msg.label,
            'note': msg.note,
            'clock_source': msg.clock_source or 'ros_system_clock',
            'host_monotonic_ns': int(msg.host_monotonic_ns),
        }
        if self._active:
            self._events.append(ev)
            self._append_jsonl('/experiment/event', ev)
            self._write_manifest()
            self.get_logger().info(
                f'Recorded /experiment/event: type={ev["event_type"]}, label={ev["label"]}'
            )

    def _on_diag(self, msg: AnomalyDiagnosis) -> None:
        if self._active:
            self._append_jsonl('/diagnostics/anomaly', {
                'stamp_sec': _ros_time_to_sec(msg.eval_stamp),
                'model_state': msg.model_state,
                'model_state_label': msg.model_state_label,
                'anomaly_score': None if np.isnan(msg.anomaly_score) else float(msg.anomaly_score),
                'alarm_active': bool(msg.alarm_active),
                'valid_steps': int(msg.valid_steps),
                'window_length': int(msg.window_length),
            })

    def _on_pack_timer(self) -> None:
        if not self._active:
            return
        if self._latest_joints is None and self._latest_imu is None:
            return
        now_sec = _ros_time_to_sec(self.get_clock().now().to_msg())
        sample = TelemetrySample(eval_time_sec=now_sec)
        if self._latest_cmd is not None:
            c = self._latest_cmd
            sample.cmd_time_sec = self._latest_cmd_sec
            sample.cmd_valid = bool(c.data_valid)
            sample.cmd_mode = float(c.mode)
            sample.cmd_vx = float(c.cmd_vx)
            sample.cmd_vy = float(c.cmd_vy)
            sample.cmd_wz = float(c.cmd_wz)
            sample.target_position_rad = np.asarray(c.target_position_rad, dtype=np.float32)
        if self._latest_joints is not None:
            j = self._latest_joints
            sample.joints_time_sec = self._latest_joints_sec
            sample.joints_valid = bool(j.data_valid)
            sample.joint_valid_mask = np.asarray(j.joint_valid, dtype=bool)
            sample.position_rad = np.asarray(j.position_rad, dtype=np.float32)
            sample.velocity_rad_s = np.asarray(j.velocity_rad_s, dtype=np.float32)
            sample.feedback_current_a = np.asarray(j.feedback_current_a, dtype=np.float32)
        if self._latest_imu is not None:
            im = self._latest_imu
            sample.imu_time_sec = self._latest_imu_sec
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

        vec, mask, _fresh = sample_to_vector_and_mask(sample, self.stale_timeout_sec)
        self._pack_times.append(now_sec)
        self._pack_mcu_us.append(self._last_mcu_stamp_us)
        self._pack_seqs.append(self._last_frame_seq)
        self._pack_offsets_us.append(self._last_clock_offset_us)
        self._pack_vecs.append(vec)
        self._pack_masks.append(mask)

    def _check_duration_limit(self) -> None:
        if not self._active or self.max_duration_sec <= 0.0 or self._trial_start_mono is None:
            return
        if (time.monotonic() - self._trial_start_mono) >= self.max_duration_sec:
            self.stop_trial(note=f'Auto-stopped at max_duration_sec={self.max_duration_sec:.1f}s')

    def destroy_node(self) -> bool:
        if self._active:
            self.stop_trial(note='Stopped on node shutdown')
        return super().destroy_node()


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = TrialLoggerNode()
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
