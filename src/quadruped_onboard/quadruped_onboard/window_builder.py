"""Shared strictly-causal sliding window & feature extraction for online and offline inference.

Ensures zero train-serve skew between onboard ROS 2 inference_node and offline PC training/replay.
Every feature is defined in fixed 8-joint order and SI units (rad, rad/s, A, m/s, m/s^2).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from quadruped_onboard.protocol import DEFAULT_JOINT_NAMES


def build_feature_names(joint_names: Tuple[str, ...] = DEFAULT_JOINT_NAMES) -> Tuple[str, ...]:
    names: List[str] = [
        'cmd_vx', 'cmd_vy', 'cmd_wz', 'cmd_mode',
    ]
    names.extend(f'target_pos_{j}' for j in joint_names)
    names.extend(f'actual_pos_{j}' for j in joint_names)
    names.extend(f'track_err_{j}' for j in joint_names)
    names.extend(f'vel_{j}' for j in joint_names)
    names.extend(f'current_{j}' for j in joint_names)
    names.extend([
        'imu_roll', 'imu_pitch', 'imu_yaw',
        'imu_gyro_x', 'imu_gyro_y', 'imu_gyro_z',
        'imu_accel_x', 'imu_accel_y', 'imu_accel_z',
        'yaw_rate_deficit',
    ])
    return tuple(names)


FEATURE_NAMES: Tuple[str, ...] = build_feature_names()
NUM_FEATURES: int = len(FEATURE_NAMES)

# Slice indices for fast interpretable diagnostics
IDX_CMD_WZ = 2
IDX_TARGET_POS = slice(4, 12)
IDX_ACTUAL_POS = slice(12, 20)
IDX_TRACK_ERR = slice(20, 28)
IDX_VEL = slice(28, 36)
IDX_CURRENT = slice(36, 44)
IDX_ROLL = 44
IDX_PITCH = 45
IDX_GYRO_Z = 49
IDX_YAW_DEFICIT = 53


@dataclass
class TelemetrySample:
    """One causal time-aligned observation assembled from latest <= eval_time messages."""

    eval_time_sec: float
    # Command channel
    cmd_time_sec: Optional[float] = None
    cmd_valid: bool = False
    cmd_mode: float = 0.0
    cmd_vx: float = 0.0
    cmd_vy: float = 0.0
    cmd_wz: float = 0.0
    target_position_rad: Optional[np.ndarray] = None
    # Joint channel
    joints_time_sec: Optional[float] = None
    joints_valid: bool = False
    joint_valid_mask: Optional[np.ndarray] = None
    position_rad: Optional[np.ndarray] = None
    velocity_rad_s: Optional[np.ndarray] = None
    feedback_current_a: Optional[np.ndarray] = None
    # IMU channel
    imu_time_sec: Optional[float] = None
    imu_valid: bool = False
    roll_rad: float = 0.0
    pitch_rad: float = 0.0
    yaw_rad: float = 0.0
    gyro_rad_s: Optional[np.ndarray] = None
    accel_m_s2: Optional[np.ndarray] = None


@dataclass
class WindowSnapshot:
    """Strictly causal (L, D) observation window and (L, D) boolean validity mask."""

    eval_time_sec: float
    window: np.ndarray          # shape (L, NUM_FEATURES), float32, NaN-free (masked entries 0.0)
    mask: np.ndarray            # shape (L, NUM_FEATURES), bool
    valid_steps: int            # number of steps with at least joints or imu valid
    window_length: int
    is_warmed_up: bool
    is_stale: bool
    valid_ratio: float
    tracking_error_rms_rad: float
    yaw_rate_deficit_rad_s: float
    tilt_angle_rad: float
    current_rms_a: float
    reset_reason: str = ''


def sample_to_vector_and_mask(
    sample: TelemetrySample,
    stale_timeout_sec: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Convert a TelemetrySample into (vec[D], mask[D], step_fresh)."""
    vec = np.zeros(NUM_FEATURES, dtype=np.float32)
    mask = np.zeros(NUM_FEATURES, dtype=bool)
    t = sample.eval_time_sec

    cmd_fresh = (
        sample.cmd_valid
        and sample.cmd_time_sec is not None
        and -0.02 <= (t - sample.cmd_time_sec) <= stale_timeout_sec
    )
    joints_fresh = (
        sample.joints_valid
        and sample.joints_time_sec is not None
        and -0.02 <= (t - sample.joints_time_sec) <= stale_timeout_sec
    )
    imu_fresh = (
        sample.imu_valid
        and sample.imu_time_sec is not None
        and -0.02 <= (t - sample.imu_time_sec) <= stale_timeout_sec
    )

    if cmd_fresh:
        vec[0] = float(sample.cmd_vx)
        vec[1] = float(sample.cmd_vy)
        vec[2] = float(sample.cmd_wz)
        vec[3] = float(sample.cmd_mode)
        mask[0:4] = True
        if sample.target_position_rad is not None and len(sample.target_position_rad) == 8:
            vec[IDX_TARGET_POS] = np.asarray(sample.target_position_rad, dtype=np.float32)
            mask[IDX_TARGET_POS] = np.isfinite(vec[IDX_TARGET_POS])

    if joints_fresh:
        jv = (
            np.asarray(sample.joint_valid_mask, dtype=bool)
            if sample.joint_valid_mask is not None and len(sample.joint_valid_mask) == 8
            else np.ones(8, dtype=bool)
        )
        if sample.position_rad is not None and len(sample.position_rad) == 8:
            arr = np.asarray(sample.position_rad, dtype=np.float32)
            ok = jv & np.isfinite(arr)
            vec[IDX_ACTUAL_POS] = np.where(ok, arr, 0.0)
            mask[IDX_ACTUAL_POS] = ok
        if sample.velocity_rad_s is not None and len(sample.velocity_rad_s) == 8:
            arr = np.asarray(sample.velocity_rad_s, dtype=np.float32)
            ok = jv & np.isfinite(arr)
            vec[IDX_VEL] = np.where(ok, arr, 0.0)
            mask[IDX_VEL] = ok
        if sample.feedback_current_a is not None and len(sample.feedback_current_a) == 8:
            arr = np.asarray(sample.feedback_current_a, dtype=np.float32)
            ok = jv & np.isfinite(arr)
            vec[IDX_CURRENT] = np.where(ok, arr, 0.0)
            mask[IDX_CURRENT] = ok

    # Tracking error requires both fresh target and fresh actual joint positions
    both_pos = mask[IDX_TARGET_POS] & mask[IDX_ACTUAL_POS]
    vec[IDX_TRACK_ERR] = np.where(both_pos, vec[IDX_TARGET_POS] - vec[IDX_ACTUAL_POS], 0.0)
    mask[IDX_TRACK_ERR] = both_pos

    if imu_fresh:
        imu_vals = [
            float(sample.roll_rad),
            float(sample.pitch_rad),
            float(sample.yaw_rad),
        ]
        gyro = sample.gyro_rad_s if sample.gyro_rad_s is not None else np.zeros(3, dtype=np.float32)
        accel = sample.accel_m_s2 if sample.accel_m_s2 is not None else np.zeros(3, dtype=np.float32)
        imu_vals.extend(float(x) for x in gyro[:3])
        imu_vals.extend(float(x) for x in accel[:3])
        arr = np.asarray(imu_vals, dtype=np.float32)
        ok = np.isfinite(arr)
        vec[44:53] = np.where(ok, arr, 0.0)
        mask[44:53] = ok

    # Yaw rate deficit (steering sluggishness cue): cmd_wz - imu_gyro_z
    if mask[IDX_CMD_WZ] and mask[IDX_GYRO_Z]:
        vec[IDX_YAW_DEFICIT] = vec[IDX_CMD_WZ] - vec[IDX_GYRO_Z]
        mask[IDX_YAW_DEFICIT] = True

    # Sanitize any residual non-finite values
    nonfinite = ~np.isfinite(vec)
    if np.any(nonfinite):
        vec[nonfinite] = 0.0
        mask[nonfinite] = False

    step_fresh = bool(joints_fresh or imu_fresh)
    return vec, mask, step_fresh


class CausalWindowBuffer:
    """Fixed-length strictly causal sliding window with gap reset and re-warmup."""

    def __init__(
        self,
        window_length: int = 50,
        stale_timeout_sec: float = 0.25,
        gap_reset_sec: float = 0.75,
        min_valid_ratio: float = 0.6,
    ) -> None:
        if window_length < 2:
            raise ValueError('window_length must be >= 2')
        self.window_length = int(window_length)
        self.stale_timeout_sec = float(stale_timeout_sec)
        self.gap_reset_sec = float(gap_reset_sec)
        self.min_valid_ratio = float(min_valid_ratio)

        self._vectors: Deque[np.ndarray] = deque(maxlen=self.window_length)
        self._masks: Deque[np.ndarray] = deque(maxlen=self.window_length)
        self._step_valid: Deque[bool] = deque(maxlen=self.window_length)
        self._last_eval_time: Optional[float] = None
        self._last_fresh_time: Optional[float] = None

    def reset(self) -> None:
        self._vectors.clear()
        self._masks.clear()
        self._step_valid.clear()
        self._last_eval_time = None
        self._last_fresh_time = None

    def push(self, sample: TelemetrySample) -> WindowSnapshot:
        """Append one causal sample and return the current (L, D) window & mask snapshot."""
        reset_reason = ''
        t = float(sample.eval_time_sec)

        # Reset on time jump backwards (e.g. bag replay restart) or large stream gap
        if self._last_eval_time is not None:
            dt = t - self._last_eval_time
            if dt < -1e-3:
                self.reset()
                reset_reason = 'time_rewind_reset'
            elif dt > self.gap_reset_sec:
                self.reset()
                reset_reason = f'gap_reset({dt:.2f}s)'

        vec, mask, step_fresh = sample_to_vector_and_mask(sample, self.stale_timeout_sec)

        if step_fresh:
            if self._last_fresh_time is not None and (t - self._last_fresh_time) > self.gap_reset_sec:
                self.reset()
                reset_reason = f'stream_recovery_rewarm({t - self._last_fresh_time:.2f}s)'
            self._last_fresh_time = t

        self._last_eval_time = t
        self._vectors.append(vec)
        self._masks.append(mask)
        self._step_valid.append(step_fresh)

        n = len(self._vectors)
        window = np.zeros((self.window_length, NUM_FEATURES), dtype=np.float32)
        full_mask = np.zeros((self.window_length, NUM_FEATURES), dtype=bool)
        if n > 0:
            # Right-align so index -1 is always the current evaluation timestamp t
            window[self.window_length - n:] = np.stack(self._vectors, axis=0)
            full_mask[self.window_length - n:] = np.stack(self._masks, axis=0)

        valid_steps = int(sum(1 for ok in self._step_valid if ok))
        valid_ratio = float(full_mask.mean()) if full_mask.size > 0 else 0.0
        is_stale = not step_fresh
        is_warmed_up = (
            n >= self.window_length
            and valid_steps >= int(math.ceil(self.window_length * self.min_valid_ratio))
            and not is_stale
        )

        # Interpretable indicators from the most recent valid portion of the window
        err_vals = window[:, IDX_TRACK_ERR][full_mask[:, IDX_TRACK_ERR]]
        track_rms = float(np.sqrt(np.mean(err_vals ** 2))) if err_vals.size > 0 else 0.0

        yaw_vals = window[:, IDX_YAW_DEFICIT][full_mask[:, IDX_YAW_DEFICIT]]
        yaw_deficit = float(np.mean(np.abs(yaw_vals))) if yaw_vals.size > 0 else 0.0

        roll_ok = full_mask[:, IDX_ROLL] & full_mask[:, IDX_PITCH]
        if np.any(roll_ok):
            tilt = float(np.mean(np.hypot(window[roll_ok, IDX_ROLL], window[roll_ok, IDX_PITCH])))
        else:
            tilt = 0.0

        cur_vals = window[:, IDX_CURRENT][full_mask[:, IDX_CURRENT]]
        cur_rms = float(np.sqrt(np.mean(cur_vals ** 2))) if cur_vals.size > 0 else 0.0

        return WindowSnapshot(
            eval_time_sec=t,
            window=window,
            mask=full_mask,
            valid_steps=valid_steps,
            window_length=self.window_length,
            is_warmed_up=is_warmed_up,
            is_stale=is_stale,
            valid_ratio=valid_ratio,
            tracking_error_rms_rad=track_rms,
            yaw_rate_deficit_rad_s=yaw_deficit,
            tilt_angle_rad=tilt,
            current_rms_a=cur_rms,
            reset_reason=reset_reason,
        )
