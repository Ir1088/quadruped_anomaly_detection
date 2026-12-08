"""Variable-operating-condition quadruped telemetry simulator.

Generates realistic STM32 telemetry frames matching the exact topics and schema of the real robot,
covering normal multi-condition gaits (stand, trot, walk, turn, varying payload) as well as
remote-operation anomalies:
  - slow_response: actuator response lag / elevated joint tracking error under overload
  - steering_sluggish: yaw rate fails to follow turning command
  - com_instability: center-of-mass tilt oscillation / lateral sway
  - packet_drop: intermittent missing frames to test drop/mask/warmup logic
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional

import numpy as np

from quadruped_onboard.protocol import Stm32Frame


@dataclass
class MockOperatingCondition:
    """Runtime operating condition and optional anomaly injection settings."""

    gait: str = 'trot'           # stand | trot | walk | turn | mixed
    payload_kg: float = 0.0      # 0.0 .. 10.0 kg
    cmd_vx: float = 0.45         # m/s
    cmd_vy: float = 0.0          # m/s
    cmd_wz: float = 0.0          # rad/s
    fault_mode: str = 'none'     # none | slow_response | steering_sluggish | com_instability | combined
    fault_severity: float = 0.0  # 0.0 .. 1.0
    drop_rate: float = 0.0       # 0.0 .. 0.5 probability of dropping a frame
    stale_joints: bool = False   # simulate frozen/stale joint feedback


class MockQuadrupedSimulator:
    """Physics-inspired kinematic/dynamic surrogate emitting Stm32Frame at fixed rate."""

    def __init__(
        self,
        rate_hz: float = 50.0,
        seed: int = 42,
        condition: Optional[MockOperatingCondition] = None,
    ) -> None:
        self.rate_hz = max(1.0, float(rate_hz))
        self.dt = 1.0 / self.rate_hz
        self.rng = np.random.default_rng(seed)
        self.condition = condition or MockOperatingCondition()

        self.frame_seq = 0
        self.sim_time_s = 0.0
        self._phase = 0.0
        self._yaw = 0.0
        self._actual_pos = np.array([0.0, -0.55] * 4, dtype=np.float64)
        self._actual_vel = np.zeros(8, dtype=np.float64)
        self._last_actual_pos = self._actual_pos.copy()
        self._last_gyro_z = 0.0

    def _resolve_gait_command(self) -> tuple[int, str, float, float, float]:
        g = self.condition.gait.lower()
        if g == 'mixed':
            cycle = self.sim_time_s % 24.0
            if cycle < 4.0:
                return 1, 'STAND', 0.0, 0.0, 0.0
            if cycle < 12.0:
                return 2, 'TROT', 0.50, 0.0, 0.0
            if cycle < 18.0:
                return 4, 'TURN', 0.25, 0.0, 0.65
            return 3, 'WALK', 0.30, 0.0, -0.35

        if g == 'stand':
            return 1, 'STAND', 0.0, 0.0, 0.0
        if g == 'walk':
            return 3, 'WALK', max(0.15, self.condition.cmd_vx * 0.6), self.condition.cmd_vy, self.condition.cmd_wz
        if g == 'turn':
            wz = self.condition.cmd_wz if abs(self.condition.cmd_wz) > 0.05 else 0.70
            return 4, 'TURN', self.condition.cmd_vx * 0.4, self.condition.cmd_vy, wz
        # Default trot
        return 2, 'TROT', self.condition.cmd_vx, self.condition.cmd_vy, self.condition.cmd_wz

    def step(self) -> Optional[Stm32Frame]:
        """Advance simulator by dt and return Stm32Frame (or None if dropped)."""
        self.sim_time_s += self.dt
        self.frame_seq = (self.frame_seq + 1) & 0xFFFFFFFF

        if self.condition.drop_rate > 0.0 and float(self.rng.random()) < self.condition.drop_rate:
            return None

        mode, _mode_name, vx, vy, wz = self._resolve_gait_command()
        speed_mag = math.hypot(vx, vy) + 0.4 * abs(wz)
        gait_freq = 0.0 if mode == 1 else (1.4 + 1.2 * min(speed_mag, 1.0))
        self._phase += 2.0 * math.pi * gait_freq * self.dt

        # Diagonal leg phase offsets for trot: FL & RR in phase, FR & RL offset by pi
        leg_phases = [0.0, math.pi, math.pi, 0.0]
        hip_amp = 0.0 if mode == 1 else (0.14 + 0.16 * min(speed_mag, 1.0))
        knee_amp = 0.0 if mode == 1 else (0.18 + 0.18 * min(speed_mag, 1.0))
        turn_bias = 0.06 * wz

        target_pos = np.zeros(8, dtype=np.float64)
        for leg in range(4):
            p = self._phase + leg_phases[leg]
            side_sign = 1.0 if leg in (0, 2) else -1.0
            target_pos[2 * leg] = 0.05 + hip_amp * math.sin(p) + side_sign * turn_bias * math.cos(p)
            target_pos[2 * leg + 1] = -0.58 + knee_amp * max(0.0, math.sin(p))

        # Severity & anomaly dynamics
        sev = float(np.clip(self.condition.fault_severity, 0.0, 1.5))
        fmode = self.condition.fault_mode.lower()
        has_slow = fmode in ('slow_response', 'combined') and sev > 0.0
        has_steer = fmode in ('steering_sluggish', 'combined') and sev > 0.0
        has_tilt = fmode in ('com_instability', 'combined') and sev > 0.0

        # Actuator tracking dynamics (first-order lag increases slightly with payload, strongly under slow_response)
        payload = max(0.0, float(self.condition.payload_kg))
        base_tau = 0.025 + 0.003 * payload
        tau = base_tau * (1.0 + 4.5 * sev) if has_slow else base_tau
        alpha = self.dt / (tau + self.dt)

        prev_pos = self._actual_pos.copy()
        if not self.condition.stale_joints:
            noise_pos = self.rng.normal(0.0, 0.004, size=8)
            next_pos = self._actual_pos + alpha * (target_pos - self._actual_pos) + noise_pos
            if has_slow:
                # Extra asymmetric stiction/sag on rear knees under heavy fault
                next_pos[5] -= 0.09 * sev
                next_pos[7] -= 0.09 * sev
            self._actual_vel = (next_pos - prev_pos) / self.dt
            self._actual_pos = next_pos
            joints_new = True
        else:
            self._actual_vel = np.zeros(8, dtype=np.float64)
            joints_new = False

        # Feedback current (A): proportional to gravity/payload + tracking effort + velocity damping
        tracking_err = target_pos - self._actual_pos
        base_load_current = 1.2 + 0.28 * payload
        knee_mask = np.array([0.85, 1.25] * 4, dtype=np.float64)
        feedback_current = (
            base_load_current * knee_mask
            + 3.5 * np.abs(tracking_err)
            + 0.35 * np.abs(self._actual_vel)
            + self.rng.normal(0.0, 0.08, size=8)
        )
        if has_slow:
            feedback_current += (1.6 * sev) * knee_mask
        if has_tilt:
            # Left/right load imbalance under CoM instability
            imbalance = np.array([1.0, 1.0, -0.7, -0.7, 1.0, 1.0, -0.7, -0.7]) * (1.4 * sev)
            feedback_current += imbalance
        feedback_current = np.clip(feedback_current, 0.0, 30.0)

        # IMU kinematics (roll, pitch, yaw, gyro, accel)
        roll = 0.025 * math.sin(self._phase) + float(self.rng.normal(0.0, 0.006))
        pitch = 0.018 * math.cos(self._phase) + 0.004 * payload + float(self.rng.normal(0.0, 0.006))
        if has_tilt:
            roll += 0.14 * sev + 0.12 * sev * math.sin(1.7 * self.sim_time_s)
            pitch += 0.10 * sev * math.cos(1.3 * self.sim_time_s)

        # Steering yaw rate tracking
        target_wz = wz
        if has_steer:
            # Actual yaw rate lags and attenuates significantly behind command
            eff_gain = max(0.15, 1.0 - 0.65 * sev)
            target_wz = wz * eff_gain - 0.18 * sev * math.sin(0.8 * self.sim_time_s)
        gyro_z = 0.75 * self._last_gyro_z + 0.25 * target_wz + float(self.rng.normal(0.0, 0.02))
        self._last_gyro_z = gyro_z
        self._yaw = (self._yaw + gyro_z * self.dt + math.pi) % (2.0 * math.pi) - math.pi

        gyro_x = 0.12 * math.cos(self._phase) + float(self.rng.normal(0.0, 0.025))
        gyro_y = -0.10 * math.sin(self._phase) + float(self.rng.normal(0.0, 0.025))
        if has_tilt:
            gyro_x += 0.45 * sev * math.cos(1.7 * self.sim_time_s)
            gyro_y += 0.32 * sev * math.sin(1.3 * self.sim_time_s)

        g_const = 9.80665
        accel_x = -g_const * math.sin(pitch) + 0.25 * math.cos(self._phase) + float(self.rng.normal(0.0, 0.12))
        accel_y = g_const * math.sin(roll) * math.cos(pitch) + 0.22 * math.sin(self._phase) + float(self.rng.normal(0.0, 0.12))
        accel_z = g_const * math.cos(roll) * math.cos(pitch) + 0.45 * math.sin(2.0 * self._phase) + float(self.rng.normal(0.0, 0.18))
        if has_tilt:
            accel_y += 1.4 * sev * math.sin(2.2 * self.sim_time_s)
            accel_z += 1.1 * sev * math.cos(2.5 * self.sim_time_s)

        action_id = {1: 1, 2: 2, 3: 2, 4: 4 if wz >= 0 else 5}.get(mode, 1)
        speed_level = 0 if speed_mag < 0.2 else (1 if speed_mag < 0.5 else 2)

        return Stm32Frame(
            frame_seq=self.frame_seq,
            mcu_stamp_us=int(self.sim_time_s * 1_000_000),
            mode=mode,
            action_id=action_id,
            speed_level=speed_level,
            cmd_vx=float(vx),
            cmd_vy=float(vy),
            cmd_wz=float(wz),
            target_position_rad=[float(v) for v in target_pos],
            position_rad=[float(v) for v in self._actual_pos],
            velocity_rad_s=[float(v) for v in self._actual_vel],
            feedback_current_a=[float(v) for v in feedback_current],
            roll_rad=float(roll),
            pitch_rad=float(pitch),
            yaw_rad=float(self._yaw),
            gyro_rad_s=[float(gyro_x), float(gyro_y), float(gyro_z)],
            accel_m_s2=[float(accel_x), float(accel_y), float(accel_z)],
            joint_valid=[not self.condition.stale_joints] * 8,
            cmd_new=True,
            joints_new=joints_new,
            imu_new=True,
            cmd_valid=True,
            joints_valid=not self.condition.stale_joints,
            imu_valid=True,
            clock_source='sim_clock',
        )
