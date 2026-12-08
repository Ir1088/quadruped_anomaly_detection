"""STM32 binary telemetry frame codec, stream parser, and unit/axis mapping.

Default wire protocol (v1, little-endian, #pragma pack(1) friendly for STM32):
  Bytes 0..1   : Header 0x55 0xAA
  Byte  2      : Protocol version (0x01)
  Bytes 3..4   : Payload length uint16 (= struct.calcsize(PAYLOAD_FMT) = 194)
  Bytes 5..198 : Payload:
                   uint32   frame_seq
                   uint64   mcu_stamp_us
                   uint8    mode
                   uint8    action_id
                   uint8    speed_level
                   uint8    reserved
                   float32  cmd_vx, cmd_vy, cmd_wz
                   float32  target_position[8]
                   float32  actual_position[8]
                   float32  actual_velocity[8]
                   float32  feedback_current[8]   # Explicitly current (A), NOT torque
                   float32  imu_rpy[3]            # roll, pitch, yaw
                   float32  imu_gyro[3]           # wx, wy, wz
                   float32  imu_accel[3]          # ax, ay, az
                   uint8    joint_valid_bits      # bit i == 1 -> joint i valid
                   uint8    channel_flags         # bit0: cmd_new, bit1: joints_new,
                                                  # bit2: imu_new, bit3: cmd_valid,
                                                  # bit4: joints_valid, bit5: imu_valid
  Bytes 199..200 : CRC-16/CCITT-FALSE over [version, payload_len, payload]
  Bytes 201..202 : Tail 0x0D 0x0A
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import struct
from typing import Dict, List, Sequence, Tuple

FRAME_HEADER = b'\x55\xAA'
FRAME_TAIL = b'\x0D\x0A'
PROTOCOL_VERSION = 1

PAYLOAD_FMT = '<IQBBBB3f8f8f8f8f3f3f3fBB'
PAYLOAD_SIZE = struct.calcsize(PAYLOAD_FMT)
FRAME_SIZE = 2 + 1 + 2 + PAYLOAD_SIZE + 2 + 2

FLAG_CMD_NEW = 1 << 0
FLAG_JOINTS_NEW = 1 << 1
FLAG_IMU_NEW = 1 << 2
FLAG_CMD_VALID = 1 << 3
FLAG_JOINTS_VALID = 1 << 4
FLAG_IMU_VALID = 1 << 5
FLAG_ALL_FRESH_VALID = (
    FLAG_CMD_NEW
    | FLAG_JOINTS_NEW
    | FLAG_IMU_NEW
    | FLAG_CMD_VALID
    | FLAG_JOINTS_VALID
    | FLAG_IMU_VALID
)

DEFAULT_JOINT_NAMES: Tuple[str, ...] = (
    'FL_hip',
    'FL_knee',
    'FR_hip',
    'FR_knee',
    'RL_hip',
    'RL_knee',
    'RR_hip',
    'RR_knee',
)

MODE_NAMES: Dict[int, str] = {
    0: 'IDLE',
    1: 'STAND',
    2: 'TROT',
    3: 'WALK',
    4: 'TURN',
    5: 'SQUAT',
    6: 'RECOVERY',
    255: 'UNKNOWN',
}


def crc16_ccitt(data: bytes, init: int = 0xFFFF) -> int:
    """Compute CRC-16/CCITT-FALSE (poly=0x1021, init=0xFFFF, no xorout)."""
    crc = init & 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def rpy_to_quaternion(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    """Convert ZYX Euler angles (rad) to quaternion (x, y, z, w)."""
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)

    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy
    return (qx, qy, qz, qw)


@dataclass
class Stm32ProtocolConfig:
    """Configurable joint mapping, signs, and unit conversions for STM32 telemetry."""

    joint_names: List[str] = field(default_factory=lambda: list(DEFAULT_JOINT_NAMES))
    # Map canonical joint index i -> raw STM32 wire slot index joint_wire_order[i]
    joint_wire_order: List[int] = field(default_factory=lambda: list(range(8)))
    joint_signs: List[float] = field(default_factory=lambda: [1.0] * 8)
    joint_angle_scale: float = 1.0      # e.g. pi/180 if STM32 sends degrees
    joint_velocity_scale: float = 1.0   # e.g. pi/180 or 2*pi/60 for RPM
    current_scale: float = 1.0          # e.g. 0.001 if STM32 sends mA
    imu_angle_scale: float = 1.0
    imu_gyro_scale: float = 1.0
    imu_accel_scale: float = 1.0        # e.g. 9.80665 if STM32 sends g
    imu_axis_signs: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    clock_source: str = 'stm32_tim'

    def validate(self) -> None:
        if len(self.joint_names) != 8:
            raise ValueError(f'Expected 8 joint_names, got {len(self.joint_names)}')
        if len(self.joint_wire_order) != 8 or sorted(self.joint_wire_order) != list(range(8)):
            raise ValueError(f'joint_wire_order must be a permutation of 0..7, got {self.joint_wire_order}')
        if len(self.joint_signs) != 8:
            raise ValueError(f'Expected 8 joint_signs, got {len(self.joint_signs)}')
        if len(self.imu_axis_signs) != 3:
            raise ValueError(f'Expected 3 imu_axis_signs, got {len(self.imu_axis_signs)}')


@dataclass
class Stm32Frame:
    """Decoded telemetry frame in canonical joint order and SI units."""

    frame_seq: int
    mcu_stamp_us: int
    mode: int
    action_id: int
    speed_level: int
    cmd_vx: float
    cmd_vy: float
    cmd_wz: float
    target_position_rad: List[float]
    position_rad: List[float]
    velocity_rad_s: List[float]
    feedback_current_a: List[float]
    roll_rad: float
    pitch_rad: float
    yaw_rad: float
    gyro_rad_s: List[float]
    accel_m_s2: List[float]
    joint_valid: List[bool]
    cmd_new: bool = True
    joints_new: bool = True
    imu_new: bool = True
    cmd_valid: bool = True
    joints_valid: bool = True
    imu_valid: bool = True
    clock_source: str = 'stm32_tim'

    @property
    def mode_name(self) -> str:
        return MODE_NAMES.get(self.mode, f'MODE_{self.mode}')

    @property
    def orientation_xyzw(self) -> Tuple[float, float, float, float]:
        return rpy_to_quaternion(self.roll_rad, self.pitch_rad, self.yaw_rad)


def encode_stm32_frame(frame: Stm32Frame) -> bytes:
    """Encode a canonical Stm32Frame into wire bytes (useful for HIL tests & alignment)."""
    if (
        len(frame.target_position_rad) != 8
        or len(frame.position_rad) != 8
        or len(frame.velocity_rad_s) != 8
        or len(frame.feedback_current_a) != 8
        or len(frame.joint_valid) != 8
    ):
        raise ValueError('Joint arrays must all have length 8')

    joint_bits = 0
    for idx, valid in enumerate(frame.joint_valid):
        if valid:
            joint_bits |= 1 << idx

    channel_flags = 0
    if frame.cmd_new:
        channel_flags |= FLAG_CMD_NEW
    if frame.joints_new:
        channel_flags |= FLAG_JOINTS_NEW
    if frame.imu_new:
        channel_flags |= FLAG_IMU_NEW
    if frame.cmd_valid:
        channel_flags |= FLAG_CMD_VALID
    if frame.joints_valid:
        channel_flags |= FLAG_JOINTS_VALID
    if frame.imu_valid:
        channel_flags |= FLAG_IMU_VALID

    payload = struct.pack(
        PAYLOAD_FMT,
        int(frame.frame_seq) & 0xFFFFFFFF,
        int(frame.mcu_stamp_us) & 0xFFFFFFFFFFFFFFFF,
        int(frame.mode) & 0xFF,
        int(frame.action_id) & 0xFF,
        int(frame.speed_level) & 0xFF,
        0,
        float(frame.cmd_vx),
        float(frame.cmd_vy),
        float(frame.cmd_wz),
        *[float(v) for v in frame.target_position_rad],
        *[float(v) for v in frame.position_rad],
        *[float(v) for v in frame.velocity_rad_s],
        *[float(v) for v in frame.feedback_current_a],
        float(frame.roll_rad),
        float(frame.pitch_rad),
        float(frame.yaw_rad),
        *[float(v) for v in frame.gyro_rad_s],
        *[float(v) for v in frame.accel_m_s2],
        joint_bits,
        channel_flags,
    )
    body = struct.pack('<BH', PROTOCOL_VERSION, PAYLOAD_SIZE) + payload
    crc = crc16_ccitt(body)
    return FRAME_HEADER + body + struct.pack('<H', crc) + FRAME_TAIL


def decode_stm32_payload(payload: bytes, config: Stm32ProtocolConfig) -> Stm32Frame:
    """Unpack verified payload bytes into a canonical SI-unit Stm32Frame."""
    unpacked = struct.unpack(PAYLOAD_FMT, payload)
    frame_seq = int(unpacked[0])
    mcu_stamp_us = int(unpacked[1])
    mode = int(unpacked[2])
    action_id = int(unpacked[3])
    speed_level = int(unpacked[4])
    # unpacked[5] is reserved
    cmd_vx, cmd_vy, cmd_wz = float(unpacked[6]), float(unpacked[7]), float(unpacked[8])

    raw_target = unpacked[9:17]
    raw_pos = unpacked[17:25]
    raw_vel = unpacked[25:33]
    raw_cur = unpacked[33:41]
    raw_rpy = unpacked[41:44]
    raw_gyro = unpacked[44:47]
    raw_accel = unpacked[47:50]
    joint_bits = int(unpacked[50])
    channel_flags = int(unpacked[51])

    order = config.joint_wire_order
    signs = config.joint_signs
    target_pos = [
        float(raw_target[order[i]]) * config.joint_angle_scale * signs[i]
        for i in range(8)
    ]
    pos = [
        float(raw_pos[order[i]]) * config.joint_angle_scale * signs[i]
        for i in range(8)
    ]
    vel = [
        float(raw_vel[order[i]]) * config.joint_velocity_scale * signs[i]
        for i in range(8)
    ]
    cur = [
        float(raw_cur[order[i]]) * config.current_scale
        for i in range(8)
    ]
    jvalid = [bool((joint_bits >> order[i]) & 1) for i in range(8)]

    sx, sy, sz = config.imu_axis_signs
    roll = float(raw_rpy[0]) * config.imu_angle_scale * sx
    pitch = float(raw_rpy[1]) * config.imu_angle_scale * sy
    yaw = float(raw_rpy[2]) * config.imu_angle_scale * sz
    gyro = [
        float(raw_gyro[0]) * config.imu_gyro_scale * sx,
        float(raw_gyro[1]) * config.imu_gyro_scale * sy,
        float(raw_gyro[2]) * config.imu_gyro_scale * sz,
    ]
    accel = [
        float(raw_accel[0]) * config.imu_accel_scale * sx,
        float(raw_accel[1]) * config.imu_accel_scale * sy,
        float(raw_accel[2]) * config.imu_accel_scale * sz,
    ]

    return Stm32Frame(
        frame_seq=frame_seq,
        mcu_stamp_us=mcu_stamp_us,
        mode=mode,
        action_id=action_id,
        speed_level=speed_level,
        cmd_vx=cmd_vx,
        cmd_vy=cmd_vy,
        cmd_wz=cmd_wz,
        target_position_rad=target_pos,
        position_rad=pos,
        velocity_rad_s=vel,
        feedback_current_a=cur,
        roll_rad=roll,
        pitch_rad=pitch,
        yaw_rad=yaw,
        gyro_rad_s=gyro,
        accel_m_s2=accel,
        joint_valid=jvalid,
        cmd_new=bool(channel_flags & FLAG_CMD_NEW),
        joints_new=bool(channel_flags & FLAG_JOINTS_NEW),
        imu_new=bool(channel_flags & FLAG_IMU_NEW),
        cmd_valid=bool(channel_flags & FLAG_CMD_VALID),
        joints_valid=bool(channel_flags & FLAG_JOINTS_VALID),
        imu_valid=bool(channel_flags & FLAG_IMU_VALID),
        clock_source=config.clock_source,
    )


class Stm32StreamParser:
    """Incremental byte-stream parser with resync, CRC checking, and drop counting."""

    def __init__(self, config: Stm32ProtocolConfig | None = None) -> None:
        self.config = config or Stm32ProtocolConfig()
        self.config.validate()
        self._buf = bytearray()
        self.total_frames_rx = 0
        self.dropped_frame_count = 0
        self.crc_error_count = 0
        self.parse_error_count = 0
        self.last_frame_seq: int | None = None

    def feed(self, data: bytes) -> List[Stm32Frame]:
        """Feed raw serial bytes and return all valid decoded frames."""
        if data:
            self._buf.extend(data)
        frames: List[Stm32Frame] = []

        while len(self._buf) >= FRAME_SIZE:
            header_idx = self._buf.find(FRAME_HEADER)
            if header_idx < 0:
                # Keep trailing 0x55 if it might start the next header
                if self._buf and self._buf[-1] == FRAME_HEADER[0]:
                    del self._buf[:-1]
                else:
                    self._buf.clear()
                break
            if header_idx > 0:
                del self._buf[:header_idx]
            if len(self._buf) < FRAME_SIZE:
                break

            version = self._buf[2]
            payload_len = struct.unpack_from('<H', self._buf, 3)[0]
            if version != PROTOCOL_VERSION or payload_len != PAYLOAD_SIZE:
                self.parse_error_count += 1
                del self._buf[:2]
                continue

            if self._buf[FRAME_SIZE - 2:FRAME_SIZE] != FRAME_TAIL:
                self.parse_error_count += 1
                del self._buf[:2]
                continue

            body = bytes(self._buf[2:5 + PAYLOAD_SIZE])
            rx_crc = struct.unpack_from('<H', self._buf, 5 + PAYLOAD_SIZE)[0]
            calc_crc = crc16_ccitt(body)
            if rx_crc != calc_crc:
                self.crc_error_count += 1
                del self._buf[:2]
                continue

            payload = bytes(self._buf[5:5 + PAYLOAD_SIZE])
            del self._buf[:FRAME_SIZE]
            frame = decode_stm32_payload(payload, self.config)
            self._update_seq_stats(frame.frame_seq)
            frames.append(frame)

        return frames

    def _update_seq_stats(self, seq: int) -> None:
        self.total_frames_rx += 1
        if self.last_frame_seq is not None:
            expected = (self.last_frame_seq + 1) & 0xFFFFFFFF
            delta = (seq - expected) & 0xFFFFFFFF
            # Treat reasonable forward jumps as dropped frames; ignore wrap/reset backwards
            if 0 < delta < 100000:
                self.dropped_frame_count += delta
        self.last_frame_seq = seq
