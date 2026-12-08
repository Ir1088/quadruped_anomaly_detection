#!/usr/bin/env python3
"""Read-only STM32 serial telemetry sniffer & protocol alignment verifier.

Safety guarantee: NEVER writes any bytes to the serial port (strictly read-only).
Useful for verifying baudrate, raw hex framing, CRC-16 validity, packet rate,
and joint/IMU fields when first bringing up real STM32 hardware.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PKG_PARENT = _REPO_ROOT / 'src' / 'quadruped_onboard'
if str(_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(_PKG_PARENT))

from quadruped_onboard.protocol import FRAME_SIZE, Stm32ProtocolConfig, Stm32StreamParser  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Read-only STM32 serial sniffer (NEVER sends bytes to robot).'
    )
    parser.add_argument('--port', default='/dev/ttyUSB0', help='Serial port, e.g. /dev/ttyUSB0 or /dev/ttyleg')
    parser.add_argument('--baud', type=int, default=460800, help='Baudrate (default: 460800)')
    parser.add_argument('--duration', type=float, default=10.0, help='Listen duration in seconds (0 = infinite)')
    parser.add_argument('--show-hex', type=int, default=32, help='Print first N raw bytes in hex on arrival (0 = off)')
    args = parser.parse_args()

    try:
        import serial  # type: ignore
    except ImportError as exc:
        raise SystemExit(f'pyserial is required: {exc}')

    print(f'[sniff] Opening {args.port} @ {args.baud} baud (STRICTLY READ-ONLY, expected frame={FRAME_SIZE} B)...')
    ser = serial.Serial(
        port=args.port,
        baudrate=args.baud,
        bytesize=serial.EIGHTBITS,
        parity=serial.PARITY_NONE,
        stopbits=serial.STOPBITS_ONE,
        timeout=0.05,
    )

    parser_obj = Stm32StreamParser(Stm32ProtocolConfig())
    t_start = time.monotonic()
    last_report = t_start
    total_bytes = 0
    hex_printed = False
    last_frame = None

    try:
        while True:
            now = time.monotonic()
            if args.duration > 0 and (now - t_start) >= args.duration:
                break

            chunk = ser.read(512)
            if chunk:
                total_bytes += len(chunk)
                if args.show_hex > 0 and not hex_printed:
                    preview = ' '.join(f'{b:02X}' for b in chunk[:args.show_hex])
                    print(f'[sniff] First raw bytes ({min(len(chunk), args.show_hex)} B): {preview}')
                    hex_printed = True

                frames = parser_obj.feed(chunk)
                if frames:
                    last_frame = frames[-1]

            if (now - last_report) >= 1.0:
                elapsed = max(now - t_start, 1e-6)
                hz = parser_obj.total_frames_rx / elapsed
                print(
                    f'[sniff] t={elapsed:5.1f}s bytes={total_bytes:7d} ({total_bytes / elapsed:7.1f} B/s) | '
                    f'frames={parser_obj.total_frames_rx:5d} ({hz:5.1f} Hz) '
                    f'drop={parser_obj.dropped_frame_count} crc_err={parser_obj.crc_error_count} '
                    f'parse_err={parser_obj.parse_error_count}'
                )
                if last_frame is not None:
                    f = last_frame
                    print(
                        f'        seq={f.frame_seq} mcu_us={f.mcu_stamp_us} mode={f.mode_name} '
                        f'rpy=({math.degrees(f.roll_rad):+.1f},{math.degrees(f.pitch_rad):+.1f},{math.degrees(f.yaw_rad):+.1f})deg '
                        f'q={[round(x, 2) for x in f.position_rad]} '
                        f'I={[round(x, 2) for x in f.feedback_current_a]}A'
                    )
                last_report = now
    except KeyboardInterrupt:
        pass
    finally:
        ser.close()
        print(
            f'[sniff] Closed {args.port}. Summary: bytes={total_bytes}, '
            f'valid_frames={parser_obj.total_frames_rx}, drop={parser_obj.dropped_frame_count}, '
            f'crc_err={parser_obj.crc_error_count}, parse_err={parser_obj.parse_error_count}'
        )


if __name__ == '__main__':
    main()
