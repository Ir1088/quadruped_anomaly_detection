"""Offline dataset loading, event-interval labeling, and synthetic multi-condition trial builder.

Shares the exact same feature schema and sliding-window logic as onboard `quadruped_onboard`
so models trained on the dev PC deploy to the onboard computer with zero train-serve skew.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Allow importing quadruped_onboard directly on a dev PC even without ROS 2 installed
_REPO_ROOT = Path(__file__).resolve().parents[1]
_PKG_PARENT = _REPO_ROOT / 'src' / 'quadruped_onboard'
if str(_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(_PKG_PARENT))

from quadruped_onboard.mock_simulator import MockOperatingCondition, MockQuadrupedSimulator  # noqa: E402
from quadruped_onboard.window_builder import (  # noqa: E402
    FEATURE_NAMES,
    CausalWindowBuffer,
    TelemetrySample,
    sample_to_vector_and_mask,
)


@dataclass
class LoadedTrial:
    """In-memory representation of a recorded trial folder."""

    trial_id: str
    trial_dir: Path
    manifest: Dict[str, Any]
    eval_times: np.ndarray        # (T,) float64
    features: np.ndarray          # (T, D) float32
    masks: np.ndarray             # (T, D) bool
    events: List[Dict[str, Any]]


def _repack_from_jsonl(jsonl_path: Path, stale_timeout_sec: float = 0.25) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """Rebuild aligned (eval_times, features, masks, events) from raw telemetry_log.jsonl."""
    events: List[Dict[str, Any]] = []
    latest_cmd: Optional[Dict[str, Any]] = None
    latest_joints: Optional[Dict[str, Any]] = None
    latest_imu: Optional[Dict[str, Any]] = None

    times: List[float] = []
    vecs: List[np.ndarray] = []
    masks: List[np.ndarray] = []

    with jsonl_path.open('r', encoding='utf-8') as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            topic = rec.get('topic', '')
            if topic == '/experiment/event':
                events.append(rec)
                continue
            if topic == '/robot/command':
                latest_cmd = rec
                continue
            if topic == '/robot/joints':
                latest_joints = rec
            elif topic == '/robot/imu':
                latest_imu = rec
            else:
                continue

            # Emit a causal snapshot on each joints arrival (or imu if no joints yet)
            if topic != '/robot/joints' and latest_joints is not None:
                continue
            t = float(rec.get('stamp_sec', 0.0))
            sample = TelemetrySample(eval_time_sec=t)
            if latest_cmd is not None:
                sample.cmd_time_sec = float(latest_cmd.get('last_true_update_sec', latest_cmd.get('stamp_sec', t)))
                sample.cmd_valid = bool(latest_cmd.get('data_valid', True))
                sample.cmd_mode = float(latest_cmd.get('mode', 0))
                sample.cmd_vx = float(latest_cmd.get('cmd_vx', 0.0))
                sample.cmd_vy = float(latest_cmd.get('cmd_vy', 0.0))
                sample.cmd_wz = float(latest_cmd.get('cmd_wz', 0.0))
                sample.target_position_rad = np.asarray(latest_cmd.get('target_position_rad', [0.0] * 8), dtype=np.float32)
            if latest_joints is not None:
                sample.joints_time_sec = float(latest_joints.get('last_true_update_sec', latest_joints.get('stamp_sec', t)))
                sample.joints_valid = bool(latest_joints.get('data_valid', True))
                sample.joint_valid_mask = np.asarray(latest_joints.get('joint_valid', [True] * 8), dtype=bool)
                sample.position_rad = np.asarray(latest_joints.get('position_rad', [0.0] * 8), dtype=np.float32)
                sample.velocity_rad_s = np.asarray(latest_joints.get('velocity_rad_s', [0.0] * 8), dtype=np.float32)
                sample.feedback_current_a = np.asarray(latest_joints.get('feedback_current_a', [0.0] * 8), dtype=np.float32)
            if latest_imu is not None:
                sample.imu_time_sec = float(latest_imu.get('last_true_update_sec', latest_imu.get('stamp_sec', t)))
                sample.imu_valid = bool(latest_imu.get('data_valid', True))
                sample.roll_rad = float(latest_imu.get('roll_rad', 0.0))
                sample.pitch_rad = float(latest_imu.get('pitch_rad', 0.0))
                sample.yaw_rad = float(latest_imu.get('yaw_rad', 0.0))
                sample.gyro_rad_s = np.asarray(latest_imu.get('gyro_rad_s', [0.0, 0.0, 0.0]), dtype=np.float32)
                sample.accel_m_s2 = np.asarray(latest_imu.get('accel_m_s2', [0.0, 0.0, 9.80665]), dtype=np.float32)

            v, m, _ = sample_to_vector_and_mask(sample, stale_timeout_sec=stale_timeout_sec)
            times.append(t)
            vecs.append(v)
            masks.append(m)

    if not vecs:
        return (
            np.zeros((0,), dtype=np.float64),
            np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32),
            np.zeros((0, len(FEATURE_NAMES)), dtype=bool),
            events,
        )
    return (
        np.asarray(times, dtype=np.float64),
        np.stack(vecs, axis=0).astype(np.float32),
        np.stack(masks, axis=0).astype(bool),
        events,
    )


def load_trial(trial_dir: str | Path) -> LoadedTrial:
    """Load a recorded trial folder (packed_dataset.npz or telemetry_log.jsonl)."""
    tdir = Path(trial_dir).expanduser().resolve()
    manifest_path = tdir / 'trial_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
    trial_id = str(manifest.get('trial_id', tdir.name))

    npz_path = tdir / 'packed_dataset.npz'
    jsonl_path = tdir / 'telemetry_log.jsonl'
    if npz_path.exists():
        data = np.load(npz_path, allow_pickle=False)
        eval_times = data['eval_times'].astype(np.float64)
        features = data['features'].astype(np.float32)
        masks = data['masks'].astype(bool)
        events = list(manifest.get('events', []))
        if not events and 'events_json' in data:
            events = json.loads(str(data['events_json']))
    elif jsonl_path.exists():
        eval_times, features, masks, events = _repack_from_jsonl(jsonl_path)
    else:
        raise FileNotFoundError(f'Neither packed_dataset.npz nor telemetry_log.jsonl found in {tdir}')

    return LoadedTrial(
        trial_id=trial_id,
        trial_dir=tdir,
        manifest=manifest,
        eval_times=eval_times,
        features=features,
        masks=masks,
        events=events,
    )


def extract_anomaly_intervals(events: Sequence[Dict[str, Any]], end_time_sec: float) -> List[Tuple[float, float]]:
    """Pair disturbance_on / fault_start events with disturbance_off / fault_end into intervals."""
    sorted_evs = sorted(events, key=lambda e: float(e.get('stamp_sec', 0.0)))
    intervals: List[Tuple[float, float]] = []
    open_start: Optional[float] = None
    for ev in sorted_evs:
        etype = str(ev.get('event_type', '')).strip().lower()
        t = float(ev.get('stamp_sec', 0.0))
        if etype in ('disturbance_on', 'fault_start', 'anomaly_start'):
            if open_start is None:
                open_start = t
        elif etype in ('disturbance_off', 'fault_end', 'anomaly_end'):
            if open_start is not None:
                intervals.append((open_start, t))
                open_start = None
    if open_start is not None:
        intervals.append((open_start, float(end_time_sec)))
    return intervals


def label_timestamps(eval_times: np.ndarray, intervals: Sequence[Tuple[float, float]]) -> np.ndarray:
    """Return binary ground-truth labels (0=normal, 1=anomaly) for each timestamp."""
    labels = np.zeros(eval_times.shape[0], dtype=np.int32)
    for start_t, end_t in intervals:
        labels[(eval_times >= start_t) & (eval_times <= end_t)] = 1
    return labels


def slice_causal_windows(
    trial: LoadedTrial,
    window_length: int = 50,
    stride: int = 1,
    min_valid_ratio: float = 0.6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Slice strictly causal (N, L, D) windows, masks, eval_times, and binary labels."""
    T, D = trial.features.shape
    if T < window_length:
        return (
            np.zeros((0, window_length, D), dtype=np.float32),
            np.zeros((0, window_length, D), dtype=bool),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.int32),
        )

    intervals = extract_anomaly_intervals(trial.events, float(trial.eval_times[-1]))
    step_labels = label_timestamps(trial.eval_times, intervals)

    wins: List[np.ndarray] = []
    msks: List[np.ndarray] = []
    ts: List[float] = []
    ys: List[int] = []

    step = max(1, int(stride))
    for end_idx in range(window_length - 1, T, step):
        start_idx = end_idx - window_length + 1
        w = trial.features[start_idx:end_idx + 1]
        m = trial.masks[start_idx:end_idx + 1]
        if float(m.mean()) < min_valid_ratio:
            continue
        wins.append(w)
        msks.append(m)
        ts.append(float(trial.eval_times[end_idx]))
        ys.append(int(step_labels[end_idx]))

    if not wins:
        return (
            np.zeros((0, window_length, D), dtype=np.float32),
            np.zeros((0, window_length, D), dtype=bool),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.int32),
        )

    return (
        np.stack(wins, axis=0).astype(np.float32),
        np.stack(msks, axis=0).astype(bool),
        np.asarray(ts, dtype=np.float64),
        np.asarray(ys, dtype=np.int32),
    )


def generate_mock_trial(
    output_dir: str | Path,
    trial_id: str,
    duration_sec: float = 30.0,
    rate_hz: float = 50.0,
    gait: str = 'mixed',
    payload_kg: float = 2.0,
    fault_schedule: Optional[List[Tuple[float, float, str, float]]] = None,
    seed: int = 42,
) -> Path:
    """Generate a complete packed mock trial folder offline (no ROS 2 required).

    fault_schedule: list of (start_sec, end_sec, fault_mode, fault_severity).
    """
    tdir = Path(output_dir).expanduser().resolve() / trial_id
    tdir.mkdir(parents=True, exist_ok=True)
    cond = MockOperatingCondition(gait=gait, payload_kg=payload_kg)
    sim = MockQuadrupedSimulator(rate_hz=rate_hz, seed=seed, condition=cond)

    schedule = fault_schedule or []
    n_steps = int(round(duration_sec * rate_hz))
    base_time = 1_700_000_000.0

    eval_times: List[float] = []
    mcu_us: List[int] = []
    seqs: List[int] = []
    vecs: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    events: List[Dict[str, Any]] = [
        {
            'stamp_sec': base_time + 0.5,
            'trial_id': trial_id,
            'event_type': 'motion_start',
            'label': f'start_{gait}',
            'note': f'gait={gait}, payload={payload_kg}kg',
            'clock_source': 'sim_clock',
        }
    ]

    for start_s, end_s, fmode, fsev in schedule:
        events.append({
            'stamp_sec': base_time + start_s,
            'trial_id': trial_id,
            'event_type': 'disturbance_on',
            'label': fmode,
            'note': f'severity={fsev}',
            'clock_source': 'sim_clock',
        })
        events.append({
            'stamp_sec': base_time + end_s,
            'trial_id': trial_id,
            'event_type': 'disturbance_off',
            'label': fmode,
            'note': 'recovered',
            'clock_source': 'sim_clock',
        })

    for step_idx in range(n_steps):
        rel_t = (step_idx + 1) / rate_hz
        active_fault = ('none', 0.0)
        for start_s, end_s, fmode, fsev in schedule:
            if start_s <= rel_t <= end_s:
                active_fault = (fmode, fsev)
                break
        sim.condition.fault_mode = active_fault[0]
        sim.condition.fault_severity = active_fault[1]

        frame = sim.step()
        if frame is None:
            continue

        t = base_time + rel_t
        sample = TelemetrySample(
            eval_time_sec=t,
            cmd_time_sec=t,
            cmd_valid=frame.cmd_valid,
            cmd_mode=float(frame.mode),
            cmd_vx=frame.cmd_vx,
            cmd_vy=frame.cmd_vy,
            cmd_wz=frame.cmd_wz,
            target_position_rad=np.asarray(frame.target_position_rad, dtype=np.float32),
            joints_time_sec=t,
            joints_valid=frame.joints_valid,
            joint_valid_mask=np.asarray(frame.joint_valid, dtype=bool),
            position_rad=np.asarray(frame.position_rad, dtype=np.float32),
            velocity_rad_s=np.asarray(frame.velocity_rad_s, dtype=np.float32),
            feedback_current_a=np.asarray(frame.feedback_current_a, dtype=np.float32),
            imu_time_sec=t,
            imu_valid=frame.imu_valid,
            roll_rad=frame.roll_rad,
            pitch_rad=frame.pitch_rad,
            yaw_rad=frame.yaw_rad,
            gyro_rad_s=np.asarray(frame.gyro_rad_s, dtype=np.float32),
            accel_m_s2=np.asarray(frame.accel_m_s2, dtype=np.float32),
        )
        v, m, _ = sample_to_vector_and_mask(sample)
        eval_times.append(t)
        mcu_us.append(frame.mcu_stamp_us)
        seqs.append(frame.frame_seq)
        vecs.append(v)
        masks.append(m)

    np.savez_compressed(
        tdir / 'packed_dataset.npz',
        eval_times=np.asarray(eval_times, dtype=np.float64),
        features=np.stack(vecs, axis=0).astype(np.float32),
        masks=np.stack(masks, axis=0).astype(bool),
        mcu_stamps_us=np.asarray(mcu_us, dtype=np.uint64),
        frame_seqs=np.asarray(seqs, dtype=np.uint32),
        host_minus_mcu_offset_us=np.zeros(len(eval_times), dtype=np.int64),
        feature_names=np.asarray(FEATURE_NAMES),
        events_json=np.asarray(json.dumps(events, ensure_ascii=False)),
    )

    manifest = {
        'trial_id': trial_id,
        'source_mode': 'mock',
        'data_origin_tag': '模拟(mock)',
        'gait_or_action': gait,
        'payload_kg': float(payload_kg),
        'operating_condition': 'with_fault' if schedule else 'normal',
        'config_version': 'v0.1.0',
        'start_time_utc': datetime.now(timezone.utc).isoformat(),
        'duration_sec': float(duration_sec),
        'packed_samples': len(eval_times),
        'events': events,
        'packed_dataset_path': str(tdir / 'packed_dataset.npz'),
    }
    (tdir / 'trial_manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding='utf-8',
    )
    return tdir
