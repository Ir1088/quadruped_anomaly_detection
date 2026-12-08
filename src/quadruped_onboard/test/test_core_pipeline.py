"""Unit and end-to-end tests for STM32 protocol, causal window, placeholder/trained models, and offline training."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

_PKG_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _PKG_ROOT.parents[1]
for p in (str(_PKG_ROOT), str(_REPO_ROOT / 'offline')):
    if p not in sys.path:
        sys.path.insert(0, p)

from quadruped_onboard.mock_simulator import MockOperatingCondition, MockQuadrupedSimulator  # noqa: E402
from quadruped_onboard.models import (  # noqa: E402
    NumpyAnomalyModel,
    PlaceholderAnomalyModel,
    load_anomaly_model,
)
from quadruped_onboard.protocol import (  # noqa: E402
    FRAME_SIZE,
    Stm32Frame,
    Stm32ProtocolConfig,
    Stm32StreamParser,
    encode_stm32_frame,
)
from quadruped_onboard.window_builder import (  # noqa: E402
    NUM_FEATURES,
    CausalWindowBuffer,
    TelemetrySample,
)
from dataset_utils import generate_mock_trial, load_trial, slice_causal_windows  # noqa: E402
from evaluate_offline import evaluate_trial  # noqa: E402
from train_anomaly_model import fit_numpy_anomaly_model  # noqa: E402
from quadruped_onboard.models import extract_window_summary_features  # noqa: E402


def _make_sample_frame(seq: int = 1, mcu_us: int = 10000) -> Stm32Frame:
    return Stm32Frame(
        frame_seq=seq,
        mcu_stamp_us=mcu_us,
        mode=2,
        action_id=2,
        speed_level=1,
        cmd_vx=0.4,
        cmd_vy=0.0,
        cmd_wz=0.2,
        target_position_rad=[0.1 * i for i in range(8)],
        position_rad=[0.1 * i - 0.02 for i in range(8)],
        velocity_rad_s=[0.5] * 8,
        feedback_current_a=[2.0 + 0.1 * i for i in range(8)],
        roll_rad=0.05,
        pitch_rad=-0.03,
        yaw_rad=0.4,
        gyro_rad_s=[0.01, -0.02, 0.19],
        accel_m_s2=[0.1, -0.1, 9.81],
        joint_valid=[True, True, True, False, True, True, True, True],
    )


def test_stm32_codec_resync_crc_and_drop_counting() -> None:
    cfg = Stm32ProtocolConfig(
        joint_wire_order=[7, 6, 5, 4, 3, 2, 1, 0],
        joint_signs=[-1.0] * 8,
        current_scale=0.001,  # mA -> A
    )
    parser = Stm32StreamParser(cfg)

    f1 = _make_sample_frame(seq=10, mcu_us=100_000)
    f2 = _make_sample_frame(seq=13, mcu_us=160_000)  # 2 dropped frames (11, 12)
    b1 = encode_stm32_frame(f1)
    b2 = encode_stm32_frame(f2)
    assert len(b1) == FRAME_SIZE

    # Corrupt one frame's payload to trigger CRC error
    bad = bytearray(b1)
    bad[12] ^= 0xFF

    stream = b'\x00\x99\x55\x00' + bytes(bad) + b'\xAA' + b1 + b2
    decoded = parser.feed(stream)

    assert len(decoded) == 2
    assert parser.crc_error_count == 1
    assert parser.dropped_frame_count == 2
    assert parser.total_frames_rx == 2

    # Check remapped order, sign flip, and mA->A scaling
    d0 = decoded[0]
    assert d0.frame_seq == 10
    assert math.isclose(d0.target_position_rad[0], -f1.target_position_rad[7], rel_tol=1e-5)
    assert math.isclose(d0.feedback_current_a[0], f1.feedback_current_a[7] * 0.001, rel_tol=1e-5)
    assert d0.joint_valid[4] is False  # original index 3 mapped to canonical index 4


def test_causal_window_mask_gap_reset_and_placeholder() -> None:
    buf = CausalWindowBuffer(window_length=10, stale_timeout_sec=0.25, gap_reset_sec=0.6, min_valid_ratio=0.7)
    placeholder = PlaceholderAnomalyModel()

    for i in range(10):
        t = 100.0 + i * 0.05
        s = TelemetrySample(
            eval_time_sec=t,
            cmd_time_sec=t,
            cmd_valid=True,
            cmd_wz=0.5,
            target_position_rad=np.zeros(8, dtype=np.float32),
            joints_time_sec=t,
            joints_valid=True,
            position_rad=np.full(8, 0.05, dtype=np.float32),
            velocity_rad_s=np.zeros(8, dtype=np.float32),
            feedback_current_a=np.full(8, 2.0, dtype=np.float32),
            imu_time_sec=t,
            imu_valid=True,
            roll_rad=0.02,
            pitch_rad=0.01,
            gyro_rad_s=np.array([0.0, 0.0, 0.45], dtype=np.float32),
            accel_m_s2=np.array([0.0, 0.0, 9.81], dtype=np.float32),
        )
        snap = buf.push(s)

    assert snap.is_warmed_up is True
    assert snap.window.shape == (10, NUM_FEATURES)
    assert snap.mask.shape == (10, NUM_FEATURES)
    assert snap.valid_ratio > 0.99

    res = placeholder.predict(snap.window, snap.mask)
    assert res.model_state == 'UNLOADED'
    assert res.model_state_label == '未加载模型'
    assert res.alarm_active is False

    # Inject a stream gap (> 0.6 s): buffer must reset and re-warm
    s_after_gap = TelemetrySample(
        eval_time_sec=102.0,
        joints_time_sec=102.0,
        joints_valid=True,
        position_rad=np.zeros(8, dtype=np.float32),
        velocity_rad_s=np.zeros(8, dtype=np.float32),
        feedback_current_a=np.ones(8, dtype=np.float32),
    )
    snap_gap = buf.push(s_after_gap)
    assert snap_gap.reset_reason.startswith('gap_reset')
    assert snap_gap.is_warmed_up is False
    assert snap_gap.valid_steps == 1


def test_async_frozen_channel_is_masked_out() -> None:
    """When joints freeze (last_true_update_stamp stops advancing) while IMU stays fresh,
    joints features must be masked False while IMU features stay True."""
    buf = CausalWindowBuffer(window_length=5, stale_timeout_sec=0.25, gap_reset_sec=1.0)
    s = TelemetrySample(
        eval_time_sec=200.50,
        cmd_time_sec=200.50,
        cmd_valid=True,
        target_position_rad=np.zeros(8, dtype=np.float32),
        joints_time_sec=200.00,  # frozen 0.50 s ago (> 0.25 s)
        joints_valid=True,
        position_rad=np.ones(8, dtype=np.float32),
        velocity_rad_s=np.zeros(8, dtype=np.float32),
        feedback_current_a=np.full(8, 2.0, dtype=np.float32),
        imu_time_sec=200.50,     # fresh
        imu_valid=True,
        roll_rad=0.05,
        pitch_rad=0.02,
        gyro_rad_s=np.array([0.0, 0.0, 0.1], dtype=np.float32),
        accel_m_s2=np.array([0.0, 0.0, 9.81], dtype=np.float32),
    )
    snap = buf.push(s)
    assert snap.is_stale is False
    # Actual joint positions (12..20) & tracking errors (20..28) must be masked False
    assert not np.any(snap.mask[-1, 12:44])
    # IMU channels (44..53) must remain masked True
    assert np.all(snap.mask[-1, 44:53])


def test_offline_train_and_detect_variable_condition_faults(tmp_path: Path) -> None:
    normal_trials = [
        generate_mock_trial(tmp_path, 'n_trot_0kg', duration_sec=15.0, gait='trot', payload_kg=0.0, seed=1),
        generate_mock_trial(tmp_path, 'n_mixed_2kg', duration_sec=18.0, gait='mixed', payload_kg=2.0, seed=2),
        generate_mock_trial(tmp_path, 'n_turn_4kg', duration_sec=15.0, gait='turn', payload_kg=4.0, seed=3),
    ]
    fault_trial_dir = generate_mock_trial(
        tmp_path,
        'f_combined_3kg',
        duration_sec=20.0,
        gait='turn',
        payload_kg=3.0,
        fault_schedule=[(8.0, 16.0, 'combined', 0.9)],
        seed=9,
    )

    feats = []
    for d in normal_trials:
        tr = load_trial(d)
        w, m, _t, y = slice_causal_windows(tr, window_length=40, stride=2)
        w, m = w[y == 0], m[y == 0]
        feats.append(np.stack([extract_window_summary_features(w[i], m[i]) for i in range(len(w))], axis=0))
    X = np.concatenate(feats, axis=0)
    fitted = fit_numpy_anomaly_model(X, window_length=40, quantile=0.99, threshold_margin=1.15)

    art = tmp_path / 'model.npz'
    np.savez(
        art,
        mean=fitted['mean'],
        scale=fitted['scale'],
        pca_components=fitted['pca_components'],
        pca_var=fitted['pca_var'],
        recon_weight=fitted['recon_weight'],
        mahal_weight=fitted['mahal_weight'],
        z_clip=fitted['z_clip'],
        threshold=fitted['threshold'],
        window_length=fitted['window_length'],
        num_features=fitted['num_features'],
    )

    model = load_anomaly_model(model_type='artifact', artifact_path=str(art), alarm_debounce_count=3)
    assert isinstance(model, NumpyAnomalyModel)

    report = evaluate_trial(fault_trial_dir, model, window_length=40)
    assert report['auroc'] is not None and report['auroc'] >= 0.90
    assert report['recall'] >= 0.60
    assert report['false_alarm_rate'] <= 0.10
    assert len(report['detection_latencies_sec']) == 1
    assert report['detection_latencies_sec'][0] < 3.0
