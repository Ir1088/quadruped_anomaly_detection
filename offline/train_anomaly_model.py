#!/usr/bin/env python3
"""Offline training script for variable-operating-condition quadruped posture anomaly detection.

Trains a portable pure-NumPy PCA-reconstruction + Mahalanobis anomaly detector on normal
multi-condition trials (varying gaits & loads), calibrates the alarm threshold, and exports
`<output>.npz` + `<output>.json` directly deployable by onboard `inference_node`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import List, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
_PKG_PARENT = _REPO_ROOT / 'src' / 'quadruped_onboard'
for p in (str(_THIS_DIR), str(_PKG_PARENT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset_utils import generate_mock_trial, load_trial, slice_causal_windows  # noqa: E402
from quadruped_onboard.models import NumpyAnomalyModel, extract_window_summary_features  # noqa: E402
from quadruped_onboard.window_builder import FEATURE_NAMES, NUM_FEATURES  # noqa: E402


def _extract_matrix(windows: np.ndarray, masks: np.ndarray) -> np.ndarray:
    return np.stack(
        [extract_window_summary_features(windows[i], masks[i]) for i in range(windows.shape[0])],
        axis=0,
    ).astype(np.float64)


def fit_numpy_anomaly_model(
    normal_feature_matrix: np.ndarray,
    window_length: int,
    variance_ratio: float = 0.95,
    recon_weight: float = 0.70,
    mahal_weight: float = 0.30,
    quantile: float = 0.995,
    threshold_margin: float = 1.15,
    z_clip: float = 12.0,
) -> dict:
    """Fit robust scaler + PCA subspace + score distribution on normal operating windows."""
    if normal_feature_matrix.shape[0] < 10:
        raise ValueError(f'Need at least 10 normal training windows, got {normal_feature_matrix.shape[0]}')

    mean = np.mean(normal_feature_matrix, axis=0)
    std = np.std(normal_feature_matrix, axis=0)
    # Guard nearly-constant channels against blowing up standardized residuals
    scale = np.where(std < 1e-2, 1.0, std)

    Z = np.clip((normal_feature_matrix - mean[None, :]) / scale[None, :], -z_clip, z_clip)
    # Economy SVD for PCA
    _u, s, vt = np.linalg.svd(Z, full_matrices=False)
    eigvals = (s ** 2) / max(1, Z.shape[0] - 1)
    total_var = float(np.sum(eigvals))
    if total_var <= 1e-12:
        k = 1
    else:
        cum = np.cumsum(eigvals) / total_var
        k = int(np.searchsorted(cum, variance_ratio) + 1)
        k = max(1, min(k, min(Z.shape[1] - 1, 24)))

    components = vt[:k, :]           # (K, F)
    pca_var = np.maximum(eigvals[:k], 1e-3)

    # Compute training normal scores to calibrate threshold
    proj = Z @ components.T          # (N, K)
    recon = proj @ components        # (N, F)
    recon_err = np.sqrt(np.mean((Z - recon) ** 2, axis=1))
    mahal = np.sqrt(np.mean((proj ** 2) / pca_var[None, :], axis=1))
    scores = recon_weight * recon_err + mahal_weight * mahal

    raw_q = float(np.quantile(scores, quantile))
    threshold = raw_q * float(threshold_margin)

    return {
        'mean': mean.astype(np.float32),
        'scale': scale.astype(np.float32),
        'pca_components': components.astype(np.float32),
        'pca_var': pca_var.astype(np.float32),
        'recon_weight': np.float32(recon_weight),
        'mahal_weight': np.float32(mahal_weight),
        'z_clip': np.float32(z_clip),
        'threshold': np.float32(threshold),
        'window_length': np.int32(window_length),
        'num_features': np.int32(NUM_FEATURES),
        'train_score_mean': float(np.mean(scores)),
        'train_score_p95': float(np.quantile(scores, 0.95)),
        'train_score_p99': float(np.quantile(scores, 0.99)),
        'train_score_max': float(np.max(scores)),
        'pca_dim': int(k),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Offline train quadruped posture anomaly model.')
    parser.add_argument(
        '--normal-trials', nargs='*', default=[],
        help='Paths to normal multi-condition trial folders (varying gaits & payloads).',
    )
    parser.add_argument(
        '--val-trials', nargs='*', default=[],
        help='Optional validation trial folders (with disturbance_on/off events) for threshold check.',
    )
    parser.add_argument(
        '--generate-demo-data', action='store_true',
        help='Generate multi-condition mock normal + anomaly trials under bags/demo_offline/ before training.',
    )
    parser.add_argument('--window-length', type=int, default=50, help='Sliding window length L.')
    parser.add_argument('--stride', type=int, default=2, help='Window sampling stride during training.')
    parser.add_argument('--quantile', type=float, default=0.995, help='Normal score quantile for threshold.')
    parser.add_argument('--margin', type=float, default=1.15, help='Safety multiplier above quantile.')
    parser.add_argument(
        '--output', default=str(_REPO_ROOT / 'models' / 'posture_anomaly_v1.npz'),
        help='Output model artifact path (.npz; metadata saved alongside as .json).',
    )
    parser.add_argument('--model-name', default='posture_pca_mahal', help='Model name in metadata.')
    parser.add_argument('--model-version', default='1.0.0', help='Model version in metadata.')
    args = parser.parse_args()

    normal_dirs: List[Path] = [Path(p) for p in args.normal_trials]
    val_dirs: List[Path] = [Path(p) for p in args.val_trials]

    if args.generate_demo_data:
        demo_root = _REPO_ROOT / 'bags' / 'demo_offline'
        print(f'[train] Generating multi-condition mock trials under {demo_root} ...')
        normal_dirs.extend([
            generate_mock_trial(demo_root, 'sim_normal_trot_0kg', duration_sec=25.0, gait='trot', payload_kg=0.0, seed=101),
            generate_mock_trial(demo_root, 'sim_normal_mixed_2kg', duration_sec=30.0, gait='mixed', payload_kg=2.0, seed=102),
            generate_mock_trial(demo_root, 'sim_normal_turn_4kg', duration_sec=25.0, gait='turn', payload_kg=4.0, seed=103),
            generate_mock_trial(demo_root, 'sim_normal_walk_5kg', duration_sec=25.0, gait='walk', payload_kg=5.0, seed=104),
        ])
        val_dirs.extend([
            generate_mock_trial(
                demo_root,
                'sim_fault_slow_response_4kg',
                duration_sec=30.0,
                gait='trot',
                payload_kg=4.0,
                fault_schedule=[(10.0, 22.0, 'slow_response', 0.85)],
                seed=201,
            ),
            generate_mock_trial(
                demo_root,
                'sim_fault_steering_sluggish_3kg',
                duration_sec=30.0,
                gait='turn',
                payload_kg=3.0,
                fault_schedule=[(10.0, 22.0, 'steering_sluggish', 0.90)],
                seed=202,
            ),
            generate_mock_trial(
                demo_root,
                'sim_fault_com_instability_5kg',
                duration_sec=30.0,
                gait='mixed',
                payload_kg=5.0,
                fault_schedule=[(10.0, 22.0, 'com_instability', 0.85)],
                seed=203,
            ),
        ])

    if not normal_dirs:
        raise SystemExit('No normal trials provided. Pass --normal-trials <dir...> or --generate-demo-data.')

    feat_blocks: List[np.ndarray] = []
    rate_estimates: List[float] = []
    trial_summaries = []
    for d in normal_dirs:
        trial = load_trial(d)
        if trial.eval_times.size >= 2:
            dts = np.diff(trial.eval_times)
            pos_dts = dts[dts > 1e-6]
            if pos_dts.size > 0:
                rate_estimates.append(float(1.0 / np.median(pos_dts)))
        wins, msks, _ts, labels = slice_causal_windows(trial, window_length=args.window_length, stride=args.stride)
        normal_sel = labels == 0
        wins = wins[normal_sel]
        msks = msks[normal_sel]
        if wins.shape[0] == 0:
            print(f'[train] Warning: {d} yielded 0 normal windows, skipping.')
            continue
        mat = _extract_matrix(wins, msks)
        feat_blocks.append(mat)
        trial_summaries.append({
            'trial_id': trial.trial_id,
            'gait': trial.manifest.get('gait_or_action', 'unknown'),
            'payload_kg': trial.manifest.get('payload_kg', 0.0),
            'windows': int(mat.shape[0]),
        })
        print(f'[train] Loaded normal trial {trial.trial_id}: {mat.shape[0]} windows')

    X_train = np.concatenate(feat_blocks, axis=0)
    fitted = fit_numpy_anomaly_model(
        X_train,
        window_length=args.window_length,
        quantile=args.quantile,
        threshold_margin=args.margin,
    )

    est_sample_rate_hz = float(np.median(rate_estimates)) if rate_estimates else 50.0
    out_path = Path(args.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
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
        sample_rate_hz=np.float32(est_sample_rate_hz),
    )

    meta = {
        'model_name': args.model_name,
        'model_version': args.model_version,
        'trained_at_utc': datetime.now(timezone.utc).isoformat(),
        'window_length': int(args.window_length),
        'sample_rate_hz': round(est_sample_rate_hz, 2),
        'num_input_channels': int(NUM_FEATURES),
        'input_feature_names': list(FEATURE_NAMES),
        'pca_dim': fitted['pca_dim'],
        'threshold': float(fitted['threshold']),
        'train_stats': {
            'total_windows': int(X_train.shape[0]),
            'score_mean': fitted['train_score_mean'],
            'score_p95': fitted['train_score_p95'],
            'score_p99': fitted['train_score_p99'],
            'score_max': fitted['train_score_max'],
        },
        'training_trials': trial_summaries,
    }
    meta_path = out_path.with_suffix('.json')
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    print(
        f'[train] Saved deployable model to {out_path}\n'
        f'        PCA dim={fitted["pca_dim"]}, threshold={float(fitted["threshold"]):.4f}, '
        f'train_p99={fitted["train_score_p99"]:.4f}'
    )

    # Optional quick validation summary
    if val_dirs:
        model = NumpyAnomalyModel(out_path)
        print('[train] Validation check:')
        for vd in val_dirs:
            trial = load_trial(vd)
            wins, msks, _ts, labels = slice_causal_windows(trial, window_length=args.window_length, stride=1)
            scores = np.array([model.raw_score(wins[i], msks[i])[0] for i in range(wins.shape[0])], dtype=np.float64)
            n_scores = scores[labels == 0]
            a_scores = scores[labels == 1]
            far = float(np.mean(n_scores >= model.threshold)) if n_scores.size else 0.0
            tpr = float(np.mean(a_scores >= model.threshold)) if a_scores.size else 0.0
            print(
                f'        {trial.trial_id}: normal_mean={n_scores.mean():.3f} (FAR={far:.3f}), '
                f'anomaly_mean={a_scores.mean():.3f} (TPR={tpr:.3f})'
            )


if __name__ == '__main__':
    main()
