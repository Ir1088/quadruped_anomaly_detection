#!/usr/bin/env python3
"""Offline replay, quantitative evaluation, and optional figure plotting for recorded trials.

Runs the exact same `predict(window, mask)` interface used onboard, computes AUROC,
Precision/Recall/F1, false alarm rate, and detection latency after `disturbance_on`.
Pass `--plot-dir <dir>` to render publication-ready PNG diagnostic timelines.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
_PKG_PARENT = _REPO_ROOT / 'src' / 'quadruped_onboard'
for p in (str(_THIS_DIR), str(_PKG_PARENT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset_utils import extract_anomaly_intervals, load_trial, slice_causal_windows  # noqa: E402
from quadruped_onboard.models import load_anomaly_model  # noqa: E402
from quadruped_onboard.window_builder import (  # noqa: E402
    IDX_CURRENT,
    IDX_PITCH,
    IDX_ROLL,
    IDX_TRACK_ERR,
    IDX_YAW_DEFICIT,
)


def compute_auroc(labels: np.ndarray, scores: np.ndarray) -> Optional[float]:
    """Pure-NumPy exact AUROC using Mann-Whitney U rank statistic."""
    pos = labels == 1
    neg = labels == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    sum_pos_ranks = float(np.sum(ranks[pos]))
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def _window_cues(window: np.ndarray, mask: np.ndarray) -> Tuple[float, float, float, float]:
    err_vals = window[:, IDX_TRACK_ERR][mask[:, IDX_TRACK_ERR]]
    track_rms = float(np.sqrt(np.mean(err_vals ** 2))) if err_vals.size > 0 else 0.0
    yaw_vals = window[:, IDX_YAW_DEFICIT][mask[:, IDX_YAW_DEFICIT]]
    yaw_def = float(np.mean(np.abs(yaw_vals))) if yaw_vals.size > 0 else 0.0
    rp_ok = mask[:, IDX_ROLL] & mask[:, IDX_PITCH]
    tilt_deg = (
        math.degrees(float(np.mean(np.hypot(window[rp_ok, IDX_ROLL], window[rp_ok, IDX_PITCH]))))
        if np.any(rp_ok) else 0.0
    )
    cur_vals = window[:, IDX_CURRENT][mask[:, IDX_CURRENT]]
    cur_rms = float(np.sqrt(np.mean(cur_vals ** 2))) if cur_vals.size > 0 else 0.0
    return track_rms, yaw_def, tilt_deg, cur_rms


def _save_diagnostic_plot(
    plot_path: Path,
    trial_id: str,
    rel_t: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    alarms: np.ndarray,
    rel_intervals: List[Tuple[float, float]],
    cues: np.ndarray,
    metrics: Dict[str, Any],
) -> None:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as exc:
        print(f'[eval] matplotlib not installed; skipping plot ({exc})')
        return

    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True, dpi=150)

    def _shade(ax):
        for idx, (s, e) in enumerate(rel_intervals):
            ax.axvspan(s, e, color='#ff6b6b', alpha=0.18, label='Ground-Truth Disturbance' if idx == 0 else None)

    # Panel 1: Anomaly score & alarm threshold
    ax0 = axes[0]
    _shade(ax0)
    ax0.plot(rel_t, scores, color='#1f77b4', linewidth=1.6, label='Anomaly Score')
    if math.isfinite(threshold):
        ax0.axhline(threshold, color='#d62728', linestyle='--', linewidth=1.3, label=f'Threshold ({threshold:.3f})')
    alarm_pts = np.where(alarms)[0]
    if alarm_pts.size > 0:
        ax0.scatter(rel_t[alarm_pts], scores[alarm_pts], color='#d62728', s=8, alpha=0.55, label='Alarm Active', zorder=4)
    auroc_txt = f"{metrics['auroc']:.3f}" if metrics.get('auroc') is not None else 'N/A'
    ax0.set_title(
        f"Trial: {trial_id} | AUROC={auroc_txt}, F1={metrics['f1']:.3f}, FAR={metrics['false_alarm_rate']:.3f}",
        fontsize=11,
    )
    ax0.set_ylabel('Anomaly Score')
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc='upper right', fontsize=8)

    # Panel 2: Tracking error RMS & Yaw rate deficit
    ax1 = axes[1]
    _shade(ax1)
    ax1.plot(rel_t, cues[:, 0], color='#2ca02c', linewidth=1.4, label='Joint Track Error RMS (rad)')
    ax1.plot(rel_t, cues[:, 1], color='#ff7f0e', linewidth=1.4, label='Yaw Rate Deficit (rad/s)')
    ax1.set_ylabel('Actuator / Turn')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right', fontsize=8)

    # Panel 3: Body tilt angle & feedback current RMS
    ax2 = axes[2]
    _shade(ax2)
    l1 = ax2.plot(rel_t, cues[:, 2], color='#9467bd', linewidth=1.4, label='Body Tilt (deg)')
    ax2.set_ylabel('Tilt (deg)', color='#9467bd')
    ax2.set_xlabel('Time (s)')
    ax2.grid(True, alpha=0.3)
    ax2_r = ax2.twinx()
    l2 = ax2_r.plot(rel_t, cues[:, 3], color='#8c564b', linewidth=1.3, linestyle='-.', label='Feedback Current RMS (A)')
    ax2_r.set_ylabel('Current (A)', color='#8c564b')
    lines = l1 + l2
    ax2.legend(lines, [ln.get_label() for ln in lines], loc='upper right', fontsize=8)

    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path)
    plt.close(fig)
    print(f'[eval] Saved diagnostic figure to {plot_path}')


def evaluate_trial(
    trial_dir: Path,
    model,
    window_length: int,
    stride: int = 1,
    plot_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    trial = load_trial(trial_dir)
    wins, msks, ts, labels = slice_causal_windows(trial, window_length=window_length, stride=stride)
    if wins.shape[0] == 0:
        return {'trial_id': trial.trial_id, 'error': 'Insufficient samples for window length'}

    if hasattr(model, 'reset_state'):
        model.reset_state()

    scores = np.zeros(wins.shape[0], dtype=np.float64)
    alarms = np.zeros(wins.shape[0], dtype=bool)
    cues = np.zeros((wins.shape[0], 4), dtype=np.float64)
    threshold = float(getattr(model, 'threshold', float('nan')))

    for i in range(wins.shape[0]):
        res = model.predict(wins[i], msks[i])
        scores[i] = float(res.score) if np.isfinite(res.score) else 0.0
        alarms[i] = bool(res.alarm_active)
        if math.isfinite(res.threshold):
            threshold = float(res.threshold)
        if plot_dir is not None:
            cues[i] = _window_cues(wins[i], msks[i])

    tp = int(np.sum((labels == 1) & alarms))
    fp = int(np.sum((labels == 0) & alarms))
    fn = int(np.sum((labels == 1) & (~alarms)))
    tn = int(np.sum((labels == 0) & (~alarms)))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    far = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    auroc = compute_auroc(labels, scores)

    intervals = extract_anomaly_intervals(trial.events, float(trial.eval_times[-1]))
    latencies: List[float] = []
    for start_t, end_t in intervals:
        hit_idx = np.where((ts >= start_t) & (ts <= end_t) & alarms)[0]
        if hit_idx.size > 0:
            latencies.append(float(ts[hit_idx[0]] - start_t))

    report = {
        'trial_id': trial.trial_id,
        'gait_or_action': trial.manifest.get('gait_or_action', 'unknown'),
        'payload_kg': trial.manifest.get('payload_kg', 0.0),
        'windows': int(wins.shape[0]),
        'anomaly_intervals': len(intervals),
        'score_mean': round(float(np.mean(scores)), 4),
        'score_max': round(float(np.max(scores)), 4),
        'alarm_windows': int(np.sum(alarms)),
        'false_alarm_rate': round(far, 4),
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1': round(f1, 4),
        'auroc': round(auroc, 4) if auroc is not None else None,
        'detection_latencies_sec': [round(x, 3) for x in latencies],
    }

    if plot_dir is not None:
        t0 = float(trial.eval_times[0])
        rel_t = ts - t0
        rel_intervals = [(s - t0, e - t0) for s, e in intervals]
        _save_diagnostic_plot(
            plot_dir / f'{trial.trial_id}_diagnosis.png',
            trial.trial_id,
            rel_t,
            scores,
            threshold,
            alarms,
            rel_intervals,
            cues,
            report,
        )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description='Offline evaluation of anomaly detector on trial folders.')
    parser.add_argument('--trials', nargs='+', required=True, help='One or more recorded trial directories.')
    parser.add_argument('--model-type', default='artifact', choices=['placeholder', 'artifact', 'custom'])
    parser.add_argument('--artifact', default=str(_REPO_ROOT / 'models' / 'posture_anomaly_v1.npz'))
    parser.add_argument('--custom-class', default='')
    parser.add_argument('--window-length', type=int, default=50)
    parser.add_argument('--threshold', type=float, default=-1.0)
    parser.add_argument('--debounce', type=int, default=3)
    parser.add_argument('--report-json', default='', help='Optional path to save evaluation report JSON.')
    parser.add_argument('--plot-dir', default='', help='Optional directory to save PNG diagnostic curves.')
    args = parser.parse_args()

    model = load_anomaly_model(
        model_type=args.model_type,
        artifact_path=args.artifact if args.model_type != 'placeholder' else '',
        custom_class=args.custom_class,
        threshold_override=args.threshold if args.threshold > 0 else None,
        alarm_debounce_count=args.debounce,
    )
    plot_dir = Path(args.plot_dir).expanduser().resolve() if args.plot_dir else None

    results = []
    for t in args.trials:
        res = evaluate_trial(Path(t), model, window_length=args.window_length, plot_dir=plot_dir)
        results.append(res)
        print(json.dumps(res, ensure_ascii=False))

    if args.report_json:
        out = Path(args.report_json).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'[eval] Saved report to {out}')


if __name__ == '__main__':
    main()
