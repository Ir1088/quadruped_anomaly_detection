#!/usr/bin/env python3
"""Offline replay & quantitative evaluation for recorded quadruped trials.

Runs the exact same `predict(window, mask)` interface used onboard, computes AUROC,
Precision/Recall/F1, false alarm rate, and detection latency after `disturbance_on`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
_PKG_PARENT = _REPO_ROOT / 'src' / 'quadruped_onboard'
for p in (str(_THIS_DIR), str(_PKG_PARENT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset_utils import extract_anomaly_intervals, load_trial, slice_causal_windows  # noqa: E402
from quadruped_onboard.models import load_anomaly_model  # noqa: E402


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


def evaluate_trial(
    trial_dir: Path,
    model,
    window_length: int,
    stride: int = 1,
) -> Dict[str, Any]:
    trial = load_trial(trial_dir)
    wins, msks, ts, labels = slice_causal_windows(trial, window_length=window_length, stride=stride)
    if wins.shape[0] == 0:
        return {'trial_id': trial.trial_id, 'error': 'Insufficient samples for window length'}

    if hasattr(model, 'reset_state'):
        model.reset_state()

    scores = np.zeros(wins.shape[0], dtype=np.float64)
    alarms = np.zeros(wins.shape[0], dtype=bool)
    for i in range(wins.shape[0]):
        res = model.predict(wins[i], msks[i])
        scores[i] = float(res.score) if np.isfinite(res.score) else 0.0
        alarms[i] = bool(res.alarm_active)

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

    return {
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
    args = parser.parse_args()

    model = load_anomaly_model(
        model_type=args.model_type,
        artifact_path=args.artifact if args.model_type != 'placeholder' else '',
        custom_class=args.custom_class,
        threshold_override=args.threshold if args.threshold > 0 else None,
        alarm_debounce_count=args.debounce,
    )

    results = []
    for t in args.trials:
        res = evaluate_trial(Path(t), model, window_length=args.window_length)
        results.append(res)
        print(json.dumps(res, ensure_ascii=False))

    if args.report_json:
        out = Path(args.report_json).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'[eval] Saved report to {out}')


if __name__ == '__main__':
    main()
