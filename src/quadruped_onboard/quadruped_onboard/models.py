"""Replaceable posture anomaly detection model interface: predict(window, mask).

Supports:
  1. PlaceholderAnomalyModel (v1 default): explicitly marks "UNLOADED" / "未加载模型"
     and strictly forbids raising alarms (alarm_active=False) while verifying the full pipeline.
  2. NumpyAnomalyModel: lightweight pure-NumPy model trained offline on normal variable-condition
     trials (PCA subspace reconstruction + temporal dynamic statistics + Mahalanobis score),
     ready for onboard deployment with zero GPU/PyTorch overhead.
  3. Custom plugin models via "module.path:ClassName" implementing BaseAnomalyModel.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import importlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from quadruped_onboard.window_builder import (
    FEATURE_NAMES,
    IDX_CURRENT,
    IDX_PITCH,
    IDX_ROLL,
    IDX_TRACK_ERR,
    IDX_YAW_DEFICIT,
    NUM_FEATURES,
)


@dataclass
class PredictionResult:
    """Standard output returned by BaseAnomalyModel.predict(window, mask)."""

    model_state: str          # "UNLOADED" | "WARMING_UP" | "READY" | "STALE" | "ERROR"
    model_state_label: str    # Human-readable Chinese/status label
    score: float              # Anomaly score (NaN when UNLOADED)
    threshold: float          # Alarm threshold
    alarm_active: bool        # MUST be False when model_state != "READY"
    detail: str = ''


def extract_window_summary_features(window: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Extract fixed-size statistical & dynamic feature vector from (L, D) window + mask.

    Shared identically between offline training (offline/train_anomaly_model.py) and
    online inference (NumpyAnomalyModel) to guarantee zero train-serve skew.
    For each of the D channels, computes:
      - masked mean
      - masked std
      - masked RMS
      - masked mean absolute first-difference (temporal rate of change)
    Plus 4 global domain features:
      - tracking_error_rms, yaw_rate_deficit_abs_mean, tilt_angle_mean, current_rms
    Total length: 4 * D + 4.
    """
    if window.ndim != 2 or mask.ndim != 2 or window.shape != mask.shape:
        raise ValueError(f'Expected matching 2D (L, D) window and mask, got {window.shape} vs {mask.shape}')
    L, D = window.shape
    w = np.where(mask, window.astype(np.float64), 0.0)
    m = mask.astype(np.float64)
    counts = np.maximum(m.sum(axis=0), 1.0)
    has_any = m.sum(axis=0) > 0.0

    mean = np.where(has_any, w.sum(axis=0) / counts, 0.0)
    sq_diff = np.where(mask, (w - mean[None, :]) ** 2, 0.0)
    std = np.where(has_any, np.sqrt(sq_diff.sum(axis=0) / counts), 0.0)
    rms = np.where(has_any, np.sqrt((w ** 2).sum(axis=0) / counts), 0.0)

    if L >= 2:
        pair_mask = mask[1:] & mask[:-1]
        pair_counts = np.maximum(pair_mask.sum(axis=0).astype(np.float64), 1.0)
        diffs = np.where(pair_mask, np.abs(w[1:] - w[:-1]), 0.0)
        madiff = np.where(pair_mask.sum(axis=0) > 0, diffs.sum(axis=0) / pair_counts, 0.0)
    else:
        madiff = np.zeros(D, dtype=np.float64)

    err_vals = w[:, IDX_TRACK_ERR][mask[:, IDX_TRACK_ERR]]
    track_rms = float(np.sqrt(np.mean(err_vals ** 2))) if err_vals.size > 0 else 0.0

    yaw_vals = w[:, IDX_YAW_DEFICIT][mask[:, IDX_YAW_DEFICIT]]
    yaw_def = float(np.mean(np.abs(yaw_vals))) if yaw_vals.size > 0 else 0.0

    rp_ok = mask[:, IDX_ROLL] & mask[:, IDX_PITCH]
    tilt = float(np.mean(np.hypot(w[rp_ok, IDX_ROLL], w[rp_ok, IDX_PITCH]))) if np.any(rp_ok) else 0.0

    cur_vals = w[:, IDX_CURRENT][mask[:, IDX_CURRENT]]
    cur_rms = float(np.sqrt(np.mean(cur_vals ** 2))) if cur_vals.size > 0 else 0.0

    domain = np.array([track_rms, yaw_def, tilt, cur_rms], dtype=np.float64)
    return np.concatenate([mean, std, rms, madiff, domain]).astype(np.float32)


class BaseAnomalyModel(ABC):
    """Abstract base class for any posture anomaly detection model."""

    name: str = 'base_model'
    version: str = '0.0.0'

    @abstractmethod
    def predict(self, window: np.ndarray, mask: np.ndarray) -> PredictionResult:
        """Score a strictly causal (L, D) window with boolean validity mask (L, D)."""


class PlaceholderAnomalyModel(BaseAnomalyModel):
    """V1 placeholder model: verifies dataflow, marks UNLOADED, never raises alarms."""

    def __init__(self, version: str = '0.1.0-placeholder') -> None:
        self.name = 'placeholder_unloaded'
        self.version = version

    def predict(self, window: np.ndarray, mask: np.ndarray) -> PredictionResult:
        valid_ratio = float(mask.mean()) if mask.size > 0 else 0.0
        return PredictionResult(
            model_state='UNLOADED',
            model_state_label='未加载模型',
            score=float('nan'),
            threshold=float('nan'),
            alarm_active=False,
            detail=f'占位模式已验证窗口({window.shape[0]}x{window.shape[1]}, valid={valid_ratio:.2f})，禁止报警',
        )


class NumpyAnomalyModel(BaseAnomalyModel):
    """Portable pure-NumPy PCA-reconstruction + standardized-distance anomaly detector.

    Trained offline on multi-condition normal trials via offline/train_anomaly_model.py.
    """

    def __init__(
        self,
        artifact_path: str | Path,
        threshold_override: Optional[float] = None,
        alarm_debounce_count: int = 3,
    ) -> None:
        self.artifact_path = Path(artifact_path)
        if not self.artifact_path.exists():
            raise FileNotFoundError(f'Model artifact not found: {self.artifact_path}')

        data = np.load(self.artifact_path, allow_pickle=False)
        self.mean = data['mean'].astype(np.float64)
        self.scale = np.maximum(data['scale'].astype(np.float64), 1e-4)
        self.pca_components = data['pca_components'].astype(np.float64)  # (K, F)
        self.pca_var = np.maximum(data['pca_var'].astype(np.float64), 1e-4)  # (K,)
        self.recon_weight = float(data['recon_weight'])
        self.mahal_weight = float(data['mahal_weight'])
        self.z_clip = float(data['z_clip']) if 'z_clip' in data else 12.0
        self.threshold = float(threshold_override) if threshold_override is not None else float(data['threshold'])
        self.expected_window_length = int(data['window_length']) if 'window_length' in data else 50
        self.expected_num_features = int(data['num_features']) if 'num_features' in data else NUM_FEATURES
        self.expected_sample_rate_hz: Optional[float] = (
            float(data['sample_rate_hz']) if 'sample_rate_hz' in data else None
        )

        meta_path = self.artifact_path.with_suffix('.json')
        meta: Dict[str, Any] = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            if self.expected_sample_rate_hz is None and 'sample_rate_hz' in meta:
                self.expected_sample_rate_hz = float(meta['sample_rate_hz'])

        self.name = str(meta.get('model_name', 'numpy_pca_mahalanobis'))
        self.version = str(meta.get('model_version', '1.0.0'))
        self.alarm_debounce_count = max(1, int(alarm_debounce_count))
        self._consecutive_hits = 0

    def reset_state(self) -> None:
        self._consecutive_hits = 0

    def raw_score(self, window: np.ndarray, mask: np.ndarray) -> Tuple[float, float, float]:
        """Compute (total_score, recon_score, mahal_score) without altering debounce state."""
        feat = extract_window_summary_features(window, mask).astype(np.float64)
        if feat.shape[0] != self.mean.shape[0]:
            raise ValueError(
                f'Feature dimension mismatch: model expects {self.mean.shape[0]}, got {feat.shape[0]}'
            )
        z = np.clip((feat - self.mean) / self.scale, -self.z_clip, self.z_clip)
        proj = self.pca_components @ z
        recon = self.pca_components.T @ proj
        residual = z - recon
        recon_err = float(np.sqrt(np.mean(residual ** 2)))
        mahal = float(np.sqrt(np.mean((proj ** 2) / self.pca_var)))
        total = self.recon_weight * recon_err + self.mahal_weight * mahal
        return total, recon_err, mahal

    def predict(self, window: np.ndarray, mask: np.ndarray) -> PredictionResult:
        total, recon_err, mahal = self.raw_score(window, mask)
        if not math.isfinite(total):
            self._consecutive_hits = 0
            return PredictionResult(
                model_state='ERROR',
                model_state_label='推理数值异常',
                score=float('nan'),
                threshold=self.threshold,
                alarm_active=False,
                detail='Non-finite anomaly score produced',
            )

        if total >= self.threshold:
            self._consecutive_hits += 1
        else:
            self._consecutive_hits = 0

        alarm = self._consecutive_hits >= self.alarm_debounce_count
        state_label = '姿态异常报警' if alarm else '在线推理正常'
        return PredictionResult(
            model_state='READY',
            model_state_label=state_label,
            score=float(total),
            threshold=float(self.threshold),
            alarm_active=bool(alarm),
            detail=f'score={total:.3f} (recon={recon_err:.3f}, mahal={mahal:.3f}, thr={self.threshold:.3f}, hits={self._consecutive_hits}/{self.alarm_debounce_count})',
        )


def load_anomaly_model(
    model_type: str = 'placeholder',
    artifact_path: str = '',
    custom_class: str = '',
    threshold_override: Optional[float] = None,
    alarm_debounce_count: int = 3,
) -> BaseAnomalyModel:
    """Factory that loads placeholder, trained NumPy artifact, or custom Python class."""
    mtype = (model_type or 'placeholder').strip().lower()
    if mtype == 'placeholder':
        return PlaceholderAnomalyModel()
    if mtype == 'artifact':
        if not artifact_path:
            raise ValueError('artifact_path is required when model_type=="artifact"')
        return NumpyAnomalyModel(
            artifact_path=artifact_path,
            threshold_override=threshold_override,
            alarm_debounce_count=alarm_debounce_count,
        )
    if mtype == 'custom':
        if ':' not in custom_class:
            raise ValueError('custom_class must have format "module.path:ClassName"')
        mod_name, cls_name = custom_class.split(':', 1)
        module = importlib.import_module(mod_name)
        cls = getattr(module, cls_name)
        instance = cls(artifact_path=artifact_path) if artifact_path else cls()
        if not isinstance(instance, BaseAnomalyModel) and not callable(getattr(instance, 'predict', None)):
            raise TypeError(f'Custom model {custom_class} must implement predict(window, mask)')
        return instance
    raise ValueError(f'Unsupported model_type: {model_type}')
