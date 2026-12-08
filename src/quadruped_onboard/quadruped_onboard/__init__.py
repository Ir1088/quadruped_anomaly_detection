"""Quadruped onboard telemetry, logging, and posture anomaly inference package."""

from quadruped_onboard.protocol import (
    DEFAULT_JOINT_NAMES,
    Stm32Frame,
    Stm32ProtocolConfig,
    Stm32StreamParser,
    crc16_ccitt,
    encode_stm32_frame,
)
from quadruped_onboard.window_builder import (
    FEATURE_NAMES,
    CausalWindowBuffer,
    TelemetrySample,
    WindowSnapshot,
)
from quadruped_onboard.models import (
    BaseAnomalyModel,
    NumpyAnomalyModel,
    PlaceholderAnomalyModel,
    PredictionResult,
    load_anomaly_model,
)

__all__ = [
    'DEFAULT_JOINT_NAMES',
    'Stm32Frame',
    'Stm32ProtocolConfig',
    'Stm32StreamParser',
    'crc16_ccitt',
    'encode_stm32_frame',
    'FEATURE_NAMES',
    'CausalWindowBuffer',
    'TelemetrySample',
    'WindowSnapshot',
    'BaseAnomalyModel',
    'NumpyAnomalyModel',
    'PlaceholderAnomalyModel',
    'PredictionResult',
    'load_anomaly_model',
]
