#!/usr/bin/env bash
set -euo pipefail

# Live onboard test of deployed ML model (models/posture_anomaly_v1.npz):
#   Phase 1: Normal 4kg trot -> expect READY, alarm_active=false
#   Phase 2: Live inject slow_response (0.85) -> expect alarm_active=true + high tracking_error_rms
#   Phase 3: Recover to normal -> expect alarm_active=false
#   Phase 4: Live inject com_instability (0.85) -> expect alarm_active=true + high tilt_angle_rad
#   Also measures live CPU/RAM usage and single-window predict() latency on this CPU.

WS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ROS_DISTRO="${ROS_DISTRO:-humble}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-78}"
export PYTHONNOUSERSITE=1

set +u
source "/opt/ros/${ROS_DISTRO}/setup.bash"
source "${WS_ROOT}/install/setup.bash"
set -u

MODEL_PATH="${WS_ROOT}/models/posture_anomaly_v1.npz"
LOG_FILE="/tmp/onboard_live_model_test.log"

echo "=== [A] Single-window predict(window, mask) CPU latency benchmark ==="
python3 - "${MODEL_PATH}" <<'PY'
import sys, time, numpy as np
from quadruped_onboard.models import NumpyAnomalyModel
from quadruped_onboard.window_builder import NUM_FEATURES

model = NumpyAnomalyModel(sys.argv[1])
win = np.random.randn(50, NUM_FEATURES).astype(np.float32)
msk = np.ones((50, NUM_FEATURES), dtype=bool)
for _ in range(50):
    model.predict(win, msk)
t0 = time.perf_counter()
N = 1000
for _ in range(N):
    model.predict(win, msk)
dt_ms = (time.perf_counter() - t0) * 1000.0 / N
print(f"Onboard predict(50x{NUM_FEATURES}) avg latency: {dt_ms:.3f} ms ({1000.0/dt_ms:.0f} inferences/sec)")
PY

echo
echo "=== [B] Starting onboard_bringup with trained model (model_type:=artifact) ==="
setsid ros2 launch quadruped_onboard onboard_bringup.launch.py \
  source_mode:=mock \
  enable_lidar:=false \
  enable_logger:=true \
  auto_record:=false \
  enable_inference:=true \
  model_type:=artifact \
  artifact_path:="${MODEL_PATH}" \
  mock_gait:=trot \
  mock_payload_kg:=4.0 \
  >"${LOG_FILE}" 2>&1 &
LAUNCH_PID=$!

cleanup() {
  kill -TERM -- -"${LAUNCH_PID}" 2>/dev/null || kill -TERM "${LAUNCH_PID}" 2>/dev/null || true
  wait "${LAUNCH_PID}" 2>/dev/null || true
  pkill -f '[q]uadruped_onboard/lib/quadruped_onboard' 2>/dev/null || true
  rm -f "${LOG_FILE}"
}
trap cleanup EXIT

# Wait for window warmup (50 steps @ 50Hz = 1.0s) + margin
sleep 2.5

echo "--- Phase 1: Normal 4kg trot (expect alarm_active=false) ---"
timeout 5 ros2 topic echo --once /diagnostics/anomaly | grep -E "model_state|anomaly_score|alarm_threshold|alarm_active|tracking_error_rms_rad|tilt_angle_rad|current_rms_a"

echo "--- Resource footprint of the 3 onboard nodes (PID, %CPU, %MEM, RSS_MB, CMD) ---"
ps -eo pid,pcpu,pmem,rss,args | grep -E "stm32_telemetry_node|trial_logger_node|inference_node" | grep -v grep | awk '{printf "PID=%-6s CPU=%-5s%% MEM=%-4s%% RSS=%6.1f MB  %s\n", $1, $2, $3, $4/1024.0, $5}'

echo "--- Phase 2: Live fault injection -> slow_response (severity=0.85) ---"
ros2 param set /stm32_telemetry_node mock_fault_mode slow_response >/dev/null
ros2 param set /stm32_telemetry_node mock_fault_severity 0.85 >/dev/null
sleep 2.0
timeout 5 ros2 topic echo --once /diagnostics/anomaly | grep -E "model_state|anomaly_score|alarm_threshold|alarm_active|tracking_error_rms_rad|tilt_angle_rad|current_rms_a"

echo "--- Phase 3: Recover to normal (expect alarm_active=false) ---"
ros2 param set /stm32_telemetry_node mock_fault_mode none >/dev/null
ros2 param set /stm32_telemetry_node mock_fault_severity 0.0 >/dev/null
sleep 3.5
timeout 5 ros2 topic echo --once /diagnostics/anomaly | grep -E "model_state|anomaly_score|alarm_threshold|alarm_active|tracking_error_rms_rad|tilt_angle_rad|current_rms_a"

echo "--- Phase 4: Live fault injection -> com_instability (severity=0.85) ---"
ros2 param set /stm32_telemetry_node mock_fault_mode com_instability >/dev/null
ros2 param set /stm32_telemetry_node mock_fault_severity 0.85 >/dev/null
sleep 2.0
timeout 5 ros2 topic echo --once /diagnostics/anomaly | grep -E "model_state|anomaly_score|alarm_threshold|alarm_active|tracking_error_rms_rad|tilt_angle_rad|current_rms_a"

echo
echo "=== ONBOARD LIVE MODEL DEMO COMPLETED ==="
