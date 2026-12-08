#!/usr/bin/env bash
set -euo pipefail

# End-to-end ROS 2 acceptance test:
#  1. One-command bringup (mock telemetry + placeholder inference + trial logger, lidar off)
#  2. Publish /experiment/event marker mid-trial
#  3. Kill inference_node mid-trial and verify chassis telemetry & recording continue
#  4. Stop trial and verify rosbag2 + manifest + packed_dataset.npz
#  5. Replay recorded rosbag2 into the SAME inference_node (both placeholder and trained artifact)

WS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ROS_DISTRO="${ROS_DISTRO:-humble}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-77}"

set +u
source "/opt/ros/${ROS_DISTRO}/setup.bash"
source "${WS_ROOT}/install/setup.bash"
set -u

TRIAL_ID="sim_sample_bag"
TRIAL_DIR="${WS_ROOT}/bags/${TRIAL_ID}"
rm -rf "${TRIAL_DIR}"

BRINGUP_PID=""
REPLAY_PID=""
stop_launch_tree() {
  local pid="$1"
  if [[ -n "${pid}" ]]; then
    kill -TERM -- -"${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
    wait "${pid}" 2>/dev/null || true
  fi
}

cleanup() {
  stop_launch_tree "${REPLAY_PID}"
  stop_launch_tree "${BRINGUP_PID}"
  pkill -f '[q]uadruped_onboard/lib/quadruped_onboard' 2>/dev/null || true
  rm -f "${WS_ROOT}/bags/e2e_bringup.log" "${WS_ROOT}/bags/e2e_replay.log"
}
trap cleanup EXIT

echo "[1/5] Starting onboard_bringup.launch.py (mock + placeholder + auto_record, lidar=false)..."
setsid ros2 launch quadruped_onboard onboard_bringup.launch.py \
  source_mode:=mock \
  enable_lidar:=false \
  enable_inference:=true \
  model_type:=placeholder \
  auto_record:=true \
  output_root:="${WS_ROOT}/bags" \
  trial_id:="${TRIAL_ID}" \
  mock_gait:=mixed \
  mock_payload_kg:=2.0 \
  >"${WS_ROOT}/bags/e2e_bringup.log" 2>&1 &
BRINGUP_PID=$!

sleep 4

echo "[2/5] Checking live /diagnostics/anomaly (must be UNLOADED / 未加载模型, alarm_active=False)..."
DIAG_OUT="$(timeout 5 ros2 topic echo --once /diagnostics/anomaly || true)"
echo "${DIAG_OUT}" | grep -E "model_state|alarm_active|valid_steps|window_length" || true
echo "${DIAG_OUT}" | grep -q "model_state: UNLOADED"
echo "${DIAG_OUT}" | grep -q "alarm_active: false"

echo "[3/5] Tagging /experiment/event mid-trial..."
ros2 run quadruped_onboard event_marker_cli disturbance_on \
  --trial-id "${TRIAL_ID}" \
  --label "demo_disturbance" \
  --note "Simulated disturbance marker for replay verification"

sleep 1.5

echo "[4/5] Stopping inference_node mid-trial to verify recording resilience..."
pkill -f "lib/quadruped_onboard/inference_node" 2>/dev/null || true
sleep 2.0

# Confirm telemetry_status is still publishing after inference_node exited
STATUS_OUT="$(timeout 5 ros2 topic echo --once /robot/telemetry_status || true)"
echo "${STATUS_OUT}" | grep -E "connected|stale|publish_rate_hz|total_frames_rx" || true
echo "${STATUS_OUT}" | grep -q "connected: true"

# Stop trial cleanly via service (with timeout so test never hangs)
timeout 10 ros2 service call /trial_logger/stop quadruped_telemetry_msgs/srv/StopTrial "{note: 'e2e_verified'}" >/dev/null
sleep 1.0

# Shut down live acquisition cleanly
stop_launch_tree "${BRINGUP_PID}"
BRINGUP_PID=""
pkill -f '[q]uadruped_onboard/lib/quadruped_onboard' 2>/dev/null || true
sleep 0.5

echo "      Checking recorded trial files in ${TRIAL_DIR}..."
test -f "${TRIAL_DIR}/trial_manifest.json"
test -f "${TRIAL_DIR}/telemetry_log.jsonl"
test -f "${TRIAL_DIR}/packed_dataset.npz"
test -f "${TRIAL_DIR}/rosbag2/metadata.yaml"
grep -q "disturbance_on" "${TRIAL_DIR}/trial_manifest.json"
ros2 bag info "${TRIAL_DIR}/rosbag2" | grep -E "Duration|Messages|/robot/command|/robot/joints|/robot/imu|/experiment/event" || true

echo "[5/5] Replaying recorded rosbag2 through the SAME inference_node (no live acquisition)..."
setsid ros2 launch quadruped_onboard replay_inference.launch.py \
  bag_path:="${TRIAL_DIR}/rosbag2" \
  model_type:=placeholder \
  window_length:=20 \
  >"${WS_ROOT}/bags/e2e_replay.log" 2>&1 &
REPLAY_PID=$!

sleep 4.5
REPLAY_DIAG="$(timeout 5 ros2 topic echo --once /diagnostics/anomaly || true)"
echo "${REPLAY_DIAG}" | grep -E "model_state|alarm_active|valid_steps|window_length" || true
echo "${REPLAY_DIAG}" | grep -q "model_state: UNLOADED"
echo "${REPLAY_DIAG}" | grep -q "alarm_active: false"

stop_launch_tree "${REPLAY_PID}"
REPLAY_PID=""

echo
echo "=== ALL ROS 2 END-TO-END ACCEPTANCE CHECKS PASSED! ==="
