#!/usr/bin/env bash
set -euo pipefail

# Helper to start or stop a trial recording via /trial_logger/start and /trial_logger/stop
# Usage:
#   ./scripts/record_trial.sh start --trial-id trial_01 --gait trot --payload 3.0 --condition overload --note "demo"
#   ./scripts/record_trial.sh stop --note "done"

ACTION="${1:-}"
shift || true

TRIAL_ID=""
GAIT="mixed"
PAYLOAD="0.0"
CONDITION="normal"
NOTE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --trial-id) TRIAL_ID="$2"; shift 2 ;;
    --gait) GAIT="$2"; shift 2 ;;
    --payload) PAYLOAD="$2"; shift 2 ;;
    --condition) CONDITION="$2"; shift 2 ;;
    --note) NOTE="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

case "${ACTION}" in
  start)
    ros2 service call /trial_logger/start quadruped_telemetry_msgs/srv/StartTrial \
      "{trial_id: '${TRIAL_ID}', gait_or_action: '${GAIT}', payload_kg: ${PAYLOAD}, operating_condition: '${CONDITION}', note: '${NOTE}'}"
    ;;
  stop)
    ros2 service call /trial_logger/stop quadruped_telemetry_msgs/srv/StopTrial \
      "{note: '${NOTE}'}"
    ;;
  *)
    echo "用法: $0 {start|stop} [--trial-id ID] [--gait GAIT] [--payload KG] [--condition COND] [--note TEXT]" >&2
    exit 2
    ;;
esac
