#!/usr/bin/env bash
set -euo pipefail

# Quick shortcut to publish an /experiment/event marker.
# Examples:
#   ./scripts/tag_event.sh motion_start --label "trot_begin"
#   ./scripts/tag_event.sh disturbance_on --label "rear_push" --note "施加侧向扰动"
#   ./scripts/tag_event.sh disturbance_off --label "rear_push"
#   ./scripts/tag_event.sh video_sync --label "clap_1"

if [[ $# -lt 1 ]]; then
  echo "用法: $0 <event_type> [--label LABEL] [--trial-id ID] [--note NOTE]" >&2
  exit 2
fi

ros2 run quadruped_onboard event_marker_cli "$@"
