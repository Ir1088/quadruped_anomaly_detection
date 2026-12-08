#!/usr/bin/env bash
set -euo pipefail

WS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ROS_DISTRO="${ROS_DISTRO:-humble}"
ROS_SETUP="/opt/ros/${ROS_DISTRO}/setup.bash"

if [[ ! -f "${ROS_SETUP}" ]]; then
  echo "未找到 ${ROS_SETUP}，请先安装或指定 ROS_DISTRO。" >&2
  exit 1
fi

set +u
source "${ROS_SETUP}"
set -u

cd "${WS_ROOT}"
# Isolate system setuptools from newer ~/.local setuptools on Ubuntu 22.04 + ROS 2 Humble
PYTHONNOUSERSITE=1 colcon build --symlink-install --packages-select quadruped_telemetry_msgs quadruped_onboard
echo
echo "构建完成！请执行：source ${WS_ROOT}/install/setup.bash"
