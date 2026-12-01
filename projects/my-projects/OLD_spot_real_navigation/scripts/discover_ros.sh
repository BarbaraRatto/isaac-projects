#!/usr/bin/env bash
# Read-only discovery: does not call services or publish to the robot.
set -euo pipefail
cd "$(dirname "$0")/.."
out="results/discovery_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
command -v ros2 >/dev/null || { echo 'source /opt/ros/humble/setup.bash first'; exit 1; }
env | sort | grep -E '^(ROS_|RMW_)' > "$out/ros_environment.txt" || true
ros2 node list > "$out/nodes.txt"
ros2 topic list -t > "$out/topics.txt"
ros2 service list -t > "$out/services.txt"
ros2 action list -t > "$out/actions.txt"
ros2 pkg list > "$out/packages.txt"
ros2 doctor --report > "$out/doctor.txt" 2>&1 || true
cat "$out/topics.txt"
echo "Saved: $out; continue with docs/COMANDI_PC_REALE.md"
