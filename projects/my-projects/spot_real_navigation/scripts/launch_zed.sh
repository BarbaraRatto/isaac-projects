#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

exec ros2 launch zed_wrapper zed_camera.launch.py \
  camera_model:=zed2 publish_tf:=false publish_map_tf:=false enable_ipc:=false \
  ros_params_override_path:="$project_root/config/zed.yaml"
