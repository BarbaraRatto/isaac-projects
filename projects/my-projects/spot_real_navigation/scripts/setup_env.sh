#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
test -f /opt/ros/humble/setup.bash || { echo 'ROS 2 Humble missing; see docs/COMANDI_PC_REALE.md'; exit 1; }
test "$(/usr/bin/python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')" = 3.10 || {
  echo 'Use Ubuntu 22.04 system Python 3.10 for ROS 2 Humble'; exit 1;
}
# ROS paths come from /opt/ros/humble/setup.bash; keep host ML packages isolated.
/usr/bin/python3 -m venv .venv
.venv/bin/python -m pip install torch==2.7.0 torchvision==0.22.0 \
  --index-url "${SPOT_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
.venv/bin/python -m pip install -r requirements.txt
echo 'Environment ready. In EVERY terminal: source scripts/activate.sh'
