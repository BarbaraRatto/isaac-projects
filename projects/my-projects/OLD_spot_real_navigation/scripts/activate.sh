# SOURCE this file; do not execute with bash.
_spot_real_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/humble/setup.bash
source "$_spot_real_root/.venv/bin/activate"
export PYTHONPATH="$_spot_real_root/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset _spot_real_root
