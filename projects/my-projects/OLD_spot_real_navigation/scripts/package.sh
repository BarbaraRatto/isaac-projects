#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
parent="$(dirname "$root")"
output="$parent/spot_real_navigation.tar.gz"
# Include trained .pt and DINO even though Git ignores model files.
tar --exclude='spot_real_navigation/.venv' \
    --exclude='*/__pycache__' --exclude='*/.pytest_cache' \
    --exclude='spot_real_navigation/results/*' \
    -czf "$output" -C "$parent" spot_real_navigation
sha256sum "$output" > "$output.sha256"
echo "$output"
