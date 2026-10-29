#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PROJECT_ROOT}/venv/bin/python"

if [[ ! -x "${PYTHON}" ]]; then
    PYTHON="python3"
fi

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: $0 IMAGE_PATH [OUTPUT_PATH]" >&2
    exit 2
fi

IMAGE_PATH="$1"
OUTPUT_ARGS=()
if [[ $# -eq 2 ]]; then
    OUTPUT_ARGS=(--output "$2")
fi

exec "${PYTHON}" "${PROJECT_ROOT}/src/modeling/analysis/h_grad_CAM.py" \
    --image "$IMAGE_PATH" \
    "${OUTPUT_ARGS[@]}"
