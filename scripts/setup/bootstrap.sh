#!/usr/bin/env bash
# Download exact runtime code and build the pure-Python verifier overlay.
set -euo pipefail

# Portable controller environment; all experiment values below remain overrideable.
export PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
export STORAGE_ROOT="${STORAGE_ROOT:-$PROJECT_ROOT/artifacts}"
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
export RUNTIME_PYTHON="${RUNTIME_PYTHON:-$(command -v python3)}"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON="${RUNTIME_PYTHON:-python3}"
mkdir -p "$STORAGE_ROOT" "$DATA_ROOT"
"$PYTHON" "$PROJECT_ROOT/tools/bootstrap_runtime.py" "$@"
"$PYTHON" -m pip install --target "$PROJECT_ROOT/third_party/python_overlay" \
  --no-deps -r "$PROJECT_ROOT/env/requirements-verifier.txt"
"$PYTHON" -m pip install --no-deps -e "$PROJECT_ROOT"
