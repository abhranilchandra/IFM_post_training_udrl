#!/bin/bash
set -euo pipefail

# Portable controller environment; all experiment values below remain overrideable.
export PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
export STORAGE_ROOT="${STORAGE_ROOT:-$PROJECT_ROOT/artifacts}"
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
export RUNTIME_PYTHON="${RUNTIME_PYTHON:-$(command -v python3)}"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"


CONFIG_PATH="${1:?usage: slurm_entry.sh CONFIG_PATH CONFIG_SHA256 SOURCE_ROOT PROJECT_ROOT RUNTIME_PYTHON HOST_PYTHON EXECUTION}"
CONFIG_SHA256="${2:?usage: slurm_entry.sh CONFIG_PATH CONFIG_SHA256 SOURCE_ROOT PROJECT_ROOT RUNTIME_PYTHON HOST_PYTHON EXECUTION}"
SOURCE_ROOT="${3:?usage: slurm_entry.sh CONFIG_PATH CONFIG_SHA256 SOURCE_ROOT PROJECT_ROOT RUNTIME_PYTHON HOST_PYTHON EXECUTION}"
PROJECT_ROOT="${4:?usage: slurm_entry.sh CONFIG_PATH CONFIG_SHA256 SOURCE_ROOT PROJECT_ROOT RUNTIME_PYTHON HOST_PYTHON EXECUTION}"
RUNTIME_PYTHON="${5:?usage: slurm_entry.sh CONFIG_PATH CONFIG_SHA256 SOURCE_ROOT PROJECT_ROOT RUNTIME_PYTHON HOST_PYTHON EXECUTION}"
HOST_PYTHON="${6:?usage: slurm_entry.sh CONFIG_PATH CONFIG_SHA256 SOURCE_ROOT PROJECT_ROOT RUNTIME_PYTHON HOST_PYTHON EXECUTION}"
EXECUTION="${7:?usage: slurm_entry.sh CONFIG_PATH CONFIG_SHA256 SOURCE_ROOT PROJECT_ROOT RUNTIME_PYTHON HOST_PYTHON EXECUTION}"

ACTUAL_CONFIG_SHA256=$(sha256sum "$CONFIG_PATH" | awk '{print $1}')
if [[ "$ACTUAL_CONFIG_SHA256" != "$CONFIG_SHA256" ]]; then
  echo "resolved config SHA-256 mismatch: expected $CONFIG_SHA256, found $ACTUAL_CONFIG_SHA256" >&2
  exit 2
fi

if [[ -z "${NCCL_NVLS_ENABLE:-}" ]]; then
  NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l || true)
  if (( NVLINK_COUNT > 0 )); then
    export NCCL_NVLS_ENABLE=1
  else
    export NCCL_NVLS_ENABLE=0
  fi
fi

cd "$SOURCE_ROOT"
export PYTHONPATH="$SOURCE_ROOT:$PROJECT_ROOT"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONSAFEPATH=1

if [[ "$EXECUTION" == "container" ]]; then
  exec "$HOST_PYTHON" -m ifm_miles.miles_runtime.cli launch-slurm-container "$CONFIG_PATH" --prepared
fi

exec "$RUNTIME_PYTHON" -m ifm_miles.miles_runtime.cli launch "$CONFIG_PATH" --prepared
