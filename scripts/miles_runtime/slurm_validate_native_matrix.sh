#!/bin/bash
set -euo pipefail

# Portable controller environment; all experiment values below remain overrideable.
export PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
export STORAGE_ROOT="${STORAGE_ROOT:-$PROJECT_ROOT/artifacts}"
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
export RUNTIME_PYTHON="${RUNTIME_PYTHON:-$(command -v python3)}"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"


SNAPSHOT=${1:?usage: slurm_validate_native_matrix.sh SNAPSHOT CONFIG IMAGE OUTPUT_ROOT MILES_ROOT SGLANG_ROOT MEGATRON_ROOT OVERLAY}
CONFIG=${2:?}
IMAGE=${3:?}
OUTPUT_ROOT=${4:?}
MILES_ROOT=${5:?}
SGLANG_ROOT=${6:?}
MEGATRON_ROOT=${7:?}
OVERLAY=${8:?}

srun \
  --nodes=1 \
  --ntasks=1 \
  --gres=gpu:1 \
  --cpus-per-task="${SLURM_CPUS_PER_TASK:-16}" \
  --kill-on-bad-exit=1 \
  --container-image="$IMAGE" \
  --container-mounts="$PROJECT_ROOT:$PROJECT_ROOT,${STORAGE_ROOT:-$PROJECT_ROOT/artifacts}:${STORAGE_ROOT:-$PROJECT_ROOT/artifacts}" \
  --container-workdir="$SNAPSHOT" \
  --container-readonly \
  --no-container-mount-home \
  --no-container-entrypoint \
  env \
  "PYTHONPATH=$SNAPSHOT:$OVERLAY:$MILES_ROOT:$SGLANG_ROOT/python:$MEGATRON_ROOT" \
  PYTHONSAFEPATH=1 \
  PYTHONDONTWRITEBYTECODE=1 \
  PYTHONNOUSERSITE=1 \
  PYTHONUNBUFFERED=1 \
  /usr/bin/python3 \
  "$SNAPSHOT/scripts/miles_runtime/validate_native_matrix.py" \
  "$CONFIG" \
  --output-root "$OUTPUT_ROOT"
