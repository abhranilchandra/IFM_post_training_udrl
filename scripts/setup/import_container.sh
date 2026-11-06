#!/usr/bin/env bash
# Import the same immutable OCI image as the experiments. No Slurm job starts.
set -euo pipefail

# Portable controller environment; all experiment values below remain overrideable.
export PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
export STORAGE_ROOT="${STORAGE_ROOT:-$PROJECT_ROOT/artifacts}"
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
export RUNTIME_PYTHON="${RUNTIME_PYTHON:-$(command -v python3)}"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
STORAGE_ROOT="${STORAGE_ROOT:-$PROJECT_ROOT/artifacts}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-$STORAGE_ROOT/containers/radixark-miles-cu12-9b8275d6.sqsh}"
OCI_IMAGE="${OCI_IMAGE:-docker://radixark/miles@sha256:9b8275d6c676c6cf0d21178601138fdc81a94a46c0fd10fcd7a422521f1544c6}"
if [[ -e "$CONTAINER_IMAGE" ]]; then
  echo "Already present: $CONTAINER_IMAGE"
else
  mkdir -p "$(dirname -- "$CONTAINER_IMAGE")"
  enroot import -o "$CONTAINER_IMAGE" "$OCI_IMAGE"
fi
sha256sum "$CONTAINER_IMAGE"
echo 'Configure runtime.container_image_sha256 with the hash above if it differs from the historical SquashFS hash.'
