#!/usr/bin/env bash
# Download and normalize the six revision-pinned evaluation-only OOD datasets.
set -euo pipefail
export PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
export RUNTIME_PYTHON="${RUNTIME_PYTHON:-$(command -v python3)}"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$PROJECT_ROOT"
exec "$RUNTIME_PYTHON" -m ood_eval.prepare_datasets \
  --output "${OOD_DATA_ROOT:-$DATA_ROOT/ood}" \
  --train-jsonl "${TRAIN_JSONL:-$DATA_ROOT/benchmarks/math7500_train.jsonl}"
