#!/usr/bin/env bash
# Download the locked base model or optional teacher. No training starts.
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
STORAGE_ROOT="${STORAGE_ROOT:-$PROJECT_ROOT/artifacts}"
case "${1:-base}" in
  base)
    repo=Qwen/Qwen3-4B-Instruct-2507
    revision=cdbee75f17c01a7cc42f958dc650907174af0554 ;;
  teacher)
    repo=deepseek-ai/DeepSeek-V4.1-Flash-1017
    revision=1bae0e1088993b9b82de08f59de5be5a34e42170 ;;
  *) echo 'Usage: download_model.sh base|teacher' >&2; exit 2 ;;
esac
destination="${MODEL_DIR:-$STORAGE_ROOT/models/${repo#*/}}"
exec hf download "$repo" --revision "$revision" --local-dir "$destination"
