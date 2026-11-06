#!/usr/bin/env bash
# Standalone HF -> model-only Miles torch_dist conversion. No training starts.
set -euo pipefail

# Portable controller environment; all experiment values below remain overrideable.
export PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
export STORAGE_ROOT="${STORAGE_ROOT:-$PROJECT_ROOT/artifacts}"
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
export RUNTIME_PYTHON="${RUNTIME_PYTHON:-$(command -v python3)}"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

ACTION="${1:-plan}"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
STORAGE_ROOT="${STORAGE_ROOT:-$PROJECT_ROOT/artifacts}"
MILES_ROOT="${MILES_ROOT:-$PROJECT_ROOT/third_party/miles_runtime_udrl_kl}"
MEGATRON_ROOT="${MEGATRON_ROOT:-$PROJECT_ROOT/third_party/Megatron-LM}"
HF_CHECKPOINT="${HF_CHECKPOINT:-$STORAGE_ROOT/models/Qwen3-4B-Instruct-2507}"
OUTPUT_TORCH_DIST="${OUTPUT_TORCH_DIST:-$STORAGE_ROOT/checkpoints/qwen3_4b_instruct_2507_torch_dist}"
MODEL_ARGS_FILE="${MODEL_ARGS_FILE:-$PROJECT_ROOT/configs/model_args/qwen3_4b_instruct_2507.sh}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-$STORAGE_ROOT/containers/radixark-miles-cu12-9b8275d6.sqsh}"
HELD_JOB_ID="${HELD_JOB_ID:-${SLURM_JOB_ID:-}}"
CONVERT_NODE="${CONVERT_NODE:-}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MASTER_PORT="${MASTER_PORT:-29551}"
PYTHON="${GPU_PYTHON:-/usr/bin/python3}"
export PROJECT_ROOT STORAGE_ROOT MILES_ROOT MEGATRON_ROOT HF_CHECKPOINT OUTPUT_TORCH_DIST
export MODEL_ARGS_FILE NPROC_PER_NODE MASTER_PORT
export PYTHONPATH="$PROJECT_ROOT:$MILES_ROOT:$MEGATRON_ROOT:$PROJECT_ROOT/third_party/python_overlay${PYTHONPATH:+:$PYTHONPATH}"
case "$ACTION" in
  plan)
    printf 'model=%s\noutput=%s\nruntime=%s\ncontainer=%s\nprocesses=%s\n' \
      "$HF_CHECKPOINT" "$OUTPUT_TORCH_DIST" "$MILES_ROOT" "$CONTAINER_IMAGE" "$NPROC_PER_NODE"
    exit 0 ;;
  run)
    args=(--overlap --nodes=1 --ntasks=1 --cpus-per-task=16 --gres="gpu:$NPROC_PER_NODE")
    [[ -z "$HELD_JOB_ID" ]] || args+=(--jobid="$HELD_JOB_ID")
    [[ -z "$CONVERT_NODE" ]] || args+=(--nodelist="$CONVERT_NODE")
    exec srun "${args[@]}" --container-image="$CONTAINER_IMAGE" \
      --container-mounts="$PROJECT_ROOT:$PROJECT_ROOT,$STORAGE_ROOT:$STORAGE_ROOT" \
      --container-workdir="$PROJECT_ROOT" env PROJECT_ROOT="$PROJECT_ROOT" STORAGE_ROOT="$STORAGE_ROOT" \
      MILES_ROOT="$MILES_ROOT" MEGATRON_ROOT="$MEGATRON_ROOT" HF_CHECKPOINT="$HF_CHECKPOINT" \
      OUTPUT_TORCH_DIST="$OUTPUT_TORCH_DIST" MODEL_ARGS_FILE="$MODEL_ARGS_FILE" \
      NPROC_PER_NODE="$NPROC_PER_NODE" MASTER_PORT="$MASTER_PORT" \
      bash "$(realpath "${BASH_SOURCE[0]}")" worker ;;
  worker) ;;
  *) echo 'Usage: convert_checkpoint.sh plan|run|worker' >&2; exit 2 ;;
esac
if [[ -e "$OUTPUT_TORCH_DIST/latest_checkpointed_iteration.txt" ]]; then
  echo "Already converted: $OUTPUT_TORCH_DIST"; exit 0
fi
mkdir -p "$(dirname -- "$OUTPUT_TORCH_DIST")"
# This sources a model-architecture argument array, not another launcher.
source "$MODEL_ARGS_FILE"
exec "$PYTHON" -m torch.distributed.run --nproc_per_node "$NPROC_PER_NODE" --master_port "$MASTER_PORT" \
  "$MILES_ROOT/tools/convert_hf_to_torch_dist.py" "${MODEL_ARGS[@]}" \
  --hf-checkpoint "$HF_CHECKPOINT" --save "$OUTPUT_TORCH_DIST" --megatron-to-hf-mode raw \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 \
  --expert-model-parallel-size 1 --expert-tensor-parallel-size 1 --bf16 \
  --transformer-impl local --no-rope-fusion --no-persist-layer-norm \
  --no-gradient-accumulation-fusion --no-masked-softmax-fusion \
  --attention-dropout 0.0 --hidden-dropout 0.0
