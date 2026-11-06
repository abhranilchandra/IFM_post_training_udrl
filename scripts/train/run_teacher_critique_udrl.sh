#!/usr/bin/env bash
# One entry point: plan | serve | preflight | smoke | run. No training starts by default.
set -euo pipefail

# Reporting only: training rewards and UDRL dataset labels remain symbolic.
# --grading-mode math_verify | math_verify_llm_judge (default).
# --judge-provider openai | huggingface; credentials come from an env var.
_eval_remaining=()
while (( $# )); do
  _eval_flag="${1%%=*}"
  _eval_var=""
  case "$_eval_flag" in
    --grading-mode) _eval_var=EVAL_GRADING_MODE ;;
    --judge-provider) _eval_var=LLM_JUDGE_PROVIDER ;;
    --judge-model) _eval_var=LLM_JUDGE_MODEL ;;
    --judge-base-url) _eval_var=LLM_JUDGE_BASE_URL ;;
    --judge-api-key-env) _eval_var=LLM_JUDGE_API_KEY_ENV ;;
    --judge-workers) _eval_var=LLM_JUDGE_WORKERS ;;
    --judge-timeout) _eval_var=LLM_JUDGE_TIMEOUT ;;
    --judge-attempts) _eval_var=LLM_JUDGE_ATTEMPTS ;;
    --judge-max-tokens) _eval_var=LLM_JUDGE_MAX_TOKENS ;;
    --judge-error-policy) _eval_var=LLM_JUDGE_ERROR_POLICY ;;
  esac
  if [[ -n "$_eval_var" ]]; then
    if [[ "$1" == *=* ]]; then
      _eval_value="${1#*=}"; shift
    else
      (( $# >= 2 )) || { echo "Missing value for $_eval_flag" >&2; exit 2; }
      _eval_value="$2"; shift 2
    fi
    export "$_eval_var=$_eval_value"
  else
    _eval_remaining+=("$1"); shift
  fi
done
set -- "${_eval_remaining[@]}"
unset _eval_remaining _eval_flag _eval_var _eval_value
export EVAL_GRADING_MODE="${EVAL_GRADING_MODE:-math_verify_llm_judge}"
export LLM_JUDGE_PROVIDER="${LLM_JUDGE_PROVIDER:-openai}"
export LLM_JUDGE_WORKERS="${LLM_JUDGE_WORKERS:-8}"
export LLM_JUDGE_TIMEOUT="${LLM_JUDGE_TIMEOUT:-120}"
export LLM_JUDGE_ATTEMPTS="${LLM_JUDGE_ATTEMPTS:-3}"
export LLM_JUDGE_MAX_TOKENS="${LLM_JUDGE_MAX_TOKENS:-4096}"
export LLM_JUDGE_ERROR_POLICY="${LLM_JUDGE_ERROR_POLICY:-error}"

# Portable controller environment; all experiment values below remain overrideable.
export PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
export STORAGE_ROOT="${STORAGE_ROOT:-$PROJECT_ROOT/artifacts}"
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
export RUNTIME_PYTHON="${RUNTIME_PYTHON:-$(command -v python3)}"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"


ACTION="${1:-plan}"
DATASET="${2:-math7500}"
case "$ACTION" in plan|serve|preflight|smoke|run) ;; *) echo "Usage: $0 {plan|serve|preflight|smoke|run} {math7500|omni}" >&2; exit 2 ;; esac
case "$DATASET" in math7500|omni) ;; *) echo "Dataset must be math7500 or omni" >&2; exit 2 ;; esac

export PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
export STORAGE_ROOT="${STORAGE_ROOT:-$PROJECT_ROOT/artifacts}"
export BASE_MODEL="${BASE_MODEL:-$STORAGE_ROOT/models/Qwen3-4B-Instruct-2507}"
export BASE_TORCH_DIST="${BASE_TORCH_DIST:-$STORAGE_ROOT/checkpoints/qwen3_4b_instruct_2507_torch_dist}"
export MILES_ROOT="${MILES_ROOT:-$PROJECT_ROOT/third_party/miles_runtime_udrl_kl}"
export MEGATRON_ROOT="${MEGATRON_ROOT:-$PROJECT_ROOT/third_party/Megatron-LM}"
export MODEL_ARGS_FILE="${MODEL_ARGS_FILE:-$PROJECT_ROOT/configs/model_args/qwen3_4b_instruct_2507.sh}"
export CONTAINER_IMAGE="${CONTAINER_IMAGE:-$STORAGE_ROOT/containers/radixark-miles-cu12-9b8275d6.sqsh}"
export VERIFIER_PYTHON="${VERIFIER_PYTHON:-/usr/bin/python3}"
export TRAIN_NODES="${TRAIN_NODES:-4}"
export EVAL_NODES="${EVAL_NODES:-2}"
export TRAIN_NODE_OFFSET="${TRAIN_NODE_OFFSET:-0}"
if [[ -n "${IFM_EVAL_HELD_ALLOCATION_JOB_ID:-}${EVAL_ALLOCATION_JSON:-}" ]]; then
  default_eval_offset=0
else
  default_eval_offset="$TRAIN_NODES"
fi
export EVAL_NODE_OFFSET="${EVAL_NODE_OFFSET:-$default_eval_offset}"
export GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-256}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-10}"
export OVERLAP_FROM_EPOCH="${OVERLAP_FROM_EPOCH:-3}"
export START_EPOCH="${START_EPOCH:-1}"
export END_EPOCH="${END_EPOCH:-$TOTAL_EPOCHS}"
if [[ "$DATASET" == omni ]]; then
  export MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-8192}"
else
  export MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-4096}"
fi
export EVAL_SAMPLES="${EVAL_SAMPLES:-16}"
export EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-1.0}"
export EVAL_TOP_P="${EVAL_TOP_P:-0.95}"
export TEACHER_MODEL_ID="deepseek-ai/DeepSeek-V4.1-Flash-1017"
export TEACHER_PORT="${TEACHER_PORT:-8000}"
export TEACHER_URL="${TEACHER_URL:-}"

PYTHON="${RUNTIME_PYTHON:-python3}"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$PROJECT_ROOT"

if [[ "$ACTION" == serve ]]; then
  : "${TEACHER_JOB_ID:?Set TEACHER_JOB_ID to a held Slurm allocation}"
  : "${TEACHER_NODE:?Set TEACHER_NODE to one node in that allocation}"
  export TEACHER_CONTAINER_IMAGE="${TEACHER_CONTAINER_IMAGE:-$STORAGE_ROOT/containers/vllm-openai-v0.33.0.sqsh}"
  export TEACHER_MODEL_PATH="${TEACHER_MODEL_PATH:-$STORAGE_ROOT/models/DeepSeek-V4.1-Flash-1017}"
  [[ -s "$TEACHER_CONTAINER_IMAGE" ]] || { echo "Missing teacher image: $TEACHER_CONTAINER_IMAGE" >&2; exit 2; }
  [[ -s "$TEACHER_MODEL_PATH/config.json" ]] || { echo "Missing teacher checkpoint: $TEACHER_MODEL_PATH" >&2; exit 2; }
  shard_count="$(find "$TEACHER_MODEL_PATH" -maxdepth 1 -name 'model-*.safetensors' -type f | wc -l)"
  [[ "$shard_count" -eq 48 ]] || { echo "Teacher checkpoint incomplete: $shard_count of 48 shards" >&2; exit 2; }
  export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  # The published H200 recipe uses TP4 with Engram CPU offload. Keep this
  # service in a separate terminal/tmux; the client workflow needs its URL.
  exec srun --jobid="$TEACHER_JOB_ID" --overlap --nodes=1 --ntasks=1 \
    --nodelist="$TEACHER_NODE" --gres=gpu:4 \
    --container-image="$TEACHER_CONTAINER_IMAGE" \
    --container-mounts="$STORAGE_ROOT:$STORAGE_ROOT" \
    vllm serve "$TEACHER_MODEL_PATH" \
      --served-model-name "$TEACHER_MODEL_ID" \
      --host 0.0.0.0 --port "$TEACHER_PORT" \
      --language-model-only \
      --tensor-parallel-size 4 \
      --reasoning-parser deepseek_v41 \
      --engram-config '{"cpu_offload":true}' \
      --max-model-len "${TEACHER_MAX_MODEL_LEN:-16384}" \
      --max-num-seqs "${TEACHER_MAX_NUM_SEQS:-16}"
fi

if [[ "$ACTION" == preflight ]]; then
  : "${TEACHER_URL:?Set TEACHER_URL=http://TEACHER_NODE:TEACHER_PORT/v1}"
  exec "$PYTHON" -m teacher_critique_udrl.teacher_feedback preflight \
    --url "$TEACHER_URL" --model "$TEACHER_MODEL_ID"
fi

if [[ "$ACTION" == run || "$ACTION" == smoke ]]; then
  : "${TEACHER_URL:?Set TEACHER_URL=http://TEACHER_NODE:TEACHER_PORT/v1}"
fi
exec "$PYTHON" -m teacher_critique_udrl.workflow "$ACTION" "$DATASET"
