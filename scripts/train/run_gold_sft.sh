#!/usr/bin/env bash
# Ordinary gold-solution SFT. All GPUs train; no UDRL tag or online rollout fleet.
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
export PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
export STORAGE_ROOT="${STORAGE_ROOT:-$PROJECT_ROOT/artifacts}"
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
export RUNTIME_PYTHON="${RUNTIME_PYTHON:-$(command -v python3)}"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export GOLD_DATA="${GOLD_DATA:-$DATA_ROOT/benchmarks/math7500_train.jsonl}"
export SOLUTION_KEY="${SOLUTION_KEY:-solution}"
export GOLD_OVERFLOW="${GOLD_OVERFLOW:-error}"
export RUN_NAME="${RUN_NAME:-gold_sft_qwen3_4b_math7500}"
export RUN_ROOT="${RUN_ROOT:-$STORAGE_ROOT/runs/$RUN_NAME}"
export BASE_MODEL="${BASE_MODEL:-$STORAGE_ROOT/models/Qwen3-4B-Instruct-2507}"
export BASE_TORCH_DIST="${BASE_TORCH_DIST:-$STORAGE_ROOT/checkpoints/qwen3_4b_instruct_2507_torch_dist}"
export CONTAINER_IMAGE="${CONTAINER_IMAGE:-$STORAGE_ROOT/containers/radixark-miles-cu12-9b8275d6.sqsh}"
export MILES_ROOT="${MILES_ROOT:-$PROJECT_ROOT/third_party/miles_runtime_udrl_kl}"
export MEGATRON_ROOT="${MEGATRON_ROOT:-$PROJECT_ROOT/third_party/Megatron-LM}"
export MODEL_ARGS_FILE="${MODEL_ARGS_FILE:-$PROJECT_ROOT/configs/model_args/qwen3_4b_instruct_2507.sh}"
export IFM_HELD_ALLOCATION_JOB_ID="${IFM_HELD_ALLOCATION_JOB_ID:-${SLURM_JOB_ID:-}}"
export TRAIN_NODES="${TRAIN_NODES:-4}" GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
export TRAIN_NODE_OFFSET="${TRAIN_NODE_OFFSET:-0}"
export EVAL_NODES="${EVAL_NODES:-2}"
if [[ -n "${IFM_EVAL_HELD_ALLOCATION_JOB_ID:-}${EVAL_ALLOCATION_JSON:-}" ]]; then
  export EVAL_NODE_OFFSET="${EVAL_NODE_OFFSET:-0}"
else
  export EVAL_NODE_OFFSET="${EVAL_NODE_OFFSET:-$((TRAIN_NODE_OFFSET + TRAIN_NODES))}"
fi
export EVAL_EVERY_EPOCH="${EVAL_EVERY_EPOCH:-1}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-256}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-10}" START_EPOCH="${START_EPOCH:-1}"
export END_EPOCH="${END_EPOCH:-$TOTAL_EPOCHS}"
export MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-4096}"
export ROLLOUT_MAX_PROMPT_LEN="${ROLLOUT_MAX_PROMPT_LEN:-2048}"
export MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-32768}"
export LEARNING_RATE="${LEARNING_RATE:-1e-6}" MIN_LEARNING_RATE="${MIN_LEARNING_RATE:-1e-7}"
export EVAL_SAMPLES="${EVAL_SAMPLES:-16}" EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-1.0}"
export EVAL_TOP_P="${EVAL_TOP_P:-0.95}" EVAL_TOP_K="${EVAL_TOP_K:--1}"
export EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-2048}" EVAL_MAX_MODEL_LEN="${EVAL_MAX_MODEL_LEN:-4096}"
cd "$PROJECT_ROOT"
exec "$RUNTIME_PYTHON" -m ifm_miles.gold_sft_experiment "${1:-plan}"
