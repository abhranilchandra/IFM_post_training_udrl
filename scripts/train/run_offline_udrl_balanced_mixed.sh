#!/usr/bin/env bash
# Fixed-data offline UDRL on 1,952 correct + 1,952 wrong rollout targets.
# Usage: ./run_offline_udrl_balanced_mixed.sh [plan|run]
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


ACTION="${1:-run}"
case "$ACTION" in plan|run) ;; *) echo "Usage: $0 [plan|run]" >&2; exit 2 ;; esac

# Paths and exact finalized experiment identity.
export PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
export STORAGE_ROOT="${STORAGE_ROOT:-$PROJECT_ROOT/artifacts}"
export RUN_NAME="${RUN_NAME:-offline_udrl_mixed_balanced_1952_each_qwen3_4b_math7500_10epoch_v1}"
export RUN_ROOT="${RUN_ROOT:-$STORAGE_ROOT/runs/$RUN_NAME}"
export BASE_MODEL="${BASE_MODEL:-$STORAGE_ROOT/models/Qwen3-4B-Instruct-2507}"
export BASE_TORCH_DIST="${BASE_TORCH_DIST:-$STORAGE_ROOT/checkpoints/qwen3_4b_instruct_2507_torch_dist}"
export MILES_ROOT="${MILES_ROOT:-$PROJECT_ROOT/third_party/miles_runtime_udrl_kl}"
export MEGATRON_ROOT="${MEGATRON_ROOT:-$PROJECT_ROOT/third_party/Megatron-LM}"
export MODEL_ARGS_FILE="${MODEL_ARGS_FILE:-$PROJECT_ROOT/configs/model_args/qwen3_4b_instruct_2507.sh}"
export CONTAINER_IMAGE="${CONTAINER_IMAGE:-$STORAGE_ROOT/containers/radixark-miles-cu12-9b8275d6.sqsh}"
export VERIFIER_PYTHON="${VERIFIER_PYTHON:-/usr/bin/python3}"
export MATH500_DATA="${MATH500_DATA:-$PROJECT_ROOT/data/benchmarks/math500_test.jsonl}"
export MATH7500_DATA="${MATH7500_DATA:-$PROJECT_ROOT/data/benchmarks/math7500_train.jsonl}"

# Held-allocation topology; all values are overrideable for a different allocation.
export IFM_HELD_ALLOCATION_JOB_ID="${IFM_HELD_ALLOCATION_JOB_ID:-${SLURM_JOB_ID:-}}"
export ALLOCATION_JSON="${ALLOCATION_JSON:-}"
export ALLOCATION_LOCK="${ALLOCATION_LOCK:-$RUN_ROOT/allocation.lock}"
export TRAIN_NODES="${TRAIN_NODES:-4}"
export TRAIN_NODE_OFFSET="${TRAIN_NODE_OFFSET:-0}"
export EVAL_NODES="${EVAL_NODES:-2}"
export EVAL_NODE_OFFSET="${EVAL_NODE_OFFSET:-$TRAIN_NODES}"
export GPUS_PER_NODE="${GPUS_PER_NODE:-8}"

# Training: every batch is exactly 16 correct + 16 wrong by default.
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-10}"
export START_EPOCH="${START_EPOCH:-1}"
export END_EPOCH="${END_EPOCH:-$TOTAL_EPOCHS}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
export MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-4096}"
export ROLLOUT_MAX_PROMPT_LEN="${ROLLOUT_MAX_PROMPT_LEN:-2048}"
export MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-32768}"
export LEARNING_RATE="${LEARNING_RATE:-1e-6}"
export MIN_LEARNING_RATE="${MIN_LEARNING_RATE:-1e-7}"
export ROLLOUT_SEED="${ROLLOUT_SEED:-42}"
if (( TRAIN_BATCH_SIZE % 2 != 0 || 3904 % TRAIN_BATCH_SIZE != 0 )); then
  echo "TRAIN_BATCH_SIZE must be even and divide the 3,904-row balanced dataset." >&2
  exit 2
fi
steps_per_epoch=$((3904 / TRAIN_BATCH_SIZE))
export LR_WARMUP_ITERS="${LR_WARMUP_ITERS:-$(((TOTAL_EPOCHS * steps_per_epoch * 3 + 99) / 100))}"

# Outcome-prefill tags used by SFT. Source rows are independently hash/tag audited.
export CORRECT_TAG="${CORRECT_TAG:-Here is a correct way to solve it. The solution has correct steps:}"
export WRONG_TAG="${WRONG_TAG:-Here is an incorrect way to solve it. The solution may have one or more incorrect steps:}"

# MATH500 and MATH7500 pass@k evaluation after every epoch.
export EVAL_SAMPLES="${EVAL_SAMPLES:-16}"
export EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-1.0}"
export EVAL_TOP_P="${EVAL_TOP_P:-0.95}"
export EVAL_TOP_K="${EVAL_TOP_K:--1}"
export EVAL_SEED="${EVAL_SEED:-42}"
export EVAL_CPUS_PER_TASK="${EVAL_CPUS_PER_TASK:-8}"
export EVAL_PROBLEM_CHUNK_SIZE="${EVAL_PROBLEM_CHUNK_SIZE:-4}"
export EVAL_MEM_FRACTION="${EVAL_MEM_FRACTION:-0.85}"
export EVAL_MAX_TOTAL_TOKENS="${EVAL_MAX_TOTAL_TOKENS:-262144}"
export EVAL_MAX_RUNNING_REQUESTS="${EVAL_MAX_RUNNING_REQUESTS:-64}"
export EVAL_MAX_ATTEMPTS="${EVAL_MAX_ATTEMPTS:-3}"
export RAY_PORT="${RAY_PORT:-6385}"
export RAY_DASHBOARD_HOST="${RAY_DASHBOARD_HOST:-127.0.0.1}"
export RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8271}"

PYTHON="${RUNTIME_PYTHON:-python3}"
cd "$PROJECT_ROOT"
exec "$PYTHON" -m ifm_miles.offline_udrl_experiment "$ACTION" fixed --variant mixed
