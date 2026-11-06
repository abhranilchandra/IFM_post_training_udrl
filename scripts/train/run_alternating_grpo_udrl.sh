#!/usr/bin/env bash
# Both phase orderings, ten rounds: 10 GRPO epochs + 10 offline UDRL epochs.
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
export STORAGE_ROOT="${STORAGE_ROOT:-$PROJECT_ROOT/artifacts}" DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
export RUNTIME_PYTHON="${RUNTIME_PYTHON:-$(command -v python3)}"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export NUM_NODES="${NUM_NODES:-4}" GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
export TRAIN_NODES="$NUM_NODES" TRAIN_NODE_OFFSET="${TRAIN_NODE_OFFSET:-0}"
export ACTOR_NODES="${ACTOR_NODES:-1}"
export EVAL_NODES="${EVAL_NODES:-2}" EVAL_GPUS_PER_NODE="${EVAL_GPUS_PER_NODE:-8}"
if [[ -n "${IFM_EVAL_HELD_ALLOCATION_JOB_ID:-}${EVAL_ALLOCATION_JSON:-}" ]]; then
  export EVAL_NODE_OFFSET="${EVAL_NODE_OFFSET:-0}"
else
  export EVAL_NODE_OFFSET="${EVAL_NODE_OFFSET:-$NUM_NODES}"
fi
export ROUNDS="${ROUNDS:-10}" UDRL_BATCH_SIZE="${UDRL_BATCH_SIZE:-256}"
export UDRL_SCHEDULER_EPOCHS="${UDRL_SCHEDULER_EPOCHS:-10}"
export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-64}" SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-16}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-1024}" STEPS_PER_ROLLOUT="${STEPS_PER_ROLLOUT:-1}"
export LEARNING_RATE="${LEARNING_RATE:-1e-6}" MIN_LEARNING_RATE="${MIN_LEARNING_RATE:-1e-7}"
export LR_WARMUP_FRACTION="${LR_WARMUP_FRACTION:-0.03}" KL_COEFFICIENT="${KL_COEFFICIENT:-0.001}"
export EVAL_SAMPLES="${EVAL_SAMPLES:-16}" EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-1.0}"
export EVAL_TOP_P="${EVAL_TOP_P:-0.95}" EVAL_TOP_K="${EVAL_TOP_K:--1}" EVAL_OOD="${EVAL_OOD:-1}"
cd "$PROJECT_ROOT"
exec "$RUNTIME_PYTHON" -m ifm_miles.alternating_experiment "${1:-plan}" \
  --dataset "${DATASET_KIND:-omni}" --order "${PHASE_ORDER:-grpo_first}" "${@:2}"
