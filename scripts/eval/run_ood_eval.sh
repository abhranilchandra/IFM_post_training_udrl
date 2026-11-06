#!/usr/bin/env bash
# All six pinned OOD datasets; one chosen token cap per invocation.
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
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}" OOD_DATA_ROOT="${OOD_DATA_ROOT:-${DATA_ROOT:-$PROJECT_ROOT/data}/ood}"
export RUNTIME_PYTHON="${RUNTIME_PYTHON:-$(command -v python3)}"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CONTAINER_IMAGE="${CONTAINER_IMAGE:-$STORAGE_ROOT/containers/radixark-miles-cu12-9b8275d6.sqsh}"
export DATASETS="${DATASETS:-all}"
export NODES="${NODES:-1}" GPUS_PER_NODE="${GPUS_PER_NODE:-2}"
export EVAL_NODES="$NODES" EVAL_GPUS_PER_NODE="$GPUS_PER_NODE"
export EVAL_NODE_OFFSET="${EVAL_NODE_OFFSET:-0}" CPUS_PER_GPU="${CPUS_PER_GPU:-8}"
export SAMPLES="${SAMPLES:-16}" TEMPERATURE="${TEMPERATURE:-1.0}"
export TOP_P="${TOP_P:-0.95}" TOP_K="${TOP_K:--1}" SEED="${SEED:-42}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}" MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
export PROBLEM_CHUNK_SIZE="${PROBLEM_CHUNK_SIZE:-4}" MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-32}"
export MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-262144}" MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.85}"
export EVAL_MAX_ATTEMPTS="${EVAL_MAX_ATTEMPTS:-3}"
ACTION="${1:-plan}"
case "$ACTION" in
  plan|run) ;;
  submit)
    : "${OUTPUT_DIR:?Set OUTPUT_DIR}"
    mkdir -p "$OUTPUT_DIR/logs"
    options=(--parsable --nodes="$NODES" --ntasks-per-node=1 --gres="gpu:$GPUS_PER_NODE"
      --cpus-per-task="$((GPUS_PER_NODE * CPUS_PER_GPU))" --time="${TIME_LIMIT:-1-00:00:00}"
      --job-name=udrl-ood-eval --output="$OUTPUT_DIR/logs/slurm-%j.out" --export=ALL)
    [[ -z "${ACCOUNT:-}" ]] || options+=(--account="$ACCOUNT")
    [[ -z "${PARTITION:-}" ]] || options+=(--partition="$PARTITION")
    [[ -z "${QOS:-}" ]] || options+=(--qos="$QOS")
    exec sbatch "${options[@]}" "$(realpath "${BASH_SOURCE[0]}")" run ;;
  *) echo 'Usage: run_ood_eval.sh plan|run|submit' >&2; exit 2 ;;
esac
cd "$PROJECT_ROOT"
exec "$RUNTIME_PYTHON" -m ifm_miles.evaluation ood "$ACTION"
