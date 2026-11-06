#!/usr/bin/env bash
# Generate, verify, split, and tag 16 Qwen3-4B rollouts for every MATH7500 problem.
# Usage: ./run_generate_verified_rollouts.sh [submit|run|worker|collect]
set -euo pipefail

# Portable controller environment; all experiment values below remain overrideable.
export PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
export STORAGE_ROOT="${STORAGE_ROOT:-$PROJECT_ROOT/artifacts}"
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
export RUNTIME_PYTHON="${RUNTIME_PYTHON:-$(command -v python3)}"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"


ACTION="${1:-submit}"
case "$ACTION" in submit|run|worker|collect) ;; *) echo "Usage: $0 [submit|run|worker|collect]" >&2; exit 2 ;; esac

PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
STORAGE_ROOT="${STORAGE_ROOT:-$PROJECT_ROOT/artifacts}"
SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
HOST_PYTHON="${HOST_PYTHON:-${RUNTIME_PYTHON:-python3}}"
GENERATION_PYTHON="${GENERATION_PYTHON:-${RUNTIME_PYTHON:-python3}}"
EVALUATION_PYTHON="${EVALUATION_PYTHON:-${RUNTIME_PYTHON:-python3}}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-$STORAGE_ROOT/containers/radixark-miles-cu12-9b8275d6.sqsh}"

MODEL="${MODEL:-$STORAGE_ROOT/models/Qwen3-4B-Instruct-2507}"
DATASET="${DATASET:-$PROJECT_ROOT/data/benchmarks/math7500_train.jsonl}"
DATASET_NAME="${DATASET_NAME:-math7500_train}"
EXPECTED_PROBLEMS="${EXPECTED_PROBLEMS:-7500}"
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-16}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:--1}"
SEED="${SEED:-42}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MIN_TARGET_TOKENS="${MIN_TARGET_TOKENS:-32}"
SOURCE_CORRECT_TAG="${SOURCE_CORRECT_TAG:-This is a correct way to solve it. The solution has correct steps:}"
SOURCE_WRONG_TAG="${SOURCE_WRONG_TAG:-This is an incorrect way to solve it. The solution may have one or more incorrect steps:}"

NUM_NODES="${NUM_NODES:-4}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
CPUS_PER_TASK="${CPUS_PER_TASK:-16}"
NUM_SHARDS="${NUM_SHARDS:-$((NUM_NODES * GPUS_PER_NODE))}"
PROBLEM_CHUNK_SIZE="${PROBLEM_CHUNK_SIZE:-8}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.85}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-262144}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-64}"

OUTPUT_ROOT="${OUTPUT_ROOT:-$STORAGE_ROOT/runs/offline_udrl_qwen3_4b_math7500_s16_t1p0_p0p95_prompt_v2}"
SHARD_DIR="${SHARD_DIR:-$OUTPUT_ROOT/shards}"
DATASET_DIR="${DATASET_DIR:-${DATASET_ROOT:-$DATA_ROOT/offline/math}}"
LOG_DIR="${LOG_DIR:-$OUTPUT_ROOT/logs}"

common_args() {
  COMMON_ARGS=(
    --model "$MODEL"
    --dataset "$DATASET"
    --dataset-name "$DATASET_NAME"
    --output-dir "$SHARD_DIR"
    --samples-per-prompt "$SAMPLES_PER_PROMPT"
    --max-new-tokens "$MAX_NEW_TOKENS"
    --max-model-len "$MAX_MODEL_LEN"
    --dtype bfloat16
    --temperature "$TEMPERATURE"
    --top-p "$TOP_P"
    --top-k "$TOP_K"
    --prompt-mode instruct
    --seed "$SEED"
    --num-shards "$NUM_SHARDS"
    --problem-chunk-size "$PROBLEM_CHUNK_SIZE"
    --mem-fraction-static "$MEM_FRACTION_STATIC"
    --max-total-tokens "$MAX_TOTAL_TOKENS"
    --max-running-requests "$MAX_RUNNING_REQUESTS"
  )
}

if [[ "$ACTION" == "worker" ]]; then
  rank="${SLURM_PROCID:?worker mode requires SLURM_PROCID}"
  local_rank="${SLURM_LOCALID:-0}"
  sleep "$((local_rank * 3))"
  export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/third_party/python_overlay${PYTHONPATH:+:$PYTHONPATH}"
  export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  export OMP_NUM_THREADS="$CPUS_PER_TASK"
  export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
  export IFM_ENABLE_STUDENT_MATH_VERIFY=1 IFM_MATH_VERIFY_INTERNAL_TIMEOUTS=1
  common_args
  "$GENERATION_PYTHON" -m ifm_miles.eval_math_passk_sglang \
    "${COMMON_ARGS[@]}" --shard-index "$rank" --skip-evaluation
  exec "$EVALUATION_PYTHON" -m ifm_miles.eval_math_passk_sglang \
    "${COMMON_ARGS[@]}" --shard-index "$rank" --skip-generation
fi

collect() {
  export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
  "$HOST_PYTHON" -m ifm_miles.build_offline_udrl_datasets \
    --input-dir "$SHARD_DIR" \
    --output-dir "$DATASET_DIR" \
    --dataset "$DATASET" \
    --dataset-name "$DATASET_NAME" \
    --expected-problems "$EXPECTED_PROBLEMS" \
    --expected-shards "$NUM_SHARDS" \
    --samples-per-prompt "$SAMPLES_PER_PROMPT" \
    --expected-temperature "$TEMPERATURE" \
    --expected-top-p "$TOP_P" \
    --prompt-mode instruct \
    --correct-tag "$SOURCE_CORRECT_TAG" \
    --wrong-tag "$SOURCE_WRONG_TAG" \
    --min-target-tokens "$MIN_TARGET_TOKENS"
}

if [[ "$ACTION" == "collect" ]]; then
  collect
  exit 0
fi

if [[ "$ACTION" == "run" ]]; then
  if (( NUM_SHARDS != NUM_NODES * GPUS_PER_NODE )); then
    echo "run mode requires NUM_SHARDS == NUM_NODES * GPUS_PER_NODE." >&2
    exit 2
  fi
  mkdir -p "$SHARD_DIR" "$DATASET_DIR" "$LOG_DIR"
  cd "$PROJECT_ROOT"
  SRUN_ARGS=(--overlap)
  HELD_JOB_ID="${HELD_JOB_ID:-${IFM_HELD_ALLOCATION_JOB_ID:-}}"
  if [[ -n "$HELD_JOB_ID" ]]; then
    HELD_LOCK_FILE="${HELD_LOCK_FILE:-$STORAGE_ROOT/locks/offline-udrl-data-generation.lock}"
    mkdir -p "$(dirname "$HELD_LOCK_FILE")"
    exec 9>"$HELD_LOCK_FILE"
    if ! flock -n 9; then
      echo "Another process owns held-allocation lock: $HELD_LOCK_FILE" >&2
      exit 1
    fi
    SRUN_ARGS+=(--jobid="$HELD_JOB_ID")
  fi
  [[ -z "${GEN_NODELIST:-}" ]] || SRUN_ARGS+=(--nodelist="$GEN_NODELIST")
  srun "${SRUN_ARGS[@]}" \
    --nodes="$NUM_NODES" \
    --ntasks="$NUM_SHARDS" \
    --ntasks-per-node="$GPUS_PER_NODE" \
    --cpus-per-task="$CPUS_PER_TASK" \
    --gpus-per-node="$GPUS_PER_NODE" \
    --gpus-per-task=1 \
    --gpu-bind=single:1 \
    --kill-on-bad-exit=1 \
    --unbuffered \
    --container-image="$CONTAINER_IMAGE" \
    --container-mounts="$PROJECT_ROOT:$PROJECT_ROOT,$STORAGE_ROOT:$STORAGE_ROOT,$DATA_ROOT:$DATA_ROOT" \
    --container-workdir="$PROJECT_ROOT" \
    env GENERATION_PYTHON="${GPU_PYTHON:-/usr/bin/python3}" EVALUATION_PYTHON="${GPU_PYTHON:-/usr/bin/python3}" \
    RUNTIME_PYTHON="${GPU_PYTHON:-/usr/bin/python3}" bash "$SCRIPT_PATH" worker
  collect
  exit 0
fi

mkdir -p "$LOG_DIR"
SBATCH_ARGS=(
  --parsable
  --nodes="$NUM_NODES"
  --ntasks-per-node=1
  --cpus-per-task="$((CPUS_PER_TASK * GPUS_PER_NODE))"
  --gpus-per-node="$GPUS_PER_NODE"
  --exclusive
  --mem=0
  --time="${TIME_LIMIT:-12:00:00}"
  --job-name="${JOB_NAME:-offline_udrl_data}"
  --chdir="$PROJECT_ROOT"
  --output="$LOG_DIR/slurm-%j.out"
  --error="$LOG_DIR/slurm-%j.err"
  --export=ALL
)
[[ -z "${PARTITION:-}" ]] || SBATCH_ARGS+=(--partition="$PARTITION")
[[ -z "${QOS:-}" ]] || SBATCH_ARGS+=(--qos="$QOS")
[[ -z "${ACCOUNT:-}" ]] || SBATCH_ARGS+=(--account="$ACCOUNT")
exec sbatch "${SBATCH_ARGS[@]}" "$SCRIPT_PATH" run
