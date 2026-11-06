#!/usr/bin/env bash
# Fair-comparison Qwen3-4B MATH7500 pure online UDRL.
# This file submits or starts training directly; it never calls another bash launcher.
# Usage: UDRL_VARIANT=wrong_only ./run_udrl_only.sh [validate|render|submit|run] [--set key=value ...]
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


ACTION="${1:-validate}"
if [[ $# -gt 0 ]]; then shift; fi
case "$ACTION" in
  validate|render|submit|run) ;;
  *) echo "Usage: $0 [validate|render|submit|run] [--set key=value ...]" >&2; exit 2 ;;
esac

# Pinned code, data, and model artifacts.
PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
STORAGE_ROOT="${STORAGE_ROOT:-$PROJECT_ROOT/artifacts}"
PYTHON="${RUNTIME_PYTHON:-python3}"
TRAIN_JSONL="${TRAIN_JSONL:-$PROJECT_ROOT/data/benchmarks/math7500_train.jsonl}"
HF_CHECKPOINT="${HF_CHECKPOINT:-$STORAGE_ROOT/models/Qwen3-4B-Instruct-2507}"
INITIAL_LOAD="${INITIAL_LOAD:-$STORAGE_ROOT/checkpoints/qwen3_4b_instruct_2507_torch_dist}"
REF_LOAD="${REF_LOAD:-$INITIAL_LOAD}"
MODEL_ARGS_FILE="${MODEL_ARGS_FILE:-$PROJECT_ROOT/configs/model_args/qwen3_4b_instruct_2507.sh}"

UDRL_VARIANT="${UDRL_VARIANT:-wrong_only}"
case "$UDRL_VARIANT" in
  wrong_only)
    CONFIG="${CONFIG:-$PROJECT_ROOT/configs/miles_runtime/qwen3_4b_instruct_udrl_wrong_sync_4node.yaml}"
    OBJECTIVE_KIND=udrl_wrong
    UDRL_EXAMPLES=wrong_only
    DEFAULT_RUN_NAME=qwen3_4b_math7500_udrl_wrong_only
    ;;
  correct_wrong)
    CONFIG="${CONFIG:-$PROJECT_ROOT/configs/miles_runtime/qwen3_4b_instruct_udrl_correct_wrong_sync_4node.yaml}"
    OBJECTIVE_KIND=udrl_correct_wrong
    UDRL_EXAMPLES=correct_and_wrong
    DEFAULT_RUN_NAME=qwen3_4b_math7500_udrl_correct_wrong
    ;;
  correct_only)
    CONFIG="${CONFIG:-$PROJECT_ROOT/configs/miles_runtime/qwen3_4b_instruct_udrl_correct_sync_4node.yaml}"
    OBJECTIVE_KIND=udrl_correct
    UDRL_EXAMPLES=correct_only
    DEFAULT_RUN_NAME=qwen3_4b_math7500_udrl_correct_only
    ;;
  *) echo "UDRL_VARIANT must be wrong_only, correct_wrong, or correct_only." >&2; exit 2 ;;
esac

# Four full nodes by default: one actor/policy-update node and three rollout nodes.
NUM_NODES="${NUM_NODES:-4}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
CPUS_PER_NODE="${CPUS_PER_NODE:-64}"
ACTOR_NODES="${ACTOR_NODES:-1}"
ACTOR_GPUS_PER_NODE="${ACTOR_GPUS_PER_NODE:-8}"
ROLLOUT_NODES="${ROLLOUT_NODES:-3}"
ROLLOUT_GPUS_PER_NODE="${ROLLOUT_GPUS_PER_NODE:-8}"
ROLLOUT_GPUS="${ROLLOUT_GPUS:-$((ROLLOUT_NODES * ROLLOUT_GPUS_PER_NODE))}"
if (( NUM_NODES < 2 || ACTOR_NODES < 1 || ROLLOUT_NODES < 1 || ACTOR_NODES + ROLLOUT_NODES > NUM_NODES )); then
  echo "Need disjoint positive actor and rollout node counts within NUM_NODES." >&2
  exit 2
fi

# The source-trajectory identity is enforced exactly. For example:
#   B=1024: 64 questions x 16 samples = 1024 x 1 update
#   B=2048: 128 questions x 16 samples = 2048 x 1 update
DATA_LIMIT="${DATA_LIMIT:-7500}"
DATA_SAMPLE_MODE="${DATA_SAMPLE_MODE:-random}"
DATA_SEED="${DATA_SEED:-42}"
RUN_SEED="${RUN_SEED:-42}"
NUM_EPOCHS="${NUM_EPOCHS:-10}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-64}"
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-16}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-1024}"
STEPS_PER_ROLLOUT="${STEPS_PER_ROLLOUT:-1}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-2048}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-4096}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-32768}"
LEARNING_RATE="${LEARNING_RATE:-1e-6}"
MIN_LEARNING_RATE="${MIN_LEARNING_RATE:-1e-7}"
LR_WARMUP_FRACTION="${LR_WARMUP_FRACTION:-0.03}"
KL_COEFFICIENT="${KL_COEFFICIENT:-0.001}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:--1}"

if (( ROLLOUT_BATCH_SIZE * SAMPLES_PER_PROMPT != GLOBAL_BATCH_SIZE * STEPS_PER_ROLLOUT )); then
  echo "Batch identity failed: rollout_batch*group_size must equal global_batch*steps_per_rollout." >&2
  exit 2
fi
ROLLOUTS_PER_EPOCH=$(((DATA_LIMIT + ROLLOUT_BATCH_SIZE - 1) / ROLLOUT_BATCH_SIZE))
# Save half epochs when the epoch has an even number of rollout cycles. With
# B=2048 (128 questions/cycle), MATH7500 has 59 cycles/epoch, so the honest
# aligned cadence is one checkpoint at each epoch end rather than a shifted
# pseudo-half-epoch checkpoint.
if (( ROLLOUTS_PER_EPOCH % 2 == 0 )); then
  DEFAULT_SAVE_INTERVAL=$((ROLLOUTS_PER_EPOCH / 2))
else
  DEFAULT_SAVE_INTERVAL=$ROLLOUTS_PER_EPOCH
fi
CHECKPOINT_SAVE_INTERVAL="${CHECKPOINT_SAVE_INTERVAL:-$DEFAULT_SAVE_INTERVAL}"
if (( ROLLOUTS_PER_EPOCH % CHECKPOINT_SAVE_INTERVAL != 0 )); then
  echo "CHECKPOINT_SAVE_INTERVAL must divide ROLLOUTS_PER_EPOCH exactly." >&2
  exit 2
fi

# Pure UDRL: constant unit-weight NLL, no GRPO policy term, no annealing.
UDRL_NLL_COEFFICIENT="${UDRL_NLL_COEFFICIENT:-1.0}"
WRONG_TAG="${WRONG_TAG:-Here is an incorrect way to solve it. The solution may have one or more incorrect steps:}"
CORRECT_TAG="${CORRECT_TAG:-Here is a correct way to solve it. The solution has correct steps:}"

OUTPUT_ROOT="${OUTPUT_ROOT:-$STORAGE_ROOT/runs/final_full_dataset_runs}"
RUN_NAME="${RUN_NAME:-$DEFAULT_RUN_NAME}"
RUN_ROOT="${RUN_ROOT:-$OUTPUT_ROOT/$RUN_NAME}"
ACCOUNT="${ACCOUNT:-}"
PARTITION="${PARTITION:-}"
QOS="${QOS:-}"
TIME_LIMIT="${TIME_LIMIT:-14-00:00:00}"

OVERRIDES=(
  --set "run.name=$RUN_NAME" --set "run.root=$RUN_ROOT" --set "run.seed=$RUN_SEED"
  --set "runtime.nodes=$NUM_NODES" --set "runtime.gpus_per_node=$GPUS_PER_NODE"
  --set "runtime.cpus_per_node=$CPUS_PER_NODE" --set "runtime.time_limit=$TIME_LIMIT"
  --set "runtime.account=$ACCOUNT" --set "runtime.partition=$PARTITION" --set "runtime.qos=$QOS"
  --set "runtime.exclusive=false" --set "runtime.requeue=true"
  --set "topology.actor_nodes=$ACTOR_NODES" --set "topology.actor_gpus_per_node=$ACTOR_GPUS_PER_NODE"
  --set "topology.rollout_nodes=$ROLLOUT_NODES" --set "topology.rollout_gpus_per_node=$ROLLOUT_GPUS_PER_NODE"
  --set "topology.rollout_gpus=$ROLLOUT_GPUS" --set "topology.eval_gpus=0"
  --set "model.hf_checkpoint=$HF_CHECKPOINT" --set "model.initial_load=$INITIAL_LOAD"
  --set "model.ref_load=$REF_LOAD" --set "model.model_args_file=$MODEL_ARGS_FILE"
  --set "model.prompt_mode=instruct"
  --set "data.train_jsonl=$TRAIN_JSONL" --set "data.limit=$DATA_LIMIT"
  --set "data.sample_mode=$DATA_SAMPLE_MODE" --set "data.seed=$DATA_SEED"
  --set "training.algorithm=grpo" --set "training.num_epochs=$NUM_EPOCHS"
  --set "training.global_batch_size=$GLOBAL_BATCH_SIZE"
  --set "training.num_steps_per_rollout=$STEPS_PER_ROLLOUT"
  --set "training.max_seq_length=$MAX_SEQ_LENGTH" --set "training.max_tokens_per_gpu=$MAX_TOKENS_PER_GPU"
  --set "training.learning_rate=$LEARNING_RATE" --set "training.min_learning_rate=$MIN_LEARNING_RATE"
  --set "training.lr_decay_style=cosine" --set "training.lr_warmup_fraction=$LR_WARMUP_FRACTION"
  --set "training.optimizer=adam" --set "training.weight_decay=0.0"
  --set "training.adam_beta1=0.9" --set "training.adam_beta2=0.95" --set "training.gradient_clip=1.0"
  --set "training.policy_clip_low=0.2" --set "training.policy_clip_high=0.2"
  --set "training.entropy_coefficient=0.0" --set "training.observe_training_entropy=true"
  --set "training.rewards_normalization=true" --set "training.grpo_std_normalization=true"
  --set "training.precision=bf16" --set "training.transformer_impl=transformer_engine"
  --set "training.attention_backend=flash" --set "training.recompute_granularity=full"
  --set "training.recompute_method=uniform" --set "training.recompute_num_layers=1"
  --set "rollout.batch_size=$ROLLOUT_BATCH_SIZE" --set "rollout.samples_per_prompt=$SAMPLES_PER_PROMPT"
  --set "rollout.max_response_length=$MAX_RESPONSE_LENGTH"
  --set "rollout.temperature=$TEMPERATURE" --set "rollout.top_p=$TOP_P" --set "rollout.top_k=$TOP_K"
  --set "rollout.server_concurrency=64" --set "rollout.max_running_requests=64"
  --set "rollout.max_total_tokens=262144" --set "rollout.mem_fraction_static=0.85"
  --set "objective.kind=$OBJECTIVE_KIND" --set "objective.kl.enabled=true"
  --set "objective.kl.coefficient=$KL_COEFFICIENT" --set "objective.kl.type=k3"
  --set "objective.udrl.examples=$UDRL_EXAMPLES"
  --set "objective.udrl.prompt_layout=offline_assistant_prefill"
  --set "objective.udrl.wrong_tag=\"$WRONG_TAG\"" --set "objective.udrl.correct_tag=\"$CORRECT_TAG\""
  --set "objective.udrl.min_target_tokens=32" --set "objective.udrl.drop_truncated=true"
  --set "objective.udrl.drop_verification_errors=true" --set "objective.udrl.mask_wrong_terminal_eos=true"
  --set "objective.udrl.source_kl_anchor=true" --set "objective.udrl.nll_coefficient=$UDRL_NLL_COEFFICIENT"
  --set "objective.udrl.lambda_schedule.mode=constant"
  --set "objective.udrl.lambda_schedule.start=1.0" --set "objective.udrl.lambda_schedule.end=1.0"
  --set "objective.udrl.lambda_schedule.hold_epochs=0"
  --set "objective.udrl.lambda_schedule.anneal_epochs=1"
  --set "objective.udrl.lambda_schedule.hold_rollouts=0"
  --set "objective.udrl.lambda_schedule.anneal_rollouts=1"
  --set "verification.workers=64" --set "verification.tasks_per_child=256"
  --set "verification.timeout_seconds=20"
  --set "checkpoint.resume=auto" --set "checkpoint.save_interval=$CHECKPOINT_SAVE_INTERVAL"
  --set "checkpoint.retain_resumable=2"
  --set "logging.wandb=true" --set "logging.wandb_mode=online"
  --set "logging.wandb_project=ifm-miles" --set "logging.dump_details=true"
  --set "logging.custom_rollout_jsonl=true" --set "logging.gpu_telemetry_interval_seconds=1"
)

OVERRIDES+=(
  --set "runtime.host_python=$RUNTIME_PYTHON"
  --set "runtime.container_image=${CONTAINER_IMAGE:-$STORAGE_ROOT/containers/radixark-miles-cu12-9b8275d6.sqsh}"
  --set "runtime.container_image_sha256=${CONTAINER_IMAGE_SHA256:-51370fdcb969811b15e9f514f97073cdc06d4e76b8794d0e13537c7de541e10a}"
  --set "runtime.miles_root=${MILES_ROOT:-$PROJECT_ROOT/third_party/miles_runtime_udrl_kl}"
  --set "runtime.megatron_root=${ONLINE_MEGATRON_ROOT:-$PROJECT_ROOT/third_party/Megatron_runtime}"
  --set "runtime.sglang_root=${SGLANG_ROOT:-$PROJECT_ROOT/third_party/sglang_runtime}"
  --set "logging.wandb=${WANDB_ENABLED:-false}" --set "logging.wandb_mode=${WANDB_MODE:-offline}"
  --set "checkpoint.retain_resumable=${CHECKPOINT_KEEP_OPTIMIZERS:-2}"
)
cd "$PROJECT_ROOT"
if [[ "$ACTION" == run ]]; then
  ALLOCATION_JSON="${ALLOCATION_JSON:?run requires the existing allocation JSON path}"
  TRAIN_NODE_OFFSET="${TRAIN_NODE_OFFSET:-0}"
  exec "$PYTHON" -m ifm_miles.miles_runtime.held_allocation --allocation "$ALLOCATION_JSON" \
    run "$CONFIG" --node-offset "$TRAIN_NODE_OFFSET" "${OVERRIDES[@]}" "$@"
fi
exec "$PYTHON" -m ifm_miles.miles_runtime.cli "$ACTION" "$CONFIG" "${OVERRIDES[@]}" "$@"
