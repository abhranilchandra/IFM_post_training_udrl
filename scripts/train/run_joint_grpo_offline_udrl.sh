#!/usr/bin/env bash
# Joint GRPO + epoch-frozen, wrong-only UDRL on eight held 8-GPU IQ nodes.
# Usage: run_joint.sh omni|math validate|render|run [--set key=value ...]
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


dataset_kind="${1:?Expected omni or math}"; action="${2:?Expected validate, render, or run}"
shift 2
case "$dataset_kind:$action" in
  omni:validate|omni:render|omni:run|math:validate|math:render|math:run) ;;
  *) echo 'Usage: run_joint.sh omni|math validate|render|run [--set key=value ...]' >&2; exit 2;;
esac

project="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
storage="${STORAGE_ROOT:-$project/artifacts}"
python="${RUNTIME_PYTHON:-python3}"
config="${CONFIG:-$project/configs/miles_runtime/qwen3_4b_instruct_grpo_udrl_kl_linear_fullrun_sync_4node_v2.yaml}"
allocation="${ALLOCATION_JSON:-}"
train_offset="${TRAIN_NODE_OFFSET:-0}"
run_name="${RUN_NAME:-qwen3_4b_${dataset_kind}_grpo_joint_epoch_frozen_wrong_gb1024_s16_v1}"
run_root="${RUN_ROOT:-$storage/runs/joint_offline_udrl/$run_name}"
base_model="${BASE_MODEL:-$storage/models/Qwen3-4B-Instruct-2507}"
initial_load="${INITIAL_LOAD:-$storage/checkpoints/qwen3_4b_instruct_2507_torch_dist}"
wrong_tag="${WRONG_TAG:-Here is an incorrect way to solve it. The solution may have one or more incorrect steps:}"
num_nodes="${NUM_NODES:-8}"; gpus_per_node="${GPUS_PER_NODE:-8}"
actor_nodes="${ACTOR_NODES:-2}"; rollout_nodes="${ROLLOUT_NODES:-$((num_nodes-actor_nodes))}"
export EVAL_NODES="${EVAL_NODES:-2}" EVAL_GPUS_PER_NODE="${EVAL_GPUS_PER_NODE:-8}"
if [[ -n "${IFM_EVAL_HELD_ALLOCATION_JOB_ID:-}${EVAL_ALLOCATION_JSON:-}" ]]; then
  export EVAL_NODE_OFFSET="${EVAL_NODE_OFFSET:-0}"
else
  export EVAL_NODE_OFFSET="${EVAL_NODE_OFFSET:-$num_nodes}"
fi
export EVAL_OOD="${EVAL_OOD:-1}"

if [[ "$dataset_kind" == omni ]]; then
  data="${TRAIN_JSONL:-$DATA_ROOT/benchmarks/omnimath_train_4000.jsonl}"
  data_limit="${DATA_LIMIT:-4000}"
  response_cap="${MAX_RESPONSE_LENGTH:-4096}"
  max_seq="${MAX_SEQ_LENGTH:-8192}"
else
  data="${TRAIN_JSONL:-$PROJECT_ROOT/data/benchmarks/math7500_train.jsonl}"
  data_limit="${DATA_LIMIT:-7500}"
  response_cap="${MAX_RESPONSE_LENGTH:-2048}"
  max_seq="${MAX_SEQ_LENGTH:-4096}"
fi

questions_per_rollout="${ROLLOUT_BATCH_SIZE:-64}"
samples_per_question="${SAMPLES_PER_PROMPT:-16}"
global_batch="${GLOBAL_BATCH_SIZE:-1024}"
epochs="${NUM_EPOCHS:-10}"
if ((questions_per_rollout*samples_per_question != global_batch)); then
  echo 'One joint update requires rollout questions × samples = global batch.' >&2; exit 2
fi
rollouts_per_epoch=$(((data_limit+questions_per_rollout-1)/questions_per_rollout))
cache_root="$run_root/frozen_caches"
overrides=(
  --set "run.name=$run_name" --set "run.root=$run_root" --set 'run.seed=42'
  --set "runtime.nodes=$num_nodes" --set "runtime.gpus_per_node=$gpus_per_node" --set "runtime.cpus_per_node=${CPUS_PER_NODE:-64}"
  --set "runtime.time_limit=${TIME_LIMIT:-28-00:00:00}" --set "runtime.account=${ACCOUNT:-}"
  --set "runtime.partition=${PARTITION:-}" --set "runtime.qos=${QOS:-}"
  --set 'runtime.exclusive=false' --set 'runtime.requeue=true'
  --set "topology.actor_nodes=$actor_nodes" --set "topology.actor_gpus_per_node=${ACTOR_GPUS_PER_NODE:-$gpus_per_node}"
  --set "topology.rollout_nodes=$rollout_nodes" --set "topology.rollout_gpus_per_node=${ROLLOUT_GPUS_PER_NODE:-$gpus_per_node}"
  --set "topology.rollout_gpus=${ROLLOUT_GPUS:-$((rollout_nodes*gpus_per_node))}" --set 'topology.eval_gpus=0'
  --set "model.hf_checkpoint=$base_model" --set "model.initial_load=$initial_load"
  --set "model.ref_load=$initial_load"
  --set "model.model_args_file=$project/configs/model_args/qwen3_4b_instruct_2507.sh"
  --set 'model.prompt_mode=instruct'
  --set "data.train_jsonl=$data" --set "data.limit=$data_limit"
  --set 'data.sample_mode=random' --set 'data.seed=42'
  --set 'training.algorithm=grpo' --set "training.num_epochs=$epochs"
  --set "training.global_batch_size=$global_batch" --set 'training.num_steps_per_rollout=1'
  --set "training.max_seq_length=$max_seq" --set 'training.max_tokens_per_gpu=32768'
  --set 'training.learning_rate=1e-6' --set 'training.min_learning_rate=1e-7'
  --set 'training.lr_decay_style=cosine' --set 'training.lr_warmup_fraction=0.03'
  --set 'training.optimizer=adam' --set 'training.weight_decay=0.0'
  --set 'training.adam_beta1=0.9' --set 'training.adam_beta2=0.95'
  --set 'training.gradient_clip=1.0'
  --set 'training.policy_clip_low=0.2' --set 'training.policy_clip_high=0.2'
  --set 'training.entropy_coefficient=0.0' --set 'training.observe_training_entropy=true'
  --set 'training.rewards_normalization=true' --set 'training.grpo_std_normalization=true'
  --set 'training.precision=bf16' --set 'training.transformer_impl=transformer_engine'
  --set 'training.attention_backend=flash' --set 'training.recompute_granularity=full'
  --set 'training.recompute_method=uniform' --set 'training.recompute_num_layers=1'
  --set "rollout.batch_size=$questions_per_rollout" --set "rollout.samples_per_prompt=$samples_per_question"
  --set "rollout.max_response_length=$response_cap"
  --set 'rollout.temperature=1.0' --set 'rollout.top_p=0.95' --set 'rollout.top_k=-1'
  --set 'rollout.server_concurrency=64' --set 'rollout.max_running_requests=64'
  --set 'rollout.max_total_tokens=262144' --set 'rollout.mem_fraction_static=0.85'
  --set 'objective.kind=grpo_udrl' --set 'objective.kl.enabled=true'
  --set 'objective.kl.coefficient=0.001' --set 'objective.kl.type=k3'
  --set 'objective.udrl.source=epoch_frozen' --set "objective.udrl.cache_root=$cache_root"
  --set 'objective.udrl.cache_wait_seconds=172800'
  --set 'objective.udrl.examples=wrong_only'
  --set 'objective.udrl.prompt_layout=offline_assistant_prefill'
  --set "objective.udrl.wrong_tag='$wrong_tag'"
  --set 'objective.udrl.min_target_tokens=32'
  --set 'objective.udrl.drop_truncated=true'
  --set 'objective.udrl.drop_verification_errors=true'
  --set 'objective.udrl.mask_wrong_terminal_eos=true'
  --set 'objective.udrl.lambda_schedule.mode=constant'
  --set 'objective.udrl.lambda_schedule.start=1.0'
  --set 'objective.udrl.lambda_schedule.end=1.0'
  --set 'verification.workers=64' --set 'verification.tasks_per_child=256'
  --set 'verification.timeout_seconds=20'
  --set 'checkpoint.resume=auto' --set "checkpoint.save_interval=$rollouts_per_epoch"
  --set 'checkpoint.retain_resumable=2'
  --set 'logging.wandb=true' --set 'logging.wandb_mode=online'
  --set 'logging.wandb_project=ifm-miles' --set 'logging.dump_details=true'
  --set 'logging.custom_rollout_jsonl=true'
  --set 'logging.gpu_telemetry_interval_seconds=1'
)

# A one-rollout pilot uses the same ten-epoch optimizer/LR plan and saves a
# resumable checkpoint at iteration 0.  The full command then resumes it.
if [[ "${PILOT:-0}" == 1 ]]; then
  overrides+=(--set 'checkpoint.save_interval=1')
  overrides+=(--set "extra_miles_args=['--log-correct-samples','--debug-exit-after-rollout','1']")
fi

overrides+=(
  --set "runtime.host_python=$RUNTIME_PYTHON"
  --set "runtime.container_image=${CONTAINER_IMAGE:-$STORAGE_ROOT/containers/radixark-miles-cu12-9b8275d6.sqsh}"
  --set "runtime.container_image_sha256=${CONTAINER_IMAGE_SHA256:-51370fdcb969811b15e9f514f97073cdc06d4e76b8794d0e13537c7de541e10a}"
  --set "runtime.miles_root=${MILES_ROOT:-$PROJECT_ROOT/third_party/miles_runtime_udrl_kl}"
  --set "runtime.megatron_root=${ONLINE_MEGATRON_ROOT:-$PROJECT_ROOT/third_party/Megatron_runtime}"
  --set "runtime.sglang_root=${SGLANG_ROOT:-$PROJECT_ROOT/third_party/sglang_runtime}"
  --set "logging.wandb=${WANDB_ENABLED:-false}" --set "logging.wandb_mode=${WANDB_MODE:-offline}"
  --set "checkpoint.retain_resumable=${CHECKPOINT_KEEP_OPTIMIZERS:-2}"
)
cd "$project"
if [[ "$action" == run ]]; then
  : "${allocation:?run requires ALLOCATION_JSON from tools/record_allocation.py}"
  exec "$python" -m ifm_miles.joint_experiment --allocation "$allocation" \
    --config "$config" --dataset "$dataset_kind" --node-offset "$train_offset" "${overrides[@]}" "$@"
fi
exec "$python" -m ifm_miles.miles_runtime.cli "$action" "$config" "${overrides[@]}" "$@"
