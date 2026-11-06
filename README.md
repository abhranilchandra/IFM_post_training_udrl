# GRPO and UDRL math experiments

Portable code for GRPO, outcome-conditioned online UDRL, annealed GRPO+UDRL,
fixed and iterative offline UDRL, joint GRPO+epoch-frozen offline UDRL,
alternating/warm-start experiments, teacher critiques, and ordinary gold SFT.
The experiment losses, prompts, generation, grading, and checkpoint patches are
preserved from the working project. Launch/control paths have been generalized.
There is no dependency on the original server or its job IDs.

The reference deployment is Linux, Slurm + Pyxis/Enroot, shared storage, and
8-GPU H200 nodes. GPU training/evaluation use a pinned Miles container;
Conda supplies the login-side controller. A native CUDA installation is not
silently treated as equivalent to that tested container.

## Repository layout

```text
ifm_miles/                 algorithms, rollout adapters, data preparation, grading
  miles_runtime/           validated online runner, objectives, prompts, cache logic
  rollouts/                pretokenized SFT and older online rollout adapters
teacher_critique_udrl/      teacher client, row audits, resumable critique workflow
ood_eval/                  pinned OOD normalization and dataset validation
data_tools/                original benchmark construction recipes
scripts/train/             one standalone bash entry point per training setup
scripts/data/              rollout generation, verification, subset construction
scripts/eval/              checkpoint, in-domain, and OOD evaluation launchers
scripts/setup/             runtime/container/model setup and checkpoint conversion
configs/experiments/       named JSON replication profiles, including batch variants
configs/miles_runtime/     typed Miles YAML configs and their inheritance
configs/model_args/        model-architecture argument arrays
data/benchmarks/           instructions for the separately shared gold splits
env/                      Conda controller environment and container/verifier locks
vendor/                    upstream patches, additions, and license notices
provenance/                runtime/model/data locks and original source inventory
tests/                     CPU contracts plus optional runtime/model integration tests
tools/                     bootstrap, profiles, allocation records, checkpoint views
```

Plotting, paper drafts, logs, generated rollout pools, and model/optimizer
checkpoints and datasets are excluded from Git. Obtain the four normalized gold
splits separately from the project maintainer and place them in
`data/benchmarks/` (or your configured `DATA_ROOT/benchmarks/`). Their exact
hashes and row counts are retained in `provenance/DATASET_LOCK.json`.
See [dataset placement instructions](data/benchmarks/README.md). Restore these
files before benchmark verification, repository auditing, or training.

## 1. Create the controller environment

```bash
cd /path/to/this/repository
export PROJECT_ROOT="$PWD"
export STORAGE_ROOT="$PROJECT_ROOT/artifacts"   # or your shared artifact volume
export DATA_ROOT="$PROJECT_ROOT/data"

conda env create -f env/control.yml
conda activate udrl-control
export RUNTIME_PYTHON="$(command -v python3)"
python -m pip install --no-deps -e .
bash scripts/setup/bootstrap.sh
python tools/verify_benchmarks.py
```

The environment pins the observed controller package versions, including
Python 3.11.15, Transformers 5.12.1, datasets 5.0.0, PyTorch 2.9.1, and
math-verify 0.9.0. CUDA/Transformer Engine/SGLang execution comes from the
container below. Installing an arbitrary recent Miles release is insufficient:
the local patches implement loss masks, compact source/UDRL batching, resume,
and logging behavior used by these experiments.

`bootstrap.sh` reconstructs Miles commit
`3a6634f85074d6908a34efb1393ea18aac9c1d1a`, the two required Megatron revisions,
and SGLang commit `cb05a44f35a7c9e27e46d74112cc841ca674ef43`, then applies the
locked patches. It installs a pure-Python verifier overlay. Exact revisions,
patch hashes, and upstream URLs are in `provenance/RUNTIME_LOCK.json`.
Use `python tools/bootstrap_runtime.py --legacy` to reconstruct the historical
trees as well. The older mentor/anchored UDRL adapters specifically require
`third_party/miles_legacy` at commit `8934b52ad65187e4a071e53742295765db97300a`;
their API differs from the finalized runtime. Seven checkouts are locked in total.

## 2. Import the pinned GPU image and model

```bash
bash scripts/setup/import_container.sh
export CONTAINER_IMAGE="$STORAGE_ROOT/containers/radixark-miles-cu12-9b8275d6.sqsh"
export CONTAINER_IMAGE_SHA256="$(sha256sum "$CONTAINER_IMAGE" | cut -d' ' -f1)"
bash scripts/setup/download_model.sh base
export BASE_MODEL="$STORAGE_ROOT/models/Qwen3-4B-Instruct-2507"
```

The training image is `radixark/miles` at immutable OCI digest
`sha256:9b8275d6c676c6cf0d21178601138fdc81a94a46c0fd10fcd7a422521f1544c6`.
Keep the actual SquashFS hash printed by your import: repacking the same OCI
content can change that file hash. The base model is pinned to revision
`cdbee75f17c01a7cc42f958dc650907174af0554`; see `provenance/MODEL_LOCK.json`.

Convert the HF weights once to a model-only Miles release checkpoint. This
uses one allocated GPU and the same container. Set `HELD_JOB_ID` to your live
allocation, or run from an `salloc` shell where `SLURM_JOB_ID` is already set.

```bash
export BASE_TORCH_DIST="$STORAGE_ROOT/checkpoints/qwen3_4b_instruct_2507_torch_dist"
HF_CHECKPOINT="$BASE_MODEL" OUTPUT_TORCH_DIST="$BASE_TORCH_DIST" \
  bash scripts/setup/convert_checkpoint.sh plan
HELD_JOB_ID=YOUR_JOB_ID HF_CHECKPOINT="$BASE_MODEL" \
  OUTPUT_TORCH_DIST="$BASE_TORCH_DIST" \
  bash scripts/setup/convert_checkpoint.sh run
```

`MODEL_ARGS_FILE` selects the architecture argument array; `NPROC_PER_NODE`,
`MASTER_PORT`, `CONVERT_NODE`, and all model/output paths are overridable.

## 3. Allocate and record nodes

Use your cluster's account, partition, QoS, and maximum wall time. For example,
six full nodes hold four online/offline training nodes and two evaluation nodes:

```bash
salloc --nodes=6 --ntasks-per-node=1 --gres=gpu:8 --cpus-per-task=128 --time=1-00:00:00 \
  --account=YOUR_ACCOUNT --partition=YOUR_PARTITION --qos=YOUR_QOS

python tools/record_allocation.py --job-id "$SLURM_JOB_ID" \
  --output "$STORAGE_ROOT/allocations/run.json"
export ALLOCATION_JSON="$STORAGE_ROOT/allocations/run.json"
```

The recorder queries the live host list rather than trusting an old allocation
file. Recreate the record under a new name after an allocation is resized or
requeued onto different hosts. Online `run` validates the job owner and layout.
Offline controllers also accept `IFM_HELD_ALLOCATION_JOB_ID` directly.

Node offsets refer to the live Slurm host ordering. Keep actor, generation,
evaluation, and teacher selections disjoint. Online four-node defaults use
one full actor node and three full rollout nodes. Offline SFT uses all of its
training GPUs for gradients; its separate evaluator generates the next source.
To scale, adjust the node/GPU role fields together and use a compatible global
batch. Do not infer training health from an allocation remaining RUNNING.

Use tmux for held-allocation controllers: they must remain alive after the
terminal disconnects. `submit` actions hand ownership to Slurm, so tmux is
optional for those actions. No training starts from the setup or `plan` commands.

## 4. Inspect and select a replication profile

```bash
python tools/print_profile.py --list
python tools/print_profile.py math_grpo_b1024
python tools/print_profile.py math_iterative_udrl_wrong
```

The tool prints a complete copyable command. Add `--execute` to execute it;
the default action is validation for online profiles and planning for offline
profiles. Explicit environment values override profile defaults. Use a new
`RUN_NAME`/`RUN_ROOT` for a new experiment; reuse them only for a resume.
Every training bash file directly invokes Python rather than another launcher.
Profiles are optional: all parameters can also be set on the bash command.

| Setup | Standalone entry point | Main profiles/variants |
| --- | --- | --- |
| GRPO | `scripts/train/run_grpo.sh` | MATH B=256/1024; OmniMath B=1024; compact 4-GPU historical profile |
| Online UDRL | `scripts/train/run_udrl_only.sh` | `UDRL_VARIANT=wrong_only`, `correct_only`, `correct_wrong`; B=256/1024/2048 |
| Annealed online UDRL + GRPO | `scripts/train/run_grpo_annealed_udrl.sh` | MATH B=256/1024; linear NLL weight 0.1 → 0 |
| Fixed offline UDRL | `run_offline_udrl_{wrong_only,correct_only,balanced_mixed,full_mixed}.sh` | Four source mixtures, fixed across epochs |
| Iterative offline UDRL | `run_offline_udrl_iterative_{wrong,correct,mixed}.sh` | Regenerate and verify after every epoch |
| Joint GRPO + frozen offline UDRL | `scripts/train/run_joint_grpo_offline_udrl.sh` | MATH/OmniMath; automatic epoch cache refresh and evaluations |
| Alternating GRPO / offline UDRL | `scripts/train/run_alternating_grpo_udrl.sh` | `PHASE_ORDER=grpo_first` or `udrl_first` |
| Teacher-critique iterative UDRL | `scripts/train/run_teacher_critique_udrl.sh` | MATH7500 and OmniMath, resumable per-row critique filtering |
| Ordinary gold SFT | `scripts/train/run_gold_sft.sh` | MATH/OmniMath gold solutions; no outcome tag |

Offline filenames in the table live under `scripts/train/` as well.
The source map is in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## 5. Run GRPO, online UDRL, or annealed GRPO+UDRL

For the 1,024-source-trajectory global batch, one optimizer update consumes
64 questions × 16 samples. Here all topology and sampling arguments are explicit:

```bash
export RUN_NAME=my_math_grpo_b1024
export RUN_ROOT="$STORAGE_ROOT/runs/$RUN_NAME"
NUM_NODES=4 GPUS_PER_NODE=8 ACTOR_NODES=1 ACTOR_GPUS_PER_NODE=8 \
ROLLOUT_NODES=3 ROLLOUT_GPUS_PER_NODE=8 ROLLOUT_GPUS=24 \
DATA_LIMIT=7500 NUM_EPOCHS=10 ROLLOUT_BATCH_SIZE=64 SAMPLES_PER_PROMPT=16 \
GLOBAL_BATCH_SIZE=1024 STEPS_PER_ROLLOUT=1 \
TEMPERATURE=1.0 TOP_P=0.95 MAX_RESPONSE_LENGTH=2048 MAX_SEQ_LENGTH=4096 \
LEARNING_RATE=1e-6 MIN_LEARNING_RATE=1e-7 KL_COEFFICIENT=0.001 \
bash scripts/train/run_grpo.sh run
```

Start the evaluator in another persistent terminal with the same `RUN_ROOT`:

```bash
EVAL_ALLOCATION_JSON="$ALLOCATION_JSON" EVAL_NODE_OFFSET=4 EVAL_NODES=2 \
EVAL_GPUS_PER_NODE=8 EVAL_SAMPLES=16 EVAL_TEMPERATURE=1.0 EVAL_TOP_P=0.95 \
EVAL_OOD=1 bash scripts/eval/run_online_checkpoint_evals.sh run
```

The evaluator follows frozen training manifests, exports committed checkpoints,
and scores train, held-out, and optionally all six standard/16k OOD sets.
`EVAL_EVERY_CHECKPOINTS=1` also evaluates saved half-epoch checkpoints.

Inspect the corresponding complete profile configurations; execute only the
selected run by adding `--action run --execute`:

```bash
# Use fresh run identities; unset earlier RUN_NAME/RUN_ROOT overrides first.
unset RUN_NAME RUN_ROOT
python tools/print_profile.py math_online_udrl_wrong_b1024
python tools/print_profile.py math_online_udrl_wrong_b2048
python tools/print_profile.py math_online_udrl_correct_b256
python tools/print_profile.py math_online_udrl_mixed_b256
python tools/print_profile.py math_grpo_annealed_udrl_b1024
```

Launch only the experiment(s) whose node slices are available. Each online
training run needs its own evaluator command using the matching run root.
For submitted training rather than a held allocation, use `submit` and set
`ACCOUNT`, `PARTITION`, `QOS`, and `TIME_LIMIT`; allocate evaluator nodes separately.

Online launchers accept any additional typed Miles integration override:

```bash
bash scripts/train/run_grpo.sh validate \
  --set training.policy_clip_low=0.2 --set training.policy_clip_high=0.2 \
  --set training.max_tokens_per_gpu=16384
```

W&B is optional. Local logs are always retained. To enable it, set
`WANDB_ENABLED=true WANDB_MODE=online` and configure the `logging.wandb_key_file`
path with your credential file; do not commit credentials.

## 6. Generate and select offline rollout datasets

Generate and grade the base-policy rollouts before fixed/iterative offline or
joint frozen-cache training. Generation and verification run inside the locked
GPU image; labels come from the gold-answer math verifier, not the teacher.

```bash
MODEL="$BASE_MODEL" DATASET="$DATA_ROOT/benchmarks/math7500_train.jsonl" \
DATASET_NAME=math7500_train EXPECTED_PROBLEMS=7500 \
HELD_JOB_ID=YOUR_JOB_ID NUM_NODES=4 GPUS_PER_NODE=8 \
SAMPLES_PER_PROMPT=16 TEMPERATURE=1.0 TOP_P=0.95 SEED=42 \
MAX_NEW_TOKENS=2048 MAX_MODEL_LEN=4096 \
DATASET_ROOT="$DATA_ROOT/offline/math" \
bash scripts/data/run_generate_verified_rollouts.sh run

DATASET_ROOT="$DATA_ROOT/offline/math" SELECTED_CORRECT_ROWS=1952 SELECTION_SEED=42 \
bash scripts/data/build_offline_udrl_subsets.sh
```

`GEN_NODELIST` can bind generation to specific available nodes. The raw shards,
per-response grades, source manifests, hashes, and selected datasets are retained.
`submit` instead allocates a generation job; `collect` rebuilds datasets from
already finished shards. By default, all eligible correct/wrong responses are
retained. The correct subset builder selects one correct response per question,
retains available overlap with wrong-question IDs, and fills the remainder with
seeded additional questions. It does not silently select just one wrong response
per question.

The archived MATH source contained 92,667 correct and 1,952 wrong trainable
responses. The final correct subset had 1,952 unique-question targets, including
346 available wrong-linked questions and 1,606 sampled additional questions.
Those counts/hashes describe the historical sampled artifacts, not a guaranteed
outcome of a new stochastic rollout generation. Actual source files determine
the rerun's counts and hashes. To use a different source, set `DATASET_ROOT`
and/or `SOURCE_JSONL`; `INITIAL_WRONG_DATA` also bootstraps iterative wrong-only runs.

For OmniMath, change the dataset/name/count to the separately supplied 4,000-question
training split, set `MAX_NEW_TOKENS=4096 MAX_MODEL_LEN=8192`, and use
`DATASET_ROOT="$DATA_ROOT/offline/omnimath"`. The source can use the existing
`This is ...` artifact tags; training consistently renders the finalized
`Here is ...` assistant prefills.

## 7. Run fixed or iterative offline UDRL

```bash
unset RUN_NAME RUN_ROOT
python tools/print_profile.py math_offline_udrl_wrong --action plan --execute
python tools/print_profile.py math_offline_udrl_wrong --action run --execute

# Alternatives; choose available disjoint nodes before starting another run.
python tools/print_profile.py math_offline_udrl_correct
python tools/print_profile.py math_offline_udrl_balanced_mixed
python tools/print_profile.py math_offline_udrl_full_mixed
python tools/print_profile.py math_iterative_udrl_wrong
python tools/print_profile.py math_iterative_udrl_correct
python tools/print_profile.py math_iterative_udrl_mixed
python tools/print_profile.py omnimath_iterative_udrl_wrong
```

Each offline controller trains, evaluates, and regenerates as required; no
separate in-domain evaluator process is needed. Separate evaluator allocations
are supported by `IFM_EVAL_HELD_ALLOCATION_JOB_ID` or `EVAL_ALLOCATION_JSON`
with `EVAL_NODE_OFFSET=0`.

Wrong-only iterative epochs use all newly verified trainable wrong targets.
Mixed iterative epochs balance the newly generated wrong pool with selected
correct targets. The historical correct-only iterative recipe selects 1,952
unique correct targets using the fixed initial wrong-question reference.
No 2,048-row cap is imposed. Only the smallest tail needed to complete the final
optimizer batch is reused. Optimizer and LR progress continue between epochs.
`EVAL_OOD=1` adds both OOD token-cap suites after each offline epoch.

## 8. Joint GRPO + offline iterative UDRL

This is a single combined objective with an epoch-frozen wrong-target cache,
not alternation and not online relabeling. It requires eight training nodes
(two actor + six rollout) and two evaluator nodes in the reference profile.
First prepare a base-rollout `MANIFEST.json` as above, then:

```bash
unset RUN_NAME RUN_ROOT
# Use a ten-node allocation here, not the six-node example above.
python tools/record_allocation.py --job-id YOUR_TEN_NODE_JOB \
  --output "$STORAGE_ROOT/allocations/joint.json"
export ALLOCATION_JSON="$STORAGE_ROOT/allocations/joint.json"
export BOOTSTRAP_MANIFEST="$DATA_ROOT/offline/math/MANIFEST.json"
export EVAL_ALLOCATION_JSON="$ALLOCATION_JSON"
export EVAL_NODE_OFFSET=8 EVAL_NODES=2
python tools/print_profile.py math_joint_grpo_offline_udrl_b1024 --action run --execute
# OmniMath: use its bootstrap manifest and omni_joint_grpo_offline_udrl_b1024.
```

The launcher publishes epoch 1's cache, starts training and the evaluator,
and publishes the next epoch's verified cache immediately after train-set
evaluation. Held-out and OOD evaluations follow. A missing cache is never
replaced by online UDRL. The parent controller records errors and stops its
paired processes if either fails; rerunning reuses committed artifacts.

## 9. Alternating and warm-start comparisons

The alternating profiles reproduce both 20-phase OmniMath orders:
`G1 U1 ... G10 U10` and `U1 G1 ... U10 G10`. Each phase is one epoch, with
a fresh optimizer at objective boundaries. Each UDRL phase consumes the most
recent GRPO checkpoint's train rollouts; the initial UDRL-first phase uses
base rollouts. The historical UDRL phase uses a ten-epoch LR horizon while
training one epoch; `UDRL_SCHEDULER_EPOCHS` makes that explicit.

```bash
python tools/print_profile.py omnimath_alternating_grpo_first
python tools/print_profile.py omnimath_alternating_udrl_first
# Add --action run --execute when the recorded training/eval nodes are ready.
```

For the MATH UDRL → GRPO warm starts, create a view of the exact starting
checkpoint and use the standard GRPO launcher. A bare `iter_...` path is not
equivalent to a checkpoint root with a tracker:

```bash
python tools/checkpoint_view.py --checkpoint /path/to/iter_0000139 \
  --output "$STORAGE_ROOT/warmstart/iterative_final"

INITIAL_LOAD="$STORAGE_ROOT/warmstart/iterative_final/empty_actor_load" \
REF_LOAD="$STORAGE_ROOT/warmstart/iterative_final/reference_view" \
RUN_NAME=grpo_from_iterative RUN_ROOT="$STORAGE_ROOT/runs/grpo_from_iterative" \
bash scripts/train/run_grpo.sh run
```

That initializes fresh GRPO optimization from the supplied UDRL weights and
uses the same weights as the frozen KL reference, matching the warm-start
comparison. Alternating experiments instead retain the original base KL
reference. Starting checkpoint selections are recorded in
`provenance/WARMSTART_EXPERIMENTS.json`; the historical online-UDRL start was
selected using test accuracy and must be reported with that selection caveat.

## 10. Teacher-critique iterative UDRL

The optional teacher is `deepseek-ai/DeepSeek-V4.1-Flash-1017`, pinned in the
model lock. Download it with `bash scripts/setup/download_model.sh teacher`.
Its weights require substantial shared storage. Import the vLLM v0.33.0 image
and set `TEACHER_CONTAINER_IMAGE` to your local SquashFS path.

```bash
bash scripts/setup/download_model.sh teacher
export TEACHER_CONTAINER_IMAGE="$STORAGE_ROOT/containers/vllm-openai-v0.33.0.sqsh"
enroot import -o "$TEACHER_CONTAINER_IMAGE" docker://vllm/vllm-openai:v0.33.0
sha256sum "$TEACHER_CONTAINER_IMAGE"
```

The teacher's historical image hash is in `env/container-lock.json`; its
historical OCI digest was not recorded. Record your resolved digest/file hash
when reimporting the version tag.

Use two dedicated teacher nodes, each with one TP4 replica; no teacher node
may overlap training/evaluation. In two persistent terminals:

```bash
TEACHER_JOB_ID=YOUR_JOB_ID TEACHER_NODE=TEACHER_HOST_A TEACHER_PORT=8000 \
bash scripts/train/run_teacher_critique_udrl.sh serve omni

TEACHER_JOB_ID=YOUR_JOB_ID TEACHER_NODE=TEACHER_HOST_B TEACHER_PORT=8001 \
bash scripts/train/run_teacher_critique_udrl.sh serve omni
```

Then start the student controller on eight training nodes and two evaluator
nodes, with the teachers on two additional nodes:

```bash
python tools/record_allocation.py --job-id YOUR_TWELVE_NODE_JOB \
  --output "$STORAGE_ROOT/allocations/teacher.json"
export ALLOCATION_JSON="$STORAGE_ROOT/allocations/teacher.json"
export IFM_HELD_ALLOCATION_JOB_ID=YOUR_TWELVE_NODE_JOB
TRAIN_NODES=8 EVAL_NODES=2 EVAL_NODE_OFFSET=8 \
TEACHER_URL=http://TEACHER_HOST_A:8000/v1,http://TEACHER_HOST_B:8001/v1 \
TEACHER_WORKERS=32 \
bash scripts/train/run_teacher_critique_udrl.sh run omni
# Use math7500 instead of omni for the MATH experiment.
```

The teacher gives an overall critique, not just the first error. Its output
limit equals the mean human-solution length: 412 Qwen tokens for OmniMath and
228 for MATH. Invalid/oversized results are retried with increasing reasoning
allowance. Suspected false negatives, disputed audits, and unassessable/failed
critiques are logged and skipped; retained rows alone enter training batches.
The same filtering repeats after every regeneration. Valid critiques and skips
are checkpointed per row, so a resume does not restart annotation from zero.
Student sampling and gold-answer evaluation retain the ordinary protocol.
`OVERLAP_FROM_EPOCH=3` regenerates the next train pool on training nodes and
lets a single queue report test/OOD results while subsequent epochs prepare
and train. The final completion marker waits for every report. Set it to zero
to use the original serial schedule; sampling and frozen-checkpoint ownership
remain the same in both schedules.
For two separate four-node training allocations, `IFM_SECOND_TRAIN_JOB_ID`
enables the tested split-allocation rank layout; use a separate evaluation
allocation and its explicit node offset in that case.

## 11. Ordinary gold-solution SFT

```bash
unset RUN_NAME RUN_ROOT
python tools/print_profile.py gold_sft_math --action plan --execute
python tools/print_profile.py gold_sft_math --action run --execute
# Alternative: gold_sft_omnimath.
```

The prompt contains only the canonical math system message and the question.
The target is the unmodified human `solution` plus a supervised EOS. There is
no correct/wrong prefill or teacher feedback. `GOLD_DATA`, `SOLUTION_KEY`,
`TRAIN_BATCH_SIZE`, epochs, learning rates, and node counts are configurable.
Overlong gold examples cause an explicit error by default; `GOLD_OVERFLOW=skip`
records exclusions without truncating targets. `EVAL_EVERY_EPOCH=0` disables
the optional post-epoch evaluations for a training-only SFT job.

## 12. Evaluate one checkpoint

```bash
MODEL_DIR=/path/to/hf_checkpoint DATASET="$DATA_ROOT/benchmarks/math500_test.jsonl" \
DATASET_NAME=math500_test EXPECTED_PROBLEMS=500 OUTPUT_DIR="$STORAGE_ROOT/evals/my_model/math500" \
HELD_JOB_ID=YOUR_EVAL_JOB EVAL_NODES=2 EVAL_NODE_OFFSET=0 EVAL_GPUS_PER_NODE=8 \
bash scripts/eval/run_dataset_eval.sh run

bash scripts/data/prepare_ood_benchmarks.sh
MODEL_DIR=/path/to/hf_checkpoint OUTPUT_DIR="$STORAGE_ROOT/evals/my_model/ood_16k" \
HELD_JOB_ID=YOUR_EVAL_JOB NODES=2 GPUS_PER_NODE=8 \
MAX_NEW_TOKENS=16384 MAX_MODEL_LEN=20480 MAX_RUNNING_REQUESTS=8 PROBLEM_CHUNK_SIZE=1 \
bash scripts/eval/run_ood_eval.sh run
```

Standard OOD uses 2,048 new / 4,096 total tokens; long OOD uses 16,384 new /
20,480 total. OmniMath train/test use 4,096 new / 8,192 total. Keep token caps
separate when reporting comparisons. The six OOD sets are AIME 2024/2025/2026,
HMMT February 2025/2026, and IMO AnswerBench. `DATASETS` selects all or a
comma-separated subset. Dataset source revisions and licenses are pinned by
`ood_eval/prepare_datasets.py`.

All evaluations use the canonical instruct prompt without outcome labels,
16 samples/question, temperature 1.0, top-p 0.95, and seed 42 by default.
Truncated outputs remain in the evaluation denominator and are graded from
their available text; truncation is not a reason to discard a test sample.
Training-dataset filtering is stricter and excludes truncated responses.
Pass@k is the per-question estimator
`1 - C(n-c,k)/C(n,k)`, averaged across questions. With n=16, pass@1 is mean
sample correctness and pass@16 is the fraction with at least one correct sample.
Raw outputs, finish reasons, judgments, truncation counts, and pass@1/2/4/8/16
are saved. Local math verification can differ from official benchmark grading.

### Evaluation grading mode

Reporting now defaults to **`math_verify_llm_judge`**. First the original
`math_verify` + exact/normalized matcher grades every completion. Only its
rejected answers go to a separate final-answer-equivalence judge. The judge
does not critique or repair the reasoning. Use `--grading-mode math_verify`
for the original evaluation protocol and direct comparison with historical scores.

All training and evaluation bash launchers accept these arguments (including
the offline controllers' automatic train/test evaluations):

```bash
# Append these flags to the desired launcher command above.
bash scripts/eval/run_dataset_eval.sh plan --grading-mode math_verify

# OpenAI: replace the placeholder, then use run with the usual dataset/model/job paths.
export OPENAI_API_KEY="YOUR_OPENAI_API_KEY"
bash scripts/eval/run_dataset_eval.sh plan \
  --grading-mode math_verify_llm_judge --judge-provider openai --judge-model YOUR_OPENAI_JUDGE_MODEL

# Open-weight alternative: start this on a separate judge host with compatible vLLM.
# This command downloads/serves the HF model only when you explicitly execute it.
vllm serve openai/gpt-oss-120b --host 0.0.0.0 --port 8000
bash scripts/eval/run_dataset_eval.sh plan \
  --grading-mode math_verify_llm_judge --judge-provider huggingface \
  --judge-model openai/gpt-oss-120b --judge-base-url http://YOUR_JUDGE_HOST:8000/v1
```

For a completed math-only evaluation, judge its existing outputs without
regeneration or student GPUs:

```bash
bash scripts/eval/run_llm_judge.sh --input-dir /path/to/completed/evaluation \
  --grading-mode math_verify_llm_judge --judge-provider openai --judge-model YOUR_OPENAI_JUDGE_MODEL
```

The original `summary.json` and `shards/` stay math-only. The default combined
report is `llm_judge/summary.json`; it includes both metric sets, upgrade/error
counts, judge configuration, and links to per-response decisions. Offline
`RESULTS.json` points to and uses the selected report. Rejected/truncated
completions stay in the denominator. Training rewards, source selection, and
joint frozen caches continue reading the original math-only labels.
Independent online evaluator processes need their own matching grading flags.

No key or judge service is bundled. Keys are read from environment variables
and never written to report configurations. Judge failures stop evaluation by
default; successful decisions are durable and reused on resume. See
[grading details and all flags](docs/EVALUATION_GRADING.md) and [.env.example](.env.example).

## Parameters, results, and verification

See [docs/ARGUMENTS.md](docs/ARGUMENTS.md) for argument meanings and scaling,
and [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for manifests and limits.
The scripts expose experiment arguments; online YAML fields can additionally
be overridden with `--set key=value`. Offline settings use environment variables.

Training roots contain `checkpoints/`, `logs/`, resolved configs, and exports.
Offline roots additionally contain `STATUS.tsv`, `epoch_plans/`,
`training_metrics/epoch_XX.json`, `training_inputs/`, and regenerated `datasets/`.
Teacher roots contain `teacher_feedback/` success/skip ledgers and source audits.
Evaluation roots contain `summary.json`, per-question metrics, and raw shards.
Completion flags validate expected sample/shard counts, not just process exit.

Run the CPU contracts in the controller environment, then the optional native
runtime/model integration checks in the pinned container. GPU training is never
started by the test or repository-audit commands. Some integration tests require
locally downloaded tokenizers or archived rollout artifacts and otherwise skip.

```bash
python tools/verify_benchmarks.py
python tools/audit_repository.py
python -m pytest -q
# Optional: objective contracts with the reconstructed finalized Miles ABI.
python -m pytest -q --runtime-tests=finalized tests/test_miles_runtime_udrl.py
# Optional: older objective contracts, in a separate interpreter process.
python tools/bootstrap_runtime.py --legacy
python -m pytest -q --runtime-tests=legacy tests/test_grpo_udrl.py \
  tests/test_mentor_udrl_weight_schedule.py tests/test_robust_udrl.py tests/test_udrl_only.py
```

The tokenizer integration tests accept `UDRL_TEST_MODEL` for the local Qwen4B
checkpoint and `UDRL_TEST_BASE_TOKENIZER` for Qwen3-1.7B-Base; they skip when
these optional inputs are absent. `--artifact-tests` includes the historical
config/preflight matrix, which requires full model weights, initial checkpoint
roots, and the GPU image installed at their configured paths. It is separate
from portable CPU contracts. These checks never start a training experiment.

To publish, initialize Git in this folder, inspect `git status --short` after
`git add .`, then commit and add your GitHub remote. The runtime downloads and
experiment artifacts and all benchmark data are ignored. Review
the source/data attribution before selecting a repository license. No remote
push or repository creation is performed by the launchers.

Stochastic generation, teacher judgments, hardware kernels, and reduction order
can prevent bitwise-identical trajectories despite matched configurations.
The separately supplied, checksum-locked gold files are the historical inputs; exact historical
sampled-rollout/teacher-text replication requires those archived artifacts.
Never silently substitute a different sampled dataset and retain its old hash.
