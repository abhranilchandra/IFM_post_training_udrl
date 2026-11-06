# Arguments and their algorithmic meaning

Training scripts expose environment variables. Online scripts also accept
`--set dotted.yaml.key=value` after the action. Values in a JSON replication
profile are launch defaults; explicitly exported environment variables win.
For a new experiment, change the run identity as well as the intended knobs.

## Paths and execution

| Variable | Meaning |
| --- | --- |
| `PROJECT_ROOT` | This repository; inferred from the standalone script location |
| `STORAGE_ROOT` | Shared models, checkpoints, containers, run outputs, and locks |
| `DATA_ROOT` | Gold and generated dataset root; defaults to repository `data/` |
| `RUNTIME_PYTHON` | Activated Conda controller interpreter; not the GPU container interpreter |
| `CONTAINER_IMAGE` | Imported locked Miles SquashFS image |
| `CONTAINER_IMAGE_SHA256` | Actual image-file hash checked by online preflight |
| `BASE_MODEL` / `HF_CHECKPOINT` | Original HF model/tokenizer directory; online scripts use `HF_CHECKPOINT` |
| `BASE_TORCH_DIST` / `INITIAL_LOAD` | Initial model checkpoint; new-run initialization versus resume is explicit |
| `REF_LOAD` | Frozen KL reference; usually base, but the historical UDRL→GRPO comparison uses the warm-start checkpoint |
| `MODEL_ARGS_FILE` | Architecture arguments, such as layers, hidden size, attention groups and RoPE |
| `MILES_ROOT` | Final patched runtime checkout, not the unpatched upstream release |
| `ONLINE_MEGATRON_ROOT` | Online runtime's pinned Megatron checkout |
| `MEGATRON_ROOT` | Offline/conversion Megatron checkout |
| `RUN_NAME`, `RUN_ROOT` | Unique experiment identity/output directory; same identity on a resume |
| `ACCOUNT`, `PARTITION`, `QOS`, `TIME_LIMIT` | Your Slurm policy; no original account/job IDs are required |

Paths must exist at identical locations on all selected compute nodes. The
container binds repository, artifact, and data roots. Models stored elsewhere
need an additional `runtime.container_mounts` entry. `VERIFIER_PYTHON` in the
offline controller is a **container** interpreter; its portable default is
`/usr/bin/python3`, with the pinned pure-Python verifier overlay.

## Resource layout

| Variable | Meaning |
| --- | --- |
| `NUM_NODES`, `GPUS_PER_NODE` | Total online training/generation allocation |
| `ACTOR_NODES`, `ACTOR_GPUS_PER_NODE` | Policy-gradient/NLL update fleet |
| `ROLLOUT_NODES`, `ROLLOUT_GPUS_PER_NODE`, `ROLLOUT_GPUS` | Separate SGLang generation fleet |
| `TRAIN_NODES`, `TRAIN_NODE_OFFSET` | Offline SFT node count and selected slice |
| `EVAL_NODES`, `EVAL_GPUS_PER_NODE`, `EVAL_NODE_OFFSET` | Independent checkpoint evaluator slice |
| `ALLOCATION_JSON` | Fresh live allocation record for the online held-node runner |
| `IFM_HELD_ALLOCATION_JOB_ID` | Direct held-allocation job ID for offline workflows |
| `EVAL_ALLOCATION_JSON`, `IFM_EVAL_HELD_ALLOCATION_JOB_ID` | Optional separate evaluation allocation |
| `HELD_JOB_ID`, `HELD_NODELIST` | Explicit held job/hosts for standalone evaluations |
| `CPUS_PER_NODE`, `CPUS_PER_GPU` | CPU capacity; verifier workers also consume CPU |

Online defaults use full disjoint actor and rollout nodes. Offline SFT needs no
online generation fleet: all training GPUs update the model, while post-epoch
rollouts run on evaluator nodes. Increase node count and adjust all role counts
and offsets together. Data-parallel global batches must be compatible with the
training world size. Hardware preflight targets H200/SM90; changing hardware
also requires checking memory limits, kernels, and parallelism settings.

## Online rollout and optimizer batches

Let R be `ROLLOUT_BATCH_SIZE` questions, G be `SAMPLES_PER_PROMPT`, B be
`GLOBAL_BATCH_SIZE` source trajectories, and S be `STEPS_PER_ROLLOUT`.
The runner enforces `R * G == B * S`.

| Profile | R | G | B | S | Rollout cycles/epoch | Optimizer updates/epoch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MATH B256 | 64 | 16 | 256 | 4 | 118 | 472 |
| MATH B1024 | 64 | 16 | 1024 | 1 | 118 | 118 |
| MATH B2048 | 128 | 16 | 2048 | 1 | 59 | 59 |
| OmniMath B1024 | 64 | 16 | 1024 | 1 | 63 | 63 |

`STEPS_PER_ROLLOUT` splits a collected source batch across optimizer updates;
it does not change the reward-comparison group. Each question's G rewards
produce its own GRPO advantages. Source-group metadata keeps auxiliary UDRL
siblings out of group reward means/standard deviations and policy denominators.
With S>1, the behavior-policy correction setting also matters as weights change
across updates on the same collected batch.

The implementation uses the sample standard deviation (G−1 denominator), with
epsilon 1e-6. `training.rewards_normalization` and
`training.grpo_std_normalization` control centering and division. Changing B or
S changes optimizer update frequency; matching epochs alone does not match
gradient counts, token exposure, or compute.

## Optimization and objectives

| Variable / typed field | Meaning and reference value |
| --- | --- |
| `NUM_EPOCHS` / `TOTAL_EPOCHS` | Online/offline epoch horizon, normally 10 |
| `START_EPOCH`, `END_EPOCH` | Offline requested range within the horizon; used on resume and one-epoch phases |
| `LEARNING_RATE`, `MIN_LEARNING_RATE` | 1e-6 → 1e-7 cosine schedule |
| `LR_WARMUP_FRACTION` | Online warmup fraction 0.03 |
| `LR_WARMUP_ITERS` | Optional explicit offline warmup override |
| `training.optimizer` | Adam; reference β1=0.9, β2=0.95, weight decay 0 |
| `training.gradient_clip` | Global gradient norm clip, 1.0 |
| `training.policy_clip_low/high` | GRPO clipped-ratio bounds, 0.2/0.2 |
| `training.entropy_coefficient` | 0; entropy can still be logged |
| `KL_COEFFICIENT` | 0.001, k3 reference-policy KL |
| `UDRL_VARIANT` | `wrong_only`, `correct_only`, `correct_wrong` source selection |
| `UDRL_NLL_COEFFICIENT` | Constant 1.0 for pure online UDRL |
| `UDRL_LAMBDA_START`, `UDRL_LAMBDA_END` | Annealed auxiliary NLL weight, 0.1 → 0 |
| `ANNEAL_ROLLOUTS` | Last source rollout index for the linear schedule, 1179 in the MATH R64 ten-epoch recipe |
| `objective.udrl.source` | `online` relabeling or `epoch_frozen` offline cache |
| `objective.udrl.prompt_layout` | Final recipes use `offline_assistant_prefill`; legacy user-relabel layout is retained as an explicit alternative |
| `objective.udrl.min_target_tokens` | 32; short/degenerate targets are excluded |
| `objective.udrl.drop_truncated` | True for training targets |
| `objective.udrl.drop_verification_errors` | True; unavailable grading is not positive SFT supervision |
| `objective.udrl.mask_wrong_terminal_eos` | True; wrong targets do not teach EOS under the wrong prefill |

Pure online UDRL has zero GRPO policy loss but retains the configured source and
auxiliary KL regularization. Annealing the auxiliary NLL to zero does **not**
anneal away its separately weighted KL term. Frozen-cache joint runs use
constant auxiliary NLL weight 1.0 in the recorded profile.

Online loss reduction follows `training.calculate_per_token_loss` (the recorded
online default is false). Offline SFT explicitly enables per-token loss.
Prompt tokens are masked; copied target tokens supply supervision. Adding UDRL
siblings preserves the source rollout/update schedule but adds supervised token
exposure. Thus GRPO and GRPO+UDRL are not automatically equal-data experiments.
The implementation and logs retain separate loss components and row roles.

Offline fixed-data runs keep optimizer state across epochs. Iterative runs also
keep it, but project the remaining cosine horizon from the current regenerated
epoch size; warmup is established from epoch 1. Alternating phases intentionally
start fresh optimization. `UDRL_SCHEDULER_EPOCHS=10` preserves the historical
one-UDRL-epoch phase's ten-epoch projected LR horizon.

## Token and sampling limits

| Variable | Meaning |
| --- | --- |
| `TEMPERATURE`, `TOP_P`, `TOP_K` | Student sampling: 1.0, 0.95, -1 |
| `MAX_RESPONSE_LENGTH` | Online maximum generated tokens: 2048 MATH / 4096 OmniMath |
| `MAX_SEQ_LENGTH` | Total training sequence context: 4096 / 8192 |
| `ROLLOUT_MAX_PROMPT_LEN` | Offline prepared-prompt ceiling, 2048 / 4096 |
| `MAX_TOKENS_PER_GPU` | Dynamic microbatch token capacity, 32768 |
| `EVAL_MAX_NEW_TOKENS`, `EVAL_MAX_MODEL_LEN` | Offline in-domain generation/total-context limits |
| `MAX_NEW_TOKENS`, `MAX_MODEL_LEN` | Standalone evaluation limits; separate flags from training |
| `MAX_RUNNING_REQUESTS`, `MAX_TOTAL_TOKENS`, `MEM_FRACTION_STATIC` | SGLang scheduling/memory controls |
| `PROBLEM_CHUNK_SIZE` | Resumable evaluation question-group chunk size |
| `EVAL_MAX_ATTEMPTS` | Resume failed evaluation shard groups, at most 3 attempts |

Long OOD evaluation uses 16384/20480 tokens, 8 concurrent requests and one
question/chunk. Changing a cap changes the measured experiment, even if the
human gold solutions are much shorter. Never mix 2k and 16k scores in one
comparison without labeling the difference.

## Offline datasets and scheduling

| Variable | Meaning |
| --- | --- |
| `DATASET_ROOT`, `SOURCE_JSONL` | Generated dataset location or explicit selected source |
| `INITIAL_WRONG_DATA` | Alternate iterative wrong-only bootstrap |
| `INITIAL_WRONG_SHA256`, `INITIAL_WRONG_PROTOCOL_HASH` | Optional strict supplied-source checks |
| `TRAIN_BATCH_SIZE` | Offline target sequences per optimizer update |
| `WRONG_PER_BATCH` | Controlled wrong slots in a mixed batch; 16/32 balanced or 6/256 full mixed |
| `CORRECT_SUBSET_ROWS` | Historical iterative correct-only selection size, 1952 |
| `SELECTED_CORRECT_ROWS` | Initial unique correct subset-builder target size, 1952 |
| `SELECTION_SEED`, `ROLLOUT_SEED` | Subset selection / training order seeds, 42 |
| `SOURCE_CORRECT_TAG`, `SOURCE_WRONG_TAG` | Expected labels in source artifacts; distinct from the rendered training prefill |
| `CORRECT_TAG`, `WRONG_TAG` | Final assistant-prefill strings |
| `GOLD_DATA`, `SOLUTION_KEY` | Ordinary SFT source and human-target field |
| `GOLD_OVERFLOW` | `error` or explicitly logged `skip`; never silent target truncation |
| `OVERLAP_FROM_EPOCH` | Teacher workflow: 3 starts overlapping later training with serialized reporting; 0 restores serial execution |
| `TEACHER_WORKERS` | Concurrent critique requests across configured endpoints, 1–64; reference 32 |
| `TEACHER_URL` | Comma-separated OpenAI-compatible endpoints for the pinned teacher replicas |
| `TEACHER_JOB_ID`, `TEACHER_NODE`, `TEACHER_PORT` | Held allocation, dedicated node and port for one teacher service |

Reference fixed-data updates/epoch are 61 for each 1952-target pure pool at
B32, 122 for the 3904-row balanced mixture at B32, and 371 for full mixed at
B256 with 250 correct + 6 wrong slots. Initial iterative wrong-only has eight
updates at B256; subsequent sizes follow newly generated data. Teacher filtering
can change these counts further. Every epoch plan records source rows, minimal
cycle-fill reuse, optimizer steps, and cumulative target iteration.

## Checkpoints and logging

| Variable | Meaning |
| --- | --- |
| `CHECKPOINT_SAVE_INTERVAL` | Online saved rollout-cycle interval; exact half-epoch when divisible, otherwise epoch-end |
| `CHECKPOINT_KEEP_OPTIMIZERS` | Online resumable optimizer-state retention, default 2 |
| `EVAL_EVERY_CHECKPOINTS` | Evaluate every save rather than only epoch ends |
| `EVAL_OOD` | Include standard and 16k OOD suites |
| `--grading-mode` / `EVAL_GRADING_MODE` | Reporting: `math_verify_llm_judge` by default; `math_verify` restores historical grading |
| `--judge-provider`, `--judge-model`, `--judge-base-url` | OpenAI API or a separately served Hugging Face model; see [grading options](EVALUATION_GRADING.md) |
| `CHECKPOINT_WAIT_SECONDS` | Maximum follower wait for an expected checkpoint |
| `WANDB_ENABLED`, `WANDB_MODE` | Optional external tracking; local logs remain available |

Checkpoint iteration counts source rollout cycles in online runs, not individual
gradient updates when S>1. Offline one-rollout/one-update SFT uses a different
counting relationship. Prefer the saved configuration and epoch plan over
inferring epochs from a checkpoint directory name.
