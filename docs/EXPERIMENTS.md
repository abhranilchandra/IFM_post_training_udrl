# Experiment families and source map

This repository preserves the experiment algorithms and separates reusable
code, launchers, configuration, data preparation, and evaluation. Plotting and
paper-writing tools are intentionally outside the repository.

| Family | Implementation | Replication choices |
| --- | --- | --- |
| GRPO | Miles native policy loss; `ifm_miles/miles_runtime/` integration | MATH7500 or OmniMath; global batch 256 or 1024; synchronous or configured asynchronous runtime |
| Online UDRL | `ifm_miles/miles_runtime/objectives.py` | Wrong-only, correct-only, correct+wrong; constant NLL weight; batches 256, 1024, 2048 |
| GRPO + annealed online UDRL | `ifm_miles/miles_runtime/objectives.py` | Linear auxiliary NLL schedule across the full run; exact schedule parameters remain configurable |
| Fixed offline UDRL | `ifm_miles/offline_udrl_experiment.py` | Wrong-only; selected correct-only; balanced mixed; full mixed with controlled wrong-pool reuse |
| Iterative offline UDRL | Same controller, `iterative_wrong`, `iterative_correct`, `iterative_mixed` | Regenerate and verify from each epoch checkpoint; preserve optimizer state; dynamic wrong/mixed source sizes |
| Joint GRPO + offline iterative UDRL | `ifm_miles/miles_runtime/epoch_frozen_udrl.py`, `joint_cache.py`, `objectives.py` | Epoch-frozen wrong-rollout cache; GRPO policy loss plus frozen-data NLL |
| Alternating GRPO / offline UDRL | Phase controller and the same GRPO/offline implementations | Both orderings; a fresh optimizer at each objective boundary, matching the historical phase experiments |
| UDRL → GRPO warm start | GRPO launcher with explicit initial/reference checkpoint roots | Reference policy choice is explicit; checkpoint views preserve Miles tracker semantics |
| Teacher-critique iterative UDRL | `teacher_critique_udrl/` | Extra critique in the masked assistant prefill; false-negative/unassessable rows excluded with durable reasons |
| Gold-solution SFT | Dedicated gold preparation plus Miles SFT training | Standard system/user prompt, human solution target, no outcome tag |

Older objective implementations and rollout adapters are also retained under
`ifm_miles/`: `mentor_udrl*`, `udrl_only`, `udrl_anchored`, `robust_udrl`, and
`rollouts/`. They are not silently substituted for the finalized runtime.
The base-model prompt helpers are retained for older base-model experiments.

## Shared evaluation

`ifm_miles/eval_math_passk_sglang.py` performs generation and grading;
`ifm_miles/miles_runtime/math_verifier.py` defines the reward-aligned verifier.
`ifm_miles/math_passk.py` computes pass@1/2/4/8/16 from per-question counts.
`ood_eval/` normalizes the six pinned OOD benchmarks and invokes the same
generation and grading code. Standard and 16k OOD protocols are distinct.

## Data and prompts

`ifm_miles/build_offline_udrl_datasets.py` selects verified complete trainable
responses. `build_one_correct_per_question_subset.py` constructs matched
correct-only and balanced mixed subsets. SFT preparation and the pretokenized
rollout adapter preserve target tokens and outcome-specific terminal-EOS masks.

Canonical chat instructions and UDRL layouts live in
`ifm_miles/miles_runtime/prompts.py`; legacy exact-text prompts live in
`ifm_miles/prompts.py`. Evaluation never includes the UDRL outcome prefill.

## Historical fidelity

Global batches count source trajectories in online joint runs. Auxiliary UDRL
rows add supervised token exposure even when optimizer-step counts match GRPO.
Epoch lengths, sampling caps, checkpoint cadence, data selection, KL reference,
and optimizer continuity must be matched explicitly when comparing variants.
The code records resolved configurations and per-epoch source sizes rather than
describing every experiment as an identical training budget.
