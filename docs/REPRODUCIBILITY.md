# Reproducibility and provenance

## What is locked

`provenance/SOURCE_INVENTORY.json` records the original copied source hashes.
Portability and controller edits intentionally change some of those files;
the original hashes remain an origin record, not a claim of byte identity after
cleanup. `ALGORITHM_AST_LOCK.json` locks fifty-one original loss, rollout, prompt,
grading, dataset-selection, and teacher-feedback modules. Their Python ASTs
remain identical through formatting. New orchestration and gold-SFT code have
separate tests.

`RUNTIME_LOCK.json` pins seven upstream source trees, their exact Git commits,
binary patch hashes, and extra source files. The reference runtime is
`miles_runtime_udrl_kl`; the older ABI is retained for legacy source auditing.
Online and offline paths historically use distinct pinned Megatron revisions,
so the bootstrap reconstructs both rather than pretending there was one.
All seven were rebuilt from the lock and patches during handoff verification.
The older mentor/anchored APIs use `miles_legacy` at commit `8934b52a`; the
other older checkout named `miles` has a different ABI and is not substituted.

`env/container-lock.json` pins the training OCI digest and records the historical
SquashFS hash. `MODEL_LOCK.json` pins base/teacher model revisions and the base
configuration/tokenizer hashes. The GPU image supplies CUDA, Transformer Engine,
SGLang dependencies, and its Python ABI. The pure-Python math verifier overlay
pins math-verify 0.9.0, latex2sympy2-extended 1.11.0 and ANTLR 4.9.3.
The grading environments share SymPy 1.14.0; the GPU image metadata was checked.
The optional teacher image's historical SquashFS checksum is also recorded.
Its old OCI digest was not recorded, so a tag-based reimport must be identified
by its resolved digest and actual file hash rather than claimed byte-identical.

`DATASET_LOCK.json` records exact hashes/counts for the four separately shared normalized
gold splits. MATH's original raw-download revisions were not recorded; those
archived bytes are the authoritative historical inputs. OmniMath's raw revision,
cleaning rules, and seeded split are preserved. OOD normalization has pinned
upstream revisions and writes source/processed hashes and license metadata.

## What a new run records

Online preflight freezes configuration and source snapshots, records runtime
checkout identities and model artifact identities, and renders the actual Miles
arguments. It rejects invalid topology and batch identities. Epoch followers
read the saved training configuration, not an assumed epoch size.

Offline preparation records source hashes, outcomes, selected rows, prompt/token
counts, target masks, and deterministic tail reuse. Each epoch records its
source size, optimizer-step count, cumulative checkpoint ID and LR horizon.
Iterative regeneration archives full source rollouts and selected datasets.
Teacher annotation records success/skip ledgers, prompt/model version, critique
budgets, source audits, and source fingerprints; only retained rows are batched.

Evaluation preserves raw prompts/responses, finish reasons, generated token
counts, extracted answers, grading methods/errors, per-question correctness,
and aggregate pass@k. Expected questions, samples, and shard completeness are
checked before a result is marked complete. Reusing an output directory with a
different model or protocol is rejected by the portable evaluator.
Reporting additionally supports a separate LLM final-answer fallback, now the
default. Its reports preserve math-only inputs, source hashes and cached judge
decisions under `llm_judge/`. Select `--grading-mode math_verify` to match the
historical grading protocol; do not mix grading modes in reported comparisons.

## Matching a reported experiment

Match all of the following, rather than only an algorithm name:

1. Gold split bytes and sample/selection seeds.
2. Starting model weights and frozen KL-reference weights.
3. Source trajectory group size, questions per rollout, global batch and updates
   per rollout; plus SFT target/token exposure.
4. Generation/evaluation temperature, top-p, top-k, prompt layout, and token caps.
5. Wrong/correct filtering, source tags, response-length exclusions and EOS masks.
6. Loss reduction and auxiliary NLL/KL coefficients/schedules.
7. Optimizer state continuity or explicit objective-boundary reset and LR horizon.
8. Checkpoint cadence, selection procedure, and evaluator/verifier version.

Recorded profiles distinguish original B256 GRPO, later B1024/B2048 variants,
and OmniMath's longer generation cap. Alternating runs have twenty phases,
not twenty epochs of one objective. The historical online-UDRL→GRPO starting
checkpoint was selected by MATH500 test accuracy; it is not an unbiased
checkpoint-selection comparison.

## Exact artifacts versus fresh stochastic regeneration

Source code/runtime revisions are reproducible from this repository. Gold-data
files are distributed separately; their hashes and construction recipes are
retained here. Exact historical sampled rollouts, teacher critiques, and trained
weights remain external artifacts; supply their archived manifests and hashes
when byte-for-byte reproduction is required. A seeded new generation can still
differ because of kernels, batching, scheduling, floating-point reduction order,
or sampling implementation. Never relabel fresh artifacts with old hashes.

Historical MATH initial pool counts were 92,667 correct / 1,952 wrong; the
unique correct pool had 6,478 questions, with 346 available overlaps and 6,132
additional questions before the final 1,952-correct selection. Those figures do
not impose fixed counts on a newly sampled source. The teacher OmniMath attempt
reused 236 previously committed v8 critiques before adopting v9's skip policy; a completely
fresh v9 annotation need not reproduce identical feedback or retention counts.

The shared automatic math grader is a reproducible local protocol, not a claim
of perfect mathematical adjudication or official contest grading. Symbolic/unit
equivalences can yield false negatives. Training audits may exclude flagged
rows, while held-out metrics retain the common grader and all generated samples.

## What was and was not executed during repository preparation

Verification includes runtime reconstruction, benchmark hashes, command/profile
assembly, shell/Python syntax, data/metric contracts, teacher skip/resume logic,
gold-SFT masks, and mocked Slurm evaluator/cache ordering. These checks do not
assert a new full GPU training run was completed from this folder. No new GPU
experiment is automatically started to prepare or test the repository.

The live experiment tree, environments, checkpoints, and allocations are
independent of this clean copy. Push only the repository's tracked source/data
files; generated artifacts, downloaded checkouts, credentials, and images are
excluded by `.gitignore`. Upstream license notices are retained under
`vendor/licenses/`; benchmark material retains its upstream attribution/terms.
