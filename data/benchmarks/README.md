# Exact normalized benchmark splits

The four JSONL files below are shared separately, not committed to Git.
Obtain them from the project maintainer and copy them into this directory,
or into `$DATA_ROOT/benchmarks/` for training. To run the repository's local
benchmark verification and audit commands, place them in this directory.
Then run `python tools/verify_benchmarks.py` from the repository root.
The scripts do not download these historical normalized files automatically.

These files preserve the exact training/evaluation questions,
solutions, row order, IDs, and formatting used by the experiments. Checksums and
counts are recorded in `provenance/DATASET_LOCK.json`; verify them before a
replication. They total approximately 16 MB, so reproducing gold-data formatting
does not depend on an unrecorded upstream default revision.

| File | Role | Rows |
| --- | --- | ---: |
| `math7500_train.jsonl` | MATH training; source for gold SFT | 7,500 |
| `math500_test.jsonl` | In-domain held-out MATH evaluation | 500 |
| `omnimath_train_4000.jsonl` | OmniMath training; source for gold SFT | 4,000 |
| `omnimath_test_396.jsonl` | Disjoint held-out OmniMath evaluation | 396 |

The MATH training merge originated from `HuggingFaceTB/MATH`, with category
order preserved by `data_tools/prepare_math7500.py`. Its original download
revision and the MATH500 file's original download revision were not recorded;
the separately shared normalized bytes and checksums are therefore the authoritative
historical artifacts. No upstream revision is inferred for those two files.

OmniMath originated from `KbsdJames/Omni-MATH`, revision
`40ba231d8f16e29ecd40e6407e2c8640145a8f62`, split `test`. The source had 4,428
rows. Missing answers and duplicate/conflicting questions were filtered to
4,396 clean questions, then stratified with seed 20260902 into 4,000 training
and 396 held-out questions. The unchanged split algorithm is included in
`data_tools/prepare_omnimath.py`.

These are third-party benchmark problems and solutions, not newly authored
project code; upstream benchmark/contest terms and attribution still apply.
Generated policy rollouts, model weights, optimizer states, and evaluation
outputs are not bundled. Their generation/selection code is included.
