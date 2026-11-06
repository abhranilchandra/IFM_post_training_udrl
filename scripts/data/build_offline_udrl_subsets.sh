#!/usr/bin/env bash
# Rebuild the 6,478-row unique-correct and final 1,952-row correct/mixed subsets.
# Usage: ./build_offline_udrl_subsets.sh
set -euo pipefail

# Portable controller environment; all experiment values below remain overrideable.
export PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
export STORAGE_ROOT="${STORAGE_ROOT:-$PROJECT_ROOT/artifacts}"
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
export RUNTIME_PYTHON="${RUNTIME_PYTHON:-$(command -v python3)}"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"


PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
STORAGE_ROOT="${STORAGE_ROOT:-$PROJECT_ROOT/artifacts}"
PYTHON="${RUNTIME_PYTHON:-python3}"
DATASET_ROOT="${DATASET_ROOT:-$DATA_ROOT/offline/math}"
PROTOCOL_HASH="${PROTOCOL_HASH:-338fe2b2eb00ee36836c49d523cb407cf6323b2ac5a8a74a9a758a6666bd717b}"
SOURCE_CORRECT_TAG="${SOURCE_CORRECT_TAG:-This is a correct way to solve it. The solution has correct steps:}"
SOURCE_WRONG_TAG="${SOURCE_WRONG_TAG:-This is an incorrect way to solve it. The solution may have one or more incorrect steps:}"
SELECTION_SEED="${SELECTION_SEED:-42}"
SELECTED_CORRECT_ROWS="${SELECTED_CORRECT_ROWS:-1952}"

FULL_CORRECT="$DATASET_ROOT/offline_udrl_correct_trainable.jsonl"
WRONG="$DATASET_ROOT/offline_udrl_wrong_trainable.jsonl"
UNIQUE_CORRECT="$DATASET_ROOT/offline_udrl_correct_one_per_question_trainable.jsonl"
UNIQUE_MIXED="$DATASET_ROOT/offline_udrl_correct_one_per_question_and_wrong_trainable.jsonl"
FINAL_CORRECT="$DATASET_ROOT/offline_udrl_correct_1952_one_per_question_trainable.jsonl"
FINAL_MIXED="$DATASET_ROOT/offline_udrl_correct_1952_and_wrong_1952_trainable.jsonl"

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# First retain one source-ordered correct rollout for every trainable-correct question.
"$PYTHON" -m ifm_miles.build_one_correct_per_question_subset \
  --correct-jsonl "$FULL_CORRECT" \
  --wrong-jsonl "$WRONG" \
  --output-jsonl "$UNIQUE_CORRECT" \
  --mixed-output-jsonl "$UNIQUE_MIXED" \
  --summary-json "$DATASET_ROOT/OFFLINE_UDRL_CORRECT_ONE_PER_QUESTION_SUMMARY.json" \
  --correct-tag "$SOURCE_CORRECT_TAG" \
  --wrong-tag "$SOURCE_WRONG_TAG"

# Then retain all 346 available wrong-linked correct targets and sample the
# remaining 1,606 from the 6,132 additional unique correct questions (seed 42).
"$PYTHON" -m ifm_miles.build_one_correct_per_question_subset \
  --correct-jsonl "$UNIQUE_CORRECT" \
  --wrong-jsonl "$WRONG" \
  --output-jsonl "$FINAL_CORRECT" \
  --mixed-output-jsonl "$FINAL_MIXED" \
  --summary-json "$DATASET_ROOT/OFFLINE_UDRL_CORRECT_1952_SUBSET_SUMMARY.json" \
  --selected-size "$SELECTED_CORRECT_ROWS" \
  --random-seed "$SELECTION_SEED" \
  --correct-tag "$SOURCE_CORRECT_TAG" \
  --wrong-tag "$SOURCE_WRONG_TAG"
