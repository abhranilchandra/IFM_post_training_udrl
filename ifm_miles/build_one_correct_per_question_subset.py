"""Select one trainable correct rollout per unique math question."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any

from ifm_miles.build_offline_udrl_datasets import (
    AtomicJsonlWriter,
    DEFAULT_CORRECT_TAG,
    DEFAULT_WRONG_TAG,
)
from ifm_miles.eval_math_passk_sglang import sha256_file
from ifm_miles.math_passk import atomic_write_json
from ifm_miles.prepare_offline_udrl_sft import iter_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correct-jsonl", required=True)
    parser.add_argument("--wrong-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument(
        "--mixed-output-jsonl",
        help="Optional output containing the selected correct rows followed by all wrong rows",
    )
    parser.add_argument("--summary-json")
    parser.add_argument(
        "--selected-size",
        type=int,
        help="Total correct rows to select; defaults to one for every correct question",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Seed used only when randomly subsampling additional correct questions",
    )
    parser.add_argument("--expected-correct-sha256")
    parser.add_argument("--expected-wrong-sha256")
    parser.add_argument("--expected-correct-rows", type=int)
    parser.add_argument("--expected-wrong-rows", type=int)
    parser.add_argument("--expected-protocol-hash")
    parser.add_argument(
        "--expected-correct-protocol-hash",
        help="Correct-source protocol hash; overrides --expected-protocol-hash",
    )
    parser.add_argument(
        "--expected-wrong-protocol-hash",
        help="Wrong-reference protocol hash; overrides --expected-protocol-hash",
    )
    parser.add_argument("--correct-tag", default=DEFAULT_CORRECT_TAG)
    parser.add_argument("--wrong-tag", default=DEFAULT_WRONG_TAG)
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_row(
    row: dict[str, Any],
    *,
    line_number: int,
    path: Path,
    expected_outcome: str,
    expected_tag: str,
    expected_protocol_hash: str | None,
) -> str:
    prefix = f"{path}: row {line_number}"
    if row.get("outcome") != expected_outcome:
        raise ValueError(f"{prefix}: expected outcome={expected_outcome!r}")
    if row.get("outcome_tag") != expected_tag:
        raise ValueError(f"{prefix}: outcome tag does not match")
    if row.get("udrl_trainable_recommended") is not True:
        raise ValueError(f"{prefix}: row is not trainable")
    if row.get("udrl_recommended_exclusion_reasons") != []:
        raise ValueError(f"{prefix}: row has exclusion reasons")
    if row.get("mask_terminal_eos") is not (expected_outcome == "wrong"):
        raise ValueError(f"{prefix}: terminal-EOS policy is inconsistent")
    if expected_protocol_hash and row.get("protocol_hash") != expected_protocol_hash:
        raise ValueError(f"{prefix}: protocol hash does not match")
    problem_id = row.get("problem_id")
    if not isinstance(problem_id, str) or not problem_id:
        raise ValueError(f"{prefix}: problem_id must be a non-empty string")
    if not isinstance(row.get("problem"), str) or not row["problem"].strip():
        raise ValueError(f"{prefix}: problem must be non-empty")
    return problem_id


def check_expected(label: str, actual: int | str, expected: int | str | None) -> None:
    if expected is not None and actual != expected:
        raise ValueError(f"Expected {label}={expected}, found {actual}")


def build_subset(args: argparse.Namespace) -> dict[str, Any]:
    correct_path = Path(args.correct_jsonl)
    wrong_path = Path(args.wrong_jsonl)
    output_path = Path(args.output_jsonl)
    correct_sha256 = sha256_file(correct_path)
    wrong_sha256 = sha256_file(wrong_path)
    check_expected("correct SHA-256", correct_sha256, args.expected_correct_sha256)
    check_expected("wrong SHA-256", wrong_sha256, args.expected_wrong_sha256)
    common_protocol_hash = getattr(args, "expected_protocol_hash", None)
    correct_protocol_hash = (
        getattr(args, "expected_correct_protocol_hash", None) or common_protocol_hash
    )
    wrong_protocol_hash = (
        getattr(args, "expected_wrong_protocol_hash", None) or common_protocol_hash
    )

    wrong_ids: list[str] = []
    wrong_id_set: set[str] = set()
    wrong_records: list[dict[str, Any]] = []
    wrong_rows = 0
    canonical_questions: dict[str, tuple[int, str]] = {}
    for line_number, row in iter_jsonl(wrong_path):
        problem_id = validate_row(
            row,
            line_number=line_number,
            path=wrong_path,
            expected_outcome="wrong",
            expected_tag=args.wrong_tag,
            expected_protocol_hash=wrong_protocol_hash,
        )
        identity = (int(row["dataset_index"]), row["problem"])
        previous = canonical_questions.setdefault(problem_id, identity)
        if previous != identity:
            raise ValueError(f"{wrong_path}: inconsistent question for {problem_id}")
        if problem_id not in wrong_id_set:
            wrong_id_set.add(problem_id)
            wrong_ids.append(problem_id)
        wrong_records.append(row)
        wrong_rows += 1
    check_expected("wrong rows", wrong_rows, args.expected_wrong_rows)

    selected: dict[str, dict[str, Any]] = {}
    correct_ids: list[str] = []
    correct_rows = 0
    sample_counts: Counter[str] = Counter()
    source_keys: set[tuple[int, int]] = set()
    for line_number, row in iter_jsonl(correct_path):
        problem_id = validate_row(
            row,
            line_number=line_number,
            path=correct_path,
            expected_outcome="correct",
            expected_tag=args.correct_tag,
            expected_protocol_hash=correct_protocol_hash,
        )
        key = (int(row["dataset_index"]), int(row["sample_index"]))
        if key in source_keys:
            raise ValueError(f"{correct_path}: duplicate source key {key}")
        source_keys.add(key)
        identity = (int(row["dataset_index"]), row["problem"])
        previous = canonical_questions.setdefault(problem_id, identity)
        if previous != identity:
            raise ValueError(f"{correct_path}: inconsistent question for {problem_id}")
        if problem_id not in selected:
            selected[problem_id] = row
            correct_ids.append(problem_id)
        sample_counts[problem_id] += 1
        correct_rows += 1
    check_expected("correct rows", correct_rows, args.expected_correct_rows)

    overlap_ids = [problem_id for problem_id in wrong_ids if problem_id in selected]
    missing_wrong_ids = [problem_id for problem_id in wrong_ids if problem_id not in selected]
    additional_ids = [problem_id for problem_id in correct_ids if problem_id not in wrong_id_set]
    selected_size = args.selected_size if args.selected_size is not None else len(selected)
    if selected_size < len(overlap_ids):
        raise ValueError(
            f"selected-size={selected_size} cannot retain all {len(overlap_ids)} "
            "wrong-linked questions with correct targets"
        )
    additional_needed = selected_size - len(overlap_ids)
    if additional_needed > len(additional_ids):
        raise ValueError(
            f"selected-size={selected_size} exceeds the {len(selected)} available unique "
            "correct questions"
        )
    if additional_needed == len(additional_ids):
        selected_additional_ids = additional_ids
    else:
        selected_additional_ids = random.Random(args.random_seed).sample(
            additional_ids, additional_needed
        )
    ordered_ids = [*overlap_ids, *selected_additional_ids]
    if len(ordered_ids) != selected_size or len(set(ordered_ids)) != len(ordered_ids):
        raise AssertionError("Subset ordering lost or duplicated a selected correct question")

    writer = AtomicJsonlWriter(output_path)
    try:
        for problem_id in ordered_ids:
            writer.write(selected[problem_id])
        artifact = writer.publish()
    except BaseException:
        writer.abort()
        raise

    mixed_artifact = None
    if args.mixed_output_jsonl:
        mixed_writer = AtomicJsonlWriter(Path(args.mixed_output_jsonl))
        try:
            for problem_id in ordered_ids:
                mixed_writer.write(selected[problem_id])
            for row in wrong_records:
                mixed_writer.write(row)
            mixed_artifact = mixed_writer.publish()
        except BaseException:
            mixed_writer.abort()
            raise

    selected_rows = len(ordered_ids)
    summary = {
        "created_at_utc": utc_now(),
        "complete": True,
        "selection": (
            "retain every trainable wrong-linked question having a correct target, then "
            "sample without replacement from additional unique correct questions; use the "
            "first source-ordered correct rollout for every selected problem_id"
        ),
        "random_seed": args.random_seed,
        "correct_source": {
            "path": str(correct_path.resolve()),
            "sha256": correct_sha256,
            "rows": correct_rows,
            "unique_questions": len(selected),
        },
        "wrong_reference_source": {
            "path": str(wrong_path.resolve()),
            "sha256": wrong_sha256,
            "rows": wrong_rows,
            "unique_questions": len(wrong_ids),
        },
        "selected": {
            "rows": selected_rows,
            "unique_questions": selected_rows,
            "wrong-linked_questions_with_correct_target": len(overlap_ids),
            "additional_correct_questions": len(selected_additional_ids),
            "available_additional_correct_questions": len(additional_ids),
            "wrong_questions_without_trainable_correct_target": len(missing_wrong_ids),
            "wrong_question_coverage": len(overlap_ids) / len(wrong_ids) if wrong_ids else 1.0,
        },
        "wrong_questions_without_trainable_correct_target_ids": missing_wrong_ids,
        "correct_rollouts_per_selected_question": {
            "min": min(sample_counts.values()),
            "max": max(sample_counts.values()),
        },
        "protocol_hash": correct_protocol_hash,
        "protocol_hashes": {
            "correct_source": correct_protocol_hash,
            "wrong_reference_source": wrong_protocol_hash,
        },
        "source_tags": {"correct": args.correct_tag, "wrong": args.wrong_tag},
        "terminal_eos_policy": {"correct_masked": False, "wrong_masked": True},
        "artifact": artifact,
        "mixed_artifact": mixed_artifact,
    }
    summary_path = (
        Path(args.summary_json) if args.summary_json else output_path.with_suffix(".summary.json")
    )
    atomic_write_json(summary_path, summary)
    return summary


def main() -> None:
    print(json.dumps(build_subset(parse_args()), indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
