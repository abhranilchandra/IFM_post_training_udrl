"""Shared metrics and integrity helpers for grouped math evaluations."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
from typing import Any


DEFAULT_PASS_K = (1, 2, 4, 8, 16)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Return the unbiased pass@k estimator used by Miles."""
    if n <= 0 or k <= 0 or k > n or c < 0 or c > n:
        raise ValueError(f"Invalid pass@k inputs n={n}, c={c}, k={k}")
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def summarize_numbers(values: Iterable[int | float]) -> dict[str, float | int | None]:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return {
            "count": 0,
            "min": None,
            "p10": None,
            "median": None,
            "mean": None,
            "p90": None,
            "max": None,
        }

    def percentile(fraction: float) -> float:
        if len(ordered) == 1:
            return ordered[0]
        position = fraction * (len(ordered) - 1)
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        weight = position - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    return {
        "count": len(ordered),
        "min": ordered[0],
        "p10": percentile(0.10),
        "median": percentile(0.50),
        "mean": statistics.fmean(ordered),
        "p90": percentile(0.90),
        "max": ordered[-1],
    }


def atomic_write_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def atomic_write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                count += 1
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return count


def read_jsonl_tolerant(path: str | Path) -> tuple[list[dict[str, Any]], int]:
    """Read complete JSON lines and report malformed/truncated lines."""
    rows: list[dict[str, Any]] = []
    malformed = 0
    source = Path(path)
    if not source.exists():
        return rows, malformed
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if not isinstance(value, dict):
                malformed += 1
                continue
            rows.append(value)
    return rows, malformed


def retain_complete_groups(
    rows: Iterable[dict[str, Any]],
    samples_per_prompt: int,
    *,
    allowed_dataset_indices: set[int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Keep exactly one complete sample group for each dataset index."""
    grouped: dict[int, dict[int, dict[str, Any]]] = {}
    duplicate_rows = 0
    invalid_rows = 0
    for row in rows:
        try:
            dataset_index = int(row["dataset_index"])
            sample_index = int(row["sample_index"])
        except (KeyError, TypeError, ValueError):
            invalid_rows += 1
            continue
        if allowed_dataset_indices is not None and dataset_index not in allowed_dataset_indices:
            invalid_rows += 1
            continue
        if not 0 <= sample_index < samples_per_prompt:
            invalid_rows += 1
            continue
        samples = grouped.setdefault(dataset_index, {})
        if sample_index in samples:
            duplicate_rows += 1
            continue
        samples[sample_index] = row

    complete: list[dict[str, Any]] = []
    incomplete_groups = 0
    for dataset_index, samples in grouped.items():
        if set(samples) != set(range(samples_per_prompt)):
            incomplete_groups += 1
            continue
        complete.extend(samples[index] for index in range(samples_per_prompt))
    complete.sort(key=lambda row: (int(row["dataset_index"]), int(row["sample_index"])))
    return complete, {
        "input_rows": sum(len(samples) for samples in grouped.values())
        + invalid_rows
        + duplicate_rows,
        "retained_rows": len(complete),
        "complete_groups": len(complete) // samples_per_prompt,
        "incomplete_groups_dropped": incomplete_groups,
        "duplicate_rows_dropped": duplicate_rows,
        "invalid_rows_dropped": invalid_rows,
    }


def finish_reason_type(row: dict[str, Any]) -> str:
    reason = row.get("finish_reason")
    if isinstance(reason, dict):
        return str(reason.get("type") or "unknown")
    return str(reason or "unknown")


def difficulty_bucket(correct: int, samples: int) -> str:
    if correct == 0:
        return "all_wrong"
    if correct == 1:
        return "one_correct"
    if correct <= samples // 4:
        return "hard"
    if correct < (3 * samples) // 4:
        return "medium"
    if correct < samples:
        return "easy"
    return "all_correct"


def build_problem_metrics(
    rows: list[dict[str, Any]],
    samples_per_prompt: int,
    pass_k_values: Iterable[int] = DEFAULT_PASS_K,
) -> dict[str, Any]:
    if len(rows) != samples_per_prompt:
        raise ValueError(f"Expected {samples_per_prompt} rows for one problem, found {len(rows)}")
    ordered = sorted(rows, key=lambda row: int(row["sample_index"]))
    sample_indices = [int(row["sample_index"]) for row in ordered]
    if sample_indices != list(range(samples_per_prompt)):
        raise ValueError(f"Invalid sample indices: {sample_indices}")
    dataset_indices = {int(row["dataset_index"]) for row in ordered}
    problem_ids = {str(row["problem_id"]) for row in ordered}
    if len(dataset_indices) != 1 or len(problem_ids) != 1:
        raise ValueError("A pass@k group spans multiple dataset rows")

    correct = sum(bool(row.get("correct")) for row in ordered)
    first = ordered[0]
    predicted = Counter(str(row.get("predicted_answer") or "<missing>") for row in ordered)
    finish_reasons = Counter(finish_reason_type(row) for row in ordered)
    metrics: dict[str, Any] = {
        "dataset_index": next(iter(dataset_indices)),
        "problem_id": next(iter(problem_ids)),
        "problem": first.get("problem"),
        "solution": first.get("solution")
        or first.get("human_solution")
        or first.get("gold_solution"),
        "answer": first.get("answer") or first.get("gold_answer"),
        "subject": first.get("subject") or first.get("type") or "unknown",
        "level": first.get("level") or "unknown",
        "samples": samples_per_prompt,
        "correct": correct,
        "incorrect": samples_per_prompt - correct,
        "sample_pass_rate": correct / samples_per_prompt,
        "state": "all_wrong"
        if correct == 0
        else "all_correct"
        if correct == samples_per_prompt
        else "mixed",
        "difficulty_bucket": difficulty_bucket(correct, samples_per_prompt),
        "parsing_failures": sum(
            bool((row.get("final_answer_check") or {}).get("parsing_failure")) for row in ordered
        ),
        "verifier_errors": sum(
            bool((row.get("final_answer_check") or {}).get("verification_error")) for row in ordered
        ),
        "empty_responses": sum(
            not str(row.get("generated_solution") or "").strip() for row in ordered
        ),
        "max_length_responses": finish_reasons.get("length", 0),
        "finish_reasons": dict(sorted(finish_reasons.items())),
        "response_tokens": summarize_numbers(
            int(row.get("generated_token_count") or 0) for row in ordered
        ),
        "predicted_answer_unique_count": len(predicted),
        "predicted_answer_frequencies": [
            {"answer": answer, "count": count}
            for answer, count in sorted(predicted.items(), key=lambda item: (-item[1], item[0]))
        ],
        "sampling_seeds": [int(row["sampling_seed"]) for row in ordered],
    }
    for k in pass_k_values:
        if k <= samples_per_prompt:
            metrics[f"pass@{k}"] = pass_at_k(samples_per_prompt, correct, k)
    return metrics


def summarize_problem_metrics(
    rows: list[dict[str, Any]], pass_k_values: Iterable[int] = DEFAULT_PASS_K
) -> dict[str, Any]:
    total_problems = len(rows)
    total_samples = sum(int(row["samples"]) for row in rows)
    total_correct = sum(int(row["correct"]) for row in rows)
    states = Counter(str(row["state"]) for row in rows)
    buckets = Counter(str(row["difficulty_bucket"]) for row in rows)
    histogram = Counter(int(row["correct"]) for row in rows)
    result: dict[str, Any] = {
        "problems": total_problems,
        "samples": total_samples,
        "correct_samples": total_correct,
        "incorrect_samples": total_samples - total_correct,
        "sample_accuracy": total_correct / total_samples if total_samples else 0.0,
        "states": dict(sorted(states.items())),
        "difficulty_buckets": dict(sorted(buckets.items())),
        "correct_count_histogram": {
            str(index): histogram.get(index, 0)
            for index in range(max((int(row["samples"]) for row in rows), default=-1) + 1)
        },
        "parsing_failures": sum(int(row["parsing_failures"]) for row in rows),
        "verifier_errors": sum(int(row["verifier_errors"]) for row in rows),
        "empty_responses": sum(int(row["empty_responses"]) for row in rows),
        "max_length_responses": sum(int(row["max_length_responses"]) for row in rows),
    }
    for k in pass_k_values:
        key = f"pass@{k}"
        values = [float(row[key]) for row in rows if key in row]
        result[key] = statistics.fmean(values) if values else None
        if len(values) > 1:
            standard_error = statistics.stdev(values) / math.sqrt(len(values))
            result[f"{key}_standard_error"] = standard_error
            result[f"{key}_95ci_normal"] = [
                max(0.0, result[key] - 1.96 * standard_error),
                min(1.0, result[key] + 1.96 * standard_error),
            ]
    return result
