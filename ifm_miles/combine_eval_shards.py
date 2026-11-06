"""Combine sharded Transformer eval outputs."""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Any

from ifm_miles.miles_runtime.math_verifier import (
    TRAINING_REWARD_VERIFICATION_METHOD,
    final_answer_check_is_correct,
    verify_final_answer,
)


def read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize_numbers(values: list[int | float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "p10": None,
            "median": None,
            "mean": None,
            "p90": None,
            "max": None,
        }
    sorted_values = sorted(values)

    def percentile(frac: float) -> float:
        if len(sorted_values) == 1:
            return float(sorted_values[0])
        pos = frac * (len(sorted_values) - 1)
        lower = int(pos)
        upper = min(lower + 1, len(sorted_values) - 1)
        weight = pos - lower
        return float(sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight)

    return {
        "count": len(sorted_values),
        "min": sorted_values[0],
        "p10": percentile(0.10),
        "median": percentile(0.50),
        "mean": float(sum(sorted_values) / len(sorted_values)),
        "p90": percentile(0.90),
        "max": sorted_values[-1],
    }


def score_generated_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rescore saved generations with the exact on-policy reward verifier."""
    os.environ.setdefault("IFM_MATH_VERIFY_INTERNAL_TIMEOUTS", "1")
    scored: list[dict[str, Any]] = []
    for row in rows:
        check = verify_final_answer(
            {
                **row,
                "student_solution": row.get("generated_solution", ""),
            }
        )
        out = dict(row)
        out["predicted_answer"] = str(check.get("student_final_answer") or "")
        out["gold_answer"] = str(check.get("gold_answer") or "")
        out["correct"] = final_answer_check_is_correct(check)
        out["final_answer_check"] = check
        out["verification_method"] = TRAINING_REWARD_VERIFICATION_METHOD
        out["math_verify_available"] = bool(check.get("math_verify_available"))
        scored.append(out)
    return scored


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge sharded IFM eval outputs.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--output-suffix", required=True)
    parser.add_argument("--shard-summary-glob", required=True)
    args = parser.parse_args()

    summary_paths = sorted(glob.glob(args.shard_summary_glob))
    if not summary_paths:
        raise FileNotFoundError(f"No shard summaries matched {args.shard_summary_glob}")

    summaries: list[dict[str, Any]] = []
    combined_rows: list[dict[str, Any]] = []
    generated_rows: list[dict[str, Any]] = []
    for summary_path in summary_paths:
        with open(summary_path, "r", encoding="utf-8") as handle:
            summary = json.load(handle)
        summaries.append(summary)
        if summary.get("output_file") and os.path.exists(summary["output_file"]):
            combined_rows.extend(read_jsonl(summary["output_file"]))
        if summary.get("generation_file") and os.path.exists(summary["generation_file"]):
            generated_rows.extend(read_jsonl(summary["generation_file"]))

    total = len(generated_rows)
    if all(
        summary.get("verification_method") == TRAINING_REWARD_VERIFICATION_METHOD
        for summary in summaries
    ):
        # New evaluator shards already use the reward verifier. Preserve their
        # richer per-row checks without repeating symbolic parsing.
        corrected_rows = combined_rows
    else:
        # Old/current shards may have used the bare-answer parser. Generation is
        # deterministic and reusable, so only verification needs to be redone.
        corrected_rows = score_generated_rows(generated_rows)
    if len(corrected_rows) != total:
        raise ValueError(
            f"Expected {total} scored rows from shard generations, found {len(corrected_rows)}"
        )
    correct = sum(bool(row.get("correct")) for row in corrected_rows)
    accuracy = (correct / total) * 100 if total else 0.0
    generated_token_counts = [int(row.get("generated_token_count") or 0) for row in generated_rows]
    generated_solution_chars = [
        len(str(row.get("generated_solution") or "")) for row in generated_rows
    ]
    generated_solution_words = [
        len(str(row.get("generated_solution") or "").split()) for row in generated_rows
    ]

    os.makedirs(args.output_dir, exist_ok=True)
    combined_file = os.path.join(args.output_dir, f"math500_combined_{args.output_suffix}.jsonl")
    generation_file = os.path.join(args.output_dir, f"math500_generated_{args.output_suffix}.jsonl")
    summary_file = os.path.join(args.output_dir, f"summary_{args.output_suffix}.json")

    write_jsonl(combined_file, corrected_rows)
    write_jsonl(generation_file, generated_rows)

    merged_summary = {
        "output_suffix": args.output_suffix,
        "summary_file": summary_file,
        "output_file": combined_file,
        "generation_file": generation_file,
        "total_examples": total,
        "correct": correct,
        "incorrect": total - correct,
        "accuracy": accuracy,
        "generated_token_count": summarize_numbers(generated_token_counts),
        "generated_solution_chars": summarize_numbers(generated_solution_chars),
        "generated_solution_words": summarize_numbers(generated_solution_words),
        "num_shards": len(summaries),
        "shard_summaries": summary_paths,
        "models": sorted({summary.get("model", "") for summary in summaries}),
        "datasets": sorted({summary.get("dataset_path", "") for summary in summaries}),
        "prompt_modes": sorted({summary.get("prompt_mode", "legacy") for summary in summaries}),
        "generation_eos_token_modes": sorted(
            {summary.get("generation_eos_token_mode", "unknown") for summary in summaries}
        ),
        "generation_eos_token_id_sets": sorted(
            {
                tuple(sorted(int(value) for value in summary.get("generation_eos_token_ids", [])))
                for summary in summaries
            }
        ),
        "verification_method": TRAINING_REWARD_VERIFICATION_METHOD,
        "source_shard_verification_methods": sorted(
            {str(summary.get("verification_method", "unknown")) for summary in summaries}
        ),
        "source_shard_correct": sum(int(summary.get("correct", 0)) for summary in summaries),
    }
    with open(summary_file, "w", encoding="utf-8") as handle:
        json.dump(merged_summary, handle, indent=2, sort_keys=True)
    print(json.dumps(merged_summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
