"""Validate and combine sharded grouped-math pass@k evaluations."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import heapq
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterator

from ifm_miles.math_passk import (
    DEFAULT_PASS_K,
    atomic_write_json,
    atomic_write_jsonl,
    summarize_problem_metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--expected-problems", type=int, required=True)
    parser.add_argument("--expected-shards", type=int, required=True)
    parser.add_argument("--samples-per-prompt", type=int, default=16)
    parser.add_argument(
        "--output-prefix",
        help="Artifact filename prefix (defaults to base_DATASET_passk for compatibility)",
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return payload


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise TypeError(f"Expected JSON object at {path}:{line_number}")
            yield row


def load_summaries(args: argparse.Namespace) -> list[dict[str, Any]]:
    paths = sorted(Path(args.input_dir).glob("summary_shard_*_of_*.json"))
    if len(paths) != args.expected_shards:
        raise ValueError(f"Expected {args.expected_shards} shard summaries, found {len(paths)}")
    summaries = [read_json(path) for path in paths]
    indices = sorted(int(summary["shard_index"]) for summary in summaries)
    if indices != list(range(args.expected_shards)):
        raise ValueError(f"Shard indices are incomplete or duplicated: {indices}")
    summaries.sort(key=lambda summary: int(summary["shard_index"]))
    protocol_hashes = {str(summary.get("protocol_hash")) for summary in summaries}
    if len(protocol_hashes) != 1:
        raise ValueError(f"Shard protocol hashes differ: {sorted(protocol_hashes)}")
    for summary in summaries:
        if not summary.get("complete"):
            raise ValueError(f"Shard {summary.get('shard_index')} is not marked complete")
        if summary.get("dataset_name") != args.dataset_name:
            raise ValueError(f"Unexpected dataset name in shard {summary.get('shard_index')}")
        if int(summary.get("num_shards", -1)) != args.expected_shards:
            raise ValueError(f"Unexpected shard count in shard {summary.get('shard_index')}")
        expected = int(summary["expected_problems"]) * args.samples_per_prompt
        if int(summary["expected_responses"]) != expected:
            raise ValueError(f"Invalid expected response count in shard {summary['shard_index']}")
        for key in ("evaluated_file", "problem_metrics_file", "generation_file"):
            path = Path(summary[key])
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Shard artifact is missing or empty: {path}")
    if sum(int(summary["expected_problems"]) for summary in summaries) != args.expected_problems:
        raise ValueError("Shard problem counts do not sum to the expected dataset size")
    return summaries


def load_problem_rows(
    summaries: list[dict[str, Any]], args: argparse.Namespace
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for summary in summaries:
        shard_rows = list(iter_jsonl(summary["problem_metrics_file"]))
        if len(shard_rows) != int(summary["expected_problems"]):
            raise ValueError(
                f"Problem metric count differs for shard {summary['shard_index']}: "
                f"{len(shard_rows)} vs {summary['expected_problems']}"
            )
        rows.extend(shard_rows)
    rows.sort(key=lambda row: int(row["dataset_index"]))
    indices = [int(row["dataset_index"]) for row in rows]
    if indices != list(range(args.expected_problems)):
        raise ValueError("Problem metrics do not cover every dataset index exactly once")
    for row in rows:
        if int(row["samples"]) != args.samples_per_prompt:
            raise ValueError(f"Wrong group size at dataset index {row['dataset_index']}")
    return rows


def aggregate_by(rows: list[dict[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(field) or "unknown")].append(row)
    return {
        key: summarize_problem_metrics(values, DEFAULT_PASS_K)
        for key, values in sorted(grouped.items())
    }


def atomic_write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "dataset_index",
        "problem_id",
        "subject",
        "level",
        "samples",
        "correct",
        "incorrect",
        "sample_pass_rate",
        "pass@1",
        "pass@2",
        "pass@4",
        "pass@8",
        "pass@16",
        "state",
        "difficulty_bucket",
        "parsing_failures",
        "verifier_errors",
        "empty_responses",
        "max_length_responses",
        "predicted_answer_unique_count",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def merged_rows(paths: list[str]) -> Iterator[dict[str, Any]]:
    iterators = [iter(iter_jsonl(path)) for path in paths]
    heap: list[tuple[tuple[int, int], int, dict[str, Any]]] = []
    for source_index, iterator in enumerate(iterators):
        try:
            row = next(iterator)
        except StopIteration:
            continue
        key = (int(row["dataset_index"]), int(row["sample_index"]))
        heapq.heappush(heap, (key, source_index, row))
    while heap:
        _key, source_index, row = heapq.heappop(heap)
        yield row
        try:
            next_row = next(iterators[source_index])
        except StopIteration:
            continue
        next_key = (int(next_row["dataset_index"]), int(next_row["sample_index"]))
        heapq.heappush(heap, (next_key, source_index, next_row))


def merge_rollouts(
    summaries: list[dict[str, Any]],
    problem_rows: list[dict[str, Any]],
    args: argparse.Namespace,
    all_path: Path,
    hard_path: Path,
    all_wrong_path: Path,
) -> dict[str, int]:
    hard_indices = {
        int(row["dataset_index"])
        for row in problem_rows
        if int(row["correct"]) <= args.samples_per_prompt // 4
    }
    all_wrong_indices = {
        int(row["dataset_index"]) for row in problem_rows if int(row["correct"]) == 0
    }
    destinations = [all_path, hard_path, all_wrong_path]
    temporary_paths: list[str] = []
    handles = []
    counts = [0, 0, 0]
    try:
        for destination in destinations:
            destination.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(
                prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
            )
            temporary_paths.append(temporary)
            handles.append(os.fdopen(fd, "w", encoding="utf-8"))

        expected_total = args.expected_problems * args.samples_per_prompt
        protocol_hash = str(summaries[0]["protocol_hash"])
        for ordinal, row in enumerate(
            merged_rows([str(summary["evaluated_file"]) for summary in summaries])
        ):
            expected_key = divmod(ordinal, args.samples_per_prompt)
            key = (int(row["dataset_index"]), int(row["sample_index"]))
            if key != expected_key:
                raise ValueError(
                    f"Rollout sequence mismatch at row {ordinal}: {key} vs {expected_key}"
                )
            if str(row.get("protocol_hash")) != protocol_hash:
                raise ValueError(f"Protocol mismatch in rollout {key}")
            encoded = json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            handles[0].write(encoded)
            counts[0] += 1
            if key[0] in hard_indices:
                handles[1].write(encoded)
                counts[1] += 1
            if key[0] in all_wrong_indices:
                handles[2].write(encoded)
                counts[2] += 1
        if counts[0] != expected_total:
            raise ValueError(f"Expected {expected_total} evaluated rollouts, merged {counts[0]}")
        if counts[1] != len(hard_indices) * args.samples_per_prompt:
            raise ValueError("Hard-rollout count does not match hard-problem count")
        if counts[2] != len(all_wrong_indices) * args.samples_per_prompt:
            raise ValueError("All-wrong rollout count does not match all-wrong problem count")
        for handle in handles:
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
        handles.clear()
        for temporary, destination in zip(temporary_paths, destinations, strict=True):
            os.replace(temporary, destination)
        temporary_paths.clear()
    finally:
        for handle in handles:
            handle.close()
        for temporary in temporary_paths:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
    return {
        "all_rollouts": counts[0],
        "hard_rollouts": counts[1],
        "all_wrong_rollouts": counts[2],
    }


def report_markdown(summary: dict[str, Any]) -> str:
    metrics = summary["metrics"]
    lines = [
        f"# Fixed-checkpoint pass@k: {summary['dataset_name']}",
        "",
        "This is a fixed-checkpoint, reward-aligned stochastic evaluation. Each problem has "
        f"{summary['samples_per_prompt']} independently seeded responses, and every response is "
        "checked with the same final-answer verifier used by Miles training.",
        "",
        "## Results",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for k in DEFAULT_PASS_K:
        lines.append(f"| pass@{k} | {100 * float(metrics[f'pass@{k}']):.2f}% |")
    lines.extend(
        [
            f"| Correct sampled responses | {metrics['correct_samples']:,}/{metrics['samples']:,} |",
            f"| All 16 wrong | {metrics['states'].get('all_wrong', 0):,}/{metrics['problems']:,} |",
            f"| Mixed outcome | {metrics['states'].get('mixed', 0):,}/{metrics['problems']:,} |",
            f"| All 16 correct | {metrics['states'].get('all_correct', 0):,}/{metrics['problems']:,} |",
            "",
            "## Hardness Definitions",
            "",
            "- `all_wrong`: zero correct responses out of 16. This is the primary set of actually hard problems under this model and sampler.",
            "- `one_correct`: one correct response out of 16.",
            "- `hard`: two to four correct responses out of 16.",
            "- The hard-problem artifact contains all groups with at most four correct responses; the all-wrong artifacts isolate the strict set.",
            "",
            "## Interpretation",
            "",
            "Sampled pass@1 is not the same statistic as the existing greedy accuracy. Comparisons to "
            "on-policy training pass@k are informative but not perfectly controlled because those training "
            "groups were generated by an evolving policy on successive prompt exposures.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    summaries = load_summaries(args)
    problem_rows = load_problem_rows(summaries, args)
    metrics = summarize_problem_metrics(problem_rows, DEFAULT_PASS_K)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix or f"base_{args.dataset_name}_passk"

    metrics_jsonl = output_dir / f"{prefix}_problem_metrics.jsonl"
    metrics_csv = output_dir / f"{prefix}_problem_metrics.csv"
    hard_problems = output_dir / f"{prefix}_hard_problems.jsonl"
    all_wrong_problems = output_dir / f"{prefix}_all_wrong_problems.jsonl"
    all_rollouts = output_dir / f"{prefix}_rollouts.jsonl"
    hard_rollouts = output_dir / f"{prefix}_hard_rollouts.jsonl"
    all_wrong_rollouts = output_dir / f"{prefix}_all_wrong_rollouts.jsonl"

    atomic_write_jsonl(metrics_jsonl, problem_rows)
    atomic_write_csv(metrics_csv, problem_rows)
    hard_rows = [row for row in problem_rows if int(row["correct"]) <= args.samples_per_prompt // 4]
    all_wrong_rows = [row for row in problem_rows if int(row["correct"]) == 0]
    atomic_write_jsonl(hard_problems, hard_rows)
    atomic_write_jsonl(all_wrong_problems, all_wrong_rows)
    rollout_counts = merge_rollouts(
        summaries,
        problem_rows,
        args,
        all_rollouts,
        hard_rollouts,
        all_wrong_rollouts,
    )

    summary: dict[str, Any] = {
        "completed_at_utc": utc_now(),
        "complete": True,
        "dataset_name": args.dataset_name,
        "output_prefix": prefix,
        "model": summaries[0]["model"],
        "dataset": summaries[0]["dataset"],
        "dataset_sha256": summaries[0]["protocol"]["dataset_sha256"],
        "samples_per_prompt": args.samples_per_prompt,
        "expected_shards": args.expected_shards,
        "protocol": summaries[0]["protocol"],
        "protocol_hash": summaries[0]["protocol_hash"],
        "metrics": metrics,
        "by_subject": aggregate_by(problem_rows, "subject"),
        "by_level": aggregate_by(problem_rows, "level"),
        "hard_problem_definition": f"correct <= {args.samples_per_prompt // 4} of {args.samples_per_prompt}",
        "all_wrong_definition": f"correct == 0 of {args.samples_per_prompt}",
        "hard_problem_count": len(hard_rows),
        "all_wrong_problem_count": len(all_wrong_rows),
        "integrity": {
            "shards": len(summaries),
            "problem_rows": len(problem_rows),
            **rollout_counts,
        },
        "artifacts": {
            "problem_metrics_jsonl": str(metrics_jsonl.resolve()),
            "problem_metrics_csv": str(metrics_csv.resolve()),
            "hard_problems_jsonl": str(hard_problems.resolve()),
            "all_wrong_problems_jsonl": str(all_wrong_problems.resolve()),
            "rollouts_jsonl": str(all_rollouts.resolve()),
            "hard_rollouts_jsonl": str(hard_rollouts.resolve()),
            "all_wrong_rollouts_jsonl": str(all_wrong_rollouts.resolve()),
        },
        "shard_summary_files": [
            str(path.resolve())
            for path in sorted(Path(args.input_dir).glob("summary_shard_*_of_*.json"))
        ],
    }
    summary_path = output_dir / f"{prefix}_summary.json"
    report_path = output_dir / f"{prefix}_REPORT.md"
    summary["artifacts"]["summary_json"] = str(summary_path.resolve())
    summary["artifacts"]["report_markdown"] = str(report_path.resolve())
    atomic_write_json(summary_path, summary)
    report_path.write_text(report_markdown(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
