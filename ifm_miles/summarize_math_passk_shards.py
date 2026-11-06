"""Combine pass@k shard summaries without duplicating the rollout JSONL files."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from ifm_miles.collect_math_passk import aggregate_by, load_problem_rows, load_summaries
from ifm_miles.math_passk import (
    DEFAULT_PASS_K,
    atomic_write_json,
    atomic_write_jsonl,
    summarize_problem_metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--problem-metrics-jsonl", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--expected-problems", type=int, required=True)
    parser.add_argument("--expected-shards", type=int, required=True)
    parser.add_argument("--samples-per-prompt", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summaries = load_summaries(args)
    problem_rows = load_problem_rows(summaries, args)
    metrics = summarize_problem_metrics(problem_rows, DEFAULT_PASS_K)
    summary = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "complete": True,
        "dataset_name": args.dataset_name,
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
        "integrity": {
            "shards": len(summaries),
            "problems": len(problem_rows),
            "responses": sum(int(row["samples"]) for row in problem_rows),
            "shard_summaries_complete": True,
            "rollouts_retained_in_shard_files": True,
        },
        "problem_metrics_jsonl": str(Path(args.problem_metrics_jsonl).resolve()),
        "shard_summary_files": [
            str(path.resolve())
            for path in sorted(Path(args.input_dir).glob("summary_shard_*_of_*.json"))
        ],
    }
    atomic_write_jsonl(args.problem_metrics_jsonl, problem_rows)
    atomic_write_json(args.output_json, summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
