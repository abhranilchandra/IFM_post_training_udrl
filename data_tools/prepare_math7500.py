#!/usr/bin/env python
"""Prepare the 7,500-example MATH train JSONL used by this project."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download


CATEGORIES = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and merge the MATH train split into one JSONL."
    )
    parser.add_argument("--repo_id", default="HuggingFaceTB/MATH")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output", default="math7500_train.jsonl")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--expected_rows", type=int, default=7500)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    local_dir = Path(
        snapshot_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            revision=args.revision,
            allow_patterns=[f"data/{category}_train.jsonl" for category in CATEGORIES],
            cache_dir=args.cache_dir,
        )
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with output.open("w", encoding="utf-8") as out:
        for category in CATEGORIES:
            path = local_dir / "data" / f"{category}_train.jsonl"
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    payload = {
                        "unique_id": f"math_train_{count:05d}",
                        "problem": row["problem"],
                        "solution": row["solution"],
                        "level": row.get("level", ""),
                        "type": row.get("type", category),
                    }
                    out.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    count += 1

    if count != args.expected_rows:
        raise RuntimeError(f"Expected {args.expected_rows} rows, wrote {count}: {output}")

    print(f"Wrote {count} rows to {output}")


if __name__ == "__main__":
    main()
