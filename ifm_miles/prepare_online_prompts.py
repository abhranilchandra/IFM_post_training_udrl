from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from ifm_miles.common import read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wrap IFM math rows for online Miles rollouts.")
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample-mode", choices=["first", "random"], default="first")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input-key", default="problem")
    parser.add_argument("--metadata-key", default="metadata")
    return parser.parse_args()


def problem_from_row(row: dict[str, Any], preferred_key: str | None = None) -> str:
    keys = dict.fromkeys((preferred_key, "problem", "prompt", "input"))
    for key in keys:
        if key is None:
            continue
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value)
    raise ValueError(f"Could not find a problem/prompt field in row keys={sorted(row)}")


def main() -> None:
    args = parse_args()
    rows = list(enumerate(read_jsonl(args.input_jsonl), start=1))
    if args.limit is not None:
        if args.sample_mode == "random":
            rng = random.Random(args.seed)
            if args.limit < len(rows):
                rows = rng.sample(rows, args.limit)
            else:
                rng.shuffle(rows)
        else:
            rows = rows[: args.limit]

    output_rows = []
    for source_line_index, row in rows:
        metadata = dict(row)
        metadata.setdefault("source_line_index", source_line_index)
        output_rows.append(
            {
                args.input_key: problem_from_row(row, args.input_key),
                args.metadata_key: metadata,
            }
        )

    write_jsonl(args.output_jsonl, output_rows)
    summary = {
        "input_jsonl": str(Path(args.input_jsonl).resolve()),
        "output_jsonl": str(Path(args.output_jsonl).resolve()),
        "rows": len(output_rows),
        "sample_mode": args.sample_mode,
        "seed": args.seed,
    }
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
