from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from ifm_miles.common import write_jsonl
from ifm_miles.full_corrected_solution import build_feature, to_miles_record
from ifm_miles.prepare_masked_sft import expand_input_paths, read_input_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare full-corrected-solution SFT data for Miles."
    )
    parser.add_argument(
        "--teacher-substeps-jsonl",
        action="append",
        default=[],
        help="Input teacher_substeps.jsonl. May be passed multiple times.",
    )
    parser.add_argument(
        "--teacher-substeps-glob",
        action="append",
        default=[],
        help="Glob for input teacher_substeps.jsonl files, e.g. '/run/batch_*/teacher_substeps.jsonl'.",
    )
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--tokenizer-name-or-path", required=True)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--summary-json", default=None)
    return parser.parse_args()


def prepare_records(
    rows: list[dict[str, Any]], tokenizer: Any, max_seq_length: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    features = [build_feature(row, tokenizer, max_seq_length) for row in rows]
    summary = {
        "training_variant": "full_corrected_solution_sft",
        "rows": len(rows),
        "trainable_rows_before_filter": sum(
            1 for feature in features if feature.loss_token_count > 0
        ),
        "total_loss_tokens_before_filter": sum(feature.loss_token_count for feature in features),
        "total_full_target_tokens_before_filter": sum(
            feature.full_target_token_count for feature in features
        ),
        "max_seq_len": max((feature.total_length for feature in features), default=0),
        "avg_seq_len": (sum(feature.total_length for feature in features) / len(features))
        if features
        else 0.0,
        "avg_full_target_tokens": (
            sum(feature.full_target_token_count for feature in features) / len(features)
        )
        if features
        else 0.0,
        "avg_target_solution_chars": (
            sum(len(feature.target_solution) for feature in features) / len(features)
        )
        if features
        else 0.0,
        "final_answer_sources": dict(Counter(feature.final_answer_source for feature in features)),
    }

    output_rows: list[dict[str, Any]] = []
    for row, feature in zip(rows, features, strict=True):
        if feature.loss_token_count <= 0:
            continue
        output_rows.append(to_miles_record(row, feature))

    summary["trainable_rows_after_filter"] = len(output_rows)
    if not output_rows:
        raise ValueError("No trainable full-corrected rows remain after tokenization/truncation.")
    return output_rows, summary


def main() -> None:
    args = parse_args()
    input_paths = expand_input_paths(args)
    rows = read_input_rows(input_paths)
    if args.limit is not None:
        rows = rows[: args.limit]

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_name_or_path, trust_remote_code=args.trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    records, summary = prepare_records(rows, tokenizer, args.max_seq_length)
    summary.update(
        {
            "teacher_substeps_jsonl": [str(path) for path in input_paths],
            "num_teacher_substeps_files": len(input_paths),
            "output_jsonl": str(Path(args.output_jsonl).resolve()),
            "tokenizer_name_or_path": args.tokenizer_name_or_path,
            "max_seq_length": args.max_seq_length,
        }
    )
    write_jsonl(args.output_jsonl, records)

    summary_path = (
        Path(args.summary_json)
        if args.summary_json
        else Path(args.output_jsonl).with_suffix(".summary.json")
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
