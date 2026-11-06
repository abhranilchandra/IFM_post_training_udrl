"""Pretokenize ordinary gold-solution SFT: standard chat prompt, no UDRL tag."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

from ifm_miles.math_passk import atomic_write_json
from ifm_miles.miles_runtime.prompts import INSTRUCT_SYSTEM_PROMPT, actor_prompt
from ifm_miles.offline_udrl_experiment import sha256


def build_record(
    row: dict, tokenizer: Any, index: int, max_seq_length: int, solution_key: str = "solution"
) -> dict:
    problem = str(row.get("problem") or row.get("question") or "").strip()
    solution = row.get(solution_key)
    if not problem or not isinstance(solution, str) or not solution.strip():
        raise ValueError(f"Gold row {index}: missing problem or {solution_key}")
    prompt = tokenizer.apply_chat_template(
        actor_prompt(problem, "instruct"), tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    target = tokenizer.encode(solution, add_special_tokens=False)
    if not target or not isinstance(tokenizer.eos_token_id, int):
        raise ValueError(f"Gold row {index}: empty target or missing EOS")
    response = target + [tokenizer.eos_token_id]
    tokens = prompt_ids + response
    if len(tokens) > max_seq_length:
        raise OverflowError(f"Gold row {index}: {len(tokens)} tokens exceeds {max_seq_length}")
    return {
        "prompt": prompt,
        "metadata": {
            "tokens": tokens,
            "response_length": len(response),
            "loss_mask": [1] * len(response),
            "loss_token_count": len(response),
            "terminal_eos_token_id": tokenizer.eos_token_id,
            "terminal_eos_masked": False,
            "prompt_token_count": len(prompt_ids),
            "completion_token_count": len(target),
            "total_length": len(tokens),
            "training_variant": "gold_solution_sft",
            "source_id": str(row.get("unique_id") or row.get("id") or index),
            "train_metadata": {
                "ifm_loss_denominator": len(response),
                "ifm_full_target_token_count": len(response),
                "ifm_loss_token_count": len(response),
                "ifm_training_variant": "gold_solution_sft",
            },
        },
    }


def prepare(
    input_path: Path,
    output: Path,
    summary_path: Path,
    tokenizer: Any,
    tokenizer_name: str,
    max_seq_length: int,
    batch_size: int,
    solution_key: str = "solution",
    overflow: str = "error",
) -> dict:
    if batch_size < 1 or max_seq_length < 1:
        raise ValueError("Batch size and sequence length must be positive")
    fingerprint = {
        "input_sha256": sha256(input_path),
        "tokenizer": tokenizer_name,
        "max_seq_length": max_seq_length,
        "batch_size": batch_size,
        "solution_key": solution_key,
        "overflow": overflow,
        "system_prompt": INSTRUCT_SYSTEM_PROMPT,
    }
    if output.exists() and summary_path.exists():
        previous = json.loads(summary_path.read_text())
        if previous.get("fingerprint") != fingerprint or previous.get("output_sha256") != sha256(
            output
        ):
            raise RuntimeError("Existing gold preparation differs from the requested inputs")
        return previous
    records, dropped = [], []
    input_rows = 0
    with input_path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            input_rows += 1
            row = json.loads(line)
            try:
                records.append(build_record(row, tokenizer, index, max_seq_length, solution_key))
            except OverflowError as exc:
                if overflow != "skip":
                    raise
                dropped.append({"source_index": index, "reason": str(exc)})
    if not records:
        raise ValueError("No gold records fit the configured sequence length")
    count = math.ceil(len(records) / batch_size) * batch_size
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".gold.", dir=output.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for index in range(count):
                handle.write(
                    json.dumps(records[index % len(records)], ensure_ascii=False, sort_keys=True)
                    + "\n"
                )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    summary = {
        "complete": True,
        "fingerprint": fingerprint,
        "input_sha256": fingerprint["input_sha256"],
        "input_rows": input_rows,
        "source_rows": len(records),
        "output_rows": count,
        "reused_rows": {"gold": count - len(records)},
        "dropped_rows": dropped,
        "targets_truncated": 0,
        "batch_size": batch_size,
        "training_variant": "gold_solution_sft",
        "output_jsonl": str(output),
        "output_sha256": sha256(output),
        "system_prompt": INSTRUCT_SYSTEM_PROMPT,
    }
    atomic_write_json(summary_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--solution-key", default="solution")
    parser.add_argument("--overflow", choices=("error", "skip"), default="error")
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    print(
        json.dumps(
            prepare(
                args.input,
                args.output,
                args.summary,
                tokenizer,
                args.tokenizer,
                args.max_seq_length,
                args.batch_size,
                args.solution_key,
                args.overflow,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
