"""Prepare fixed correct/wrong offline UDRL targets for masked Miles SFT."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable

from transformers import AutoTokenizer

from ifm_miles.build_offline_udrl_datasets import DEFAULT_CORRECT_TAG, DEFAULT_WRONG_TAG
from ifm_miles.eval_math_passk_sglang import sha256_file
from ifm_miles.math_passk import atomic_write_json
from ifm_miles.miles_runtime.prompts import INSTRUCT_SYSTEM_PROMPT
from ifm_miles.prepare_offline_udrl_sft import (
    OFFLINE_WRONG_ASSISTANT_PREFILL,
    encode,
    iter_jsonl,
    rendered_udrl_prompt,
)


OFFLINE_CORRECT_ASSISTANT_PREFILL = (
    "Here is a correct way to solve it. The solution has correct steps:"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--summary-json")
    parser.add_argument("--tokenizer-name-or-path", required=True)
    parser.add_argument("--outcomes", nargs="+", choices=["correct", "wrong"], required=True)
    parser.add_argument("--expected-input-rows", type=int)
    parser.add_argument("--expected-output-rows", type=int)
    parser.add_argument("--expected-correct-rows", type=int)
    parser.add_argument("--expected-wrong-rows", type=int)
    parser.add_argument("--expected-input-sha256")
    parser.add_argument("--expected-protocol-hash")
    parser.add_argument("--correct-tag", default=OFFLINE_CORRECT_ASSISTANT_PREFILL)
    parser.add_argument("--wrong-tag", default=OFFLINE_WRONG_ASSISTANT_PREFILL)
    parser.add_argument("--expected-source-correct-tag", default=DEFAULT_CORRECT_TAG)
    parser.add_argument("--expected-source-wrong-tag", default=DEFAULT_WRONG_TAG)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--wrong-per-batch",
        type=int,
        default=0,
        help="For a two-outcome dataset, guarantee this many wrong rows in every batch.",
    )
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def finish_reason_type(row: dict[str, Any]) -> str:
    reason = row.get("finish_reason")
    if isinstance(reason, dict):
        return str(reason.get("type") or "")
    return str(reason or "")


def validate_source_row(
    row: dict[str, Any],
    *,
    line_number: int,
    allowed_outcomes: set[str],
    source_tags: dict[str, str],
    expected_protocol_hash: str | None,
) -> str:
    prefix = f"row {line_number}"
    outcome = str(row.get("outcome") or "")
    if outcome not in allowed_outcomes:
        raise ValueError(f"{prefix}: outcome {outcome!r} is not allowed")
    if row.get("outcome_tag") != source_tags[outcome]:
        raise ValueError(f"{prefix}: source {outcome} tag does not match")
    if row.get("udrl_trainable_recommended") is not True:
        raise ValueError(f"{prefix}: row is not in the recommended trainable subset")
    if row.get("udrl_recommended_exclusion_reasons") != []:
        raise ValueError(f"{prefix}: row has recommended exclusion reasons")
    expected_eos_mask = outcome == "wrong"
    if row.get("mask_terminal_eos") is not expected_eos_mask:
        raise ValueError(f"{prefix}: terminal-EOS policy is wrong for outcome={outcome}")
    if expected_protocol_hash and row.get("protocol_hash") != expected_protocol_hash:
        raise ValueError(f"{prefix}: protocol hash does not match")
    if finish_reason_type(row).lower() != "stop":
        raise ValueError(f"{prefix}: expected a complete stop-terminated response")
    if not isinstance(row.get("problem"), str) or not row["problem"].strip():
        raise ValueError(f"{prefix}: problem must be non-empty")
    completion = row.get("completion")
    if not isinstance(completion, str) or not completion.strip():
        raise ValueError(f"{prefix}: completion must be non-empty")
    prompt_messages = row.get("prompt_messages")
    if not isinstance(prompt_messages, list) or not prompt_messages:
        raise ValueError(f"{prefix}: prompt_messages must be non-empty")
    if row.get("messages") != [*prompt_messages, {"role": "assistant", "content": completion}]:
        raise ValueError(f"{prefix}: messages do not equal prompt_messages + completion")
    return outcome


def build_record(
    row: dict[str, Any],
    tokenizer: Any,
    *,
    line_number: int,
    max_seq_length: int,
    allowed_outcomes: set[str],
    output_tags: dict[str, str],
    source_tags: dict[str, str],
    expected_protocol_hash: str | None,
) -> dict[str, Any]:
    outcome = validate_source_row(
        row,
        line_number=line_number,
        allowed_outcomes=allowed_outcomes,
        source_tags=source_tags,
        expected_protocol_hash=expected_protocol_hash,
    )
    eos_token_id = tokenizer.eos_token_id
    if not isinstance(eos_token_id, int):
        raise ValueError("Tokenizer must expose one integer eos_token_id")
    prompt = rendered_udrl_prompt(tokenizer, row["problem"], output_tags[outcome])
    prompt_ids = encode(tokenizer, prompt)
    completion_ids = encode(tokenizer, row["completion"])
    if not completion_ids:
        raise ValueError(f"row {line_number}: completion tokenized to zero tokens")
    mask_terminal_eos = outcome == "wrong"
    tokens = [*prompt_ids, *completion_ids, eos_token_id]
    if len(tokens) > max_seq_length:
        raise ValueError(
            f"row {line_number}: sequence has {len(tokens)} tokens, exceeding "
            f"--max-seq-length={max_seq_length}; targets are never truncated"
        )
    loss_mask = [1] * len(completion_ids) + [0 if mask_terminal_eos else 1]
    response_length = len(completion_ids) + 1
    return {
        "prompt": prompt,
        "metadata": {
            "tokens": tokens,
            "response_length": response_length,
            "loss_mask": loss_mask,
            "loss_token_count": sum(loss_mask),
            "terminal_eos_token_id": eos_token_id,
            "terminal_eos_masked": mask_terminal_eos,
            "prompt_token_count": len(prompt_ids),
            "completion_token_count": len(completion_ids),
            "total_length": len(tokens),
            "training_variant": "offline_udrl_outcome_sft",
            "outcome": outcome,
            "outcome_tag": output_tags[outcome],
            "source_id": row.get("id"),
            "dataset_name": row.get("dataset_name"),
            "dataset_index": row.get("dataset_index"),
            "sample_index": row.get("sample_index"),
            "problem_id": row.get("problem_id"),
            "protocol_hash": row.get("protocol_hash"),
            "mask_terminal_eos": mask_terminal_eos,
            "train_metadata": {
                "ifm_loss_denominator": sum(loss_mask),
                "ifm_full_target_token_count": response_length,
                "ifm_loss_token_count": sum(loss_mask),
                "ifm_training_variant": "offline_udrl_outcome_sft",
                "ifm_udrl_outcome": outcome,
            },
        },
    }


class CyclingLines:
    def __init__(self, path: Path):
        self.path = path
        self.handle = path.open("r", encoding="utf-8")
        self.reads = 0

    def next(self) -> str:
        line = self.handle.readline()
        if not line:
            self.handle.seek(0)
            line = self.handle.readline()
        if not line:
            raise ValueError(f"Cannot cycle empty outcome file: {self.path}")
        self.reads += 1
        return line

    def close(self) -> None:
        self.handle.close()


def ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def ordered_batch(correct: list[str], wrong: list[str], batch_index: int) -> list[str]:
    size = len(correct) + len(wrong)
    if not correct:
        return wrong
    if not wrong:
        return correct
    wrong_positions = {
        (batch_index + (offset * size) // len(wrong)) % size for offset in range(len(wrong))
    }
    if len(wrong_positions) != len(wrong):
        raise AssertionError("Wrong-row positions collided")
    result: list[str] = []
    correct_iter = iter(correct)
    wrong_iter = iter(wrong)
    for position in range(size):
        result.append(next(wrong_iter) if position in wrong_positions else next(correct_iter))
    return result


def prepare(args: argparse.Namespace, tokenizer: Any) -> dict[str, Any]:
    allowed_outcomes = set(args.outcomes)
    if not allowed_outcomes:
        raise ValueError("At least one outcome is required")
    if args.batch_size < 1 or args.max_seq_length < 2:
        raise ValueError("Batch size and max sequence length must be positive")
    if allowed_outcomes == {"correct", "wrong"}:
        if not 1 <= args.wrong_per_batch < args.batch_size:
            raise ValueError("Mixed preparation requires 1 <= wrong-per-batch < batch-size")
    elif allowed_outcomes == {"correct"} and args.wrong_per_batch != 0:
        raise ValueError("Correct-only preparation requires wrong-per-batch=0")
    elif allowed_outcomes == {"wrong"} and args.wrong_per_batch != args.batch_size:
        raise ValueError("Wrong-only preparation requires wrong-per-batch=batch-size")

    input_path = Path(args.input_jsonl)
    input_sha256 = sha256_file(input_path)
    if args.expected_input_sha256 and input_sha256 != args.expected_input_sha256:
        raise ValueError("Input SHA-256 mismatch")
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_tags = {"correct": args.correct_tag, "wrong": args.wrong_tag}
    source_tags = {
        "correct": args.expected_source_correct_tag,
        "wrong": args.expected_source_wrong_tag,
    }

    temporary_paths: dict[str, Path] = {}
    temporary_handles: dict[str, Any] = {}
    final_temporary: str | None = None
    source_counts: Counter[str] = Counter()
    source_keys: set[tuple[int, int]] = set()
    protocol_hashes: Counter[str] = Counter()
    try:
        for outcome in allowed_outcomes:
            fd, path = tempfile.mkstemp(
                prefix=f".{outcome}.", suffix=".jsonl", dir=output_path.parent
            )
            temporary_paths[outcome] = Path(path)
            temporary_handles[outcome] = os.fdopen(fd, "w", encoding="utf-8")
        for line_number, row in iter_jsonl(input_path):
            record = build_record(
                row,
                tokenizer,
                line_number=line_number,
                max_seq_length=args.max_seq_length,
                allowed_outcomes=allowed_outcomes,
                output_tags=output_tags,
                source_tags=source_tags,
                expected_protocol_hash=args.expected_protocol_hash,
            )
            outcome = record["metadata"]["outcome"]
            key = (int(row["dataset_index"]), int(row["sample_index"]))
            if key in source_keys:
                raise ValueError(f"row {line_number}: duplicate source key {key}")
            source_keys.add(key)
            temporary_handles[outcome].write(
                json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
            )
            source_counts[outcome] += 1
            protocol_hashes[str(row.get("protocol_hash"))] += 1
        for handle in temporary_handles.values():
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
        temporary_handles.clear()

        source_rows = sum(source_counts.values())
        if args.expected_input_rows is not None and source_rows != args.expected_input_rows:
            raise ValueError(f"Expected {args.expected_input_rows} input rows, found {source_rows}")
        expected_counts = {
            "correct": args.expected_correct_rows,
            "wrong": args.expected_wrong_rows,
        }
        for outcome, expected in expected_counts.items():
            if expected is not None and source_counts[outcome] != expected:
                raise ValueError(
                    f"Expected {expected} {outcome} rows, found {source_counts[outcome]}"
                )
        if len(protocol_hashes) != 1:
            raise ValueError(f"Input contains multiple protocol hashes: {dict(protocol_hashes)}")

        slots = {
            "wrong": args.wrong_per_batch if "wrong" in allowed_outcomes else 0,
            "correct": args.batch_size - args.wrong_per_batch
            if "correct" in allowed_outcomes
            else 0,
        }
        required_batches = [
            ceil_div(source_counts[outcome], slots[outcome])
            for outcome in allowed_outcomes
            if source_counts[outcome] > 0
        ]
        batches = max(required_batches)
        output_rows = batches * args.batch_size
        if args.expected_output_rows is not None and output_rows != args.expected_output_rows:
            raise ValueError(
                f"Expected {args.expected_output_rows} output rows, scheduled {output_rows}"
            )

        readers = {outcome: CyclingLines(temporary_paths[outcome]) for outcome in allowed_outcomes}
        fd, final_temporary = tempfile.mkstemp(
            prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent
        )
        digest = hashlib.sha256()
        scheduled_counts: Counter[str] = Counter()
        loss_tokens = prompt_tokens = sequence_tokens = 0
        min_length: int | None = None
        max_length = 0
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as output:
                for batch_index in range(batches):
                    correct = (
                        [readers["correct"].next() for _ in range(slots["correct"])]
                        if slots["correct"]
                        else []
                    )
                    wrong = (
                        [readers["wrong"].next() for _ in range(slots["wrong"])]
                        if slots["wrong"]
                        else []
                    )
                    batch_lines = ordered_batch(correct, wrong, batch_index)
                    batch_outcomes: Counter[str] = Counter()
                    for line in batch_lines:
                        record = json.loads(line)
                        metadata = record["metadata"]
                        outcome = metadata["outcome"]
                        batch_outcomes[outcome] += 1
                        scheduled_counts[outcome] += 1
                        loss_tokens += int(metadata["loss_token_count"])
                        prompt_tokens += int(metadata["prompt_token_count"])
                        length = int(metadata["total_length"])
                        sequence_tokens += length
                        min_length = length if min_length is None else min(min_length, length)
                        max_length = max(max_length, length)
                        encoded = line.encode("utf-8")
                        output.write(line)
                        digest.update(encoded)
                    if any(
                        batch_outcomes[outcome] != slots[outcome] for outcome in allowed_outcomes
                    ):
                        raise AssertionError(f"Batch {batch_index} violates outcome slots")
                output.flush()
                os.fsync(output.fileno())
        finally:
            for reader in readers.values():
                reader.close()
        os.replace(final_temporary, output_path)
        final_temporary = None
    except BaseException:
        for handle in temporary_handles.values():
            handle.close()
        if final_temporary:
            try:
                os.unlink(final_temporary)
            except FileNotFoundError:
                pass
        raise
    finally:
        for path in temporary_paths.values():
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass

    summary = {
        "created_at_utc": utc_now(),
        "complete": True,
        "training_variant": "offline_udrl_outcome_sft",
        "input_jsonl": str(input_path.resolve()),
        "input_sha256": input_sha256,
        "output_jsonl": str(output_path.resolve()),
        "output_sha256": digest.hexdigest(),
        "source_rows": sum(source_counts.values()),
        "source_outcomes": dict(sorted(source_counts.items())),
        "unique_source_keys": len(source_keys),
        "output_rows": output_rows,
        "scheduled_outcomes": dict(sorted(scheduled_counts.items())),
        "reused_rows": {
            outcome: scheduled_counts[outcome] - source_counts[outcome]
            for outcome in sorted(allowed_outcomes)
        },
        "batches": batches,
        "batch_size": args.batch_size,
        "batch_outcome_slots": {key: value for key, value in slots.items() if value},
        "every_batch_mixed": allowed_outcomes == {"correct", "wrong"},
        "protocol_hash": next(iter(protocol_hashes)),
        "tags": output_tags,
        "source_tags": source_tags,
        "system_prompt": INSTRUCT_SYSTEM_PROMPT,
        "prompt_layout": "system math instruction + user problem + assistant outcome-tag prefill",
        "tokenizer_name_or_path": args.tokenizer_name_or_path,
        "eos_token_id": tokenizer.eos_token_id,
        "max_seq_length": args.max_seq_length,
        "sequence_tokens": {
            "min": min_length,
            "max": max_length,
            "mean": sequence_tokens / output_rows,
            "total": sequence_tokens,
        },
        "prompt_tokens_total": prompt_tokens,
        "completion_loss_tokens_total": loss_tokens,
        "terminal_eos": {
            "masked_wrong_rows": scheduled_counts["wrong"],
            "unmasked_correct_rows": scheduled_counts["correct"],
        },
        "targets_truncated": 0,
    }
    summary_path = (
        Path(args.summary_json) if args.summary_json else output_path.with_suffix(".summary.json")
    )
    atomic_write_json(summary_path, summary)
    return summary


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_name_or_path,
        trust_remote_code=args.trust_remote_code,
        local_files_only=True,
    )
    print(json.dumps(prepare(args, tokenizer), indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
