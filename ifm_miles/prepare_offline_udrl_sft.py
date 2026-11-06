"""Validate and pretokenize an offline UDRL JSONL dataset for Miles SFT."""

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

from ifm_miles.build_offline_udrl_datasets import DEFAULT_WRONG_TAG
from ifm_miles.eval_math_passk_sglang import sha256_file
from ifm_miles.math_passk import atomic_write_json
from ifm_miles.miles_runtime.prompts import INSTRUCT_SYSTEM_PROMPT


OFFLINE_WRONG_ASSISTANT_PREFILL = (
    "Here is an incorrect way to solve it. The solution may have one or more incorrect steps:"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--summary-json")
    parser.add_argument("--tokenizer-name-or-path", required=True)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--expected-rows", type=int)
    parser.add_argument("--expected-input-sha256")
    parser.add_argument("--expected-protocol-hash")
    parser.add_argument("--wrong-tag", default=OFFLINE_WRONG_ASSISTANT_PREFILL)
    parser.add_argument("--expected-source-wrong-tag", default=DEFAULT_WRONG_TAG)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def encode(tokenizer: Any, text: str) -> list[int]:
    return [int(token) for token in tokenizer.encode(text, add_special_tokens=False)]


def rendered_generation_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    return str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    )


def rendered_udrl_prompt(tokenizer: Any, problem: str, wrong_tag: str) -> str:
    """Render the canonical math chat and use the outcome tag as assistant prefill."""
    base_messages = [
        {"role": "system", "content": INSTRUCT_SYSTEM_PROMPT},
        {"role": "user", "content": problem.strip()},
    ]
    return rendered_generation_prompt(tokenizer, base_messages) + wrong_tag.rstrip() + "\n"


def validate_source_row(
    row: dict[str, Any],
    *,
    line_number: int,
    source_wrong_tag: str,
    expected_protocol_hash: str | None,
) -> None:
    prefix = f"row {line_number}"
    if row.get("outcome") != "wrong":
        raise ValueError(f"{prefix}: expected outcome='wrong'")
    if row.get("outcome_tag") != source_wrong_tag:
        raise ValueError(f"{prefix}: wrong outcome tag")
    if row.get("udrl_trainable_recommended") is not True:
        raise ValueError(f"{prefix}: row is not in the recommended trainable subset")
    if row.get("udrl_recommended_exclusion_reasons") != []:
        raise ValueError(f"{prefix}: row has recommended exclusion reasons")
    if row.get("mask_terminal_eos") is not True:
        raise ValueError(f"{prefix}: wrong examples must request terminal-EOS masking")
    if expected_protocol_hash and row.get("protocol_hash") != expected_protocol_hash:
        raise ValueError(f"{prefix}: protocol hash does not match")

    prompt_messages = row.get("prompt_messages")
    if not isinstance(prompt_messages, list) or not prompt_messages:
        raise ValueError(f"{prefix}: prompt_messages must be a non-empty list")
    if any(
        not isinstance(message, dict)
        or message.get("role") not in {"system", "user"}
        or not isinstance(message.get("content"), str)
        for message in prompt_messages
    ):
        raise ValueError(f"{prefix}: malformed prompt message")
    completion = row.get("completion")
    if not isinstance(completion, str) or not completion.strip():
        raise ValueError(f"{prefix}: completion must be non-empty")
    messages = row.get("messages")
    expected_messages = [*prompt_messages, {"role": "assistant", "content": completion}]
    if messages != expected_messages:
        raise ValueError(f"{prefix}: messages do not equal prompt_messages + completion")
    finish_reason = row.get("finish_reason")
    finish_type = finish_reason.get("type") if isinstance(finish_reason, dict) else finish_reason
    if str(finish_type).lower() != "stop":
        raise ValueError(f"{prefix}: expected a complete stop-terminated response")
    if not isinstance(row.get("problem"), str) or not row["problem"].strip():
        raise ValueError(f"{prefix}: problem must be non-empty")


def build_record(
    row: dict[str, Any],
    tokenizer: Any,
    *,
    max_seq_length: int,
    wrong_tag: str,
    source_wrong_tag: str = DEFAULT_WRONG_TAG,
    expected_protocol_hash: str | None = None,
    line_number: int = 1,
) -> dict[str, Any]:
    validate_source_row(
        row,
        line_number=line_number,
        source_wrong_tag=source_wrong_tag,
        expected_protocol_hash=expected_protocol_hash,
    )
    eos_token_id = tokenizer.eos_token_id
    if not isinstance(eos_token_id, int):
        raise ValueError("Tokenizer must expose one integer eos_token_id")

    prompt = rendered_udrl_prompt(tokenizer, row["problem"], wrong_tag)
    prompt_ids = encode(tokenizer, prompt)
    completion_ids = encode(tokenizer, row["completion"])
    if not completion_ids:
        raise ValueError(f"row {line_number}: completion tokenized to zero tokens")

    # Deliberately construct the sequence rather than tokenizing the full chat.
    # Qwen's full-chat template places a newline after <|im_end|>; appending EOS
    # ourselves makes the terminal token unambiguous and lets wrong-only UDRL
    # mask precisely that token while retaining CE loss on all solution content.
    tokens = [*prompt_ids, *completion_ids, eos_token_id]
    if len(tokens) > max_seq_length:
        raise ValueError(
            f"row {line_number}: sequence has {len(tokens)} tokens, exceeding "
            f"--max-seq-length={max_seq_length}; targets are never truncated"
        )
    response_length = len(completion_ids) + 1
    loss_mask = [1] * len(completion_ids) + [0]
    if tokens[-1] != eos_token_id or loss_mask[-1] != 0:
        raise AssertionError("Terminal EOS invariant failed")

    return {
        "prompt": prompt,
        "metadata": {
            "tokens": tokens,
            "response_length": response_length,
            "loss_mask": loss_mask,
            "loss_token_count": len(completion_ids),
            "terminal_eos_token_id": eos_token_id,
            "terminal_eos_masked": True,
            "prompt_token_count": len(prompt_ids),
            "completion_token_count": len(completion_ids),
            "total_length": len(tokens),
            "train_metadata": {
                "ifm_loss_denominator": len(completion_ids),
                "ifm_full_target_token_count": len(completion_ids),
                "ifm_loss_token_count": len(completion_ids),
                "ifm_training_variant": "offline_udrl_wrong_sft",
            },
            "training_variant": "offline_udrl_wrong_sft",
            "source_id": row.get("id"),
            "dataset_name": row.get("dataset_name"),
            "dataset_index": row.get("dataset_index"),
            "sample_index": row.get("sample_index"),
            "problem_id": row.get("problem_id"),
            "protocol_hash": row.get("protocol_hash"),
            "outcome": "wrong",
            "outcome_tag": wrong_tag,
            "mask_terminal_eos": True,
        },
    }


def iter_jsonl(path: str | Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise TypeError(f"Expected a JSON object at {path}:{line_number}")
            yield line_number, row


def prepare(args: argparse.Namespace, tokenizer: Any) -> dict[str, Any]:
    input_path = Path(args.input_jsonl)
    input_sha256 = sha256_file(input_path)
    if args.expected_input_sha256 and input_sha256 != args.expected_input_sha256:
        raise ValueError(f"Input SHA-256 mismatch: {input_sha256} != {args.expected_input_sha256}")
    if args.max_seq_length < 2:
        raise ValueError("--max-seq-length must be at least 2")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")

    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent
    )
    output_digest = hashlib.sha256()
    rows = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    min_total: int | None = None
    max_total = 0
    protocol_hashes: Counter[str] = Counter()
    source_keys: set[tuple[int, int]] = set()
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for line_number, row in iter_jsonl(input_path):
                if args.limit is not None and rows >= args.limit:
                    break
                record = build_record(
                    row,
                    tokenizer,
                    max_seq_length=args.max_seq_length,
                    wrong_tag=args.wrong_tag,
                    source_wrong_tag=args.expected_source_wrong_tag,
                    expected_protocol_hash=args.expected_protocol_hash,
                    line_number=line_number,
                )
                key = (int(row["dataset_index"]), int(row["sample_index"]))
                if key in source_keys:
                    raise ValueError(f"row {line_number}: duplicate source key {key}")
                source_keys.add(key)
                metadata = record["metadata"]
                if len(metadata["loss_mask"]) != metadata["response_length"]:
                    raise AssertionError("Response mask length invariant failed")
                if sum(metadata["loss_mask"]) != metadata["loss_token_count"]:
                    raise AssertionError("Loss-token count invariant failed")
                encoded = (json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode()
                handle.write(encoded.decode())
                output_digest.update(encoded)
                rows += 1
                prompt_tokens += metadata["prompt_token_count"]
                completion_tokens += metadata["completion_token_count"]
                total_tokens += metadata["total_length"]
                min_total = (
                    metadata["total_length"]
                    if min_total is None
                    else min(min_total, metadata["total_length"])
                )
                max_total = max(max_total, metadata["total_length"])
                protocol_hashes[str(row.get("protocol_hash"))] += 1
            handle.flush()
            os.fsync(handle.fileno())

        expected_rows = args.expected_rows
        if expected_rows is not None and args.limit is None and rows != expected_rows:
            raise ValueError(f"Expected {expected_rows} rows, prepared {rows}")
        if rows == 0:
            raise ValueError("Input produced no training rows")
        if len(protocol_hashes) != 1:
            raise ValueError(f"Input contains multiple protocol hashes: {dict(protocol_hashes)}")
        os.replace(temporary, output_path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise

    summary = {
        "created_at_utc": utc_now(),
        "complete": True,
        "training_variant": "offline_udrl_wrong_sft",
        "input_jsonl": str(input_path.resolve()),
        "input_sha256": input_sha256,
        "output_jsonl": str(output_path.resolve()),
        "output_sha256": output_digest.hexdigest(),
        "rows": rows,
        "unique_source_keys": len(source_keys),
        "protocol_hash": next(iter(protocol_hashes)),
        "wrong_tag": args.wrong_tag,
        "source_wrong_tag": args.expected_source_wrong_tag,
        "system_prompt": INSTRUCT_SYSTEM_PROMPT,
        "prompt_layout": "system math instruction + user problem + assistant wrong-tag prefill",
        "tokenizer_name_or_path": args.tokenizer_name_or_path,
        "eos_token_id": tokenizer.eos_token_id,
        "max_seq_length": args.max_seq_length,
        "sequence_tokens": {
            "min": min_total,
            "max": max_total,
            "mean": total_tokens / rows,
            "total": total_tokens,
        },
        "prompt_tokens_total": prompt_tokens,
        "completion_loss_tokens_total": completion_tokens,
        "terminal_eos": {
            "appended_per_row": True,
            "masked_per_row": True,
            "masked_rows": rows,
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
    summary = prepare(args, tokenizer)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
