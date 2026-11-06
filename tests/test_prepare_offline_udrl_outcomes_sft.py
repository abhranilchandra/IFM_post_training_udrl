from __future__ import annotations

import argparse
import json

from ifm_miles.build_offline_udrl_datasets import DEFAULT_CORRECT_TAG, DEFAULT_WRONG_TAG
from ifm_miles.prepare_offline_udrl_outcomes_sft import (
    OFFLINE_CORRECT_ASSISTANT_PREFILL,
    prepare,
)
from ifm_miles.prepare_offline_udrl_sft import OFFLINE_WRONG_ASSISTANT_PREFILL


class FakeTokenizer:
    eos_token_id = 999

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is False
        body = "".join(f"<{item['role']}>{item['content']}" for item in messages)
        return body + ("<assistant>" if add_generation_prompt else "")

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return [ord(char) for char in text]


def source_row(index: int, outcome: str) -> dict:
    source_tag = DEFAULT_CORRECT_TAG if outcome == "correct" else DEFAULT_WRONG_TAG
    prompt_messages = [{"role": "user", "content": f"Question {index}\n\n{source_tag}"}]
    completion = f"Fixed {outcome} response {index}."
    return {
        "id": f"tiny:{index}:0:{outcome}",
        "dataset_name": "tiny",
        "dataset_index": index,
        "sample_index": 0,
        "problem_id": f"p{index}",
        "problem": f"What is problem {index}?",
        "outcome": outcome,
        "outcome_tag": source_tag,
        "prompt_messages": prompt_messages,
        "completion": completion,
        "messages": [*prompt_messages, {"role": "assistant", "content": completion}],
        "udrl_trainable_recommended": True,
        "udrl_recommended_exclusion_reasons": [],
        "mask_terminal_eos": outcome == "wrong",
        "finish_reason": {"type": "stop", "matched": 999},
        "protocol_hash": "protocol-v1",
    }


def arguments(tmp_path, *, outcomes, rows, batch_size, wrong_per_batch):
    input_path = tmp_path / "input.jsonl"
    input_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return argparse.Namespace(
        input_jsonl=str(input_path),
        output_jsonl=str(tmp_path / "prepared.jsonl"),
        summary_json=str(tmp_path / "summary.json"),
        tokenizer_name_or_path="fake",
        outcomes=outcomes,
        expected_input_rows=len(rows),
        expected_output_rows=None,
        expected_correct_rows=sum(row["outcome"] == "correct" for row in rows),
        expected_wrong_rows=sum(row["outcome"] == "wrong" for row in rows),
        expected_input_sha256=None,
        expected_protocol_hash="protocol-v1",
        correct_tag=OFFLINE_CORRECT_ASSISTANT_PREFILL,
        wrong_tag=OFFLINE_WRONG_ASSISTANT_PREFILL,
        expected_source_correct_tag=DEFAULT_CORRECT_TAG,
        expected_source_wrong_tag=DEFAULT_WRONG_TAG,
        max_seq_length=4096,
        batch_size=batch_size,
        wrong_per_batch=wrong_per_batch,
    )


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_mixed_schedule_guarantees_each_batch_and_cycles_minimally(tmp_path):
    rows = [*(source_row(i, "correct") for i in range(5))]
    rows.extend(source_row(i + 5, "wrong") for i in range(2))
    args = arguments(
        tmp_path, outcomes=["correct", "wrong"], rows=rows, batch_size=4, wrong_per_batch=1
    )
    args.expected_output_rows = 8
    summary = prepare(args, FakeTokenizer())
    prepared = read_rows(tmp_path / "prepared.jsonl")

    assert summary["source_outcomes"] == {"correct": 5, "wrong": 2}
    assert summary["scheduled_outcomes"] == {"correct": 6, "wrong": 2}
    assert summary["reused_rows"] == {"correct": 1, "wrong": 0}
    assert summary["batch_outcome_slots"] == {"correct": 3, "wrong": 1}
    assert summary["every_batch_mixed"] is True
    for offset in range(0, len(prepared), 4):
        outcomes = [row["metadata"]["outcome"] for row in prepared[offset : offset + 4]]
        assert outcomes.count("correct") == 3
        assert outcomes.count("wrong") == 1

    correct = next(row for row in prepared if row["metadata"]["outcome"] == "correct")
    wrong = next(row for row in prepared if row["metadata"]["outcome"] == "wrong")
    assert correct["metadata"]["loss_mask"][-1] == 1
    assert correct["metadata"]["terminal_eos_masked"] is False
    assert correct["prompt"].endswith(OFFLINE_CORRECT_ASSISTANT_PREFILL + "\n")
    assert wrong["metadata"]["loss_mask"][-1] == 0
    assert wrong["metadata"]["terminal_eos_masked"] is True
    assert wrong["prompt"].endswith(OFFLINE_WRONG_ASSISTANT_PREFILL + "\n")


def test_correct_only_pads_to_complete_batches(tmp_path):
    rows = [source_row(i, "correct") for i in range(5)]
    args = arguments(tmp_path, outcomes=["correct"], rows=rows, batch_size=4, wrong_per_batch=0)
    args.expected_output_rows = 8
    summary = prepare(args, FakeTokenizer())
    prepared = read_rows(tmp_path / "prepared.jsonl")

    assert len(prepared) == 8
    assert summary["scheduled_outcomes"] == {"correct": 8}
    assert summary["reused_rows"] == {"correct": 3}
    assert summary["every_batch_mixed"] is False
    assert all(row["metadata"]["loss_mask"][-1] == 1 for row in prepared)
