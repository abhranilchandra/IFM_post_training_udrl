from __future__ import annotations

import argparse
import json

import pytest

from ifm_miles.build_offline_udrl_datasets import DEFAULT_WRONG_TAG
from ifm_miles.miles_runtime.prompts import INSTRUCT_SYSTEM_PROMPT
from ifm_miles.prepare_offline_udrl_sft import (
    OFFLINE_WRONG_ASSISTANT_PREFILL,
    build_record,
    prepare,
)


class FakeTokenizer:
    eos_token_id = 999

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is False
        body = "".join(f"<{item['role']}>{item['content']}" for item in messages)
        return body + ("<assistant>" if add_generation_prompt else "")

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return [ord(char) for char in text]


def source_row(**overrides):
    prompt_messages = [{"role": "user", "content": f"Question\n\n{DEFAULT_WRONG_TAG}"}]
    completion = "An incorrect solution."
    row = {
        "id": "tiny:0:0:wrong",
        "dataset_name": "tiny",
        "dataset_index": 0,
        "sample_index": 0,
        "problem_id": "p0",
        "problem": "What is 1+1?",
        "outcome": "wrong",
        "outcome_tag": DEFAULT_WRONG_TAG,
        "prompt_messages": prompt_messages,
        "completion": completion,
        "messages": [*prompt_messages, {"role": "assistant", "content": completion}],
        "udrl_trainable_recommended": True,
        "udrl_recommended_exclusion_reasons": [],
        "mask_terminal_eos": True,
        "finish_reason": {"type": "stop", "matched": 999},
        "protocol_hash": "protocol-v1",
    }
    row.update(overrides)
    return row


def test_build_record_masks_exact_terminal_eos():
    record = build_record(
        source_row(),
        FakeTokenizer(),
        max_seq_length=4096,
        wrong_tag=OFFLINE_WRONG_ASSISTANT_PREFILL,
        expected_protocol_hash="protocol-v1",
    )
    metadata = record["metadata"]
    assert metadata["tokens"][-1] == FakeTokenizer.eos_token_id
    assert metadata["loss_mask"] == [1] * len("An incorrect solution.") + [0]
    assert metadata["response_length"] == len(metadata["loss_mask"])
    assert metadata["loss_token_count"] == len("An incorrect solution.")
    assert metadata["terminal_eos_masked"] is True
    assert f"<system>{INSTRUCT_SYSTEM_PROMPT}" in record["prompt"]
    assert "<user>What is 1+1?" in record["prompt"]
    assert record["prompt"].endswith(OFFLINE_WRONG_ASSISTANT_PREFILL + "\n")


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"outcome": "correct"}, "outcome='wrong'"),
        ({"outcome_tag": "different"}, "wrong outcome tag"),
        ({"mask_terminal_eos": False}, "terminal-EOS masking"),
        ({"udrl_recommended_exclusion_reasons": ["truncated"]}, "exclusion reasons"),
        ({"finish_reason": {"type": "length"}}, "stop-terminated"),
        ({"protocol_hash": "other"}, "protocol hash"),
    ],
)
def test_rejects_unsafe_source_rows(override, message):
    with pytest.raises(ValueError, match=message):
        build_record(
            source_row(**override),
            FakeTokenizer(),
            max_seq_length=4096,
            wrong_tag=OFFLINE_WRONG_ASSISTANT_PREFILL,
            expected_protocol_hash="protocol-v1",
        )


def test_never_truncates_target():
    with pytest.raises(ValueError, match="never truncated"):
        build_record(
            source_row(),
            FakeTokenizer(),
            max_seq_length=10,
            wrong_tag=OFFLINE_WRONG_ASSISTANT_PREFILL,
        )


def test_prepare_is_atomic_and_audited(tmp_path):
    input_path = tmp_path / "input.jsonl"
    input_path.write_text(json.dumps(source_row()) + "\n", encoding="utf-8")
    output_path = tmp_path / "prepared.jsonl"
    summary_path = tmp_path / "summary.json"
    args = argparse.Namespace(
        input_jsonl=str(input_path),
        output_jsonl=str(output_path),
        summary_json=str(summary_path),
        tokenizer_name_or_path="fake",
        max_seq_length=4096,
        expected_rows=1,
        expected_input_sha256=None,
        expected_protocol_hash="protocol-v1",
        wrong_tag=OFFLINE_WRONG_ASSISTANT_PREFILL,
        expected_source_wrong_tag=DEFAULT_WRONG_TAG,
        limit=None,
    )
    summary = prepare(args, FakeTokenizer())
    prepared = json.loads(output_path.read_text(encoding="utf-8"))
    assert summary["complete"] is True
    assert summary["rows"] == 1
    assert summary["unique_source_keys"] == 1
    assert summary["targets_truncated"] == 0
    assert summary["terminal_eos"]["masked_rows"] == 1
    assert prepared["metadata"]["training_variant"] == "offline_udrl_wrong_sft"
    assert json.loads(summary_path.read_text(encoding="utf-8"))["output_sha256"]
