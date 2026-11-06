from __future__ import annotations

import argparse
import json

from ifm_miles.build_offline_udrl_datasets import DEFAULT_CORRECT_TAG, DEFAULT_WRONG_TAG
from ifm_miles.build_one_correct_per_question_subset import build_subset


def row(index: int, sample: int, outcome: str) -> dict:
    tag = DEFAULT_CORRECT_TAG if outcome == "correct" else DEFAULT_WRONG_TAG
    prompt_messages = [{"role": "user", "content": f"Question {index}\n\n{tag}"}]
    completion = f"Response {index}:{sample}:{outcome}"
    return {
        "id": f"tiny:{index}:{sample}:{outcome}",
        "dataset_index": index,
        "sample_index": sample,
        "problem_id": f"p{index}",
        "problem": f"Question {index}",
        "outcome": outcome,
        "outcome_tag": tag,
        "prompt_messages": prompt_messages,
        "completion": completion,
        "messages": [*prompt_messages, {"role": "assistant", "content": completion}],
        "udrl_trainable_recommended": True,
        "udrl_recommended_exclusion_reasons": [],
        "mask_terminal_eos": outcome == "wrong",
        "finish_reason": {"type": "stop"},
        "protocol_hash": "protocol-v1",
    }


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")


def test_selects_one_correct_per_question_with_wrong_overlap_first(tmp_path):
    correct = [row(0, 0, "correct"), row(0, 1, "correct"), row(1, 2, "correct")]
    correct.extend([row(2, 0, "correct"), row(2, 1, "correct")])
    wrong = [row(2, 4, "wrong"), row(3, 0, "wrong"), row(2, 5, "wrong")]
    correct_path = tmp_path / "correct.jsonl"
    wrong_path = tmp_path / "wrong.jsonl"
    output_path = tmp_path / "subset.jsonl"
    write_jsonl(correct_path, correct)
    write_jsonl(wrong_path, wrong)
    args = argparse.Namespace(
        correct_jsonl=str(correct_path),
        wrong_jsonl=str(wrong_path),
        output_jsonl=str(output_path),
        mixed_output_jsonl=str(tmp_path / "mixed.jsonl"),
        summary_json=str(tmp_path / "summary.json"),
        selected_size=None,
        random_seed=42,
        expected_correct_sha256=None,
        expected_wrong_sha256=None,
        expected_correct_rows=5,
        expected_wrong_rows=3,
        expected_protocol_hash="protocol-v1",
        correct_tag=DEFAULT_CORRECT_TAG,
        wrong_tag=DEFAULT_WRONG_TAG,
    )

    summary = build_subset(args)
    selected = [json.loads(line) for line in output_path.read_text().splitlines()]
    mixed = [json.loads(line) for line in (tmp_path / "mixed.jsonl").read_text().splitlines()]

    assert [(item["problem_id"], item["sample_index"]) for item in selected] == [
        ("p2", 0),
        ("p0", 0),
        ("p1", 2),
    ]
    assert summary["selected"] == {
        "rows": 3,
        "unique_questions": 3,
        "wrong-linked_questions_with_correct_target": 1,
        "additional_correct_questions": 2,
        "available_additional_correct_questions": 2,
        "wrong_questions_without_trainable_correct_target": 1,
        "wrong_question_coverage": 0.5,
    }
    assert summary["wrong_questions_without_trainable_correct_target_ids"] == ["p3"]
    assert [item["outcome"] for item in mixed] == [
        "correct",
        "correct",
        "correct",
        "wrong",
        "wrong",
        "wrong",
    ]
    assert summary["mixed_artifact"]["rows"] == 6


def test_fixed_size_keeps_overlap_and_seeded_sample(tmp_path):
    correct = [row(index, 0, "correct") for index in range(7)]
    wrong = [row(1, 2, "wrong"), row(5, 1, "wrong"), row(9, 0, "wrong")]
    correct_path = tmp_path / "correct.jsonl"
    wrong_path = tmp_path / "wrong.jsonl"
    output_path = tmp_path / "subset.jsonl"
    write_jsonl(correct_path, correct)
    write_jsonl(wrong_path, wrong)
    args = argparse.Namespace(
        correct_jsonl=str(correct_path),
        wrong_jsonl=str(wrong_path),
        output_jsonl=str(output_path),
        mixed_output_jsonl=None,
        summary_json=str(tmp_path / "summary.json"),
        selected_size=4,
        random_seed=17,
        expected_correct_sha256=None,
        expected_wrong_sha256=None,
        expected_correct_rows=7,
        expected_wrong_rows=3,
        expected_protocol_hash="protocol-v1",
        correct_tag=DEFAULT_CORRECT_TAG,
        wrong_tag=DEFAULT_WRONG_TAG,
    )

    summary = build_subset(args)
    selected = [json.loads(line) for line in output_path.read_text().splitlines()]

    assert len(selected) == 4
    assert len({item["problem_id"] for item in selected}) == 4
    assert [item["problem_id"] for item in selected[:2]] == ["p1", "p5"]
    assert {item["problem_id"] for item in selected[2:]}.isdisjoint({"p1", "p5"})
    assert summary["random_seed"] == 17
    assert summary["selected"]["wrong-linked_questions_with_correct_target"] == 2
    assert summary["selected"]["additional_correct_questions"] == 2
    assert summary["selected"]["available_additional_correct_questions"] == 5


def test_accepts_distinct_correct_and_wrong_reference_protocols(tmp_path):
    correct = [row(0, 0, "correct"), row(1, 0, "correct")]
    wrong = [row(0, 1, "wrong")]
    for item in correct:
        item["protocol_hash"] = "current-protocol"
    wrong[0]["protocol_hash"] = "original-protocol"
    correct_path = tmp_path / "current-correct.jsonl"
    wrong_path = tmp_path / "original-wrong.jsonl"
    output_path = tmp_path / "selected.jsonl"
    write_jsonl(correct_path, correct)
    write_jsonl(wrong_path, wrong)

    summary = build_subset(
        argparse.Namespace(
            correct_jsonl=str(correct_path),
            wrong_jsonl=str(wrong_path),
            output_jsonl=str(output_path),
            mixed_output_jsonl=None,
            summary_json=str(tmp_path / "summary.json"),
            selected_size=2,
            random_seed=42,
            expected_correct_sha256=None,
            expected_wrong_sha256=None,
            expected_correct_rows=2,
            expected_wrong_rows=1,
            expected_protocol_hash=None,
            expected_correct_protocol_hash="current-protocol",
            expected_wrong_protocol_hash="original-protocol",
            correct_tag=DEFAULT_CORRECT_TAG,
            wrong_tag=DEFAULT_WRONG_TAG,
        )
    )

    assert summary["protocol_hash"] == "current-protocol"
    assert summary["protocol_hashes"] == {
        "correct_source": "current-protocol",
        "wrong_reference_source": "original-protocol",
    }
    assert summary["selected"]["wrong-linked_questions_with_correct_target"] == 1
