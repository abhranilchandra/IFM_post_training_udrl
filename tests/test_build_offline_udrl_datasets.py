from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pytest

from ifm_miles.build_offline_udrl_datasets import build
from ifm_miles.miles_runtime.prompts import INSTRUCT_SYSTEM_PROMPT


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def dataset_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_fixture(tmp_path: Path) -> argparse.Namespace:
    dataset = tmp_path / "source.jsonl"
    source = [
        {"unique_id": "p0", "problem": "Compute 1+1.", "solution": "2"},
        {"unique_id": "p1", "problem": "Compute 2+2.", "solution": "4"},
    ]
    write_jsonl(dataset, source)
    shard_dir = tmp_path / "shards"
    protocol = {
        "dataset_sha256": dataset_hash(dataset),
        "samples_per_prompt": 2,
        "temperature": 1.0,
        "top_p": 0.95,
        "prompt_mode": "instruct",
        "system_prompt": INSTRUCT_SYSTEM_PROMPT,
    }
    rows = [
        (0, 0, True, None, "stop", 8, "Good solution"),
        (0, 1, False, None, "stop", 8, "Bad solution"),
        (1, 0, False, None, "length", 8, "Truncated solution"),
        (1, 1, False, "timeout", "stop", 8, "Unknown solution"),
    ]
    by_shard = {0: [], 1: []}
    for dataset_index, sample_index, correct, error, status, tokens, response in rows:
        row = {
            **source[dataset_index],
            "dataset_name": "tiny",
            "dataset_index": dataset_index,
            "problem_id": source[dataset_index]["unique_id"],
            "sample_index": sample_index,
            "sampling_seed": 42 + dataset_index * 2 + sample_index,
            "generated_solution": response,
            "generated_token_count": tokens,
            "finish_reason": {"type": status},
            "status": status,
            "correct": correct,
            "math_verify_available": True,
            "protocol_hash": "protocol",
            "shard_index": dataset_index,
            "final_answer_check": {"verification_error": error, "math_verify_available": True},
        }
        by_shard[dataset_index].append(row)
    for shard_index in range(2):
        evaluated = shard_dir / f"evaluated_shard_{shard_index:03d}_of_002.jsonl"
        generated = shard_dir / f"generated_shard_{shard_index:03d}_of_002.jsonl"
        problems = shard_dir / f"problems_shard_{shard_index:03d}_of_002.jsonl"
        write_jsonl(evaluated, by_shard[shard_index])
        write_jsonl(generated, [{"ok": True}])
        write_jsonl(problems, [{"dataset_index": shard_index}])
        summary = {
            "complete": True,
            "dataset_name": "tiny",
            "num_shards": 2,
            "shard_index": shard_index,
            "expected_problems": 1,
            "expected_responses": 2,
            "protocol": protocol,
            "protocol_hash": "protocol",
            "evaluated_file": str(evaluated),
            "generation_file": str(generated),
            "problem_metrics_file": str(problems),
        }
        (shard_dir / f"summary_shard_{shard_index:03d}_of_002.json").write_text(
            json.dumps(summary), encoding="utf-8"
        )
    return argparse.Namespace(
        input_dir=str(shard_dir),
        output_dir=str(tmp_path / "output"),
        dataset=str(dataset),
        dataset_name="tiny",
        expected_problems=2,
        expected_shards=2,
        samples_per_prompt=2,
        expected_temperature=1.0,
        expected_top_p=0.95,
        prompt_mode="instruct",
        correct_tag="CORRECT TAG",
        wrong_tag="WRONG TAG",
        min_target_tokens=4,
    )


def test_builds_full_and_recommended_offline_splits(tmp_path: Path) -> None:
    args = make_fixture(tmp_path)
    manifest = build(args)
    output = Path(args.output_dir)

    assert manifest["outcomes"] == {"correct": 1, "wrong": 2, "verification_error": 1}
    assert manifest["recommended_trainable"] == {
        "correct": 1,
        "wrong": 1,
        "correct_and_wrong": 2,
    }
    assert len(read_jsonl(output / "correct_rollouts.jsonl")) == 1
    assert len(read_jsonl(output / "wrong_rollouts.jsonl")) == 2
    assert len(read_jsonl(output / "correct_and_wrong_rollouts.jsonl")) == 3
    assert len(read_jsonl(output / "verification_error_rollouts.jsonl")) == 1
    assert len(read_jsonl(output / "offline_udrl_correct_and_wrong.jsonl")) == 3
    assert len(read_jsonl(output / "offline_udrl_correct_and_wrong_trainable.jsonl")) == 2

    wrong = read_jsonl(output / "offline_udrl_wrong.jsonl")[0]
    assert "WRONG TAG" in wrong["prompt"]
    assert wrong["messages"][-1] == {"role": "assistant", "content": "Bad solution"}
    assert wrong["mask_terminal_eos"] is True
    assert wrong["udrl_trainable_recommended"] is True
    truncated = read_jsonl(output / "offline_udrl_wrong.jsonl")[1]
    assert truncated["udrl_recommended_exclusion_reasons"] == ["truncated"]


def test_rejects_protocol_mismatch_without_publishing_outputs(tmp_path: Path) -> None:
    args = make_fixture(tmp_path)
    args.expected_top_p = 1.0
    with pytest.raises(ValueError, match="top_p"):
        build(args)
    assert not (Path(args.output_dir) / "MANIFEST.json").exists()


def test_rejects_stale_system_prompt_without_publishing_outputs(tmp_path: Path) -> None:
    args = make_fixture(tmp_path)
    for summary_path in Path(args.input_dir).glob("summary_*.json"):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["protocol"]["system_prompt"] = "stale prompt"
        summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="system_prompt"):
        build(args)
    assert not (Path(args.output_dir) / "MANIFEST.json").exists()
