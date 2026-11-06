from __future__ import annotations

import math

import pytest

from ifm_miles.math_passk import (
    build_problem_metrics,
    pass_at_k,
    retain_complete_groups,
    summarize_problem_metrics,
)


def rollout(dataset_index: int, sample_index: int, correct: bool) -> dict:
    return {
        "dataset_index": dataset_index,
        "problem_id": f"problem-{dataset_index}",
        "sample_index": sample_index,
        "sampling_seed": 1000 + dataset_index * 16 + sample_index,
        "problem": "What is 1 + 1?",
        "solution": "The answer is 2.",
        "answer": "2",
        "subject": "Algebra",
        "level": "Level 1",
        "generated_solution": "Final Answer: The final answer is $\\boxed{2}$.",
        "generated_token_count": 12,
        "predicted_answer": "2" if correct else "3",
        "correct": correct,
        "finish_reason": {"type": "stop"},
        "final_answer_check": {
            "parsing_failure": False,
            "verification_error": None,
        },
    }


def test_pass_at_k_matches_closed_form() -> None:
    assert pass_at_k(16, 0, 1) == 0.0
    assert pass_at_k(16, 16, 16) == 1.0
    assert pass_at_k(16, 1, 16) == 1.0
    assert pass_at_k(16, 4, 1) == 0.25
    assert pass_at_k(16, 4, 4) == pytest.approx(1.0 - math.comb(12, 4) / math.comb(16, 4))
    with pytest.raises(ValueError):
        pass_at_k(16, 1, 17)


def test_retain_complete_groups_drops_partial_and_duplicates() -> None:
    rows = [rollout(0, index, index == 0) for index in range(16)]
    rows += [rollout(1, index, False) for index in range(8)]
    rows += [rollout(0, 0, False)]
    rows += [{"dataset_index": 5, "sample_index": 99}]
    retained, stats = retain_complete_groups(rows, 16, allowed_dataset_indices={0, 1})
    assert [(row["dataset_index"], row["sample_index"]) for row in retained] == [
        (0, index) for index in range(16)
    ]
    assert stats["complete_groups"] == 1
    assert stats["incomplete_groups_dropped"] == 1
    assert stats["duplicate_rows_dropped"] == 1
    assert stats["invalid_rows_dropped"] == 1


def test_problem_metrics_and_dataset_summary() -> None:
    first = build_problem_metrics(
        [rollout(0, index, index < 4) for index in range(16)],
        16,
    )
    second = build_problem_metrics(
        [rollout(1, index, False) for index in range(16)],
        16,
    )
    assert first["correct"] == 4
    assert first["state"] == "mixed"
    assert first["difficulty_bucket"] == "hard"
    assert first["pass@1"] == 0.25
    assert second["state"] == "all_wrong"
    assert second["pass@16"] == 0.0

    summary = summarize_problem_metrics([first, second])
    assert summary["problems"] == 2
    assert summary["samples"] == 32
    assert summary["correct_samples"] == 4
    assert summary["sample_accuracy"] == 0.125
    assert summary["states"] == {"all_wrong": 1, "mixed": 1}
    assert summary["pass@1"] == 0.125


def test_problem_metrics_rejects_duplicate_sample_index() -> None:
    rows = [rollout(0, index, False) for index in range(16)]
    rows[-1]["sample_index"] = 0
    with pytest.raises(ValueError, match="Invalid sample indices"):
        build_problem_metrics(rows, 16)
