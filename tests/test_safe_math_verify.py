from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

from ifm_miles.rollouts.grpo_udrl_rollout import _generate_rollout_async
from ifm_miles.rollouts.safe_math_verify import verify_student_final_answer
from ifm_miles.miles_runtime.math_verifier import (
    final_answer_check_is_correct,
    verify_final_answer,
)


def test_process_isolated_verifier_accepts_equivalent_answers():
    row = {
        "gold_answer": r"\frac{1}{2}",
        "student_solution": r"Final Answer: \boxed{0.5}",
    }

    result = asyncio.run(verify_student_final_answer(row))

    assert result["final_answer_correct"] is True


def test_lightweight_verifier_accepts_equivalent_answers(monkeypatch):
    monkeypatch.setenv("IFM_MATH_VERIFY_INTERNAL_TIMEOUTS", "0")
    result = verify_final_answer(
        {
            "gold_answer": r"\frac{1}{2}",
            "student_solution": r"Final Answer: \boxed{0.5}",
        }
    )

    assert result["math_verify_available"] is True
    assert result["parsing_failure"] is False
    assert result["final_answer_correct"] is True
    assert result["verification_error"] is None


def test_lightweight_verifier_preserves_mixed_number_whole_part(monkeypatch):
    monkeypatch.setenv("IFM_MATH_VERIFY_INTERNAL_TIMEOUTS", "0")
    result = verify_final_answer(
        {
            "gold_answer": r"\frac{1}{3}",
            "student_solution": r"Final Answer: \boxed{3\frac{1}{3}}",
        }
    )

    assert result["parsing_failure"] is False
    assert "10/3" in result["parsed_generated_solution"]
    assert result["final_answer_correct"] is False


def test_lightweight_verifier_does_not_reduce_coordinate_tuple_to_radius(monkeypatch):
    monkeypatch.setenv("IFM_MATH_VERIFY_INTERNAL_TIMEOUTS", "0")
    result = verify_final_answer(
        {
            "gold_answer": r"\left(3, \frac{\pi}{2}\right)",
            "student_solution": r"Final Answer: The final answer is $\boxed{3}$.",
        }
    )

    assert result["parsed_solution"] is not None
    assert "pi/2" in result["parsed_solution"]
    assert result["final_answer_correct"] is False
    assert final_answer_check_is_correct(result) is False


def test_lightweight_verifier_tolerates_unprintable_parsed_diagnostics(monkeypatch):
    class UnprintableParsedValue:
        def __str__(self):
            raise RecursionError("pathological symbolic tree")

    monkeypatch.setenv("IFM_MATH_VERIFY_INTERNAL_TIMEOUTS", "0")
    with (
        patch(
            "ifm_miles.miles_runtime.math_verifier._parse_answer",
            side_effect=[[object()], UnprintableParsedValue()],
        ),
        patch("math_verify.verify", return_value=False),
    ):
        result = verify_final_answer(
            {
                "gold_answer": "1",
                "student_solution": r"Final Answer: \boxed{0}",
            }
        )

    assert result["parsed_generated_solution"] == ("<unprintable parsed value: RecursionError>")
    assert result["final_answer_correct"] is False


def test_reward_acceptance_helper_honors_configured_fallbacks():
    check = {
        "final_answer_correct": False,
        "fallback_exact_answer_match": False,
        "fallback_normalized_answer_match": True,
    }

    assert final_answer_check_is_correct(check) is True
    assert final_answer_check_is_correct(check, fallback_normalized=False) is False


def test_rollout_concurrency_limit_is_shared_across_groups():
    active = 0
    maximum_active = 0

    class DataSource:
        def get_samples(self, _batch_size):
            return [[object(), object()], [object(), object()]]

    async def fake_process(_args, sample, _tokenizer, semaphore):
        nonlocal active, maximum_active
        async with semaphore:
            active += 1
            maximum_active = max(maximum_active, active)
            await asyncio.sleep(0.01)
            active -= 1
        return [sample]

    with (
        patch.dict("os.environ", {"IFM_ONLINE_SAMPLE_CONCURRENCY": "2"}),
        patch("ifm_miles.rollouts.grpo_udrl_rollout._get_tokenizer", return_value=object()),
        patch("ifm_miles.rollouts.grpo_udrl_rollout._process_sample", new=fake_process),
    ):
        result = asyncio.run(
            _generate_rollout_async(SimpleNamespace(rollout_batch_size=2), DataSource())
        )

    assert maximum_active == 2
    assert [len(group) for group in result] == [2, 2]
