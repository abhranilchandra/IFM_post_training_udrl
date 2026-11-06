from __future__ import annotations

from ifm_miles.math_answers import (
    answers_match,
    best_gold_answer,
    boxed_answers,
    extract_final_answer,
    normalized_answers_match,
)
from ifm_miles.rollouts.grpo_udrl_rollout import _reward_from_check


def test_extracts_deeply_nested_boxed_latex():
    answer = r"\frac{2\sqrt{35}}{35}"
    solution = rf"After rationalizing, the answer is $\boxed{{{answer}}}$."

    assert boxed_answers(solution) == [answer]
    assert extract_final_answer(solution) == answer


def test_extracts_matrix_with_multiple_brace_levels():
    answer = r"\begin{pmatrix} 1 \\ \frac{2}{3} \end{pmatrix}"

    assert extract_final_answer(rf"Therefore $\boxed{{{answer}}}$.") == answer


def test_final_answer_tag_has_priority_and_is_clean():
    text = r"Earlier: \boxed{1}. <final_answer>\frac{1}{2}</final_answer>"

    assert extract_final_answer(text) == r"\frac{1}{2}"


def test_last_complete_box_is_the_final_answer():
    text = r"First \boxed{1}, corrected to \boxed{2}."

    assert extract_final_answer(text) == "2"


def test_braceless_box_from_math_dataset_is_supported():
    assert extract_final_answer(r"It follows that \boxed 9$.") == "9"


def test_unclosed_box_is_not_returned_as_a_giant_answer():
    assert extract_final_answer(r"The final expression starts \boxed{1 + \boxed{2}") == "2"


def test_empty_box_is_not_reinterpreted_as_a_plain_answer():
    assert extract_final_answer(r"Therefore the answer is $\boxed{}$.") == ""


def test_best_gold_answer_recovers_nested_dataset_answer():
    row = {"solution": r"The result is \boxed{\frac{4\sqrt{35}}{35}}."}

    assert best_gold_answer(row) == r"\frac{4\sqrt{35}}{35}"


def test_normalized_fallback_accepts_only_formatting_differences():
    assert normalized_answers_match(r"\left( 3, \frac{\pi}{2} \right)", r"(3,\frac{\pi}{2})")
    assert not normalized_answers_match("3", "4")


def test_answers_match_preserves_structured_answer_unit():
    assert not answers_match("3", r"\left(3, \frac{\pi}{2}\right)")
    assert answers_match(r"\dfrac{3}{2}", r"\frac{3}{2}")


def test_grpo_reward_uses_normalized_fallback(monkeypatch):
    monkeypatch.setenv("IFM_GRPO_REWARD_FALLBACK_NORMALIZED", "1")
    check = {
        "final_answer_correct": False,
        "fallback_normalized_answer_match": True,
        "fallback_exact_answer_match": False,
    }

    assert _reward_from_check(check) == 1.0
