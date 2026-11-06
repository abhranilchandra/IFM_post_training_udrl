from concurrent.futures import ThreadPoolExecutor

from ifm_miles.rollouts.substep_masked_rollout import _verify_student_final_answer


def test_math_verify_works_in_rollout_worker_thread(monkeypatch):
    monkeypatch.setenv("IFM_ENABLE_STUDENT_MATH_VERIFY", "1")
    row = {
        "solution": r"The answer is \boxed{160000}.",
        "student_solution": r"Since \(20^4=160000\), the answer is \boxed{20^4}.",
    }

    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(_verify_student_final_answer, row).result()

    assert result["math_verify_available"] is True
    assert result["parsing_failure"] is False
    assert result["verification_error"] is None
    assert result["final_answer_correct"] is True


def test_online_verifier_records_normalized_fallback_for_symbolic_formatting(monkeypatch):
    monkeypatch.setenv("IFM_ENABLE_STUDENT_MATH_VERIFY", "1")
    row = {
        "gold_answer": r"6r^2-4r-24",
        "student_solution": r"Final Answer: \boxed{6r^2 - 4r - 24}",
    }

    result = _verify_student_final_answer(row)

    assert result["fallback_exact_answer_match"] is False
    assert result["fallback_normalized_answer_match"] is True
