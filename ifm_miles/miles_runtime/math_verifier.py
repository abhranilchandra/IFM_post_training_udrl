from __future__ import annotations

import os
import sys
from typing import Any

from ifm_miles.math_answers import (
    best_gold_answer,
    extract_final_answer,
    normalized_answers_match,
)


TRAINING_REWARD_VERIFICATION_METHOD = (
    "ifm_miles.miles_runtime.math_verifier.verify_final_answer+exact_normalized_fallbacks"
)


def final_answer_check_is_correct(
    check: dict[str, Any],
    *,
    fallback_exact: bool = True,
    fallback_normalized: bool = True,
) -> bool:
    """Apply the same acceptance rule used by the on-policy reward path."""
    if check.get("final_answer_correct"):
        return True
    if fallback_normalized and check.get("fallback_normalized_answer_match"):
        return True
    if fallback_exact and check.get("fallback_exact_answer_match"):
        return True
    return False


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return int(value)


def _parse_answer(text: str | None) -> Any | None:
    if text and len(text) > 100_000:
        text = text[:100_000]
    try:
        current_limit = sys.get_int_max_str_digits()
        if current_limit < 10_000:
            sys.set_int_max_str_digits(10_000)
    except Exception:
        pass

    try:
        from math_verify import parse

        # `parse()` applies its own extraction rules. Passing a bare mixed
        # number such as `3\frac{1}{3}` can make it extract only the fraction;
        # restoring one box makes the complete extracted answer the parse unit.
        candidate = str(text or "").strip()
        parse_input = r"\boxed{" + candidate + "}" if candidate else ""
        timeout = (
            _env_int("IFM_MATH_VERIFY_PARSE_TIMEOUT_SECONDS", 5)
            if _env_bool("IFM_MATH_VERIFY_INTERNAL_TIMEOUTS", False)
            else None
        )
        parsed = parse(parse_input, parsing_timeout=timeout)
    except Exception:
        return None
    if not parsed:
        return None
    return [item for item in parsed if not isinstance(item, str) or len(item) <= 5_000] or None


def _safe_parsed_string(value: Any | None) -> str | None:
    """Serialize verifier diagnostics without letting pathological SymPy trees abort scoring."""
    if value is None:
        return None
    try:
        return str(value)
    except Exception as exc:
        return f"<unprintable parsed value: {type(exc).__name__}>"


def verify_final_answer(row: dict[str, Any]) -> dict[str, Any]:
    student_solution = str(row.get("student_solution") or "")
    gold_answer = best_gold_answer(row)
    student_answer = extract_final_answer(student_solution)
    result: dict[str, Any] = {
        "verification_method": "math_verify.parse(extracted_final_answer)+verify",
        "math_verify_enabled": _env_bool("IFM_ENABLE_STUDENT_MATH_VERIFY", True),
        "math_verify_available": False,
        "gold_answer": gold_answer,
        "student_final_answer": student_answer,
        "final_answer_correct": False,
        "parsing_failure": True,
        "verification_error": None,
        "parsed_solution": None,
        "parsed_generated_solution": None,
        "fallback_exact_answer_match": bool(
            gold_answer and student_answer and gold_answer.strip() == student_answer.strip()
        ),
        "fallback_normalized_answer_match": normalized_answers_match(student_answer, gold_answer),
    }
    if not result["math_verify_enabled"]:
        result["verification_method"] = "disabled"
        return result

    try:
        import math_verify  # noqa: F401

        result["math_verify_available"] = True
    except Exception as exc:
        result["verification_error"] = f"math_verify import failed: {exc}"
        return result

    gold_parsed = _parse_answer(gold_answer)
    student_parsed = _parse_answer(student_answer)
    result["parsed_solution"] = _safe_parsed_string(gold_parsed)
    result["parsed_generated_solution"] = _safe_parsed_string(student_parsed)
    result["parsing_failure"] = gold_parsed is None or student_parsed is None
    if result["parsing_failure"]:
        return result

    try:
        from math_verify import verify

        timeout = (
            _env_int("IFM_MATH_VERIFY_COMPARE_TIMEOUT_SECONDS", 5)
            if _env_bool("IFM_MATH_VERIFY_INTERNAL_TIMEOUTS", False)
            else None
        )
        result["final_answer_correct"] = bool(
            verify(gold_parsed, student_parsed, timeout_seconds=timeout)
        )
    except Exception as exc:
        result["verification_error"] = str(exc)
    return result
