from __future__ import annotations

import json
import os
import re
from typing import Any

JSON_OBJECT_RE = re.compile(r"\{.*\}", flags=re.DOTALL)
INVALID_JSON_BACKSLASH_RE = re.compile(r"(?<!\\)\\(?![\"\\/nrtu])")

DEFAULT_SYSTEM_PROMPT = "You are a careful math teacher. Verify solution substeps, correct only incorrect substeps, and return strict JSON."

FIRST_ERROR_SYSTEM_PROMPT = (
    "You are a strict math teacher. Find only the earliest mathematically wrong or unsupported step, "
    "return strict JSON, and do not include any prose outside JSON."
)


def make_teacher_prompt(row: dict[str, Any], use_oracle: bool = True) -> str:
    mode = (
        str(row.get("teacher_prompt_mode") or "").strip().lower()
        or os.environ.get("IFM_TEACHER_PROMPT_MODE", "substeps").strip().lower()
    )
    if mode in {"first_error", "first_error_strict", "strict_first_error"}:
        return make_first_error_prompt(row, use_oracle=use_oracle)

    oracle = str(row.get("gold_solution") or "").strip() if use_oracle else ""
    oracle_block = (
        f"\n\nHuman/oracle solution you may use for checking:\n{oracle}" if oracle else ""
    )
    final_answer_correct = row.get("final_answer_correct")
    final_answer_block = (
        "\n\nFinal-answer check computed before substep localization:\n"
        f"- check_method: {row.get('final_answer_check_method', 'unknown')}\n"
        f"- final_answer_correct: {final_answer_correct}\n"
        f"- parsed_gold_solution: {row.get('parsed_solution')}\n"
        f"- parsed_student_solution: {row.get('parsed_generated_solution')}\n"
        f"- parsing_failure: {row.get('parsing_failure')}\n"
        f"- verification_error: {row.get('verification_error')}"
    )
    return (
        "A student solved a math problem. Split the student's solution into substeps using line breaks and sentence-final periods. "
        "For each substep, verify whether it is mathematically correct and useful for solving the problem. "
        "Use the final-answer check as a global signal, but still inspect the reasoning step by step.\n\n"
        "Return exactly one JSON object with this schema and no extra text:\n"
        "{\n"
        '  "substeps": [\n'
        "    {\n"
        '      "substep_id": 1,\n'
        '      "student_substep": "copy the student substep exactly",\n'
        '      "is_correct": true,\n'
        '      "corrected_substep": "if correct, copy student_substep exactly; if incorrect, write only the corrected substep in similar style",\n'
        '      "feedback": "if correct, empty string; if incorrect, explain what was wrong and how you fixed it"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "Rules:\n"
        "- Keep substep_id as 1, 2, 3, ... in solution order.\n"
        "- For correct substeps, corrected_substep must equal student_substep and feedback must be empty.\n"
        "- For incorrect substeps, corrected_substep must contain only the corrected step, no explanation.\n"
        "- Put the explanation only in feedback.\n"
        "- Do not merge all steps into one string.\n"
        f"\nProblem:\n{row.get('problem', '')}{final_answer_block}\n\nStudent solution:\n{row.get('student_solution', '')}{oracle_block}"
    )


def make_first_error_prompt(row: dict[str, Any], use_oracle: bool = True) -> str:
    """Strict prompt for the debug overfit run.

    It asks for only the correct prefix and the first wrong substep. This keeps
    teacher work small and makes the SFT target easy to inspect.
    """

    oracle = (
        str(row.get("gold_solution") or row.get("solution") or "").strip() if use_oracle else ""
    )
    oracle_block = f"\n\nOracle correct solution y_o:\n{oracle}" if oracle else ""
    answer = str(row.get("gold_answer") or row.get("answer") or "").strip()
    answer_block = f"\nGold final answer: {answer}" if answer else ""
    return (
        "We are debugging an online math SFT pipeline.\n"
        "Given a math problem and a student's solution, split the solution mentally into small reasoning substeps. "
        "Find the earliest substep that is mathematically wrong, unsupported, or causes the solution to go off track. "
        "Do not localize later errors. Do not rewrite the whole solution.\n\n"
        "Return exactly one JSON object and no extra text, with this schema:\n"
        "{\n"
        '  "has_error": true,\n'
        '  "correct_prefix_substeps": ["copy each correct student substep before the first error exactly"],\n'
        '  "first_incorrect_substep": "copy the earliest incorrect student substep exactly",\n'
        '  "corrected_substep": "write one corrected replacement substep, concise and self-contained",\n'
        '  "why_wrong": "brief reason",\n'
        '  "final_answer": "the final answer only, no prose"\n'
        "}\n\n"
        "If the student's solution has no error, return:\n"
        "{\n"
        '  "has_error": false,\n'
        '  "correct_prefix_substeps": ["copy the full student solution as substeps"],\n'
        '  "first_incorrect_substep": "",\n'
        '  "corrected_substep": "",\n'
        '  "why_wrong": "",\n'
        '  "final_answer": "the final answer only, no prose"\n'
        "}\n\n"
        "Rules:\n"
        "- The prefix must contain only correct student reasoning that appears before the first error.\n"
        "- corrected_substep must not contain feedback or explanation.\n"
        "- final_answer should come from the teacher/oracle/gold answer when available.\n"
        "- Prefer strict correctness over being generous to the student.\n\n"
        f"Problem x:\n{row.get('problem', '')}{answer_block}\n\n"
        f"Student solution y_pi:\n{row.get('student_solution', '')}{oracle_block}"
    )


def extract_json(text: str) -> dict[str, Any]:
    def parsed(value: Any) -> dict[str, Any]:
        if isinstance(value, dict):
            value.setdefault("_parse_ok", True)
            return value
        return {
            "substeps": [],
            "raw_text": text,
            "_parse_ok": False,
            "_parse_error": "json_root_not_object",
        }

    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        return parsed(json.loads(text))
    except json.JSONDecodeError:
        pass
    repaired_text = INVALID_JSON_BACKSLASH_RE.sub(r"\\\\", text)
    if repaired_text != text:
        try:
            return parsed(json.loads(repaired_text))
        except json.JSONDecodeError:
            pass
    match = JSON_OBJECT_RE.search(text)
    if match:
        json_text = match.group(0)
        try:
            return parsed(json.loads(json_text))
        except json.JSONDecodeError:
            pass
        repaired_json_text = INVALID_JSON_BACKSLASH_RE.sub(r"\\\\", json_text)
        if repaired_json_text != json_text:
            try:
                return parsed(json.loads(repaired_json_text))
            except json.JSONDecodeError:
                pass
    return {
        "substeps": [],
        "raw_text": text,
        "_parse_ok": False,
        "_parse_error": "no_parseable_json_object",
    }


def has_teacher_schema(obj: dict[str, Any]) -> bool:
    if not obj.get("_parse_ok", True):
        return False
    if "substeps" in obj:
        return True
    return any(
        key in obj
        for key in (
            "has_error",
            "correct_prefix_substeps",
            "first_incorrect_substep",
            "corrected_substep",
            "final_answer",
        )
    )


def simple_split(solution: str) -> list[str]:
    chunks: list[str] = []
    for line in solution.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = re.split(r"(?<=[.!?])\s+", line)
        chunks.extend(part.strip() for part in parts if part.strip())
    return chunks or ([solution.strip()] if solution.strip() else [])


def normalize_substeps(obj: dict[str, Any], student_solution: str) -> list[dict[str, Any]]:
    if "has_error" in obj or "correct_prefix_substeps" in obj or "first_incorrect_substep" in obj:
        return normalize_first_error(obj, student_solution)

    raw_steps = obj.get("substeps") or []
    if isinstance(raw_steps, dict):
        raw_steps = [raw_steps]
    clean: list[dict[str, Any]] = []
    for idx, step in enumerate(raw_steps, start=1):
        if not isinstance(step, dict):
            continue
        student = str(step.get("student_substep") or "").strip()
        corrected = str(step.get("corrected_substep") or "").strip()
        is_correct = bool(step.get("is_correct", corrected == student))
        if not student and corrected:
            student = corrected
        if is_correct:
            corrected = student
        clean.append(
            {
                "substep_id": int(step.get("substep_id") or idx),
                "student_substep": student,
                "is_correct": is_correct,
                "corrected_substep": corrected,
                "feedback": "" if is_correct else str(step.get("feedback") or "").strip(),
            }
        )
    if clean:
        return clean
    return [
        {
            "substep_id": idx,
            "student_substep": part,
            "is_correct": True,
            "corrected_substep": part,
            "feedback": "",
        }
        for idx, part in enumerate(simple_split(student_solution), start=1)
    ]


def normalize_first_error(obj: dict[str, Any], student_solution: str) -> list[dict[str, Any]]:
    prefix = obj.get("correct_prefix_substeps") or []
    if isinstance(prefix, str):
        prefix = [prefix]
    clean: list[dict[str, Any]] = []
    for idx, text in enumerate(prefix, start=1):
        text = str(text or "").strip()
        if not text:
            continue
        clean.append(
            {
                "substep_id": len(clean) + 1,
                "student_substep": text,
                "is_correct": True,
                "corrected_substep": text,
                "feedback": "",
            }
        )

    has_error = bool(obj.get("has_error", False))
    original = str(obj.get("first_incorrect_substep") or "").strip()
    corrected = str(obj.get("corrected_substep") or "").strip()
    if has_error and (original or corrected):
        clean.append(
            {
                "substep_id": len(clean) + 1,
                "student_substep": original or corrected,
                "is_correct": False,
                "corrected_substep": corrected or original,
                "feedback": str(obj.get("why_wrong") or "").strip(),
            }
        )

    final_answer = str(obj.get("final_answer") or "").strip()
    if final_answer:
        clean.append(
            {
                "substep_id": len(clean) + 1,
                "student_substep": "Final Answer:",
                "is_correct": False,
                "corrected_substep": f"Final Answer: The final answer is $\\boxed{{{final_answer}}}$. I hope it is correct.",
                "feedback": "teacher final answer",
            }
        )

    if clean:
        return clean
    return [
        {
            "substep_id": idx,
            "student_substep": part,
            "is_correct": True,
            "corrected_substep": part,
            "feedback": "",
        }
        for idx, part in enumerate(simple_split(student_solution), start=1)
    ]
