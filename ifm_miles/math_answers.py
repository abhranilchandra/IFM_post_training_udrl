"""Shared extraction and equivalence helpers for math final answers."""

from __future__ import annotations

import re
from typing import Any


FINAL_TAG_RE = re.compile(
    r"<final_answer>\s*(.*?)\s*</final_answer>", flags=re.IGNORECASE | re.DOTALL
)
BOXED_COMMAND_RE = re.compile(r"\\boxed\b", flags=re.IGNORECASE)
FINAL_LINE_RE = re.compile(
    r"(?:final\s*answer|answer|####)\s*(?:is|=|:)?\s*([^\n]+)",
    flags=re.IGNORECASE,
)


def _is_escaped(text: str, index: int) -> bool:
    backslashes = 0
    index -= 1
    while index >= 0 and text[index] == "\\":
        backslashes += 1
        index -= 1
    return backslashes % 2 == 1


def _balanced_brace_content(text: str, open_index: int) -> tuple[str, int] | None:
    if open_index >= len(text) or text[open_index] != "{":
        return None
    depth = 0
    for index in range(open_index, len(text)):
        char = text[index]
        if char == "{" and not _is_escaped(text, index):
            depth += 1
        elif char == "}" and not _is_escaped(text, index):
            depth -= 1
            if depth == 0:
                return text[open_index + 1 : index], index + 1
    return None


def _unbraced_box_content(text: str, start: int) -> str:
    """Handle uncommon MATH rows such as ``\boxed 9``."""
    tail = text[start:].lstrip()
    if not tail:
        return ""
    match = re.match(r"([+-]?(?:\d+(?:\.\d+)?|\\[A-Za-z]+|[A-Za-z]+))", tail)
    return match.group(1).strip() if match else ""


def boxed_answers(text: str | None) -> list[str]:
    if not text:
        return []
    raw = str(text)
    answers: list[str] = []
    for match in BOXED_COMMAND_RE.finditer(raw):
        cursor = match.end()
        while cursor < len(raw) and raw[cursor].isspace():
            cursor += 1
        if cursor < len(raw) and raw[cursor] == "{":
            parsed = _balanced_brace_content(raw, cursor)
            if parsed is not None and parsed[0].strip():
                answers.append(parsed[0].strip())
        else:
            answer = _unbraced_box_content(raw, cursor)
            if answer:
                answers.append(answer)
    return answers


def _clean_final_line(candidate: str) -> str:
    candidate = candidate.strip()
    candidate = re.split(r"\s*(?:I hope|Therefore|Thus)\b", candidate, maxsplit=1)[0].strip()
    candidate = candidate.rstrip()
    if candidate.endswith(".") and not re.search(r"\d\.\d+\.$", candidate):
        candidate = candidate[:-1].rstrip()
    if len(candidate) >= 2 and candidate.startswith("$") and candidate.endswith("$"):
        candidate = candidate[1:-1].strip()
    return candidate


def extract_final_answer(text: str | None) -> str:
    if not text:
        return ""
    raw = str(text)
    tags = FINAL_TAG_RE.findall(raw)
    if tags:
        return tags[-1].strip()
    boxed = boxed_answers(raw)
    if boxed:
        return boxed[-1]
    # Do not reinterpret an empty or malformed box as a plain final-answer
    # sentence; doing so can feed the whole broken LaTeX tail to math-verify.
    if BOXED_COMMAND_RE.search(raw):
        return ""
    finals = FINAL_LINE_RE.findall(raw)
    if finals:
        return _clean_final_line(finals[-1])
    return ""


def best_gold_answer(row: dict[str, Any]) -> str:
    for key in ("gold_answer", "answer", "label"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    for key in ("gold_solution", "solution"):
        answer = extract_final_answer(row.get(key))
        if answer:
            return answer
    return ""


def normalize_answer(text: str | None) -> str:
    if text is None:
        return ""
    normalized = str(text).strip()
    normalized = normalized.replace("\\left", "").replace("\\right", "")
    normalized = normalized.replace("$", "")
    normalized = re.sub(r"\s+", "", normalized)
    return normalized.rstrip(".")


def normalized_answers_match(prediction: str | None, target: str | None) -> bool:
    if not prediction or not target:
        return False
    return normalize_answer(prediction) == normalize_answer(target)


def answers_match(prediction: str, target: str) -> bool:
    if not prediction or not target:
        return False
    try:
        from math_verify import parse, verify

        # Keep each extracted answer as one parse unit. Bare parsing can reduce
        # structured answers such as ``(3, pi/2)`` to their first scalar and
        # incorrectly accept a prediction of ``3``.
        parsed_prediction = parse(r"\boxed{" + str(prediction).strip() + "}")
        parsed_target = parse(r"\boxed{" + str(target).strip() + "}")
        if parsed_prediction and parsed_target and verify(parsed_prediction, parsed_target):
            return True
    except Exception:
        pass
    return normalized_answers_match(prediction, target)
