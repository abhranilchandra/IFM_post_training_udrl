from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ifm_miles.full_corrected_solution import clean_target_step, is_final_answer_fragment
from ifm_miles.prompts import exact_math_prompt
from ifm_miles.substep_masking import IGNORE_INDEX, TokenizerLike, encode
from ifm_miles.teacher import simple_split

TRAINING_VARIANT = "first_error_no_answer_sft"

NO_ANSWER_SYSTEM_PROMPT = (
    "You are a strict math teacher. Find only the earliest mathematically wrong "
    "or unsupported continuation step, return strict JSON, and do not include "
    "final answers or prose outside JSON."
)

BOXED_RE = re.compile(r"\\boxed\s*\{", flags=re.IGNORECASE)


@dataclass(frozen=True)
class FirstErrorNoAnswerTarget:
    target_solution: str
    has_correction: bool
    correction_source: str


@dataclass(frozen=True)
class FirstErrorNoAnswerFeature:
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    loss_token_count: int
    full_target_token_count: int
    response_length: int
    loss_mask: list[int]
    first_loss_index: int
    target_solution: str
    has_correction: bool
    correction_source: str

    @property
    def total_length(self) -> int:
        return len(self.input_ids)


def join_solution_parts(*parts: str) -> str:
    clean = [str(part).strip() for part in parts if str(part or "").strip()]
    return "\n".join(clean).strip()


def prompt_with_accepted_prefix(prompt: str, accepted_prefix: str | None) -> str:
    accepted_prefix = str(accepted_prefix or "").strip()
    if not accepted_prefix:
        return prompt
    return prompt.rstrip() + "\n" + accepted_prefix + "\n"


def make_teacher_prompt(row: dict[str, Any], use_oracle: bool = True) -> str:
    oracle = (
        str(row.get("gold_solution") or row.get("solution") or "").strip() if use_oracle else ""
    )
    oracle_block = f"\n\nOracle correct solution y_o for checking only:\n{oracle}" if oracle else ""
    accepted_prefix = str(row.get("accepted_prefix") or "").strip()
    continuation = str(row.get("student_continuation") or row.get("student_solution") or "").strip()
    accepted_block = (
        "Accepted corrected prefix y_c. Treat this as fixed context and do not rewrite it:\n"
        f"{accepted_prefix}\n\n"
        if accepted_prefix
        else ""
    )
    continuation_label = (
        "Student continuation after y_c" if accepted_prefix else "Student solution y_pi"
    )
    return (
        "We are training an online math correction model.\n"
        "Given a math problem, an optional already accepted corrected prefix, and a student continuation, "
        "find the earliest continuation substep that is mathematically wrong, unsupported, or causes the solution to go off track. "
        "Use the oracle solution only to check and repair reasoning. Do not give or copy the final answer.\n\n"
        "Return exactly one JSON object and no extra text, with this schema:\n"
        "{\n"
        '  "has_error": true,\n'
        '  "correct_prefix_substeps": ["copy each correct continuation substep before the first error exactly"],\n'
        '  "first_incorrect_substep": "copy the earliest incorrect continuation substep exactly",\n'
        '  "corrected_substep": "write one corrected replacement substep, concise and self-contained",\n'
        '  "why_wrong": "brief reason"\n'
        "}\n\n"
        "If the continuation has no error, return:\n"
        "{\n"
        '  "has_error": false,\n'
        '  "correct_prefix_substeps": ["copy the continuation as substeps"],\n'
        '  "first_incorrect_substep": "",\n'
        '  "corrected_substep": "",\n'
        '  "why_wrong": ""\n'
        "}\n\n"
        "Rules:\n"
        "- Do not include a final_answer field.\n"
        "- Do not write a final answer line in corrected_substep.\n"
        "- The prefix list must contain only correct continuation reasoning after the accepted prefix.\n"
        "- corrected_substep must not contain feedback or explanation.\n"
        "- Prefer strict correctness over being generous to the student.\n\n"
        f"Problem x:\n{row.get('problem', '')}\n\n"
        f"{accepted_block}"
        f"{continuation_label}:\n{continuation}{oracle_block}"
    )


def has_teacher_schema(obj: dict[str, Any]) -> bool:
    if not obj.get("_parse_ok", True):
        return False
    return any(
        key in obj
        for key in (
            "has_error",
            "correct_prefix_substeps",
            "first_incorrect_substep",
            "corrected_substep",
        )
    )


def normalize_teacher_response(
    obj: dict[str, Any], student_continuation: str
) -> list[dict[str, Any]]:
    prefix = obj.get("correct_prefix_substeps") or []
    if isinstance(prefix, str):
        prefix = [prefix]

    clean: list[dict[str, Any]] = []
    for text in prefix:
        text = clean_target_step(str(text or "").strip())
        if not text or _is_final_answer_text(text):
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
    original = clean_target_step(str(obj.get("first_incorrect_substep") or "").strip())
    corrected = clean_target_step(str(obj.get("corrected_substep") or "").strip())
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
        for idx, part in enumerate(simple_split(student_continuation), start=1)
    ]


def _is_final_answer_text(text: str) -> bool:
    clean = str(text or "").strip()
    return is_final_answer_fragment(clean) or BOXED_RE.search(clean) is not None


def _is_teacher_final_answer_step(step: dict[str, Any]) -> bool:
    feedback = str(step.get("feedback") or "").strip().lower()
    student = str(step.get("student_substep") or "").strip()
    corrected = str(step.get("corrected_substep") or "").strip()
    return (
        feedback == "teacher final answer"
        or _is_final_answer_text(student)
        or _is_final_answer_text(corrected)
    )


def build_target_solution(row: dict[str, Any]) -> FirstErrorNoAnswerTarget:
    """Build a correction target with no final-answer supervision.

    The target is only the correct continuation prefix plus the first corrected
    non-final-answer error. Existing accepted prefix is prompt context and is
    not included in the loss target.
    """

    parts: list[str] = []
    for step_index, step in enumerate(row.get("substeps", [])):
        if _is_teacher_final_answer_step(step):
            continue

        if bool(step.get("is_correct", False)):
            text = clean_target_step(step.get("student_substep"))
            if text and not _is_final_answer_text(text):
                parts.append(text)
            continue

        corrected = clean_target_step(step.get("corrected_substep") or step.get("student_substep"))
        if corrected and not _is_final_answer_text(corrected):
            parts.append(corrected)
            return FirstErrorNoAnswerTarget(
                target_solution="\n".join(parts).strip(),
                has_correction=True,
                correction_source=f"substeps[{step_index}].corrected_substep",
            )
        break

    return FirstErrorNoAnswerTarget(
        target_solution="", has_correction=False, correction_source="none"
    )


def build_feature(
    row: dict[str, Any], tokenizer: TokenizerLike, max_seq_length: int
) -> FirstErrorNoAnswerFeature:
    target = build_target_solution(row)
    prompt = str(row.get("prompt") or exact_math_prompt(str(row.get("problem") or "")))
    prompt_ids = encode(prompt, tokenizer)
    target_ids = encode(target.target_solution, tokenizer) if target.target_solution else []
    eos = tokenizer.eos_token_id
    if eos is not None and target_ids:
        target_ids.append(eos)

    input_ids = prompt_ids + target_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + list(target_ids)

    if len(input_ids) > max_seq_length:
        input_ids = input_ids[:max_seq_length]
        labels = labels[:max_seq_length]

    full_loss_mask = [0 if label == IGNORE_INDEX else 1 for label in labels]
    loss_token_count = sum(full_loss_mask)
    full_target_token_count = loss_token_count
    if loss_token_count > 0:
        first_loss_index = full_loss_mask.index(1)
        response_loss_mask = full_loss_mask[first_loss_index:]
        response_length = len(input_ids) - first_loss_index
    else:
        first_loss_index = len(input_ids)
        response_loss_mask = []
        response_length = 0

    return FirstErrorNoAnswerFeature(
        input_ids=input_ids,
        attention_mask=[1] * len(input_ids),
        labels=labels,
        loss_token_count=loss_token_count,
        full_target_token_count=full_target_token_count,
        response_length=response_length,
        loss_mask=response_loss_mask,
        first_loss_index=first_loss_index,
        target_solution=target.target_solution,
        has_correction=target.has_correction and loss_token_count > 0,
        correction_source=target.correction_source,
    )


def to_miles_record(row: dict[str, Any], feature: FirstErrorNoAnswerFeature) -> dict[str, Any]:
    return {
        "prompt": row.get("prompt") or exact_math_prompt(str(row.get("problem") or "")),
        "metadata": {
            "tokens": feature.input_ids,
            "response_length": feature.response_length,
            "loss_mask": feature.loss_mask,
            "loss_token_count": feature.loss_token_count,
            "full_target_token_count": feature.full_target_token_count,
            "first_loss_index": feature.first_loss_index,
            "total_length": feature.total_length,
            "train_metadata": {
                "ifm_loss_denominator": max(feature.full_target_token_count, 1),
                "ifm_full_target_token_count": feature.full_target_token_count,
                "ifm_loss_token_count": feature.loss_token_count,
                "ifm_training_variant": TRAINING_VARIANT,
            },
            "target_solution": feature.target_solution,
            "target_solution_chars": len(feature.target_solution),
            "has_correction": feature.has_correction,
            "correction_source": feature.correction_source,
            "problem_id": row.get("problem_id"),
            "generation_id": row.get("generation_id"),
            "problem": row.get("problem"),
            "accepted_prefix": row.get("accepted_prefix"),
            "student_continuation": row.get("student_continuation"),
            "num_substeps": row.get("num_substeps", len(row.get("substeps", []))),
            "num_incorrect_substeps": row.get("num_incorrect_substeps"),
            "teacher_correction_schema": row.get("teacher_correction_schema"),
            "teacher_used_oracle_solution": row.get("teacher_used_oracle_solution"),
            "training_variant": TRAINING_VARIANT,
        },
    }
