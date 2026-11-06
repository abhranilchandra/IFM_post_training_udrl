from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ifm_miles.prompts import exact_math_prompt
from ifm_miles.substep_masking import IGNORE_INDEX, TokenizerLike, encode
from ifm_miles.teacher import simple_split

TRAINING_VARIANT_NOCARRY = "first_error_splice_sft"
TRAINING_VARIANT_CARRY = "first_error_splice_carry_sft"

SPLICE_SYSTEM_PROMPT = (
    "You are a strict math teacher. Find only the earliest mathematically wrong "
    "or unsupported continuation step, return strict JSON, and do not include "
    "any prose outside JSON."
)


@dataclass(frozen=True)
class FirstErrorSpliceParts:
    has_error: bool
    correct_prefix_substeps: tuple[str, ...]
    first_incorrect_substep: str
    corrected_substep: str
    remaining_student_substeps: tuple[str, ...]
    remaining_student_text: str
    why_wrong: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_error": self.has_error,
            "correct_prefix_substeps": list(self.correct_prefix_substeps),
            "first_incorrect_substep": self.first_incorrect_substep,
            "corrected_substep": self.corrected_substep,
            "remaining_student_substeps": list(self.remaining_student_substeps),
            "remaining_student_text": self.remaining_student_text,
            "why_wrong": self.why_wrong,
        }


@dataclass(frozen=True)
class FirstErrorSpliceTarget:
    target_solution: str
    has_correction: bool
    correction_source: str
    carry_update_segment: str
    copied_tail: str


@dataclass(frozen=True)
class FirstErrorSpliceFeature:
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
    carry_update_segment: str
    copied_tail: str

    @property
    def total_length(self) -> int:
        return len(self.input_ids)


def _clean_piece(text: Any) -> str:
    return str(text or "").strip()


def _coerce_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [_clean_piece(value)] if _clean_piece(value) else []
    if isinstance(value, (list, tuple)):
        return [_clean_piece(item) for item in value if _clean_piece(item)]
    return [_clean_piece(value)] if _clean_piece(value) else []


def join_solution_parts(*parts: str) -> str:
    clean = [_clean_piece(part) for part in parts if _clean_piece(part)]
    return "\n".join(clean).strip()


def prompt_with_accepted_prefix(prompt: str, accepted_prefix: str | None) -> str:
    accepted_prefix = _clean_piece(accepted_prefix)
    if not accepted_prefix:
        return prompt
    return prompt.rstrip() + "\n" + accepted_prefix + "\n"


def make_teacher_prompt(row: dict[str, Any], use_oracle: bool = True) -> str:
    oracle = _clean_piece(row.get("gold_solution") or row.get("solution")) if use_oracle else ""
    oracle_block = f"\n\nOracle correct solution y_o for checking only:\n{oracle}" if oracle else ""
    accepted_prefix = _clean_piece(row.get("accepted_prefix"))
    continuation = _clean_piece(row.get("student_continuation") or row.get("student_solution"))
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
        "split the continuation into small line-level reasoning substeps. Find the earliest continuation substep "
        "that is mathematically wrong, unsupported, or causes the solution to go off track. "
        "Use the oracle solution only to check and repair reasoning.\n\n"
        "Return exactly one JSON object and no extra text, with this schema:\n"
        "{\n"
        '  "has_error": true,\n'
        '  "correct_prefix_substeps": ["copy each correct continuation substep before the first error exactly"],\n'
        '  "first_incorrect_substep": "copy the earliest incorrect continuation substep exactly",\n'
        '  "corrected_substep": "write one corrected replacement substep, concise and self-contained",\n'
        '  "remaining_student_substeps": ["copy every continuation substep after the first incorrect substep exactly, even if later steps are wrong"],\n'
        '  "why_wrong": "brief reason"\n'
        "}\n\n"
        "If the continuation has no error, return:\n"
        "{\n"
        '  "has_error": false,\n'
        '  "correct_prefix_substeps": ["copy the full continuation as substeps"],\n'
        '  "first_incorrect_substep": "",\n'
        '  "corrected_substep": "",\n'
        '  "remaining_student_substeps": [],\n'
        '  "why_wrong": ""\n'
        "}\n\n"
        "Rules:\n"
        "- Do not include a final_answer field.\n"
        "- Do not append any teacher, oracle, or gold final answer.\n"
        "- If a final-answer line already appears after the first error in the student continuation, copy it only as part of remaining_student_substeps.\n"
        "- The prefix list must contain only correct continuation reasoning after the accepted prefix.\n"
        "- corrected_substep must repair only the first incorrect substep and must not contain feedback or explanation.\n"
        "- remaining_student_substeps must be copied from the student continuation after the first incorrect substep, unchanged.\n"
        "- Prefer strict correctness over being generous to the student.\n\n"
        f"Problem x:\n{row.get('problem', '')}\n\n"
        f"{accepted_block}"
        f"{continuation_label}:\n{continuation}{oracle_block}"
    )


def has_teacher_schema(obj: dict[str, Any]) -> bool:
    if not obj.get("_parse_ok", True):
        return False
    if "has_error" not in obj:
        return False
    if "correct_prefix_substeps" not in obj:
        return False
    if bool(obj.get("has_error", False)):
        return "corrected_substep" in obj or "first_incorrect_substep" in obj
    return True


def _tail_after_first_error(student_continuation: str, first_incorrect_substep: str) -> str:
    continuation = str(student_continuation or "")
    needle = str(first_incorrect_substep or "")
    if not continuation.strip() or not needle.strip():
        return ""
    pos = continuation.find(needle)
    if pos < 0:
        return ""
    return continuation[pos + len(needle) :].strip()


def normalize_teacher_response(
    obj: dict[str, Any], student_continuation: str
) -> FirstErrorSpliceParts:
    prefix = _coerce_list(obj.get("correct_prefix_substeps"))
    has_error = bool(obj.get("has_error", False))
    original = _clean_piece(obj.get("first_incorrect_substep"))
    corrected = _clean_piece(obj.get("corrected_substep"))
    remaining = _coerce_list(obj.get("remaining_student_substeps"))
    tail_text = "\n".join(remaining).strip()

    if has_error:
        reconstructed_tail = _tail_after_first_error(student_continuation, original)
        if reconstructed_tail:
            tail_text = reconstructed_tail
        elif not remaining:
            split_steps = simple_split(student_continuation)
            try:
                first_idx = split_steps.index(original)
                remaining = split_steps[first_idx + 1 :]
            except ValueError:
                remaining = []
            tail_text = "\n".join(remaining).strip()
    else:
        if not prefix:
            prefix = simple_split(student_continuation)
        original = ""
        corrected = ""
        remaining = []
        tail_text = ""

    return FirstErrorSpliceParts(
        has_error=has_error,
        correct_prefix_substeps=tuple(prefix),
        first_incorrect_substep=original,
        corrected_substep=corrected,
        remaining_student_substeps=tuple(remaining),
        remaining_student_text=tail_text,
        why_wrong=_clean_piece(obj.get("why_wrong")),
    )


def parts_to_substeps(parts: FirstErrorSpliceParts) -> list[dict[str, Any]]:
    substeps: list[dict[str, Any]] = []
    for text in parts.correct_prefix_substeps:
        substeps.append(
            {
                "substep_id": len(substeps) + 1,
                "student_substep": text,
                "is_correct": True,
                "corrected_substep": text,
                "feedback": "",
            }
        )
    if parts.has_error and (parts.first_incorrect_substep or parts.corrected_substep):
        substeps.append(
            {
                "substep_id": len(substeps) + 1,
                "student_substep": parts.first_incorrect_substep or parts.corrected_substep,
                "is_correct": False,
                "corrected_substep": parts.corrected_substep or parts.first_incorrect_substep,
                "feedback": parts.why_wrong,
            }
        )
    for text in parts.remaining_student_substeps:
        substeps.append(
            {
                "substep_id": len(substeps) + 1,
                "student_substep": text,
                "is_correct": True,
                "corrected_substep": text,
                "feedback": "copied unchanged after first correction",
                "is_copied_tail": True,
            }
        )
    return substeps


def _parts_from_row(row: dict[str, Any]) -> FirstErrorSpliceParts:
    raw = row.get("splice_parts")
    if isinstance(raw, FirstErrorSpliceParts):
        return raw
    if isinstance(raw, dict):
        return FirstErrorSpliceParts(
            has_error=bool(raw.get("has_error", False)),
            correct_prefix_substeps=tuple(_coerce_list(raw.get("correct_prefix_substeps"))),
            first_incorrect_substep=_clean_piece(raw.get("first_incorrect_substep")),
            corrected_substep=_clean_piece(raw.get("corrected_substep")),
            remaining_student_substeps=tuple(_coerce_list(raw.get("remaining_student_substeps"))),
            remaining_student_text=_clean_piece(raw.get("remaining_student_text")),
            why_wrong=_clean_piece(raw.get("why_wrong")),
        )

    substeps = row.get("substeps") or []
    prefix: list[str] = []
    remaining: list[str] = []
    found_error = False
    original = ""
    corrected = ""
    why_wrong = ""
    for step in substeps:
        if not isinstance(step, dict):
            continue
        student = _clean_piece(step.get("student_substep"))
        replacement = _clean_piece(step.get("corrected_substep") or student)
        if not found_error and bool(step.get("is_correct", False)):
            if student:
                prefix.append(student)
            continue
        if not found_error:
            found_error = True
            original = student
            corrected = replacement
            why_wrong = _clean_piece(step.get("feedback"))
            continue
        if student:
            remaining.append(student)

    return FirstErrorSpliceParts(
        has_error=found_error,
        correct_prefix_substeps=tuple(prefix),
        first_incorrect_substep=original,
        corrected_substep=corrected,
        remaining_student_substeps=tuple(remaining),
        remaining_student_text="\n".join(remaining).strip(),
        why_wrong=why_wrong,
    )


def build_target_solution(row: dict[str, Any]) -> FirstErrorSpliceTarget:
    parts = _parts_from_row(row)
    prefix_text = "\n".join(parts.correct_prefix_substeps).strip()

    if parts.has_error:
        correction = parts.corrected_substep or parts.first_incorrect_substep
        copied_tail = (
            parts.remaining_student_text or "\n".join(parts.remaining_student_substeps).strip()
        )
        target = join_solution_parts(prefix_text, correction, copied_tail)
        carry_update_segment = join_solution_parts(prefix_text, correction)
        return FirstErrorSpliceTarget(
            target_solution=target,
            has_correction=bool(correction),
            correction_source="splice_parts.corrected_substep",
            carry_update_segment=carry_update_segment,
            copied_tail=copied_tail,
        )

    target = prefix_text or _clean_piece(
        row.get("student_continuation") or row.get("student_solution")
    )
    return FirstErrorSpliceTarget(
        target_solution=target,
        has_correction=False,
        correction_source="none",
        carry_update_segment="",
        copied_tail="",
    )


def build_feature(
    row: dict[str, Any], tokenizer: TokenizerLike, max_seq_length: int
) -> FirstErrorSpliceFeature:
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

    return FirstErrorSpliceFeature(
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
        carry_update_segment=target.carry_update_segment,
        copied_tail=target.copied_tail,
    )


def to_miles_record(
    row: dict[str, Any], feature: FirstErrorSpliceFeature, training_variant: str
) -> dict[str, Any]:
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
                "ifm_training_variant": training_variant,
            },
            "target_solution": feature.target_solution,
            "target_solution_chars": len(feature.target_solution),
            "has_correction": feature.has_correction,
            "correction_source": feature.correction_source,
            "carry_update_segment": feature.carry_update_segment,
            "copied_tail": feature.copied_tail,
            "problem_id": row.get("problem_id"),
            "generation_id": row.get("generation_id"),
            "problem": row.get("problem"),
            "accepted_prefix": row.get("accepted_prefix"),
            "student_continuation": row.get("student_continuation"),
            "num_substeps": row.get("num_substeps", len(row.get("substeps", []))),
            "num_incorrect_substeps": row.get("num_incorrect_substeps"),
            "teacher_correction_schema": row.get("teacher_correction_schema"),
            "teacher_used_oracle_solution": row.get("teacher_used_oracle_solution"),
            "training_variant": training_variant,
        },
    }
