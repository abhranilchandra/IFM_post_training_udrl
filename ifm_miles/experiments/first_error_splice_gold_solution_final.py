from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ifm_miles.experiments.first_error_splice import (
    SPLICE_SYSTEM_PROMPT,
    build_target_solution as build_splice_target_solution,
    has_teacher_schema,
    join_solution_parts,
    make_teacher_prompt,
    normalize_teacher_response,
    parts_to_substeps,
    prompt_with_accepted_prefix,
)
from ifm_miles.full_corrected_solution import best_gold_answer, clean_target_step, final_answer_line
from ifm_miles.prompts import exact_math_prompt
from ifm_miles.substep_masking import IGNORE_INDEX, TokenizerLike, encode
from ifm_miles.teacher import simple_split

TRAINING_VARIANT_NOCARRY = "first_error_splice_gold_solution_final_sft"
TRAINING_VARIANT_CARRY = "first_error_splice_gold_solution_final_carry_sft"

REFERENCE_SOLUTION_KEYS = ("gold_solution", "solution", "reference_solution")


@dataclass(frozen=True)
class FirstErrorSpliceGoldSolutionFinalTarget:
    target_solution: str
    has_correction: bool
    correction_source: str
    carry_update_segment: str
    copied_tail: str
    final_answer_line: str
    final_answer_source: str


@dataclass(frozen=True)
class FirstErrorSpliceGoldSolutionFinalFeature:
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
    final_answer_line: str
    final_answer_source: str

    @property
    def total_length(self) -> int:
        return len(self.input_ids)


def _looks_like_reference_final_step(text: str) -> bool:
    clean = text.lower()
    return (
        "\\boxed" in text
        or "boxed{" in clean
        or "final answer" in clean
        or "<final_answer" in clean
    )


def extract_reference_final_answer_step(solution: str | None) -> str:
    """Return the answer-bearing final step copied from a reference solution."""

    if not solution:
        return ""
    candidates = [clean_target_step(step) for step in simple_split(str(solution))]
    candidates = [step for step in candidates if step]
    for step in reversed(candidates):
        if _looks_like_reference_final_step(step):
            return step
    return ""


def choose_reference_final_answer_step(row: dict[str, Any]) -> tuple[str, str]:
    for key in REFERENCE_SOLUTION_KEYS:
        step = extract_reference_final_answer_step(row.get(key))
        if step:
            return step, f"{key}.final_answer_step"

    answer = best_gold_answer(row)
    if answer:
        return final_answer_line(answer), "gold_answer_fallback"
    return "", "missing"


def build_target_solution(row: dict[str, Any]) -> FirstErrorSpliceGoldSolutionFinalTarget:
    splice_target = build_splice_target_solution(row)
    line, source = choose_reference_final_answer_step(row)
    target = join_solution_parts(splice_target.target_solution, line)
    correction_source = splice_target.correction_source
    if line:
        correction_source = f"{correction_source}+reference_final_step"
    return FirstErrorSpliceGoldSolutionFinalTarget(
        target_solution=target,
        has_correction=splice_target.has_correction,
        correction_source=correction_source,
        carry_update_segment=splice_target.carry_update_segment,
        copied_tail=splice_target.copied_tail,
        final_answer_line=line,
        final_answer_source=source,
    )


def build_feature(
    row: dict[str, Any], tokenizer: TokenizerLike, max_seq_length: int
) -> FirstErrorSpliceGoldSolutionFinalFeature:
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

    return FirstErrorSpliceGoldSolutionFinalFeature(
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
        final_answer_line=target.final_answer_line,
        final_answer_source=target.final_answer_source,
    )


def to_miles_record(
    row: dict[str, Any], feature: FirstErrorSpliceGoldSolutionFinalFeature, training_variant: str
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
            "final_answer_line": feature.final_answer_line,
            "final_answer_source": feature.final_answer_source,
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
