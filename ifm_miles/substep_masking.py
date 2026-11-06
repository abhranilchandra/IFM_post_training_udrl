from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from ifm_miles.prompts import exact_math_prompt

IGNORE_INDEX = -100


class TokenizerLike(Protocol):
    eos_token_id: int | None

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]: ...


@dataclass(frozen=True)
class MaskedFeature:
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    loss_token_count: int
    full_target_token_count: int
    response_length: int
    loss_mask: list[int]
    first_loss_index: int

    @property
    def total_length(self) -> int:
        return len(self.input_ids)


def encode(text: str, tokenizer: TokenizerLike) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def _full_target_token_count(
    row: dict[str, Any], tokenizer: TokenizerLike, max_seq_length: int, prompt_length: int
) -> int:
    from ifm_miles.full_corrected_solution import build_target_solution

    target = build_target_solution(row).target_solution
    target_ids = encode(target, tokenizer) if target else []
    eos = tokenizer.eos_token_id
    if eos is not None and target_ids:
        target_ids.append(eos)
    remaining = max(max_seq_length - prompt_length, 0)
    return min(len(target_ids), remaining)


def build_feature(
    row: dict[str, Any], tokenizer: TokenizerLike, max_seq_length: int
) -> MaskedFeature:
    """Build the exact old substep-masked SFT token stream plus Miles masks.

    This mirrors IFM_Work/udrl_math/train_substep_masked_sft.py:
    prompt tokens are ignored, correct substeps are context only, incorrect
    corrected substeps receive CE loss, EOS receives loss only when at least
    one previous token had loss, and truncation recomputes the loss count.
    """

    prompt = str(row.get("prompt") or exact_math_prompt(str(row.get("problem") or "")))
    input_ids = encode(prompt, tokenizer)
    full_target_token_count = _full_target_token_count(
        row, tokenizer, max_seq_length, len(input_ids)
    )
    labels = [IGNORE_INDEX] * len(input_ids)
    loss_token_count = 0

    for step in row.get("substeps", []):
        corrected = str(step.get("corrected_substep") or step.get("student_substep") or "").strip()
        if not corrected:
            continue
        segment_ids = encode(corrected + "\n", tokenizer)
        is_correct = bool(step.get("is_correct", False))
        input_ids.extend(segment_ids)
        if is_correct:
            labels.extend([IGNORE_INDEX] * len(segment_ids))
        else:
            labels.extend(segment_ids)
            loss_token_count += len(segment_ids)

    eos = tokenizer.eos_token_id
    if eos is not None:
        input_ids.append(eos)
        labels.append(eos if loss_token_count > 0 else IGNORE_INDEX)
        if loss_token_count > 0:
            loss_token_count += 1

    if len(input_ids) > max_seq_length:
        input_ids = input_ids[:max_seq_length]
        labels = labels[:max_seq_length]
        loss_token_count = sum(1 for label in labels if label != IGNORE_INDEX)

    full_loss_mask = [0 if label == IGNORE_INDEX else 1 for label in labels]
    if loss_token_count > 0:
        first_loss_index = full_loss_mask.index(1)
        response_loss_mask = full_loss_mask[first_loss_index:]
        response_length = len(input_ids) - first_loss_index
    else:
        first_loss_index = len(input_ids)
        response_loss_mask = []
        response_length = 0

    return MaskedFeature(
        input_ids=input_ids,
        attention_mask=[1] * len(input_ids),
        labels=labels,
        loss_token_count=loss_token_count,
        full_target_token_count=full_target_token_count,
        response_length=response_length,
        loss_mask=response_loss_mask,
        first_loss_index=first_loss_index,
    )


def to_miles_record(row: dict[str, Any], feature: MaskedFeature) -> dict[str, Any]:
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
                "ifm_training_variant": "substep_masked_sft",
            },
            "problem_id": row.get("problem_id"),
            "problem": row.get("problem"),
            "num_substeps": row.get("num_substeps"),
            "num_incorrect_substeps": row.get("num_incorrect_substeps"),
            "teacher_correction_schema": row.get("teacher_correction_schema"),
            "source_teacher_substeps_jsonl": row.get("_source_teacher_substeps_jsonl"),
            "source_line_index": row.get("_source_line_index"),
            "training_variant": "substep_masked_sft",
        },
    }
