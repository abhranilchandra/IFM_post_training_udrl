"""Frozen legacy feature builder for the Miles substep-mask parity tests.

Extracted unchanged from the original Transformers trainer's encode/build_feature
functions. It is a test reference; training uses ifm_miles.substep_masking.
"""

from typing import Any

from udrl_math.prompts import exact_math_prompt


def encode(text: str, tokenizer: Any) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def build_feature(row: dict[str, Any], tokenizer: Any, max_seq_length: int) -> dict[str, Any]:
    prompt = str(row.get("prompt") or exact_math_prompt(str(row.get("problem") or "")))
    input_ids = encode(prompt, tokenizer)
    labels = [-100] * len(input_ids)
    loss_token_count = 0
    for step in row.get("substeps", []):
        corrected = str(step.get("corrected_substep") or step.get("student_substep") or "").strip()
        if not corrected:
            continue
        segment = corrected + "\n"
        segment_ids = encode(segment, tokenizer)
        is_correct = bool(step.get("is_correct", False))
        input_ids.extend(segment_ids)
        if is_correct:
            labels.extend([-100] * len(segment_ids))
        else:
            labels.extend(segment_ids)
            loss_token_count += len(segment_ids)
    eos = tokenizer.eos_token_id
    if eos is not None:
        input_ids.append(eos)
        labels.append(eos if loss_token_count > 0 else -100)
        if loss_token_count > 0:
            loss_token_count += 1
    if len(input_ids) > max_seq_length:
        input_ids = input_ids[:max_seq_length]
        labels = labels[:max_seq_length]
        loss_token_count = sum(1 for label in labels if label != -100)
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
        "loss_token_count": loss_token_count,
    }
