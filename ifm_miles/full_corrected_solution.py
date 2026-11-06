from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ifm_miles.prompts import exact_math_prompt
from ifm_miles.math_answers import best_gold_answer, extract_final_answer
from ifm_miles.substep_masking import IGNORE_INDEX, TokenizerLike, encode

TEACHER_FINAL_KEYS = (
    "teacher_final_answer_line",
    "teacher_final_answer",
    "final_answer_line",
    "final_answer",
)

FINAL_FORMAT_INSTRUCTION_RE = re.compile(
    r"at\s+the\s+end\s+of\s+the\s+solution.*final\s+answer",
    flags=re.IGNORECASE | re.DOTALL,
)
SPECIAL_TOKEN_SPAM_RE = re.compile(r"(?:<bos>|<eos>|<pad>|<unk>){4,}", flags=re.IGNORECASE)


@dataclass(frozen=True)
class FullCorrectedTarget:
    target_solution: str
    final_answer_line: str
    final_answer_source: str


@dataclass(frozen=True)
class FullCorrectedFeature:
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    loss_token_count: int
    full_target_token_count: int
    response_length: int
    loss_mask: list[int]
    first_loss_index: int
    target_solution: str
    final_answer_line: str
    final_answer_source: str

    @property
    def total_length(self) -> int:
        return len(self.input_ids)


def is_final_answer_fragment(text: str) -> bool:
    clean = text.strip().lower()
    return (
        clean.startswith("final answer")
        or clean.startswith("<final_answer")
        or clean in {"answer:", "final:"}
    )


def final_answer_line(answer: str) -> str:
    answer = str(answer or "").strip()
    if len(answer) >= 2 and answer.startswith("$") and answer.endswith("$"):
        answer = answer[1:-1].strip()
    if answer.startswith("\\(") and answer.endswith("\\)"):
        answer = answer[2:-2].strip()
    if answer.startswith("\\[") and answer.endswith("\\]"):
        answer = answer[2:-2].strip()
    return "Final Answer: The final answer is $\\boxed{" + answer + "}$. I hope it is correct."


def clean_target_step(text: str | None) -> str:
    if text is None:
        return ""
    clean = str(text).replace("<eos>", "").strip()
    if not clean:
        return ""
    low = clean.lower().strip()
    if SPECIAL_TOKEN_SPAM_RE.search(low) or low.count("<bos>") >= 4:
        return ""
    if FINAL_FORMAT_INSTRUCTION_RE.search(clean):
        return ""
    if low.strip(" .\"'") == "i hope it is correct":
        return ""
    if low in {"problem:", "solution:", "solution", "problem"}:
        return ""
    if low.startswith("problem:\n") or low.startswith("problem: "):
        return ""
    if low.startswith("solution:\n"):
        return ""
    # Student generations often echo the full prompt repeatedly. Those are not
    # mathematical target steps, even when the teacher parser falls back.
    if clean.count("\nProblem:") or clean.count("\nSolution:") > 1:
        return ""
    return clean


def _line_from_final_text(text: str | None) -> str:
    if text is None:
        return ""
    raw = str(text).strip()
    if not raw:
        return ""

    clean = raw.lower()
    if clean in {"final answer:", "final answer", "answer:", "answer", "final:", "final"}:
        return ""
    if clean.startswith("final answer") and len(raw.split(":", 1)[-1].strip()) > 0:
        return raw

    answer = extract_final_answer(raw)
    if answer:
        return final_answer_line(answer)

    if clean.startswith("answer:") or clean.startswith("final:"):
        answer = raw.split(":", 1)[-1].strip()
        if answer:
            return final_answer_line(answer)
    return ""


def choose_final_answer_line(row: dict[str, Any]) -> tuple[str, str]:
    for key in TEACHER_FINAL_KEYS:
        line = _line_from_final_text(row.get(key))
        if line:
            return line, key

    for step_index, step in enumerate(row.get("substeps", [])):
        text = step.get("corrected_substep")
        if (
            bool(step.get("is_correct", False))
            or text is None
            or not is_final_answer_fragment(str(text))
        ):
            continue
        line = _line_from_final_text(str(text))
        if line:
            return line, f"substeps[{step_index}].corrected_substep"

    return final_answer_line(best_gold_answer(row)), "gold_answer"


def build_target_solution(row: dict[str, Any]) -> FullCorrectedTarget:
    parts: list[str] = []
    for step in row.get("substeps", []):
        if bool(step.get("is_correct", False)):
            text = clean_target_step(step.get("student_substep"))
        else:
            text = clean_target_step(step.get("corrected_substep"))
        if text and not is_final_answer_fragment(text):
            parts.append(text)

    line, source = choose_final_answer_line(row)
    if line:
        parts.append(line)
    return FullCorrectedTarget(
        target_solution="\n".join(parts).strip(),
        final_answer_line=line,
        final_answer_source=source,
    )


def build_feature(
    row: dict[str, Any], tokenizer: TokenizerLike, max_seq_length: int
) -> FullCorrectedFeature:
    """Build full-corrected-solution SFT features for Miles.

    Unlike the old substep-masked objective, every token in the constructed
    target solution receives CE loss. Prompt tokens remain context only.
    """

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

    return FullCorrectedFeature(
        input_ids=input_ids,
        attention_mask=[1] * len(input_ids),
        labels=labels,
        loss_token_count=loss_token_count,
        full_target_token_count=full_target_token_count,
        response_length=response_length,
        loss_mask=response_loss_mask,
        first_loss_index=first_loss_index,
        target_solution=target.target_solution,
        final_answer_line=target.final_answer_line,
        final_answer_source=target.final_answer_source,
    )


def to_miles_record(row: dict[str, Any], feature: FullCorrectedFeature) -> dict[str, Any]:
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
                "ifm_training_variant": "full_corrected_solution_sft",
            },
            "target_solution": feature.target_solution,
            "target_solution_chars": len(feature.target_solution),
            "final_answer_line": feature.final_answer_line,
            "final_answer_source": feature.final_answer_source,
            "problem_id": row.get("problem_id"),
            "generation_id": row.get("generation_id"),
            "problem": row.get("problem"),
            "num_substeps": row.get("num_substeps", len(row.get("substeps", []))),
            "num_incorrect_substeps": row.get("num_incorrect_substeps"),
            "teacher_correction_schema": row.get("teacher_correction_schema"),
            "teacher_used_oracle_solution": row.get("teacher_used_oracle_solution"),
            "source_teacher_substeps_jsonl": row.get("_source_teacher_substeps_jsonl"),
            "source_line_index": row.get("_source_line_index"),
            "training_variant": "full_corrected_solution_sft",
        },
    }
