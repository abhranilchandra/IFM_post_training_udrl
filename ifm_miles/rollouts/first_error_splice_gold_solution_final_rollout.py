from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import time

from ifm_miles.experiments.first_error_splice_gold_solution_final import (
    TRAINING_VARIANT_CARRY,
    TRAINING_VARIANT_NOCARRY,
    build_feature,
    join_solution_parts,
    parts_to_substeps,
    prompt_with_accepted_prefix,
)
from ifm_miles.prompts import exact_math_prompt
from ifm_miles.rollouts.first_error_splice_rollout import (
    _call_teacher,
    _data_source_metadata,
    _sample_key,
)
from ifm_miles.rollouts.substep_masked_rollout import (
    _env_bool,
    _env_int,
    _generate_actor,
    _get_tokenizer,
    _teacher_localization_summary,
    _verify_student_final_answer,
)

CARRY_STATE_KEY = "ifm_first_error_splice_gold_solution_final_corrected_prefix_by_key"
TEACHER_PROMPT_MODE = "first_error_splice_gold_solution_final_isolated"


def _training_variant() -> str:
    variant = (
        os.environ.get("IFM_ONLINE_TRAINING_VARIANT", TRAINING_VARIANT_NOCARRY).strip().lower()
    )
    if variant in {
        TRAINING_VARIANT_CARRY,
        "first_error_splice_gold_solution_final_carry",
        "splice_gold_solution_final_carry",
    }:
        return TRAINING_VARIANT_CARRY
    if variant in {
        TRAINING_VARIANT_NOCARRY,
        "first_error_splice_gold_solution_final",
        "splice_gold_solution_final",
    }:
        return TRAINING_VARIANT_NOCARRY
    raise ValueError(
        f"Unsupported IFM_ONLINE_TRAINING_VARIANT={variant!r}. "
        f"Use {TRAINING_VARIANT_NOCARRY} or {TRAINING_VARIANT_CARRY}."
    )


def _write_debug_rollout(row: dict, training_variant: str, feature) -> None:
    debug_dir = os.environ.get("IFM_ROLLOUT_DEBUG_DIR")
    if not debug_dir:
        return
    Path(debug_dir).mkdir(parents=True, exist_ok=True)
    path = (
        Path(debug_dir) / f"first_error_splice_gold_solution_final_rollouts_pid{os.getpid()}.jsonl"
    )
    payload = {
        "source_metadata": row.get("_source_metadata"),
        "source_line_index": row.get("source_line_index"),
        "unique_id": row.get("unique_id"),
        "problem": row.get("problem"),
        "base_prompt": row.get("base_prompt"),
        "actor_prompt": row.get("prompt"),
        "accepted_prefix": row.get("accepted_prefix"),
        "student_continuation": row.get("student_continuation"),
        "student_solution": row.get("student_solution"),
        "carry_update_segment": feature.carry_update_segment,
        "new_carry_prefix": row.get("new_carry_prefix"),
        "human_solution": row.get("solution") or row.get("gold_solution"),
        "gold_answer": row.get("student_final_answer_check", {}).get("gold_answer")
        or row.get("answer"),
        "student_final_answer_check": row.get("student_final_answer_check"),
        "splice_parts": row.get("splice_parts"),
        "substeps": row.get("substeps"),
        "teacher_localization": _teacher_localization_summary(row),
        "teacher_prompt_mode": TEACHER_PROMPT_MODE,
        "teacher_prompt": row.get("teacher_prompt"),
        "teacher_raw_output": row.get("teacher_raw_output"),
        "teacher_json_parse_ok": row.get("teacher_json_parse_ok"),
        "teacher_json_schema_ok": row.get("teacher_json_schema_ok"),
        "teacher_returned_final_answer_field": row.get("teacher_returned_final_answer_field"),
        "teacher_parse_error": row.get("teacher_parse_error"),
        "invalid_teacher_fallback": row.get("invalid_teacher_fallback"),
        "drop_sample": row.get("drop_sample"),
        "target_solution": feature.target_solution,
        "copied_tail": feature.copied_tail,
        "has_correction": feature.has_correction,
        "correction_source": feature.correction_source,
        "final_answer_line": feature.final_answer_line,
        "final_answer_source": feature.final_answer_source,
        "target_contains_final_answer": "Final Answer" in feature.target_solution
        or "\\boxed" in feature.target_solution,
        "actor_seconds": row.get("actor_seconds"),
        "student_verify_seconds": row.get("student_verify_seconds"),
        "teacher_seconds": row.get("teacher_seconds"),
        "total_sample_seconds": row.get("total_sample_seconds"),
        "num_substeps": row.get("num_substeps"),
        "num_incorrect_substeps": row.get("num_incorrect_substeps"),
        "training_variant": training_variant,
        "loss_token_count": feature.loss_token_count,
        "full_target_token_count": feature.full_target_token_count,
        "train_metadata": {
            "ifm_loss_denominator": max(feature.full_target_token_count, 1),
            "ifm_full_target_token_count": feature.full_target_token_count,
            "ifm_loss_token_count": feature.loss_token_count,
            "ifm_training_variant": training_variant,
        },
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


async def _process_sample(
    args, sample, tokenizer, max_seq_length: int, semaphore: asyncio.Semaphore
):
    async with semaphore:
        start_time = time.monotonic()
        training_variant = _training_variant()
        carry_enabled = training_variant == TRAINING_VARIANT_CARRY
        metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
        problem = str(metadata.get("problem") or sample.prompt or "")
        base_prompt = exact_math_prompt(problem)
        accepted_prefix = (
            str(metadata.get("ifm_first_error_splice_gold_solution_final_prefix") or "").strip()
            if carry_enabled
            else ""
        )
        prompt = prompt_with_accepted_prefix(base_prompt, accepted_prefix)

        actor_start = time.monotonic()
        student_continuation = await _generate_actor(args, sample, prompt)
        actor_seconds = time.monotonic() - actor_start
        student_solution = join_solution_parts(accepted_prefix, student_continuation)
        row = {
            **metadata,
            "_source_metadata": metadata,
            "problem": problem,
            "base_prompt": base_prompt,
            "prompt": prompt,
            "accepted_prefix": accepted_prefix,
            "student_continuation": student_continuation,
            "student_solution": student_solution,
        }

        verify_start = time.monotonic()
        student_final_answer_check = _verify_student_final_answer(row)
        verify_seconds = time.monotonic() - verify_start
        row.update(
            {
                "student_final_answer_check": student_final_answer_check,
                "final_answer_correct": student_final_answer_check.get("final_answer_correct"),
                "final_answer_check_method": student_final_answer_check.get("verification_method"),
                "parsed_solution": student_final_answer_check.get("parsed_solution"),
                "parsed_generated_solution": student_final_answer_check.get(
                    "parsed_generated_solution"
                ),
                "parsing_failure": student_final_answer_check.get("parsing_failure"),
                "verification_error": student_final_answer_check.get("verification_error"),
            }
        )

        teacher_start = time.monotonic()
        parts, teacher_prompt, teacher_raw_output, teacher_status = await asyncio.to_thread(
            _call_teacher, row
        )
        teacher_seconds = time.monotonic() - teacher_start
        substeps = parts_to_substeps(parts)
        row.update(
            {
                "teacher_correction_schema": "first_error_splice_gold_solution_final_v1",
                "teacher_prompt_mode": TEACHER_PROMPT_MODE,
                "teacher_prompt": teacher_prompt,
                "teacher_raw_output": teacher_raw_output,
                "teacher_used_oracle_solution": _env_bool("IFM_USE_ORACLE_SOLUTION", True),
                **teacher_status,
                "splice_parts": parts.to_dict(),
                "substeps": substeps,
                "num_substeps": len(substeps),
                "num_incorrect_substeps": sum(1 for step in substeps if not step["is_correct"]),
            }
        )

        feature = build_feature(row, tokenizer, max_seq_length)
        row["actor_seconds"] = round(actor_seconds, 3)
        row["student_verify_seconds"] = round(verify_seconds, 3)
        row["teacher_seconds"] = round(teacher_seconds, 3)
        row["total_sample_seconds"] = round(time.monotonic() - start_time, 3)

        new_carry_prefix = ""
        if carry_enabled and feature.has_correction and feature.carry_update_segment.strip():
            new_carry_prefix = join_solution_parts(accepted_prefix, feature.carry_update_segment)
        row["new_carry_prefix"] = new_carry_prefix
        _write_debug_rollout(row, training_variant, feature)

        if row.get("drop_sample"):
            sample.remove_sample = True
        if feature.loss_token_count <= 0:
            sample.remove_sample = True
        sample.tokens = feature.input_ids
        sample.response_length = feature.response_length
        sample.loss_mask = feature.loss_mask
        sample.rollout_log_probs = None
        sample.rollout_routed_experts = None
        sample.rollout_indexer_topk = None
        sample.train_metadata = {
            "ifm_loss_denominator": max(feature.full_target_token_count, 1),
            "ifm_full_target_token_count": feature.full_target_token_count,
            "ifm_loss_token_count": feature.loss_token_count,
            "ifm_training_variant": training_variant,
        }
        sample.reward = 0
        sample.metadata = {
            **metadata,
            "ifm_row": row,
            "ifm_first_error_splice_gold_solution_final_key": metadata.get(
                "ifm_first_error_splice_gold_solution_final_key"
            ),
            "ifm_first_error_splice_gold_solution_final_prefix": accepted_prefix,
            "ifm_first_error_splice_gold_solution_final_new_prefix": new_carry_prefix,
            "ifm_first_error_splice_gold_solution_final_has_correction": feature.has_correction,
            "loss_token_count": feature.loss_token_count,
            "full_target_token_count": feature.full_target_token_count,
            "ifm_training_variant": training_variant,
            "weight_versions": list(sample.weight_versions),
        }
        return sample


async def _generate_group(args, group):
    tokenizer = _get_tokenizer(args)
    max_seq_length = int(os.environ.get("IFM_MAX_SEQ_LENGTH", "2048"))
    concurrency = max(1, _env_int("IFM_ONLINE_SAMPLE_CONCURRENCY", 64))
    semaphore = asyncio.Semaphore(concurrency)
    return await asyncio.gather(
        *[_process_sample(args, sample, tokenizer, max_seq_length, semaphore) for sample in group]
    )


async def _generate_rollout_async(args, data_source):
    training_variant = _training_variant()
    carry_enabled = training_variant == TRAINING_VARIANT_CARRY
    groups = data_source.get_samples(args.rollout_batch_size)
    metadata = _data_source_metadata(data_source)
    carry_state = metadata.setdefault(CARRY_STATE_KEY, {})
    if not isinstance(carry_state, dict):
        carry_state = {}
        metadata[CARRY_STATE_KEY] = carry_state

    for group in groups:
        for sample in group:
            sample_metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
            problem = str(sample_metadata.get("problem") or sample.prompt or "")
            key = _sample_key(sample_metadata, problem)
            sample_metadata["ifm_first_error_splice_gold_solution_final_key"] = key
            sample_metadata["ifm_first_error_splice_gold_solution_final_prefix"] = (
                str(carry_state.get(key) or "") if carry_enabled else ""
            )
            sample.metadata = sample_metadata

    result_groups = await asyncio.gather(*[_generate_group(args, group) for group in groups])

    if carry_enabled:
        for group in result_groups:
            for sample in group:
                sample_metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
                key = sample_metadata.get("ifm_first_error_splice_gold_solution_final_key")
                if not key:
                    continue
                has_correction = bool(
                    sample_metadata.get(
                        "ifm_first_error_splice_gold_solution_final_has_correction", False
                    )
                )
                new_prefix = str(
                    sample_metadata.get("ifm_first_error_splice_gold_solution_final_new_prefix")
                    or ""
                ).strip()
                if has_correction and new_prefix:
                    carry_state[str(key)] = new_prefix
                else:
                    carry_state.pop(str(key), None)
    metadata[CARRY_STATE_KEY] = carry_state
    return result_groups


def generate_rollout(args, rollout_id, data_source, evaluation=False):
    if evaluation:
        return {}
    return asyncio.run(_generate_rollout_async(args, data_source))
