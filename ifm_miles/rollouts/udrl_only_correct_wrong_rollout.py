from __future__ import annotations

import asyncio
import itertools
import json
import os
from pathlib import Path
import time
from typing import Any

from miles.utils.async_utils import run
from miles.utils.types import Sample

from ifm_miles.mentor_udrl import SFT_DOMAIN_TAG, build_mentor_sft_prompt
from ifm_miles.prompts import exact_math_prompt
from ifm_miles.rollouts.grpo_udrl_rollout import (
    _env_bool,
    _env_float,
    _env_int,
    _generate_actor,
    _get_tokenizer,
    _reward_from_check,
)
from ifm_miles.rollouts.safe_math_verify import verify_student_final_answer


CORRECT_SFT_PROMPT_TEMPLATE = (
    "This was the original question with instruction: {problem}\n\n"
    "This is a correct way to solve it. The solution has correct steps:"
)


def build_correct_sft_prompt(problem_with_instruction: str) -> str:
    return CORRECT_SFT_PROMPT_TEMPLATE.format(problem=str(problem_with_instruction).strip())


def build_outcome_sft_prompt(problem_with_instruction: str, *, is_correct: bool) -> str:
    if is_correct:
        return build_correct_sft_prompt(problem_with_instruction)
    return build_mentor_sft_prompt(problem_with_instruction)


def build_outcome_sft_aux_sample(
    args: Any,
    source_sample: Sample,
    tokenizer: Any,
    row: dict[str, Any],
    *,
    is_correct: bool,
) -> Sample | None:
    response_length = int(source_sample.response_length or 0)
    if (
        response_length <= 0
        or source_sample.status == Sample.Status.TRUNCATED
        or source_sample.remove_sample
    ):
        return None

    original_prompt = str(
        row.get("prompt") or row.get("problem") or source_sample.prompt or ""
    ).strip()
    prompt = build_outcome_sft_prompt(original_prompt, is_correct=is_correct)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    response_tokens = list(source_sample.tokens[-response_length:])

    max_seq_length = int(
        os.environ.get("IFM_MAX_SEQ_LENGTH", int(getattr(args, "seq_length", 2048) or 2048))
    )
    response_tokens = response_tokens[: max(max_seq_length - len(prompt_ids), 0)]
    response_length = len(response_tokens)
    if response_length <= 0:
        return None

    source_index = int(source_sample.index or 0)
    sentinel = -(source_index + 1)
    outcome = "correct" if is_correct else "wrong"
    aux = Sample(
        group_index=sentinel,
        index=sentinel,
        prompt=prompt,
        tokens=prompt_ids + response_tokens,
        response=source_sample.response,
        response_length=response_length,
        label=source_sample.label,
        reward=0.0,
        loss_mask=[1] * response_length,
        rollout_log_probs=[0.0] * response_length,
        weight_versions=list(source_sample.weight_versions),
        status=Sample.Status.COMPLETED,
        remove_sample=False,
    )
    aux.train_metadata = {
        "domain": SFT_DOMAIN_TAG,
        "ifm_training_variant": "udrl_only_correct_wrong",
        "ifm_sample_role": "mentor_sft_aux",
        "ifm_source_sample_index": source_sample.index,
        "ifm_grpo_group_index": sentinel,
        "ifm_udrl_outcome": outcome,
        "ifm_mentor_sft_prompt": prompt,
    }
    aux.metadata = {
        **(source_sample.metadata or {}),
        "domain": SFT_DOMAIN_TAG,
        "ifm_sample_role": "mentor_sft_aux",
        "ifm_udrl_outcome": outcome,
        "ifm_row": row,
        "ifm_mentor_sft_prompt": prompt,
        "ifm_source_weight_versions": list(source_sample.weight_versions),
    }
    return aux


def _write_debug(row: dict[str, Any], source_sample: Sample, aux_sample: Sample | None) -> None:
    debug_dir = os.environ.get("IFM_ROLLOUT_DEBUG_DIR")
    if not debug_dir:
        return
    Path(debug_dir).mkdir(parents=True, exist_ok=True)
    path = Path(debug_dir) / f"udrl_only_correct_wrong_pid{os.getpid()}.jsonl"
    payload = {
        "source_line_index": row.get("source_line_index"),
        "unique_id": row.get("unique_id"),
        "problem": row.get("problem"),
        "student_solution": row.get("student_solution"),
        "student_final_answer_check": row.get("student_final_answer_check"),
        "reward": source_sample.reward,
        "response_length": source_sample.response_length,
        "created_udrl_aux": aux_sample is not None,
        "udrl_outcome": (aux_sample.train_metadata or {}).get("ifm_udrl_outcome")
        if aux_sample
        else None,
        "udrl_prompt": aux_sample.prompt if aux_sample else None,
        "actor_seconds": row.get("actor_seconds"),
        "verify_seconds": row.get("verify_seconds"),
        "total_sample_seconds": row.get("total_sample_seconds"),
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


async def _process_sample(args: Any, sample: Sample, tokenizer: Any, semaphore: asyncio.Semaphore):
    async with semaphore:
        start_time = time.monotonic()
        metadata = sample.metadata or {}
        problem = str(metadata.get("problem") or sample.prompt or "")
        prompt = exact_math_prompt(problem)

        actor_start = time.monotonic()
        sample = await _generate_actor(args, sample, prompt)
        actor_seconds = time.monotonic() - actor_start

        row = {
            **metadata,
            "_source_metadata": metadata,
            "problem": problem,
            "prompt": prompt,
            "student_solution": sample.response.strip(),
        }
        verify_start = time.monotonic()
        check = await verify_student_final_answer(row)
        verify_seconds = time.monotonic() - verify_start
        reward = _reward_from_check(check)
        is_correct = reward > _env_float("IFM_GRPO_WRONG_REWARD", 0.0)

        row.update(
            {
                "student_final_answer_check": check,
                "final_answer_correct": check.get("final_answer_correct"),
                "final_answer_check_method": check.get("verification_method"),
                "parsed_solution": check.get("parsed_solution"),
                "parsed_generated_solution": check.get("parsed_generated_solution"),
                "parsing_failure": check.get("parsing_failure"),
                "verification_error": check.get("verification_error"),
            }
        )

        sample.reward = reward
        sample.loss_mask = [1] * sample.response_length
        sample.train_metadata = {
            "ifm_training_variant": "udrl_only_correct_wrong",
            "ifm_sample_role": "grpo",
            "ifm_grpo_group_index": sample.group_index,
            "ifm_reward": reward,
            "ifm_final_answer_correct": is_correct,
            "ifm_udrl_sft_loss_mask": [0] * sample.response_length,
        }
        sample.metadata = {
            **metadata,
            "ifm_sample_role": "grpo",
            "ifm_row": row,
            "ifm_reward": reward,
            "ifm_final_answer_correct": is_correct,
            "weight_versions": list(sample.weight_versions),
        }

        aux_sample = None
        if _env_bool("IFM_UDRL_ENABLE_AUX", True) and sample.response_length > 0:
            aux_sample = build_outcome_sft_aux_sample(
                args,
                sample,
                tokenizer,
                row,
                is_correct=is_correct,
            )

        row["actor_seconds"] = round(actor_seconds, 3)
        row["verify_seconds"] = round(verify_seconds, 3)
        row["total_sample_seconds"] = round(time.monotonic() - start_time, 3)
        _write_debug(row, sample, aux_sample)

        if sample.response_length <= 0:
            sample.remove_sample = True
        return [sample] + ([aux_sample] if aux_sample is not None else [])


async def _generate_group(
    args: Any,
    group: list[Sample],
    semaphore: asyncio.Semaphore,
):
    tokenizer = _get_tokenizer(args)
    nested = await asyncio.gather(
        *[_process_sample(args, sample, tokenizer, semaphore) for sample in group]
    )
    return list(itertools.chain.from_iterable(nested))


async def _generate_rollout_async(args: Any, data_source: Any):
    groups = data_source.get_samples(args.rollout_batch_size)
    concurrency = max(1, _env_int("IFM_ONLINE_SAMPLE_CONCURRENCY", 64))
    semaphore = asyncio.Semaphore(concurrency)
    return await asyncio.gather(*[_generate_group(args, group, semaphore) for group in groups])


def generate_rollout(args, rollout_id, data_source, evaluation=False):
    del rollout_id
    if evaluation:
        return {}
    return run(_generate_rollout_async(args, data_source))
