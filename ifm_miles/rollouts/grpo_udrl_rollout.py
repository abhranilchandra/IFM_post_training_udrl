from __future__ import annotations

import asyncio
import itertools
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any

import requests
from transformers import AutoTokenizer

from ifm_miles.grpo_udrl import (
    DEFAULT_CRITIQUE_TARGET,
    DEFAULT_WRONGNESS_TAG,
    build_wrong_solution_critique_prompt,
    build_wrong_solution_prompt,
)
from ifm_miles.prompts import exact_math_prompt
from ifm_miles.rollouts.safe_math_verify import verify_student_final_answer

TOKENIZER = None
TAG_ENDPOINT_COUNTER = itertools.count()
TAG_ENDPOINT_LOCK = threading.Lock()


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return float(value)


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return int(value)


def _get_tokenizer(args):
    global TOKENIZER
    if TOKENIZER is None:
        TOKENIZER = AutoTokenizer.from_pretrained(args.hf_checkpoint, trust_remote_code=True)
        if TOKENIZER.pad_token is None:
            TOKENIZER.pad_token = TOKENIZER.eos_token
    return TOKENIZER


async def _generate_actor(args, sample, prompt: str):
    from miles.rollout.sglang_rollout import generate

    sample.prompt = prompt
    sampling_params = {
        "temperature": args.rollout_temperature,
        "top_p": args.rollout_top_p,
        "top_k": args.rollout_top_k,
        "max_new_tokens": args.rollout_max_response_len,
        "stop": args.rollout_stop,
        "stop_token_ids": args.rollout_stop_token_ids,
        "skip_special_tokens": args.rollout_skip_special_tokens,
        "no_stop_trim": True,
        "spaces_between_special_tokens": False,
    }
    return await generate(args, sample, sampling_params)


def _clean_wrongness_tag(text: str | None) -> str:
    if not text:
        return DEFAULT_WRONGNESS_TAG
    tag = re.sub(r"\s+", " ", str(text)).strip()
    tag = tag.strip("\"'` ")
    tag = re.sub(r"^(wrongness tag|tag)\s*:\s*", "", tag, flags=re.IGNORECASE)
    if not tag:
        return DEFAULT_WRONGNESS_TAG
    return tag[: int(os.environ.get("IFM_UDRL_TAG_MAX_CHARS", "240"))]


def _make_wrongness_tag_prompt(row: dict[str, Any], use_reference: bool) -> str:
    parts = [
        "Write one short sentence that describes why the proposed solution is a wrong way to solve the problem.",
        "Do not solve the problem. Do not reveal the correct final answer. Return only the sentence.",
        "",
        "Problem:",
        str(row.get("problem") or "").strip(),
        "",
        "Proposed wrong solution:",
        str(row.get("student_solution") or "").strip()[
            : int(os.environ.get("IFM_UDRL_TAG_MAX_ROLLOUT_CHARS", "6000"))
        ],
    ]
    if use_reference:
        parts.extend(
            [
                "",
                "Human reference solution, for diagnosis only:",
                str(row.get("solution") or row.get("gold_solution") or "").strip()[
                    : int(os.environ.get("IFM_UDRL_TAG_MAX_REFERENCE_CHARS", "6000"))
                ],
            ]
        )
    else:
        check = row.get("student_final_answer_check") or {}
        parts.extend(
            [
                "",
                "Final-answer checker result:",
                json.dumps(
                    {
                        "gold_answer": check.get("gold_answer"),
                        "student_final_answer": check.get("student_final_answer"),
                        "final_answer_correct": check.get("final_answer_correct"),
                    },
                    ensure_ascii=False,
                ),
            ]
        )
    return "\n".join(parts).strip()


def _call_openai_compatible_tag_teacher(prompt: str) -> str:
    base_urls_raw = (
        os.environ.get("IFM_UDRL_TAG_TEACHER_API_BASE_URLS")
        or os.environ.get("IFM_UDRL_TAG_TEACHER_API_BASE_URL")
        or os.environ.get("IFM_TEACHER_API_BASE_URLS")
        or os.environ.get("IFM_TEACHER_API_BASE_URL")
    )
    if not base_urls_raw:
        raise ValueError(
            "Set IFM_UDRL_TAG_TEACHER_API_BASE_URL(S) or IFM_TEACHER_API_BASE_URL(S) "
            "when IFM_UDRL_TAG_MODE=teacher and IFM_UDRL_TAG_TEACHER_BACKEND=openai_compatible."
        )
    base_urls = [url.strip().rstrip("/") for url in base_urls_raw.split(",") if url.strip()]
    with TAG_ENDPOINT_LOCK:
        base_url = base_urls[next(TAG_ENDPOINT_COUNTER) % len(base_urls)]
    model = os.environ.get("IFM_UDRL_TAG_TEACHER_MODEL") or os.environ.get("IFM_TEACHER_MODEL")
    if not model:
        raise ValueError(
            "Set IFM_UDRL_TAG_TEACHER_MODEL or IFM_TEACHER_MODEL for teacher-generated UDRL tags."
        )
    api_key = os.environ.get(
        "IFM_UDRL_TAG_TEACHER_API_KEY", os.environ.get("IFM_TEACHER_API_KEY", "")
    )
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You produce concise diagnostic tags for incorrect math solutions.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": _env_float("IFM_UDRL_TAG_TEMPERATURE", 0.0),
        "top_p": _env_float("IFM_UDRL_TAG_TOP_P", 1.0),
        "max_tokens": _env_int("IFM_UDRL_TAG_MAX_NEW_TOKENS", 64),
    }
    response = requests.post(
        f"{base_url}/chat/completions",
        headers=headers,
        json=payload,
        timeout=_env_float("IFM_UDRL_TAG_TEACHER_TIMEOUT", 120.0),
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


async def _generate_sglang_tag(args, prompt: str) -> str:
    from miles.rollout.sglang_rollout import generate
    from miles.utils.types import Sample

    tag_sample = Sample(prompt=prompt)
    sampling_params = {
        "temperature": _env_float("IFM_UDRL_TAG_TEMPERATURE", 0.0),
        "top_p": _env_float("IFM_UDRL_TAG_TOP_P", 1.0),
        "top_k": int(getattr(args, "rollout_top_k", -1)),
        "max_new_tokens": _env_int("IFM_UDRL_TAG_MAX_NEW_TOKENS", 64),
        "stop": args.rollout_stop,
        "stop_token_ids": args.rollout_stop_token_ids,
        "skip_special_tokens": args.rollout_skip_special_tokens,
        "no_stop_trim": True,
        "spaces_between_special_tokens": False,
    }
    tag_sample = await generate(args, tag_sample, sampling_params)
    return tag_sample.response


async def _generate_named_sglang_tag(args, prompt: str, model_name: str) -> str:
    from miles.rollout.sglang_rollout import get_model_url
    from miles.utils.http_utils import post

    tokenizer = _get_tokenizer(args)
    payload = {
        "input_ids": tokenizer.encode(prompt, add_special_tokens=False),
        "sampling_params": {
            "temperature": _env_float("IFM_UDRL_TAG_TEMPERATURE", 0.0),
            "top_p": _env_float("IFM_UDRL_TAG_TOP_P", 1.0),
            "top_k": int(getattr(args, "rollout_top_k", -1)),
            "max_new_tokens": _env_int("IFM_UDRL_TAG_MAX_NEW_TOKENS", 64),
            "stop": args.rollout_stop,
            "stop_token_ids": args.rollout_stop_token_ids,
            "skip_special_tokens": args.rollout_skip_special_tokens,
            "no_stop_trim": True,
            "spaces_between_special_tokens": False,
        },
        "return_logprob": False,
    }
    output = await post(get_model_url(args, model_name, "/generate"), payload)
    return str(output.get("text") or "")


async def _wrongness_tag(args, row: dict[str, Any]) -> str:
    mode = os.environ.get("IFM_UDRL_TAG_MODE", "simple").strip().lower()
    if mode in {"simple", "static", "constant"}:
        return _clean_wrongness_tag(os.environ.get("IFM_UDRL_SIMPLE_TAG", DEFAULT_WRONGNESS_TAG))
    if mode not in {"teacher", "diagnostic"}:
        raise ValueError(f"Unsupported IFM_UDRL_TAG_MODE={mode!r}. Use simple or teacher.")

    use_reference = _env_bool("IFM_UDRL_TAG_USE_REFERENCE", False)
    prompt = _make_wrongness_tag_prompt(row, use_reference=use_reference)
    backend = os.environ.get("IFM_UDRL_TAG_TEACHER_BACKEND", "sglang_actor").strip().lower()
    if backend in {"sglang_actor", "actor", "student"}:
        raw = await _generate_sglang_tag(args, prompt)
    elif backend in {"sglang_teacher", "teacher"}:
        model_name = os.environ.get("IFM_UDRL_TAG_SGLANG_MODEL_NAME", "teacher")
        raw = await _generate_named_sglang_tag(args, prompt, model_name)
    elif backend in {"openai_compatible", "openai"}:
        raw = await asyncio.to_thread(_call_openai_compatible_tag_teacher, prompt)
    else:
        raise ValueError(
            f"Unsupported IFM_UDRL_TAG_TEACHER_BACKEND={backend!r}. "
            "Use sglang_actor, sglang_teacher, or openai_compatible."
        )
    return _clean_wrongness_tag(raw)


def _reward_from_check(check: dict[str, Any]) -> float:
    correct = bool(check.get("final_answer_correct"))
    if not correct and _env_bool("IFM_GRPO_REWARD_FALLBACK_NORMALIZED", True):
        correct = bool(check.get("fallback_normalized_answer_match"))
    if not correct and _env_bool("IFM_GRPO_REWARD_FALLBACK_EXACT", True):
        correct = bool(check.get("fallback_exact_answer_match"))
    return (
        _env_float("IFM_GRPO_CORRECT_REWARD", 1.0)
        if correct
        else _env_float("IFM_GRPO_WRONG_REWARD", 0.0)
    )


def _build_aux_sample(args, source_sample, tokenizer, row: dict[str, Any], wrongness_tag: str):
    from miles.utils.types import Sample

    max_seq_length = _env_int("IFM_MAX_SEQ_LENGTH", int(getattr(args, "seq_length", 2048) or 2048))
    objective = os.environ.get("IFM_UDRL_AUX_OBJECTIVE", "wrong_solution").strip().lower()
    if objective in {"critique", "critique_sft", "diagnosis", "label"}:
        wrong_solution = str(row.get("student_solution") or source_sample.response or "").strip()
        if not wrong_solution:
            return None
        prompt = build_wrong_solution_critique_prompt(str(row.get("problem") or ""), wrong_solution)
        if os.environ.get("IFM_UDRL_CRITIQUE_TARGET"):
            response_text = os.environ["IFM_UDRL_CRITIQUE_TARGET"].strip()
        elif os.environ.get("IFM_UDRL_CRITIQUE_USE_TAG", "1").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            response_text = (wrongness_tag or DEFAULT_CRITIQUE_TARGET).strip()
        else:
            response_text = DEFAULT_CRITIQUE_TARGET
        if not response_text:
            response_text = DEFAULT_CRITIQUE_TARGET
        response_tokens = tokenizer.encode(response_text, add_special_tokens=False)
        training_variant = "grpo_udrl_critique_sft"
    elif objective in {"wrong_solution", "wrong_rollout", "legacy"}:
        response_tokens = (
            list(source_sample.tokens[-source_sample.response_length :])
            if source_sample.response_length
            else []
        )
        if not response_tokens:
            return None
        prompt = build_wrong_solution_prompt(str(row.get("problem") or ""), wrongness_tag)
        response_text = source_sample.response
        training_variant = "grpo_udrl_wrong_sft"
    elif objective in {"mentor_wrong_solution", "mentor_sft", "mentor"}:
        from ifm_miles.mentor_udrl import build_mentor_sft_aux_sample

        return build_mentor_sft_aux_sample(args, source_sample, tokenizer, row)
    else:
        raise ValueError(
            f"Unsupported IFM_UDRL_AUX_OBJECTIVE={objective!r}. "
            "Use wrong_solution, critique, or mentor_wrong_solution."
        )

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    available_response = max_seq_length - len(prompt_ids)
    if available_response <= 0:
        return None
    response_tokens = response_tokens[:available_response]
    response_length = len(response_tokens)
    if response_length <= 0:
        return None

    aux = Sample(
        group_index=source_sample.group_index,
        index=(int(source_sample.index or 0) * 1000 + 997),
        prompt=prompt,
        tokens=prompt_ids + response_tokens,
        response=response_text,
        response_length=response_length,
        reward=0.0,
        loss_mask=[0] * response_length,
        rollout_log_probs=[0.0] * response_length,
        weight_versions=list(source_sample.weight_versions),
        status=source_sample.status,
    )
    aux.train_metadata = {
        "ifm_training_variant": training_variant,
        "ifm_sample_role": "udrl_aux",
        "ifm_grpo_group_index": source_sample.group_index,
        "ifm_source_sample_index": source_sample.index,
        "ifm_udrl_aux_objective": objective,
        "ifm_udrl_tag_mode": os.environ.get("IFM_UDRL_TAG_MODE", "simple"),
        "ifm_udrl_tag_use_reference": _env_bool("IFM_UDRL_TAG_USE_REFERENCE", False),
        "ifm_udrl_wrongness_tag": wrongness_tag,
        "ifm_udrl_sft_loss_mask": [1] * response_length,
        "ifm_udrl_policy_loss_mask": [0] * response_length,
    }
    aux.metadata = {
        **(source_sample.metadata or {}),
        "ifm_sample_role": "udrl_aux",
        "ifm_row": row,
        "ifm_udrl_prompt": prompt,
        "ifm_udrl_aux_objective": objective,
        "ifm_udrl_wrongness_tag": wrongness_tag,
        "ifm_source_weight_versions": list(source_sample.weight_versions),
    }
    return aux


def _write_debug(row: dict[str, Any], source_sample, aux_sample) -> None:
    debug_dir = os.environ.get("IFM_ROLLOUT_DEBUG_DIR")
    if not debug_dir:
        return
    Path(debug_dir).mkdir(parents=True, exist_ok=True)
    path = Path(debug_dir) / f"grpo_udrl_rollouts_pid{os.getpid()}.jsonl"
    payload = {
        "source_metadata": row.get("_source_metadata"),
        "source_line_index": row.get("source_line_index"),
        "unique_id": row.get("unique_id"),
        "problem": row.get("problem"),
        "human_solution": row.get("solution") or row.get("gold_solution"),
        "actor_prompt": row.get("prompt"),
        "student_solution": row.get("student_solution"),
        "student_final_answer_check": row.get("student_final_answer_check"),
        "reward": source_sample.reward,
        "response_length": source_sample.response_length,
        "weight_versions": list(source_sample.weight_versions),
        "created_udrl_aux": aux_sample is not None,
        "udrl_aux_objective": (aux_sample.train_metadata or {}).get("ifm_udrl_aux_objective")
        if aux_sample is not None
        else None,
        "udrl_wrongness_tag": (aux_sample.train_metadata or {}).get("ifm_udrl_wrongness_tag")
        if aux_sample is not None
        else None,
        "udrl_aux_response_length": aux_sample.response_length if aux_sample is not None else 0,
        "actor_seconds": row.get("actor_seconds"),
        "verify_seconds": row.get("verify_seconds"),
        "tag_seconds": row.get("tag_seconds"),
        "total_sample_seconds": row.get("total_sample_seconds"),
        "training_variant": "grpo_udrl",
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


async def _process_sample(args, sample, tokenizer, semaphore: asyncio.Semaphore):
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
            "ifm_training_variant": "grpo_udrl",
            "ifm_sample_role": "grpo",
            "ifm_grpo_group_index": sample.group_index,
            "ifm_reward": reward,
            "ifm_final_answer_correct": bool(check.get("final_answer_correct")),
            "ifm_udrl_sft_loss_mask": [0] * sample.response_length,
        }
        sample.metadata = {
            **metadata,
            "ifm_sample_role": "grpo",
            "ifm_row": row,
            "ifm_reward": reward,
            "ifm_final_answer_correct": bool(check.get("final_answer_correct")),
            "weight_versions": list(sample.weight_versions),
        }

        aux_sample = None
        tag_seconds = 0.0
        make_aux = _env_bool("IFM_UDRL_ENABLE_AUX", True) and reward <= _env_float(
            "IFM_GRPO_WRONG_REWARD", 0.0
        )
        if make_aux and sample.response_length > 0:
            tag_start = time.monotonic()
            tag = await _wrongness_tag(args, row)
            tag_seconds = time.monotonic() - tag_start
            aux_sample = _build_aux_sample(args, sample, tokenizer, row, tag)

        row["actor_seconds"] = round(actor_seconds, 3)
        row["verify_seconds"] = round(verify_seconds, 3)
        row["tag_seconds"] = round(tag_seconds, 3)
        row["total_sample_seconds"] = round(time.monotonic() - start_time, 3)
        _write_debug(row, sample, aux_sample)

        if sample.response_length <= 0:
            sample.remove_sample = True
        return [sample] + ([aux_sample] if aux_sample is not None else [])


async def _generate_group(args, group, semaphore: asyncio.Semaphore):
    tokenizer = _get_tokenizer(args)
    nested = await asyncio.gather(
        *[_process_sample(args, sample, tokenizer, semaphore) for sample in group]
    )
    return list(itertools.chain.from_iterable(nested))


async def _generate_rollout_async(args, data_source):
    groups = data_source.get_samples(args.rollout_batch_size)
    concurrency = max(1, _env_int("IFM_ONLINE_SAMPLE_CONCURRENCY", 64))
    semaphore = asyncio.Semaphore(concurrency)
    return await asyncio.gather(*[_generate_group(args, group, semaphore) for group in groups])


def generate_rollout(args, rollout_id, data_source, evaluation=False):
    if evaluation:
        return {}
    return asyncio.run(_generate_rollout_async(args, data_source))
