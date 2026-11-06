from __future__ import annotations

import asyncio
import itertools
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import requests
from transformers import AutoTokenizer

from ifm_miles.prompts import exact_math_prompt
from ifm_miles.teacher import (
    DEFAULT_SYSTEM_PROMPT,
    FIRST_ERROR_SYSTEM_PROMPT,
    extract_json,
    has_teacher_schema,
    make_teacher_prompt,
    normalize_substeps,
)

TOKENIZER = None
TEACHER_ENDPOINT_COUNTER = itertools.count()
TEACHER_ENDPOINT_LOCK = threading.Lock()


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _get_tokenizer(args):
    global TOKENIZER
    if TOKENIZER is None:
        TOKENIZER = AutoTokenizer.from_pretrained(args.hf_checkpoint, trust_remote_code=True)
        if TOKENIZER.pad_token is None:
            TOKENIZER.pad_token = TOKENIZER.eos_token
    return TOKENIZER


async def _generate_actor(args, sample, prompt: str) -> str:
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
    out = await generate(args, sample, sampling_params)
    return out.response.strip()


def _call_openai_compatible_teacher(prompt: str) -> str:
    base_urls_raw = (
        os.environ.get("IFM_TEACHER_API_BASE_URLS") or os.environ["IFM_TEACHER_API_BASE_URL"]
    )
    base_urls = [url.strip().rstrip("/") for url in base_urls_raw.split(",") if url.strip()]
    if not base_urls:
        raise ValueError("Set IFM_TEACHER_API_BASE_URL or IFM_TEACHER_API_BASE_URLS.")
    with TEACHER_ENDPOINT_LOCK:
        base_url = base_urls[next(TEACHER_ENDPOINT_COUNTER) % len(base_urls)]
    model = os.environ["IFM_TEACHER_MODEL"]
    api_key = os.environ.get("IFM_TEACHER_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    default_system = (
        FIRST_ERROR_SYSTEM_PROMPT
        if os.environ.get("IFM_TEACHER_PROMPT_MODE", "").strip().lower()
        in {"first_error", "first_error_strict", "strict_first_error"}
        else DEFAULT_SYSTEM_PROMPT
    )
    requested_max_tokens = int(os.environ.get("IFM_TEACHER_MAX_NEW_TOKENS", "2048"))
    retry_max_tokens = [requested_max_tokens] + [
        value for value in (4096, 2048, 1024, 512) if value < requested_max_tokens
    ]
    retry_max_tokens = [
        value
        for idx, value in enumerate(retry_max_tokens)
        if value > 0 and value not in retry_max_tokens[:idx]
    ]
    last_error: Exception | None = None
    for max_tokens in retry_max_tokens:
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": os.environ.get("IFM_TEACHER_SYSTEM_PROMPT", default_system),
                },
                {
                    "role": "user",
                    "content": prompt[
                        : int(os.environ.get("IFM_MAX_TEACHER_INPUT_CHARS", "16000"))
                    ],
                },
            ],
            "temperature": float(os.environ.get("IFM_TEACHER_TEMPERATURE", "0")),
            "top_p": float(os.environ.get("IFM_TEACHER_TOP_P", "1")),
            "max_tokens": max_tokens,
        }
        response = requests.post(
            f"{base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=float(os.environ.get("IFM_TEACHER_TIMEOUT", "180")),
        )
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            body = response.text[:2000]
            last_error = RuntimeError(
                f"Teacher request failed at {base_url} with max_tokens={max_tokens}: "
                f"{response.status_code} {body}"
            )
            if (
                response.status_code == 400
                and max_tokens > 512
                and (
                    "max_tokens" in body
                    or "max_completion_tokens" in body
                    or "maximum context length" in body
                )
            ):
                continue
            raise last_error from exc
        return response.json()["choices"][0]["message"]["content"].strip()
    if last_error is not None:
        raise last_error
    raise RuntimeError("Teacher request failed before receiving a response.")


def _invalid_teacher_fallback_policy() -> str:
    configured = os.environ.get("IFM_INVALID_TEACHER_FALLBACK")
    if configured:
        return configured.strip().lower()
    variant = os.environ.get("IFM_ONLINE_TRAINING_VARIANT", "substep_masked_sft").strip().lower()
    if variant in {"full_corrected_solution_sft", "full_corrected", "full"}:
        return "oracle"
    return "drop"


def _oracle_fallback_substeps(row: dict[str, Any]) -> list[dict[str, Any]]:
    oracle = str(row.get("gold_solution") or row.get("solution") or "").strip()
    if not oracle:
        from ifm_miles.full_corrected_solution import best_gold_answer, final_answer_line

        answer = best_gold_answer(row)
        oracle = final_answer_line(answer) if answer else ""
    if not oracle:
        return []
    return [
        {
            "substep_id": 1,
            "student_substep": "[invalid teacher JSON fallback]",
            "is_correct": False,
            "corrected_substep": oracle,
            "feedback": "teacher response was not valid strict JSON; using oracle fallback target",
        }
    ]


def _call_teacher(row: dict[str, Any]) -> tuple[list[dict[str, Any]], str, str, dict[str, Any]]:
    backend = os.environ.get("IFM_TEACHER_BACKEND", "openai_compatible")
    use_oracle = _env_bool("IFM_USE_ORACLE_SOLUTION", True)
    prompt = make_teacher_prompt(row, use_oracle=use_oracle)
    if backend == "openai_compatible":
        raw = _call_openai_compatible_teacher(prompt)
    elif backend == "heuristic":
        raw = "{}"
    else:
        raise ValueError(
            f"Unsupported IFM_TEACHER_BACKEND={backend!r}. Use openai_compatible or heuristic."
        )
    parsed = extract_json(raw)
    status = {
        "teacher_json_parse_ok": bool(parsed.get("_parse_ok", False)),
        "teacher_json_schema_ok": has_teacher_schema(parsed),
        "teacher_parse_error": parsed.get("_parse_error"),
        "invalid_teacher_fallback": "none",
        "drop_sample": False,
    }
    if not status["teacher_json_schema_ok"]:
        policy = _invalid_teacher_fallback_policy()
        status["invalid_teacher_fallback"] = policy
        if policy == "oracle":
            return _oracle_fallback_substeps(row), prompt, raw, status
        if policy in {"drop", "skip"}:
            status["drop_sample"] = True
            return [], prompt, raw, status
        raise ValueError(
            f"Teacher returned invalid JSON/schema and IFM_INVALID_TEACHER_FALLBACK={policy!r} is unsupported."
        )
    return normalize_substeps(parsed, str(row.get("student_solution") or "")), prompt, raw, status


def _build_training_feature(row: dict[str, Any], tokenizer, max_seq_length: int):
    variant = os.environ.get("IFM_ONLINE_TRAINING_VARIANT", "substep_masked_sft").strip().lower()
    if variant in {"substep_masked_sft", "masked", "masked_sft"}:
        from ifm_miles.substep_masking import build_feature

        return build_feature(row, tokenizer, max_seq_length), "substep_masked_sft"
    if variant in {"full_corrected_solution_sft", "full_corrected", "full"}:
        from ifm_miles.full_corrected_solution import build_feature

        return build_feature(row, tokenizer, max_seq_length), "full_corrected_solution_sft"
    raise ValueError(
        f"Unsupported IFM_ONLINE_TRAINING_VARIANT={variant!r}. "
        "Use substep_masked_sft or full_corrected_solution_sft."
    )


def _parse_with_math_verify(text: str | None) -> Any | None:
    if not _env_bool("IFM_ENABLE_STUDENT_MATH_VERIFY", True):
        return None
    if text and len(text) > 100000:
        text = text[:100000]
    try:
        current_limit = sys.get_int_max_str_digits()
        if current_limit < 10000:
            sys.set_int_max_str_digits(10000)
    except Exception:
        pass
    try:
        from math_verify import parse

        # The normal rollout thread cannot use math-verify's signal timeout.
        # The isolated verifier worker runs on a process main thread and opts in.
        parsing_timeout = None
        if _env_bool("IFM_MATH_VERIFY_INTERNAL_TIMEOUTS", False):
            parsing_timeout = _env_int("IFM_MATH_VERIFY_PARSE_TIMEOUT_SECONDS", 5)
        parsed = parse(text or "", parsing_timeout=parsing_timeout)
    except Exception:
        return None
    if not parsed:
        return None
    filtered = []
    for item in parsed:
        if isinstance(item, str) and len(item) > 5000:
            continue
        filtered.append(item)
    return filtered or None


def _verify_student_final_answer(row: dict[str, Any]) -> dict[str, Any]:
    from ifm_miles.full_corrected_solution import best_gold_answer, extract_final_answer
    from ifm_miles.math_answers import normalized_answers_match

    student_solution = str(row.get("student_solution") or "")
    gold_answer = best_gold_answer(row)
    student_answer = extract_final_answer(student_solution)
    result: dict[str, Any] = {
        "verification_method": "math_verify.parse(extracted_final_answer)+verify",
        "math_verify_enabled": _env_bool("IFM_ENABLE_STUDENT_MATH_VERIFY", True),
        "math_verify_available": False,
        "gold_answer": gold_answer,
        "student_final_answer": student_answer,
        "final_answer_correct": False,
        "parsing_failure": True,
        "verification_error": None,
        "parsed_solution": None,
        "parsed_generated_solution": None,
        "fallback_exact_answer_match": bool(
            gold_answer and student_answer and gold_answer.strip() == student_answer.strip()
        ),
        "fallback_normalized_answer_match": normalized_answers_match(student_answer, gold_answer),
    }
    if not result["math_verify_enabled"]:
        result["verification_method"] = "disabled"
        return result

    try:
        import math_verify  # noqa: F401

        result["math_verify_available"] = True
    except Exception as exc:
        result["verification_error"] = f"math_verify import failed: {exc}"
        return result

    # Parsing only the extracted answers is both cheaper and less ambiguous than
    # parsing entire multi-page derivations.
    gold_parsed = _parse_with_math_verify(gold_answer)
    student_parsed = _parse_with_math_verify(student_answer)
    result["parsed_solution"] = str(gold_parsed) if gold_parsed is not None else None
    result["parsed_generated_solution"] = (
        str(student_parsed) if student_parsed is not None else None
    )
    result["parsing_failure"] = gold_parsed is None or student_parsed is None
    if gold_parsed is None or student_parsed is None:
        return result
    try:
        from math_verify import verify

        timeout_seconds = None
        if _env_bool("IFM_MATH_VERIFY_INTERNAL_TIMEOUTS", False):
            timeout_seconds = _env_int("IFM_MATH_VERIFY_COMPARE_TIMEOUT_SECONDS", 5)
        result["final_answer_correct"] = bool(
            verify(gold_parsed, student_parsed, timeout_seconds=timeout_seconds)
        )
    except Exception as exc:
        result["verification_error"] = str(exc)
    return result


def _teacher_localization_summary(row: dict[str, Any]) -> dict[str, Any]:
    def is_final_answer_step(step: dict[str, Any]) -> bool:
        feedback = str(step.get("feedback") or "").strip().lower()
        student = str(step.get("student_substep") or "").strip().lower()
        corrected = str(step.get("corrected_substep") or "").strip().lower()
        return (
            feedback == "teacher final answer"
            or student.startswith("final answer")
            or corrected.startswith("final answer")
        )

    incorrect = [step for step in row.get("substeps", []) if not step.get("is_correct")]
    nonfinal_incorrect = [step for step in incorrect if not is_final_answer_step(step)]
    first = incorrect[0] if incorrect else {}
    first_nonfinal = nonfinal_incorrect[0] if nonfinal_incorrect else {}
    return {
        "num_substeps": row.get("num_substeps"),
        "num_incorrect_substeps": row.get("num_incorrect_substeps"),
        "has_any_incorrect_or_final_fix": bool(incorrect),
        "has_nonfinal_localized_error": bool(nonfinal_incorrect),
        "first_incorrect_substep_id": first.get("substep_id"),
        "first_incorrect_student_substep": first.get("student_substep"),
        "first_correction": first.get("corrected_substep"),
        "first_feedback": first.get("feedback"),
        "first_nonfinal_error_substep_id": first_nonfinal.get("substep_id"),
        "first_nonfinal_error_student_substep": first_nonfinal.get("student_substep"),
        "first_nonfinal_correction": first_nonfinal.get("corrected_substep"),
        "first_nonfinal_feedback": first_nonfinal.get("feedback"),
    }


def _write_debug_rollout(row: dict[str, Any], training_variant: str, feature) -> None:
    debug_dir = os.environ.get("IFM_ROLLOUT_DEBUG_DIR")
    if not debug_dir:
        return
    Path(debug_dir).mkdir(parents=True, exist_ok=True)
    path = Path(debug_dir) / f"rollouts_pid{os.getpid()}.jsonl"
    payload = {
        "source_metadata": row.get("_source_metadata"),
        "source_line_index": row.get("source_line_index"),
        "unique_id": row.get("unique_id"),
        "problem": row.get("problem"),
        "actor_prompt": row.get("prompt"),
        "human_solution": row.get("solution") or row.get("gold_solution"),
        "gold_answer": row.get("student_final_answer_check", {}).get("gold_answer"),
        "student_solution": row.get("student_solution"),
        "student_final_answer_check": row.get("student_final_answer_check"),
        "substeps": row.get("substeps"),
        "teacher_localization": _teacher_localization_summary(row),
        "teacher_prompt_mode": row.get("teacher_prompt_mode"),
        "teacher_prompt": row.get("teacher_prompt"),
        "teacher_raw_output": row.get("teacher_raw_output"),
        "teacher_json_parse_ok": row.get("teacher_json_parse_ok"),
        "teacher_json_schema_ok": row.get("teacher_json_schema_ok"),
        "teacher_parse_error": row.get("teacher_parse_error"),
        "invalid_teacher_fallback": row.get("invalid_teacher_fallback"),
        "drop_sample": row.get("drop_sample"),
        "actor_seconds": row.get("actor_seconds"),
        "student_verify_seconds": row.get("student_verify_seconds"),
        "teacher_seconds": row.get("teacher_seconds"),
        "total_sample_seconds": row.get("total_sample_seconds"),
        "target_solution": getattr(feature, "target_solution", None),
        "final_answer_line": getattr(feature, "final_answer_line", None),
        "final_answer_source": getattr(feature, "final_answer_source", None),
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


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return int(value)


async def _process_sample(
    args, sample, tokenizer, max_seq_length: int, semaphore: asyncio.Semaphore
):
    async with semaphore:
        start_time = time.monotonic()
        metadata = sample.metadata or {}
        problem = str(metadata.get("problem") or sample.prompt or "")
        prompt = exact_math_prompt(problem)
        actor_start = time.monotonic()
        student_solution = await _generate_actor(args, sample, prompt)
        actor_seconds = time.monotonic() - actor_start
        row = {
            **metadata,
            "_source_metadata": metadata,
            "problem": problem,
            "prompt": prompt,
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
        substeps, teacher_prompt, teacher_raw_output, teacher_status = await asyncio.to_thread(
            _call_teacher, row
        )
        teacher_seconds = time.monotonic() - teacher_start
        row.update(
            {
                "teacher_correction_schema": "substep_dict_v1",
                "teacher_prompt_mode": os.environ.get("IFM_TEACHER_PROMPT_MODE", "substeps"),
                "teacher_prompt": teacher_prompt,
                "teacher_raw_output": teacher_raw_output,
                "teacher_used_oracle_solution": _env_bool("IFM_USE_ORACLE_SOLUTION", True),
                **teacher_status,
                "substeps": substeps,
                "num_substeps": len(substeps),
                "num_incorrect_substeps": sum(1 for step in substeps if not step["is_correct"]),
            }
        )
        feature, training_variant = _build_training_feature(row, tokenizer, max_seq_length)
        row["actor_seconds"] = round(actor_seconds, 3)
        row["student_verify_seconds"] = round(verify_seconds, 3)
        row["teacher_seconds"] = round(teacher_seconds, 3)
        row["total_sample_seconds"] = round(time.monotonic() - start_time, 3)
        _write_debug_rollout(row, training_variant, feature)
        if row.get("drop_sample"):
            sample.remove_sample = True
        if feature.loss_token_count <= 0 and not _env_bool(
            "IFM_INCLUDE_ALL_CORRECT_EXAMPLES", False
        ):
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
    groups = data_source.get_samples(args.rollout_batch_size)
    return await asyncio.gather(*[_generate_group(args, group) for group in groups])


def generate_rollout(args, rollout_id, data_source, evaluation=False):
    if evaluation:
        return {}
    return asyncio.run(_generate_rollout_async(args, data_source))
