from __future__ import annotations

import asyncio
from functools import lru_cache
import json
import os
from pathlib import Path
import socket
import time
from typing import Any

from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_hub.single_turn import generate as single_turn_generate
from miles.rollout.generate_utils.generate_endpoint_utils import compute_prompt_ids_from_sample
from miles.utils.types import Sample

from ifm_miles.miles_runtime.prompts import actor_prompt, udrl_prompt
from ifm_miles.miles_runtime.math_verifier import final_answer_check_is_correct
from ifm_miles.miles_runtime.settings import runtime_config
from ifm_miles.rollouts.safe_math_verify import (
    ensure_verifier_ready,
    verify_student_final_answer,
)


SFT_DOMAIN_TAG = "sft_synthetic"
GRPO_DOMAIN_TAG = "grpo"


def add_arguments(parser):
    parser.add_argument(
        "--ifm-runtime-config",
        type=str,
        required=True,
        help="Resolved IFM Miles runtime YAML shared by rollout and training workers.",
    )
    return parser


def _problem(sample: Sample) -> str:
    metadata = sample.metadata or {}
    return str(metadata.get("problem") or sample.prompt or "").strip()


def _reward(config: dict[str, Any], check: dict[str, Any]) -> float:
    objective = config["objective"]
    correct = final_answer_check_is_correct(
        check,
        fallback_exact=bool(objective["fallback_exact"]),
        fallback_normalized=bool(objective["fallback_normalized"]),
    )
    return float(objective["correct_reward"] if correct else objective["wrong_reward"])


def _udrl_aux_decision(
    config: dict[str, Any],
    check: dict[str, Any],
    *,
    is_correct: bool,
    evaluation: bool,
) -> tuple[bool, str | None]:
    if config["objective"]["kind"] == "grpo":
        return False, "grpo_objective"
    if evaluation:
        return False, "evaluation"
    udrl = config["objective"]["udrl"]
    if udrl.get("drop_verification_errors", True) and check.get("verification_error"):
        return False, "verification_error"
    examples = udrl["examples"]
    if is_correct and examples == "wrong_only":
        return False, "correct_not_selected"
    if not is_correct and examples == "correct_only":
        return False, "wrong_not_selected"
    return True, None


def _token_ids(value: Any) -> set[int]:
    if value is None:
        return set()
    if isinstance(value, int):
        return {value}
    if isinstance(value, (list, tuple, set)):
        return {int(item) for item in value}
    return set()


@lru_cache(maxsize=None)
def _checkpoint_eos_ids(hf_checkpoint: str | None) -> frozenset[int]:
    if not hf_checkpoint:
        return frozenset()
    root = Path(hf_checkpoint)
    values: set[int] = set()
    for filename in ("config.json", "generation_config.json"):
        path = root / filename
        if not path.is_file():
            continue
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
            values.update(_token_ids(config.get("eos_token_id")))
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return frozenset(values)


def _eos_ids(tokenizer: Any, hf_checkpoint: str | None = None) -> set[int]:
    eos = getattr(tokenizer, "eos_token_id", None)
    return _token_ids(eos) | set(_checkpoint_eos_ids(hf_checkpoint))


def _build_aux_sample(
    input: GenerateFnInput,
    source: Sample,
    original_prompt: str | list[dict[str, str]],
    *,
    is_correct: bool,
) -> Sample | None:
    config = runtime_config(input.args)
    udrl = config["objective"]["udrl"]
    tokenizer = input.state.tokenizer
    response_length = int(source.response_length or 0)
    if response_length <= 0 or source.remove_sample:
        return None
    if udrl["drop_truncated"] and source.status == Sample.Status.TRUNCATED:
        return None

    outcome = "correct" if is_correct else "wrong"
    outcome_tag = udrl["correct_tag"] if is_correct else udrl["wrong_tag"]
    prompt = udrl_prompt(
        original_prompt,
        outcome_tag,
        model_prompt_mode=config["model"]["prompt_mode"],
        tokenizer=tokenizer,
        # Old resolved configs predate this field and must remain resumable.
        prompt_layout=udrl.get("prompt_layout", "legacy_user_relabel"),
    )
    prompt_holder = Sample(prompt=prompt)
    prompt_ids = list(compute_prompt_ids_from_sample(input.state, prompt_holder))
    response_tokens = list(source.tokens[-response_length:])
    available = int(config["training"]["max_seq_length"]) - len(prompt_ids)
    aux_target_truncated = len(response_tokens) > max(available, 0)
    if aux_target_truncated and udrl["drop_truncated"]:
        return None
    response_tokens = response_tokens[: max(available, 0)]
    if len(response_tokens) < int(udrl["min_target_tokens"]):
        return None

    loss_mask = [1] * len(response_tokens)
    terminal_token_id = response_tokens[-1] if response_tokens else None
    configured_eos_ids = _eos_ids(tokenizer, config.get("model", {}).get("hf_checkpoint"))
    terminal_eos_masked = False
    if (
        not is_correct
        and udrl["mask_wrong_terminal_eos"]
        and terminal_token_id in configured_eos_ids
    ):
        loss_mask[-1] = 0
        terminal_eos_masked = True
    if not any(loss_mask):
        return None

    source_index = int(source.index or 0)
    rollout_id = source.rollout_id if source.rollout_id is not None else source_index
    aux = Sample(
        group_index=source.group_index,
        index=-(source_index + 1),
        rollout_id=rollout_id,
        prompt=prompt,
        tokens=prompt_ids + response_tokens,
        response=tokenizer.decode(response_tokens, skip_special_tokens=False),
        response_length=len(response_tokens),
        label=source.label,
        reward=0.0,
        loss_mask=loss_mask,
        rollout_log_probs=[0.0] * len(response_tokens),
        weight_versions=list(source.weight_versions),
        status=Sample.Status.COMPLETED,
    )
    aux.train_metadata = {
        "domain": SFT_DOMAIN_TAG,
        "ifm_training_variant": config["objective"]["kind"],
        "ifm_sample_role": "mentor_sft_aux",
        "ifm_source_sample_index": source.index,
        "ifm_grpo_group_index": source.group_index,
        "ifm_udrl_outcome": outcome,
        "ifm_udrl_aux_target_truncated": aux_target_truncated,
        "ifm_udrl_terminal_token_id": terminal_token_id,
        "ifm_udrl_configured_eos_ids": sorted(configured_eos_ids),
        "ifm_udrl_terminal_eos_masked": terminal_eos_masked,
        "ifm_udrl_active_target_tokens": sum(loss_mask),
    }
    aux.metadata = {
        **(source.metadata or {}),
        "domain": SFT_DOMAIN_TAG,
        "ifm_sample_role": "mentor_sft_aux",
        "ifm_udrl_outcome": outcome,
        "ifm_udrl_aux_target_truncated": aux_target_truncated,
        "ifm_udrl_terminal_token_id": terminal_token_id,
        "ifm_udrl_configured_eos_ids": sorted(configured_eos_ids),
        "ifm_udrl_terminal_eos_masked": terminal_eos_masked,
        "ifm_source_sample_index": source.index,
        "ifm_source_weight_versions": list(source.weight_versions),
    }
    return aux


def _write_local_rollout(
    config: dict[str, Any],
    source: Sample,
    aux: Sample | None,
    auxiliaries: list[Sample] | None = None,
) -> None:
    if not config["logging"]["custom_rollout_jsonl"]:
        return
    directory = Path(config["logging"]["rollout_jsonl_directory"])
    directory.mkdir(parents=True, exist_ok=True)
    hostname = socket.gethostname().split(".", 1)[0]
    path = directory / f"rollouts_{hostname}_pid{os.getpid()}.jsonl"
    metadata = source.metadata or {}
    check = metadata.get("ifm_final_answer_check") or {}
    record = {
        "sample_index": source.index,
        "group_index": source.group_index,
        "rollout_id": source.rollout_id,
        "problem": metadata.get("problem"),
        "human_solution": metadata.get("solution") or metadata.get("gold_solution"),
        "student_solution": source.response,
        "reward": source.reward,
        "response_length": source.response_length,
        "status": source.status.value,
        "weight_versions": list(source.weight_versions),
        "final_answer_check": check,
        "verification_seconds": metadata.get("ifm_verification_seconds"),
        "created_udrl_aux": aux is not None,
        "udrl_outcome": (aux.train_metadata or {}).get("ifm_udrl_outcome") if aux else None,
        "udrl_response_length": aux.response_length if aux else 0,
        "udrl_active_tokens": sum(aux.loss_mask or []) if aux else 0,
        "udrl_terminal_token_id": (aux.train_metadata or {}).get("ifm_udrl_terminal_token_id")
        if aux
        else None,
        "udrl_configured_eos_ids": (aux.train_metadata or {}).get("ifm_udrl_configured_eos_ids")
        if aux
        else None,
        "udrl_terminal_eos_masked": (aux.train_metadata or {}).get("ifm_udrl_terminal_eos_masked")
        if aux
        else None,
        "udrl_skip_reason": metadata.get("ifm_udrl_aux_skip_reason"),
        "udrl_cache_epoch": (aux.train_metadata or {}).get("ifm_udrl_cache_epoch") if aux else None,
        "udrl_cache_sha256": (aux.train_metadata or {}).get("ifm_udrl_cache_sha256")
        if aux
        else None,
        "udrl_cache_source_ids": [
            (item.train_metadata or {}).get("ifm_udrl_source_id")
            for item in (auxiliaries if auxiliaries is not None else ([aux] if aux else []))
        ],
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    config = runtime_config(input.args)
    sample = input.sample
    frozen_cache = None
    frozen_slot = None
    if config["objective"]["udrl"]["source"] == "epoch_frozen" and not input.evaluation:
        from ifm_miles.miles_runtime.epoch_frozen_udrl import cache_for_sample

        frozen_cache, frozen_slot = await cache_for_sample(config, int(sample.index))
    metadata = dict(sample.metadata or {})
    problem = _problem(sample)
    formatted_prompt = actor_prompt(problem, config["model"]["prompt_mode"])
    sample.prompt = formatted_prompt

    # Hide one-time SymPy/parser process startup behind the first SGLang decode.
    verifier_ready = asyncio.create_task(ensure_verifier_ready())
    sample = (await single_turn_generate(input)).samples
    await verifier_ready
    if isinstance(sample, list):
        raise TypeError("IFM single-turn generation expected one source sample")

    row = {
        **metadata,
        "problem": problem,
        "prompt": formatted_prompt,
        "student_solution": sample.response.strip(),
    }
    verify_start = time.monotonic()
    check = await verify_student_final_answer(row)
    verify_seconds = time.monotonic() - verify_start
    reward = _reward(config, check)
    is_correct = reward > float(config["objective"]["wrong_reward"])

    sample.rollout_id = (
        sample.rollout_id if sample.rollout_id is not None else int(sample.index or 0)
    )
    sample.reward = reward
    sample.loss_mask = [1] * int(sample.response_length or 0)
    sample.non_generation_time += verify_seconds
    if sample.response_length <= 0:
        sample.remove_sample = True
    sample.train_metadata = {
        "domain": GRPO_DOMAIN_TAG,
        "ifm_training_variant": config["objective"]["kind"],
        "ifm_sample_role": "grpo",
        "ifm_grpo_group_index": sample.group_index,
        "ifm_reward": reward,
        "ifm_final_answer_correct": is_correct,
    }
    sample.metadata = {
        **metadata,
        "problem": problem,
        "ifm_sample_role": "grpo",
        "ifm_reward": reward,
        "ifm_final_answer_correct": is_correct,
        "ifm_final_answer_check": check,
        "ifm_verification_seconds": verify_seconds,
    }

    aux = None
    auxiliaries: list[Sample] = []
    if frozen_cache is not None:
        from ifm_miles.miles_runtime.epoch_frozen_udrl import build_aux_samples

        auxiliaries = build_aux_samples(input, sample, frozen_cache, int(frozen_slot))
        aux = auxiliaries[0] if auxiliaries else None
        aux_skip_reason = None if auxiliaries else "no_frozen_cache_target_at_slot"
    else:
        create_aux, aux_skip_reason = _udrl_aux_decision(
            config,
            check,
            is_correct=is_correct,
            evaluation=input.evaluation,
        )
        if create_aux:
            aux = _build_aux_sample(input, sample, formatted_prompt, is_correct=is_correct)
            if aux is None:
                aux_skip_reason = "target_filtered"
            else:
                auxiliaries = [aux]

    sample.train_metadata["ifm_udrl_aux_skip_reason"] = aux_skip_reason
    sample.metadata["ifm_udrl_aux_skip_reason"] = aux_skip_reason

    _write_local_rollout(config, sample, aux, auxiliaries)
    if config["objective"]["kind"] != "grpo" and not input.evaluation:
        return GenerateFnOutput(samples=[sample, *auxiliaries])
    return GenerateFnOutput(samples=sample)


generate.add_arguments = add_arguments
