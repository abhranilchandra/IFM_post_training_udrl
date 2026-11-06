from __future__ import annotations

import json
import os
from typing import Any

from miles.utils.types import Sample


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return int(value)


def _sample_role(sample: Sample) -> str:
    metadata = sample.train_metadata or sample.metadata or {}
    return str(metadata.get("ifm_sample_role") or "grpo")


def _sample_outcome(sample: Sample) -> str:
    metadata = sample.train_metadata or sample.metadata or {}
    return str(metadata.get("ifm_udrl_outcome") or "wrong").strip().lower()


def _terminal_eos_ids(tokenizer: Any) -> set[int]:
    ids: set[int] = set()
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_token_id, int):
        ids.add(eos_token_id)
    elif eos_token_id is not None:
        ids.update(int(value) for value in eos_token_id)
    extra_ids = os.environ.get("IFM_UDRL_EXTRA_EOS_TOKEN_IDS", "")
    ids.update(int(value.strip()) for value in extra_ids.split(",") if value.strip())
    return ids


def sanitize_udrl_rollout_groups(
    groups: list[list[Sample]],
    tokenizer: Any,
    *,
    udrl_only: bool,
) -> list[list[Sample]]:
    """Filter degenerate UDRL targets and make loss masks match the objective."""

    min_target_tokens = _env_int("IFM_UDRL_MIN_TARGET_TOKENS", 32)
    mask_wrong_eos = _env_bool("IFM_UDRL_MASK_WRONG_TERMINAL_EOS", True)
    eos_ids = _terminal_eos_ids(tokenizer)
    sanitized_groups: list[list[Sample]] = []
    stats = {
        "source_samples": 0,
        "source_short_or_eos": 0,
        "aux_candidates": 0,
        "aux_dropped_short": 0,
        "aux_dropped_empty_mask": 0,
        "aux_wrong_terminal_eos_masked": 0,
        "aux_kept": 0,
        "aux_active_tokens": 0,
    }

    for group in groups:
        sanitized: list[Sample] = []
        for sample in group:
            role = _sample_role(sample)
            if role not in {"mentor_sft_aux", "udrl_aux"}:
                stats["source_samples"] += 1
                source_length = int(sample.response_length or 0)
                source_tokens = list(sample.tokens[-source_length:]) if source_length else []
                if source_length < min_target_tokens or (
                    source_tokens and source_tokens[-1] in eos_ids and source_length == 1
                ):
                    stats["source_short_or_eos"] += 1
                if udrl_only:
                    sample.loss_mask = [0] * source_length
                sanitized.append(sample)
                continue

            stats["aux_candidates"] += 1
            response_length = int(sample.response_length or 0)
            if response_length < min_target_tokens:
                stats["aux_dropped_short"] += 1
                continue

            mask = list(sample.loss_mask or [1] * response_length)
            if len(mask) != response_length:
                raise ValueError(
                    f"UDRL aux loss-mask length {len(mask)} does not match response length {response_length}"
                )

            response_tokens = list(sample.tokens[-response_length:])
            outcome = _sample_outcome(sample)
            if (
                mask_wrong_eos
                and outcome == "wrong"
                and response_tokens
                and response_tokens[-1] in eos_ids
            ):
                mask[-1] = 0
                stats["aux_wrong_terminal_eos_masked"] += 1
            if not any(mask):
                stats["aux_dropped_empty_mask"] += 1
                continue

            sample.loss_mask = mask
            train_metadata = dict(sample.train_metadata or {})
            train_metadata.update(
                {
                    "ifm_udrl_target_guard": "min_tokens_and_wrong_eos_mask",
                    "ifm_udrl_min_target_tokens": min_target_tokens,
                    "ifm_udrl_terminal_eos_masked": bool(
                        response_tokens
                        and response_tokens[-1] in eos_ids
                        and outcome == "wrong"
                        and mask_wrong_eos
                    ),
                    "ifm_udrl_active_target_tokens": sum(mask),
                }
            )
            sample.train_metadata = train_metadata
            sanitized.append(sample)
            stats["aux_kept"] += 1
            stats["aux_active_tokens"] += sum(mask)
        sanitized_groups.append(sanitized)
    print(
        "[IFM_UDRL_GUARD] "
        + json.dumps(
            {
                **stats,
                "min_target_tokens": min_target_tokens,
                "mask_wrong_terminal_eos": mask_wrong_eos,
                "udrl_only": udrl_only,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return sanitized_groups
