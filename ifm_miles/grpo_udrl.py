from __future__ import annotations

import itertools
import math
from collections import defaultdict
from typing import Any

from miles.utils.types import Sample

DEFAULT_WRONGNESS_TAG = "Here is a wrong way to solve this question."
DEFAULT_CRITIQUE_TARGET = "This attempted solution is incorrect."

UDRL_WRONG_PROMPT_TEMPLATE = (
    "You are a math expert. I am going to give you a math Problem and a requested outcome. "
    "When you respond, write only the requested Solution, thinking step by step.\n\n"
    "Problem:\n{problem}\n\n"
    "Requested outcome:\n{wrongness_tag}\n\n"
    "Solution:"
)

UDRL_CRITIQUE_PROMPT_TEMPLATE = (
    "You are a math solution critic. I am going to give you a math Problem and a proposed Solution attempt. "
    "Your task is only to classify or briefly diagnose the attempt. Do not continue the solution. "
    "Do not produce a corrected solution.\n\n"
    "Problem:\n{problem}\n\n"
    "Proposed solution attempt:\n{wrong_solution}\n\n"
    "Critique:"
)


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def build_wrong_solution_prompt(problem: str, wrongness_tag: str | None = None) -> str:
    tag = (wrongness_tag or DEFAULT_WRONGNESS_TAG).strip() or DEFAULT_WRONGNESS_TAG
    return UDRL_WRONG_PROMPT_TEMPLATE.format(problem=str(problem).strip(), wrongness_tag=tag)


def build_wrong_solution_critique_prompt(problem: str, wrong_solution: str) -> str:
    return UDRL_CRITIQUE_PROMPT_TEMPLATE.format(
        problem=str(problem).strip(),
        wrong_solution=str(wrong_solution).strip(),
    )


def normalize_grpo_rewards(args: Any, samples: list[Sample]) -> tuple[list[float], list[float]]:
    """Return raw rewards and GRPO-normalized rewards while ignoring UDRL aux rows.

    UDRL aux samples are ordinary token sequences for the model forward pass, but
    they should not affect group reward statistics. Their policy loss mask is
    zeroed and their processed reward is kept at 0.
    """

    raw_rewards = [float(sample.get_reward_value(args) or 0.0) for sample in samples]
    processed = [0.0 for _ in samples]

    if getattr(args, "advantage_estimator", "grpo") not in {
        "grpo",
        "gspo",
        "reinforce_plus_plus_baseline",
    }:
        return raw_rewards, raw_rewards

    if not getattr(args, "rewards_normalization", True):
        return raw_rewards, raw_rewards

    group_to_indices: dict[Any, list[int]] = defaultdict(list)
    for idx, sample in enumerate(samples):
        metadata = sample.train_metadata or sample.metadata or {}
        if metadata.get("ifm_sample_role") != "grpo":
            continue
        group_key = metadata.get("ifm_grpo_group_index", sample.group_index)
        group_to_indices[group_key].append(idx)

    use_std = bool(getattr(args, "grpo_std_normalization", True))
    for indices in group_to_indices.values():
        values = [raw_rewards[idx] for idx in indices]
        mean = sum(values) / max(len(values), 1)
        centered = [value - mean for value in values]
        if use_std and len(values) > 1:
            variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
            std = math.sqrt(max(variance, 0.0))
            centered = [value / (std + 1e-6) for value in centered]
        for idx, value in zip(indices, centered, strict=True):
            processed[idx] = float(value)

    return raw_rewards, processed


def convert_samples_to_train_data(
    args: Any, samples: list[Sample] | list[list[Sample]]
) -> dict[str, Any]:
    """Miles custom converter for mixed GRPO and UDRL auxiliary samples."""

    while samples and isinstance(samples[0], list):
        samples = list(itertools.chain.from_iterable(samples))  # type: ignore[assignment]
    flat_samples: list[Sample] = list(samples)  # type: ignore[arg-type]

    raw_rewards, rewards = normalize_grpo_rewards(args, flat_samples)
    train_data: dict[str, Any] = {
        "tokens": [sample.tokens for sample in flat_samples],
        "response_lengths": [sample.response_length for sample in flat_samples],
        "rewards": rewards,
        "raw_reward": raw_rewards,
        "truncated": [
            1 if sample.status == Sample.Status.TRUNCATED else 0 for sample in flat_samples
        ],
        "sample_indices": [sample.index for sample in flat_samples],
    }

    loss_masks = []
    metadata = []
    include_rollout_log_probs = bool(
        getattr(args, "use_rollout_logprobs", False) or getattr(args, "get_mismatch_metrics", False)
    )
    rollout_log_probs = []
    for sample in flat_samples:
        if sample.loss_mask is None:
            sample.loss_mask = [1] * sample.response_length
        if sample.remove_sample:
            sample.loss_mask = [0] * sample.response_length
        assert len(sample.loss_mask) == sample.response_length, (
            f"loss mask length {len(sample.loss_mask)} != response length {sample.response_length}"
        )
        loss_masks.append(sample.loss_mask)

        train_metadata = sample.train_metadata or {}
        if not train_metadata:
            train_metadata = {
                "ifm_sample_role": "grpo",
                "ifm_training_variant": "grpo_udrl",
                "ifm_udrl_sft_loss_mask": [0] * sample.response_length,
            }
        metadata.append(train_metadata)

        if include_rollout_log_probs:
            if sample.rollout_log_probs is None:
                rollout_log_probs.append([0.0] * sample.response_length)
            else:
                assert len(sample.rollout_log_probs) == sample.response_length, (
                    f"rollout_log_probs length {len(sample.rollout_log_probs)} "
                    f"!= response length {sample.response_length}"
                )
                rollout_log_probs.append(sample.rollout_log_probs)

    train_data["loss_masks"] = loss_masks
    train_data["metadata"] = metadata

    if include_rollout_log_probs:
        train_data["rollout_log_probs"] = rollout_log_probs

    if any(sample.weight_versions for sample in flat_samples):
        train_data["weight_versions"] = [sample.weight_versions for sample in flat_samples]

    if getattr(args, "use_dynamic_global_batch_size", False):
        train_data["dynamic_global_batch_size"] = len(flat_samples)

    return train_data
