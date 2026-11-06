from __future__ import annotations

import itertools
import math
from collections import defaultdict
from typing import Any

from miles.utils.types import Sample

from ifm_miles.miles_runtime.settings import runtime_config


def _flatten(samples: list[Sample] | list[list[Sample]]) -> list[Sample]:
    data: Any = samples
    while data and isinstance(data[0], list):
        data = list(itertools.chain.from_iterable(data))
    return list(data)


def _is_rl(sample: Sample) -> bool:
    metadata = sample.train_metadata or sample.metadata or {}
    return metadata.get("ifm_sample_role") != "mentor_sft_aux"


def _normalize_rewards(args: Any, samples: list[Sample]) -> tuple[list[float], list[float]]:
    raw = [float(sample.get_reward_value(args) or 0.0) for sample in samples]
    if not getattr(args, "rewards_normalization", True):
        return raw, raw.copy()
    if getattr(args, "advantage_estimator", "grpo") not in {
        "grpo",
        "gspo",
        "reinforce_plus_plus_baseline",
    }:
        return raw, raw.copy()

    normalized = [0.0] * len(samples)
    groups: dict[Any, list[int]] = defaultdict(list)
    for position, sample in enumerate(samples):
        if not _is_rl(sample):
            continue
        metadata = sample.train_metadata or sample.metadata or {}
        groups[metadata.get("ifm_grpo_group_index", sample.group_index)].append(position)

    use_std = bool(getattr(args, "grpo_std_normalization", True)) and getattr(
        args, "advantage_estimator", "grpo"
    ) in {"grpo", "gspo"}
    for positions in groups.values():
        values = [raw[position] for position in positions]
        mean = sum(values) / len(values)
        centered = [value - mean for value in values]
        if use_std and len(values) > 1:
            variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
            scale = math.sqrt(max(variance, 0.0)) + 1.0e-6
            centered = [value / scale for value in centered]
        for position, value in zip(positions, centered, strict=True):
            normalized[position] = float(value)
    return raw, normalized


def _rollout_mask_sums(samples: list[Sample], loss_masks: list[list[int]]) -> list[int]:
    # Policy loss/TIS denominators include only source trajectories. Auxiliary
    # SFT rows use their own reducer in the custom objective.
    totals: dict[int, int] = defaultdict(int)
    rollout_ids = [
        int(sample.rollout_id if sample.rollout_id is not None else sample.index)
        for sample in samples
    ]
    for rollout_id, sample, mask in zip(rollout_ids, samples, loss_masks, strict=True):
        if _is_rl(sample):
            totals[rollout_id] += sum(mask)
    return [totals[rollout_id] for rollout_id in rollout_ids]


def convert_samples_to_train_data(
    args: Any,
    samples: list[Sample] | list[list[Sample]],
) -> dict[str, Any]:
    """Convert compact source+UDRL siblings while preserving rollout identity."""

    flat = _flatten(samples)
    if not flat:
        raise ValueError("Cannot convert an empty rollout batch")
    objective_kind = runtime_config(args)["objective"]["kind"]
    udrl_only = objective_kind in {
        "udrl_wrong",
        "udrl_correct_wrong",
        "udrl_correct",
    }
    raw_rewards, rewards = _normalize_rewards(args, flat)

    loss_masks: list[list[int]] = []
    source_only_masks: list[list[int]] = []
    metadata: list[dict[str, Any]] = []
    for sample in flat:
        mask = list(
            sample.loss_mask if sample.loss_mask is not None else [1] * sample.response_length
        )
        if sample.remove_sample:
            mask = [0] * sample.response_length
        if len(mask) != sample.response_length:
            raise ValueError(
                f"loss mask length {len(mask)} != response length {sample.response_length} "
                f"for sample {sample.index}"
            )
        source_only_masks.append(mask.copy() if _is_rl(sample) else [0] * sample.response_length)
        if udrl_only and _is_rl(sample):
            mask = [0] * sample.response_length
        loss_masks.append(mask)
        metadata.append(dict(sample.train_metadata or {}))

    rollout_ids = [
        int(sample.rollout_id if sample.rollout_id is not None else sample.index) for sample in flat
    ]
    train_data: dict[str, Any] = {
        "tokens": [sample.tokens for sample in flat],
        "response_lengths": [sample.response_length for sample in flat],
        "rewards": rewards,
        "raw_reward": raw_rewards,
        "truncated": [int(sample.status == Sample.Status.TRUNCATED) for sample in flat],
        "sample_indices": [sample.index for sample in flat],
        "rollout_ids": rollout_ids,
        "loss_masks": loss_masks,
        # Miles does not compute advantages for UDRL-only runs. The existing
        # source-only channel remains useful as the normal-prompt KL mask.
        "advantage_loss_masks": source_only_masks,
        "rollout_mask_sums": _rollout_mask_sums(flat, loss_masks),
        "metadata": metadata,
    }

    if (
        getattr(args, "use_rollout_logprobs", False)
        or getattr(args, "use_tis", False)
        or getattr(args, "get_mismatch_metrics", False)
    ):
        rollout_log_probs = []
        for sample in flat:
            values = sample.rollout_log_probs
            if values is None:
                if _is_rl(sample):
                    raise ValueError(
                        f"Missing rollout log probabilities for source sample {sample.index}"
                    )
                values = [0.0] * sample.response_length
            if len(values) != sample.response_length:
                raise ValueError(
                    f"rollout log-prob length {len(values)} != response length {sample.response_length}"
                )
            rollout_log_probs.append(values)
        train_data["rollout_log_probs"] = rollout_log_probs

    if any(sample.weight_versions for sample in flat):
        train_data["weight_versions"] = [list(sample.weight_versions) for sample in flat]
    if any(sample.teacher_log_probs is not None for sample in flat):
        train_data["teacher_log_probs"] = [sample.teacher_log_probs for sample in flat]
    if getattr(args, "use_dynamic_global_batch_size", False):
        train_data["dynamic_global_batch_size"] = len(set(rollout_ids))
    return train_data
