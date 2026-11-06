from __future__ import annotations

from typing import Any

import torch

from miles.backends.training_utils.cp_utils import get_sum_of_sample_mean
from miles.backends.training_utils.loss_hub.logit_processors import get_log_probs_and_entropy
from miles.backends.training_utils.loss_hub.losses import policy_loss_function
from miles.backends.training_utils.loss_hub.math_utils import compute_approx_kl

from ifm_miles.miles_runtime.settings import runtime_config


def _is_aux(metadata: Any) -> bool:
    return isinstance(metadata, dict) and metadata.get("ifm_sample_role") == "mentor_sft_aux"


def _outcome(metadata: Any) -> str:
    if not isinstance(metadata, dict):
        return "none"
    value = str(metadata.get("ifm_udrl_outcome") or "wrong").lower()
    return value if value in {"correct", "wrong"} else "wrong"


def _masked_reducer(args: Any, batch: dict[str, Any], masks: list[torch.Tensor]):
    return get_sum_of_sample_mean(
        batch["total_lengths"],
        batch["response_lengths"],
        masks,
        args.calculate_per_token_loss,
        args.qkv_format,
        batch.get("max_seq_lens"),
    )


def _has_tokens(masks: list[torch.Tensor]) -> bool:
    return any(bool(mask.any().detach().item()) for mask in masks)


def _reported_rollout_constant(
    value: float,
    aux_flags: list[bool],
    *,
    device: torch.device,
) -> torch.Tensor:
    """Encode a constant for Miles' later per-rollout metric reduction."""

    source_rollouts = sum(not flag for flag in aux_flags)
    return torch.tensor(value * source_rollouts, device=device)


def _lambda(args: Any) -> float:
    schedule = runtime_config(args)["objective"]["udrl"]["lambda_schedule"]
    mode = schedule["mode"]
    start = float(schedule["start"])
    end = float(schedule["end"])
    if mode in {"constant", "fixed"}:
        return start
    if mode != "hold_then_linear":
        raise ValueError(f"Unsupported UDRL lambda schedule: {mode}")
    current = max(int(getattr(args, "ifm_curr_rollout", 0)), 0)
    hold = int(schedule["hold_rollouts"])
    anneal = max(int(schedule["anneal_rollouts"]), 1)
    if current < hold:
        return start
    progress = min(max((current - hold) / anneal, 0.0), 1.0)
    return start + (end - start) * progress


def _masks(batch: dict[str, Any]):
    metadata = batch.get("metadata") or [{} for _ in batch["response_lengths"]]
    source_masks = batch["loss_masks"]
    aux_flags = [_is_aux(item) for item in metadata]
    outcomes = [
        _outcome(item) if flag else "none" for item, flag in zip(metadata, aux_flags, strict=True)
    ]
    rl_masks = [
        torch.zeros_like(mask) if flag else mask
        for mask, flag in zip(source_masks, aux_flags, strict=True)
    ]
    aux_masks = [
        mask if flag else torch.zeros_like(mask)
        for mask, flag in zip(source_masks, aux_flags, strict=True)
    ]
    wrong_masks = [
        mask if outcome == "wrong" else torch.zeros_like(mask)
        for mask, outcome in zip(source_masks, outcomes, strict=True)
    ]
    correct_masks = [
        mask if outcome == "correct" else torch.zeros_like(mask)
        for mask, outcome in zip(source_masks, outcomes, strict=True)
    ]
    return metadata, aux_flags, outcomes, rl_masks, aux_masks, wrong_masks, correct_masks


def _aux_terms(
    args: Any,
    batch: dict[str, Any],
    log_probs: list[torch.Tensor],
    aux_masks: list[torch.Tensor],
    wrong_masks: list[torch.Tensor],
    correct_masks: list[torch.Tensor],
):
    current = torch.cat(log_probs, dim=0)
    zero = current.sum() * 0
    if _has_tokens(aux_masks):
        nll = -_masked_reducer(args, batch, aux_masks)(current)
        wrong_nll = (
            -_masked_reducer(args, batch, wrong_masks)(current)
            if _has_tokens(wrong_masks)
            else zero
        )
        correct_nll = (
            -_masked_reducer(args, batch, correct_masks)(current)
            if _has_tokens(correct_masks)
            else zero
        )
        aux_kl = _reference_kl(args, batch, log_probs, aux_masks, zero)
    else:
        nll = wrong_nll = correct_nll = aux_kl = zero
    return nll, wrong_nll, correct_nll, aux_kl, zero


def _reference_kl(
    args: Any,
    batch: dict[str, Any],
    log_probs: list[torch.Tensor],
    masks: list[torch.Tensor],
    zero: torch.Tensor,
) -> torch.Tensor:
    if not args.use_kl_loss or not _has_tokens(masks):
        return zero
    current = torch.cat(log_probs, dim=0)
    reference = torch.cat(batch["ref_log_probs"], dim=0)
    token_kl = compute_approx_kl(current, reference, kl_loss_type=args.kl_loss_type)
    return _masked_reducer(args, batch, masks)(token_kl)


def grpo_udrl_loss_function(
    args: Any,
    batch: dict[str, Any],
    logits: torch.Tensor,
    sum_of_sample_mean: Any,
):
    del sum_of_sample_mean
    metadata, aux_flags, outcomes, rl_masks, aux_masks, wrong_masks, correct_masks = _masks(batch)
    calculate_entropy = args.entropy_coef != 0 or args.use_rollout_entropy
    log_probs_and_entropy = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        with_entropy=calculate_entropy,
        entropy_requires_grad=args.entropy_coef != 0,
        max_seq_lens=batch.get("max_seq_lens"),
    )
    rl_batch = dict(batch)
    rl_batch["loss_masks"] = rl_masks
    rl_batch["_precomputed_log_probs_and_entropy"] = log_probs_and_entropy
    rl_reducer = _masked_reducer(args, batch, rl_masks)
    policy_loss, reported = policy_loss_function(args, rl_batch, logits, rl_reducer)
    reported = dict(reported)

    nll, wrong_nll, correct_nll, aux_kl, _ = _aux_terms(
        args,
        batch,
        log_probs_and_entropy["log_probs"],
        aux_masks,
        wrong_masks,
        correct_masks,
    )
    coefficient = _lambda(args)
    kl_coefficient = float(args.kl_loss_coef) if args.use_kl_loss else 0.0
    weighted_nll = coefficient * nll.to(policy_loss.dtype)
    weighted_aux_kl = kl_coefficient * aux_kl.to(policy_loss.dtype)
    total = policy_loss + weighted_nll + weighted_aux_kl
    device = logits.device
    reported.update(
        {
            "loss": total.detach().clone(),
            "grpo_policy_loss": policy_loss.detach().clone(),
            "udrl_sft_loss": nll.detach().clone(),
            "udrl_wrong_nll": wrong_nll.detach().clone(),
            "udrl_correct_nll": correct_nll.detach().clone(),
            "udrl_lambda": _reported_rollout_constant(coefficient, aux_flags, device=device),
            "weighted_udrl_sft_loss": weighted_nll.detach().clone(),
            "udrl_kl_loss": aux_kl.detach().clone(),
            "weighted_udrl_kl_loss": weighted_aux_kl.detach().clone(),
            "udrl_aux_samples": torch.tensor(float(sum(aux_flags)), device=device),
            "udrl_wrong_samples": torch.tensor(
                float(sum(value == "wrong" for value in outcomes)), device=device
            ),
            "udrl_correct_samples": torch.tensor(
                float(sum(value == "correct" for value in outcomes)), device=device
            ),
            "udrl_aux_tokens": torch.tensor(
                float(sum(int(mask.sum().detach().item()) for mask in aux_masks)), device=device
            ),
        }
    )
    return total, reported


def udrl_only_loss_function(
    args: Any,
    batch: dict[str, Any],
    logits: torch.Tensor,
    sum_of_sample_mean: Any,
):
    del sum_of_sample_mean
    config = runtime_config(args)
    _, aux_flags, outcomes, _, aux_masks, wrong_masks, correct_masks = _masks(batch)
    log_probs = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        with_entropy=False,
        max_seq_lens=batch.get("max_seq_lens"),
    )["log_probs"]
    nll, wrong_nll, correct_nll, aux_kl, zero = _aux_terms(
        args, batch, log_probs, aux_masks, wrong_masks, correct_masks
    )
    source_kl_masks = batch.get("advantage_loss_masks") or [
        torch.zeros_like(mask) for mask in batch["loss_masks"]
    ]
    source_kl_enabled = bool(config["objective"]["udrl"].get("source_kl_anchor", True))
    source_kl = (
        _reference_kl(args, batch, log_probs, source_kl_masks, zero) if source_kl_enabled else zero
    )
    nll_coefficient = float(config["objective"]["udrl"]["nll_coefficient"])
    kl_coefficient = float(args.kl_loss_coef) if args.use_kl_loss else 0.0
    weighted_nll = nll_coefficient * nll
    weighted_aux_kl = kl_coefficient * aux_kl
    weighted_source_kl = kl_coefficient * source_kl
    total = weighted_nll + weighted_aux_kl + weighted_source_kl
    device = logits.device
    reported = {
        "loss": total.detach().clone(),
        "udrl_only_nll": nll.detach().clone(),
        "udrl_wrong_nll": wrong_nll.detach().clone(),
        "udrl_correct_nll": correct_nll.detach().clone(),
        "udrl_nll_coef": _reported_rollout_constant(nll_coefficient, aux_flags, device=device),
        "weighted_udrl_nll": weighted_nll.detach().clone(),
        "udrl_kl_loss": aux_kl.detach().clone(),
        "udrl_source_kl_loss": source_kl.detach().clone(),
        "udrl_kl_loss_coef": _reported_rollout_constant(kl_coefficient, aux_flags, device=device),
        "weighted_udrl_kl_loss": weighted_aux_kl.detach().clone(),
        "weighted_udrl_source_kl_loss": weighted_source_kl.detach().clone(),
        "grpo_policy_loss": zero.detach().clone(),
        "udrl_aux_samples": torch.tensor(float(sum(aux_flags)), device=device),
        "udrl_wrong_samples": torch.tensor(
            float(sum(value == "wrong" for value in outcomes)), device=device
        ),
        "udrl_correct_samples": torch.tensor(
            float(sum(value == "correct" for value in outcomes)), device=device
        ),
        "udrl_aux_tokens": torch.tensor(
            float(sum(int(mask.sum().detach().item()) for mask in aux_masks)), device=device
        ),
    }
    return total, reported
