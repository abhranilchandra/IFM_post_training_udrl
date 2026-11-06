from __future__ import annotations

import os
from typing import Any

import torch

from miles.backends.training_utils.cp_utils import get_sum_of_sample_mean
from miles.backends.training_utils.loss import get_log_probs_and_entropy

from ifm_miles.mentor_udrl import SFT_DOMAIN_TAG, convert_samples_to_train_data


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return float(value)


def _is_udrl_aux(metadata: Any) -> bool:
    if not isinstance(metadata, dict):
        return False
    return (
        metadata.get("domain") == SFT_DOMAIN_TAG
        or metadata.get("ifm_sample_role") == "mentor_sft_aux"
    )


def _outcome(metadata: Any) -> str:
    if not isinstance(metadata, dict):
        return "none"
    value = str(metadata.get("ifm_udrl_outcome") or "wrong").strip().lower()
    return value if value in {"correct", "wrong"} else "wrong"


def _masked_nll(
    args: Any,
    batch: dict[str, Any],
    concatenated_log_probs: torch.Tensor,
    masks: list[torch.Tensor],
) -> torch.Tensor:
    if not any(bool(mask.any().detach().item()) for mask in masks):
        return concatenated_log_probs.sum() * 0

    reducer = get_sum_of_sample_mean(
        batch["total_lengths"],
        batch["response_lengths"],
        masks,
        args.calculate_per_token_loss,
        args.qkv_format,
        batch.get("max_seq_lens"),
    )
    return -reducer(concatenated_log_probs)


def udrl_only_nll_loss_function(
    args: Any,
    batch: dict[str, Any],
    logits: torch.Tensor,
    sum_of_sample_mean: Any,
):
    """Optimize only NLL on UDRL relabeled rows; original rollout rows have zero gradient."""

    del sum_of_sample_mean
    response_lengths = batch["response_lengths"]
    metadata = batch.get("metadata") or [{} for _ in response_lengths]
    source_masks = batch["loss_masks"]
    aux_flags = [_is_udrl_aux(item) for item in metadata]
    outcomes = [
        _outcome(item) if is_aux else "none"
        for item, is_aux in zip(metadata, aux_flags, strict=True)
    ]

    aux_masks = [
        mask if is_aux else torch.zeros_like(mask)
        for mask, is_aux in zip(source_masks, aux_flags, strict=True)
    ]
    wrong_masks = [
        mask if outcome == "wrong" else torch.zeros_like(mask)
        for mask, outcome in zip(source_masks, outcomes, strict=True)
    ]
    correct_masks = [
        mask if outcome == "correct" else torch.zeros_like(mask)
        for mask, outcome in zip(source_masks, outcomes, strict=True)
    ]

    if any(aux_flags):
        log_probs = get_log_probs_and_entropy(
            logits,
            args=args,
            unconcat_tokens=batch["unconcat_tokens"],
            total_lengths=batch["total_lengths"],
            response_lengths=response_lengths,
            with_entropy=False,
            max_seq_lens=batch.get("max_seq_lens"),
        )["log_probs"]
        concatenated_log_probs = torch.cat(log_probs, dim=0)
        nll = _masked_nll(args, batch, concatenated_log_probs, aux_masks)
        wrong_nll = _masked_nll(args, batch, concatenated_log_probs, wrong_masks)
        correct_nll = _masked_nll(args, batch, concatenated_log_probs, correct_masks)
    else:
        nll = logits.sum() * 0
        wrong_nll = nll
        correct_nll = nll

    coefficient = _env_float("IFM_UDRL_ONLY_NLL_COEF", 0.1)
    loss = coefficient * nll
    zero = logits.sum() * 0
    device = logits.device

    aux_samples = sum(aux_flags)
    wrong_samples = sum(outcome == "wrong" for outcome in outcomes)
    correct_samples = sum(outcome == "correct" for outcome in outcomes)
    aux_tokens = sum(int(mask.sum().detach().item()) for mask in aux_masks)
    wrong_tokens = sum(int(mask.sum().detach().item()) for mask in wrong_masks)
    correct_tokens = sum(int(mask.sum().detach().item()) for mask in correct_masks)

    reported = {
        "loss": loss.clone().detach(),
        "udrl_only_nll": nll.clone().detach(),
        "udrl_wrong_nll": wrong_nll.clone().detach(),
        "udrl_correct_nll": correct_nll.clone().detach(),
        "udrl_nll_coef": torch.tensor(coefficient, device=device),
        "weighted_udrl_nll": loss.clone().detach(),
        "grpo_policy_loss": zero.clone().detach(),
        "grpo_policy_weight": torch.zeros((), device=device),
        "weighted_grpo_policy_loss": zero.clone().detach(),
        "udrl_aux_samples": torch.tensor(float(aux_samples), device=device),
        "udrl_wrong_samples": torch.tensor(float(wrong_samples), device=device),
        "udrl_correct_samples": torch.tensor(float(correct_samples), device=device),
        "udrl_aux_tokens": torch.tensor(float(aux_tokens), device=device),
        "udrl_wrong_tokens": torch.tensor(float(wrong_tokens), device=device),
        "udrl_correct_tokens": torch.tensor(float(correct_tokens), device=device),
    }
    return loss, reported


def wrong_only_nll_loss_function(
    args: Any, batch: dict[str, Any], logits: torch.Tensor, reducer: Any
):
    return udrl_only_nll_loss_function(args, batch, logits, reducer)


def correct_wrong_nll_loss_function(
    args: Any, batch: dict[str, Any], logits: torch.Tensor, reducer: Any
):
    return udrl_only_nll_loss_function(args, batch, logits, reducer)
