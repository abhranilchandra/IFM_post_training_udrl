from __future__ import annotations

import os
from typing import Any

import torch

from miles.backends.training_utils.cp_utils import get_sum_of_sample_mean
from miles.backends.training_utils.loss import get_log_probs_and_entropy
from miles.utils.ppo_utils import compute_approx_kl

from ifm_miles.mentor_udrl import SFT_DOMAIN_TAG, convert_samples_to_train_data


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return float(value)


def _is_udrl_aux(metadata: Any) -> bool:
    if not isinstance(metadata, dict):
        return False
    return metadata.get("domain") == SFT_DOMAIN_TAG or metadata.get("ifm_sample_role") in {
        "mentor_sft_aux",
        "udrl_aux",
    }


def _outcome(metadata: Any) -> str:
    if not isinstance(metadata, dict):
        return "none"
    value = str(metadata.get("ifm_udrl_outcome") or "wrong").strip().lower()
    return value if value in {"correct", "wrong"} else "wrong"


def _masked_reducer(args: Any, batch: dict[str, Any], masks: list[torch.Tensor]):
    return get_sum_of_sample_mean(
        batch["total_lengths"],
        batch["response_lengths"],
        masks,
        True,
        args.qkv_format,
        batch.get("max_seq_lens"),
    )


def _has_active_tokens(masks: list[torch.Tensor]) -> bool:
    return any(bool(mask.any().detach().item()) for mask in masks)


def anchored_udrl_only_loss_function(
    args: Any,
    batch: dict[str, Any],
    logits: torch.Tensor,
    sum_of_sample_mean: Any,
):
    """Token-normalized UDRL NLL plus reference-policy KL on active aux tokens."""

    del sum_of_sample_mean
    metadata = batch.get("metadata") or [{} for _ in batch["response_lengths"]]
    source_masks = batch["loss_masks"]
    aux_flags = [_is_udrl_aux(item) for item in metadata]
    outcomes = [
        _outcome(item) if flag else "none" for item, flag in zip(metadata, aux_flags, strict=True)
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

    log_probs = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        with_entropy=False,
        max_seq_lens=batch.get("max_seq_lens"),
    )["log_probs"]
    current_log_probs = torch.cat(log_probs, dim=0)
    zero = current_log_probs.sum() * 0

    if _has_active_tokens(aux_masks):
        nll = -_masked_reducer(args, batch, aux_masks)(current_log_probs)
        wrong_nll = (
            -_masked_reducer(args, batch, wrong_masks)(current_log_probs)
            if _has_active_tokens(wrong_masks)
            else zero
        )
        correct_nll = (
            -_masked_reducer(args, batch, correct_masks)(current_log_probs)
            if _has_active_tokens(correct_masks)
            else zero
        )
    else:
        nll = zero
        wrong_nll = zero
        correct_nll = zero

    if args.use_kl_loss and _has_active_tokens(aux_masks):
        ref_log_probs = torch.cat(batch["ref_log_probs"], dim=0)
        token_kl = compute_approx_kl(
            current_log_probs,
            ref_log_probs,
            kl_loss_type=args.kl_loss_type,
        )
        kl_loss = _masked_reducer(args, batch, aux_masks)(token_kl)
    else:
        kl_loss = zero

    nll_coefficient = _env_float("IFM_UDRL_ONLY_NLL_COEF", 1.0)
    kl_coefficient = float(args.kl_loss_coef) if args.use_kl_loss else 0.0
    weighted_nll = nll_coefficient * nll
    weighted_kl = kl_coefficient * kl_loss
    loss = weighted_nll + weighted_kl
    device = logits.device

    reported = {
        "loss": loss.clone().detach(),
        "udrl_only_nll": nll.clone().detach(),
        "udrl_wrong_nll": wrong_nll.clone().detach(),
        "udrl_correct_nll": correct_nll.clone().detach(),
        "udrl_nll_coef": torch.tensor(nll_coefficient, device=device),
        "weighted_udrl_nll": weighted_nll.clone().detach(),
        "kl_loss": kl_loss.clone().detach(),
        "kl_loss_coef": torch.tensor(kl_coefficient, device=device),
        "weighted_kl_loss": weighted_kl.clone().detach(),
        "grpo_policy_loss": zero.clone().detach(),
        "udrl_aux_samples": torch.tensor(float(sum(aux_flags)), device=device),
        "udrl_wrong_samples": torch.tensor(
            float(sum(value == "wrong" for value in outcomes)), device=device
        ),
        "udrl_correct_samples": torch.tensor(
            float(sum(value == "correct" for value in outcomes)), device=device
        ),
        "udrl_aux_tokens": torch.tensor(
            float(sum(int(mask.sum().detach().item()) for mask in aux_masks)),
            device=device,
        ),
        "udrl_wrong_tokens": torch.tensor(
            float(sum(int(mask.sum().detach().item()) for mask in wrong_masks)),
            device=device,
        ),
        "udrl_correct_tokens": torch.tensor(
            float(sum(int(mask.sum().detach().item()) for mask in correct_masks)),
            device=device,
        ),
    }
    return loss, reported


def wrong_only_loss_function(args: Any, batch: dict[str, Any], logits: torch.Tensor, reducer: Any):
    return anchored_udrl_only_loss_function(args, batch, logits, reducer)


def correct_wrong_loss_function(
    args: Any, batch: dict[str, Any], logits: torch.Tensor, reducer: Any
):
    return anchored_udrl_only_loss_function(args, batch, logits, reducer)
