from __future__ import annotations

from typing import Any

import torch

from miles.backends.training_utils.cp_utils import get_sum_of_sample_mean
from miles.backends.training_utils.loss import get_log_probs_and_entropy, policy_loss_function
from miles.utils.ppo_utils import compute_approx_kl

from ifm_miles.mentor_udrl import (
    SFT_DOMAIN_TAG,
    _is_sft_metadata,
    convert_samples_to_train_data,
)
from ifm_miles.mentor_udrl_weight_schedule import mentor_sft_loss_coefficient


def sft_aware_policy_loss_function(
    args: Any,
    batch: dict[str, Any],
    logits: torch.Tensor,
    sum_of_sample_mean: Any,
):
    """Miles GRPO KL plus scheduled UDRL NLL and KL on UDRL aux tokens."""

    metadata = batch.get("metadata") or [{} for _ in batch["response_lengths"]]
    is_sft = [_is_sft_metadata(item, SFT_DOMAIN_TAG) for item in metadata]
    loss_masks = batch["loss_masks"]
    rl_masks = [
        torch.zeros_like(mask) if sft else mask
        for sft, mask in zip(is_sft, loss_masks, strict=True)
    ]
    sft_masks = [
        mask if sft else torch.zeros_like(mask)
        for sft, mask in zip(is_sft, loss_masks, strict=True)
    ]

    rl_batch = dict(batch)
    rl_batch["loss_masks"] = rl_masks
    rl_reducer = get_sum_of_sample_mean(
        batch["total_lengths"],
        batch["response_lengths"],
        rl_masks,
        args.calculate_per_token_loss,
        args.qkv_format,
        batch.get("max_seq_lens"),
    )
    policy_loss, reported = policy_loss_function(args, rl_batch, logits, rl_reducer)
    reported = dict(reported)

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
    sft_tokens = sum(int(mask.sum().detach().item()) for mask in sft_masks)

    if sft_tokens:
        sft_reducer = get_sum_of_sample_mean(
            batch["total_lengths"],
            batch["response_lengths"],
            sft_masks,
            True,
            args.qkv_format,
            batch.get("max_seq_lens"),
        )
        sft_nll = -sft_reducer(current_log_probs)
        if args.use_kl_loss:
            ref_log_probs = torch.cat(batch["ref_log_probs"], dim=0)
            aux_token_kl = compute_approx_kl(
                current_log_probs,
                ref_log_probs,
                kl_loss_type=args.kl_loss_type,
            )
            udrl_kl_loss = sft_reducer(aux_token_kl)
        else:
            udrl_kl_loss = zero
    else:
        sft_nll = zero
        udrl_kl_loss = zero

    sft_coef = mentor_sft_loss_coefficient(args)
    kl_coef = float(args.kl_loss_coef) if args.use_kl_loss else 0.0
    weighted_sft = sft_coef * sft_nll.to(policy_loss.dtype)
    weighted_udrl_kl = kl_coef * udrl_kl_loss.to(policy_loss.dtype)
    total_loss = policy_loss + weighted_sft + weighted_udrl_kl
    device = logits.device

    reported.update(
        {
            "loss": total_loss.clone().detach(),
            "grpo_policy_loss": policy_loss.clone().detach(),
            "sft_nll": sft_nll.clone().detach(),
            "udrl_sft_loss": sft_nll.clone().detach(),
            "sft_loss_coef": torch.tensor(sft_coef, device=device),
            "udrl_lambda": torch.tensor(sft_coef, device=device),
            "weighted_udrl_sft_loss": weighted_sft.clone().detach(),
            "udrl_kl_loss": udrl_kl_loss.clone().detach(),
            "udrl_kl_loss_coef": torch.tensor(kl_coef, device=device),
            "weighted_udrl_kl_loss": weighted_udrl_kl.clone().detach(),
            "udrl_aux_samples": torch.tensor(float(sum(is_sft)), device=device),
            "udrl_aux_tokens": torch.tensor(float(sft_tokens), device=device),
        }
    )
    return total_loss, reported
