from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable
import math
import os
from typing import Any

import torch
import torch.distributed as dist

from miles.backends.training_utils.cp_utils import get_logits_and_tokens_offset_with_cp
from miles.backends.training_utils.parallel import get_parallel_state

try:
    from miles.backends.training_utils.loss_hub.losses import policy_loss_function
except ModuleNotFoundError:
    from miles.backends.training_utils.loss import policy_loss_function

try:
    from miles.backends.training_utils.loss_hub.logit_processors import get_log_probs_and_entropy
except ModuleNotFoundError:
    from miles.backends.training_utils.loss import get_log_probs_and_entropy


def _metadata_denominator(metadata: Any, fallback: int, device: torch.device) -> torch.Tensor:
    value = fallback
    if isinstance(metadata, dict):
        value = metadata.get(
            "ifm_loss_denominator", metadata.get("ifm_full_target_token_count", fallback)
        )
    return torch.clamp_min(torch.tensor(float(value), device=device, dtype=torch.float32), 1.0)


def _local_response_loss_masks(
    total_lengths: list[int],
    response_lengths: list[int],
    loss_masks: list[torch.Tensor],
    qkv_format: str,
    max_seq_lens: list[int] | None,
) -> list[torch.Tensor]:
    """Return response-side masks aligned with `get_log_probs_and_entropy`.

    Newer Miles exposes this as `get_local_response_loss_masks`; the fork-base
    Miles used on the cluster does not. Keep the compatibility copy here so the
    target-token custom loss works with the forked baseline.
    """

    parallel_state = get_parallel_state()
    if parallel_state.cp.size == 1:
        return loss_masks

    local_masks: list[torch.Tensor] = []
    for i, (total_length, response_length, loss_mask) in enumerate(
        zip(total_lengths, response_lengths, loss_masks, strict=True)
    ):
        max_seq_len = max_seq_lens[i] if max_seq_lens is not None else None
        prompt_length = total_length - response_length
        _, _, _, tokens_offset = get_logits_and_tokens_offset_with_cp(
            total_length,
            response_length,
            qkv_format,
            max_seq_len,
        )
        loss_mask_0 = loss_mask[
            tokens_offset[0][0] - prompt_length : tokens_offset[0][1] - prompt_length
        ]
        loss_mask_1 = loss_mask[
            tokens_offset[1][0] - prompt_length : tokens_offset[1][1] - prompt_length
        ]
        local_masks.append(torch.cat([loss_mask_0, loss_mask_1], dim=0))
    return local_masks


def length_normalized_sft_loss_function(
    args: Namespace,
    batch: dict[str, Any],
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """SFT loss with per-sample denominator equal to IFM full target length.

    Numerator: the usual masked SFT negative log-likelihood.
    Denominator: `sample.train_metadata["ifm_loss_denominator"]`, populated by
    the IFM rollout/data-prep code as the token count of the full constructed
    target solution. This keeps old masked-SFT numerator behavior while allowing
    length normalization by the same final target length used by the full
    corrected-solution objective.
    """

    response_lengths = batch["response_lengths"]
    total_lengths = batch["total_lengths"]
    max_seq_lens = batch.get("max_seq_lens", None)

    log_probs = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        with_entropy=False,
        max_seq_lens=max_seq_lens,
    )["log_probs"]

    local_loss_masks = _local_response_loss_masks(
        total_lengths,
        response_lengths,
        batch["loss_masks"],
        args.qkv_format,
        max_seq_lens,
    )
    metadata = batch.get("metadata") or [{} for _ in response_lengths]

    losses: list[torch.Tensor] = []
    denominators: list[torch.Tensor] = []
    active_loss_tokens: list[torch.Tensor] = []
    for log_prob, loss_mask, sample_metadata, response_length in zip(
        log_probs,
        local_loss_masks,
        metadata,
        response_lengths,
        strict=True,
    ):
        mask = loss_mask.to(device=log_prob.device, dtype=log_prob.dtype)
        denominator = _metadata_denominator(sample_metadata, response_length, log_prob.device)
        losses.append(-((log_prob * mask).sum() / denominator))
        denominators.append(denominator)
        active_loss_tokens.append(loss_mask.to(device=log_prob.device, dtype=torch.float32).sum())

    if losses:
        loss = sum(losses)
        denominator_mean = torch.stack(denominators).mean()
        active_loss_token_mean = torch.stack(active_loss_tokens).mean()
    else:
        loss = logits.sum() * 0
        denominator_mean = torch.zeros((), device=logits.device)
        active_loss_token_mean = torch.zeros((), device=logits.device)

    if logits.numel() == 0:
        loss += 0 * logits.sum()

    return (
        loss,
        {
            "loss": loss.clone().detach(),
            "ifm_loss_denominator": denominator_mean.clone().detach(),
            "ifm_active_loss_tokens": active_loss_token_mean.clone().detach(),
        },
    )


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


def _schedule_iteration(args: Namespace) -> int:
    for name in ("ifm_curr_iteration", "curr_iteration", "iteration"):
        value = getattr(args, name, None)
        if value is not None:
            return max(int(value), 0)
    return 0


def _scheduled_env_float(
    args: Namespace,
    *,
    prefix: str,
    default: float,
    default_end: float,
    device: torch.device,
) -> torch.Tensor:
    schedule = os.environ.get(f"{prefix}_SCHEDULE", "constant").strip().lower()
    if schedule in {"linear", "linear_anneal", "anneal"}:
        start = _env_float(f"{prefix}_START", _env_float(prefix, default))
        end = _env_float(f"{prefix}_END", default_end)
        steps = max(_env_int(f"{prefix}_ANNEAL_STEPS", 1000), 1)
        iteration = _schedule_iteration(args)
        mix = min(iteration / steps, 1.0)
        value = start + (end - start) * mix
    elif schedule in {"cosine", "cosine_anneal"}:
        start = _env_float(f"{prefix}_START", _env_float(prefix, default))
        end = _env_float(f"{prefix}_END", default_end)
        steps = max(_env_int(f"{prefix}_ANNEAL_STEPS", 1000), 1)
        iteration = _schedule_iteration(args)
        mix = min(iteration / steps, 1.0)
        eased = 0.5 - 0.5 * math.cos(math.pi * mix)
        value = start + (end - start) * eased
    else:
        value = _env_float(prefix, default)
    return torch.tensor(float(value), device=device, dtype=torch.float32)


def _udrl_lambda(args: Namespace, device: torch.device) -> torch.Tensor:
    return _scheduled_env_float(
        args,
        prefix="IFM_UDRL_LAMBDA",
        default=0.1,
        default_end=0.0,
        device=device,
    )


def _grpo_policy_weight(args: Namespace, device: torch.device) -> torch.Tensor:
    return _scheduled_env_float(
        args,
        prefix="IFM_GRPO_POLICY_WEIGHT",
        default=1.0,
        default_end=1.0,
        device=device,
    )


def _dp_metric_sum(value: torch.Tensor) -> torch.Tensor:
    metric = value.detach().clone()
    parallel_state = get_parallel_state()
    if parallel_state.intra_dp.size > 1 and dist.is_available() and dist.is_initialized():
        dist.all_reduce(metric, op=dist.ReduceOp.SUM, group=parallel_state.intra_dp.group)
    return metric


def _metadata_udrl_mask(metadata: Any, response_length: int, device: torch.device) -> torch.Tensor:
    mask = None
    if isinstance(metadata, dict):
        mask = metadata.get("ifm_udrl_sft_loss_mask", metadata.get("ifm_udrl_loss_mask"))
    if mask is None:
        mask = [0] * response_length
    if len(mask) != response_length:
        raise ValueError(
            f"UDRL SFT loss mask length {len(mask)} != response_length {response_length}"
        )
    return torch.tensor(mask, dtype=torch.int, device=device)


def grpo_udrl_loss_function(
    args: Namespace,
    batch: dict[str, Any],
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Miles custom loss: GRPO/PPO policy loss + lambda * UDRL SFT loss.

    The normal Miles policy loss consumes `batch["loss_masks"]`; UDRL auxiliary
    samples set that mask to zero. Their separate SFT mask is carried in
    `sample.train_metadata["ifm_udrl_sft_loss_mask"]`, so a wrong rollout can be
    relabeled under a different prompt without contaminating GRPO advantages.
    """

    policy_loss, policy_log = policy_loss_function(args, batch, logits, sum_of_sample_mean)
    response_lengths = batch["response_lengths"]
    total_lengths = batch["total_lengths"]
    max_seq_lens = batch.get("max_seq_lens", None)
    metadata = batch.get("metadata") or [{} for _ in response_lengths]

    log_probs = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        with_entropy=False,
        max_seq_lens=max_seq_lens,
    )["log_probs"]

    full_udrl_masks = [
        _metadata_udrl_mask(sample_metadata, response_length, logits.device)
        for sample_metadata, response_length in zip(metadata, response_lengths, strict=True)
    ]
    local_udrl_masks = _local_response_loss_masks(
        total_lengths,
        response_lengths,
        full_udrl_masks,
        args.qkv_format,
        max_seq_lens,
    )

    per_sample_losses: list[torch.Tensor] = []
    active_sample_flags: list[torch.Tensor] = []
    active_token_counts: list[torch.Tensor] = []
    for log_prob, mask in zip(log_probs, local_udrl_masks, strict=True):
        mask_f = mask.to(device=log_prob.device, dtype=log_prob.dtype)
        active_tokens = mask_f.sum()
        active_token_counts.append(active_tokens.detach().to(torch.float32))
        active_sample_flags.append((active_tokens > 0).to(torch.float32))
        denominator = torch.clamp_min(active_tokens, 1.0)
        per_sample_losses.append(-((log_prob * mask_f).sum() / denominator))

    if per_sample_losses:
        udrl_sft_loss = sum(per_sample_losses)
        udrl_aux_samples = torch.stack(active_sample_flags).sum().to(logits.device)
        udrl_aux_tokens = torch.stack(active_token_counts).sum().to(logits.device)
    else:
        udrl_sft_loss = logits.sum() * 0
        udrl_aux_samples = torch.zeros((), device=logits.device)
        udrl_aux_tokens = torch.zeros((), device=logits.device)

    policy_weight = _grpo_policy_weight(args, logits.device)
    lam = _udrl_lambda(args, logits.device)
    weighted_policy_loss = policy_weight.to(policy_loss.dtype) * policy_loss
    weighted_udrl_loss = lam.to(policy_loss.dtype) * udrl_sft_loss.to(policy_loss.dtype)
    total_loss = weighted_policy_loss + weighted_udrl_loss
    metric_scale = torch.tensor(
        float(len(response_lengths)), device=logits.device, dtype=torch.float32
    )

    log = dict(policy_log)
    log["loss"] = total_loss.clone().detach()
    log["grpo_policy_loss"] = policy_loss.clone().detach()
    log["grpo_policy_weight"] = (policy_weight * metric_scale).clone().detach()
    log["weighted_grpo_policy_loss"] = weighted_policy_loss.clone().detach()
    log["udrl_sft_loss"] = udrl_sft_loss.clone().detach()
    log["udrl_lambda"] = (lam * metric_scale).clone().detach()
    log["weighted_udrl_sft_loss"] = weighted_udrl_loss.clone().detach()
    log["udrl_aux_samples"] = _dp_metric_sum(udrl_aux_samples)
    log["udrl_aux_tokens"] = _dp_metric_sum(udrl_aux_tokens)
    return total_loss, log
