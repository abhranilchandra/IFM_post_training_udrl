from __future__ import annotations

import os
from typing import Any

import torch

from miles.backends.training_utils.cp_utils import get_sum_of_sample_mean
from miles.backends.training_utils.loss import get_log_probs_and_entropy, policy_loss_function
from miles.utils.types import Sample

from ifm_miles.grpo_udrl import convert_samples_to_train_data as base_convert_samples_to_train_data

SFT_DOMAIN_TAG = "sft_synthetic"
GRPO_DOMAIN_TAG = "grpo"

SFT_PROMPT_TEMPLATE = (
    "This was the original question with instruction: {problem}\n\n"
    "This is an incorrect way to solve it. The solution maybe have one or more incorrect steps:"
)


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return float(value)


def build_mentor_sft_prompt(problem_with_instruction: str) -> str:
    return SFT_PROMPT_TEMPLATE.format(problem=str(problem_with_instruction).strip())


def _sample_domain(metadata: Any) -> str:
    if not isinstance(metadata, dict):
        return GRPO_DOMAIN_TAG
    domain = metadata.get("domain")
    if domain:
        return str(domain)
    role = metadata.get("ifm_sample_role")
    if role in {"mentor_sft_aux", "udrl_aux"}:
        return SFT_DOMAIN_TAG
    return GRPO_DOMAIN_TAG


def build_mentor_sft_aux_sample(
    args: Any, source_sample: Sample, tokenizer: Any, row: dict[str, Any]
) -> Sample | None:
    response_length = int(source_sample.response_length or 0)
    if response_length <= 0:
        return None
    if source_sample.status == Sample.Status.TRUNCATED or source_sample.remove_sample:
        return None

    original_prompt = str(
        row.get("prompt") or row.get("problem") or source_sample.prompt or ""
    ).strip()
    prompt = build_mentor_sft_prompt(original_prompt)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    response_tokens = list(source_sample.tokens[-response_length:])

    max_seq_length = int(
        os.environ.get("IFM_MAX_SEQ_LENGTH", int(getattr(args, "seq_length", 2048) or 2048))
    )
    available_response = max_seq_length - len(prompt_ids)
    if available_response <= 0:
        return None
    response_tokens = response_tokens[:available_response]
    response_length = len(response_tokens)
    if response_length <= 0:
        return None

    source_index = int(source_sample.index or 0)
    sentinel = -(source_index + 1)
    aux = Sample(
        group_index=sentinel,
        index=sentinel,
        prompt=prompt,
        tokens=prompt_ids + response_tokens,
        response=source_sample.response,
        response_length=response_length,
        label=source_sample.label,
        reward=0.0,
        loss_mask=[1] * response_length,
        rollout_log_probs=[0.0] * response_length,
        weight_versions=list(source_sample.weight_versions),
        status=Sample.Status.COMPLETED,
        remove_sample=False,
    )
    aux.train_metadata = {
        "domain": SFT_DOMAIN_TAG,
        "ifm_training_variant": "mentor_grpo_udrl",
        "ifm_sample_role": "mentor_sft_aux",
        "ifm_source_sample_index": source_sample.index,
        "ifm_grpo_group_index": sentinel,
        "ifm_mentor_sft_prompt": prompt,
    }
    aux.metadata = {
        **(source_sample.metadata or {}),
        "domain": SFT_DOMAIN_TAG,
        "ifm_sample_role": "mentor_sft_aux",
        "ifm_row": row,
        "ifm_mentor_sft_prompt": prompt,
        "ifm_source_weight_versions": list(source_sample.weight_versions),
    }
    return aux


def convert_samples_to_train_data(
    args: Any, samples: list[Sample] | list[list[Sample]]
) -> dict[str, Any]:
    train_data = base_convert_samples_to_train_data(args, samples)
    metadata = train_data.get("metadata") or [{} for _ in train_data["tokens"]]
    fixed_metadata = []
    domains = []
    for item in metadata:
        meta = dict(item or {})
        domain = _sample_domain(meta)
        meta["domain"] = domain
        domains.append(domain)
        fixed_metadata.append(meta)
    train_data["metadata"] = fixed_metadata
    train_data["domains"] = domains
    return train_data


def _is_sft_metadata(metadata: Any, sft_domain_tag: str) -> bool:
    if not isinstance(metadata, dict):
        return False
    return (
        metadata.get("domain") == sft_domain_tag
        or metadata.get("ifm_sample_role") == "mentor_sft_aux"
    )


def _add_mentor_metrics(
    reported_loss: dict[str, torch.Tensor],
    *,
    policy_loss: torch.Tensor,
    sft_nll: torch.Tensor,
    sft_loss_coef: float,
    sft_aux_samples: int,
    sft_aux_tokens: int,
) -> dict[str, torch.Tensor]:
    weighted_sft_loss = sft_loss_coef * sft_nll.to(policy_loss.dtype)
    total_loss = policy_loss + weighted_sft_loss
    zero_device = policy_loss.device

    # Miles aggregates metric vectors across microbatches and DP ranks, so every
    # branch must emit the same keys in the same insertion order.
    reported_loss["loss"] = total_loss.clone().detach()
    reported_loss["grpo_policy_loss"] = policy_loss.clone().detach()
    reported_loss["sft_nll"] = sft_nll.clone().detach()
    reported_loss["udrl_sft_loss"] = sft_nll.clone().detach()
    reported_loss["sft_loss_coef"] = torch.tensor(sft_loss_coef, device=zero_device)
    reported_loss["udrl_lambda"] = torch.tensor(sft_loss_coef, device=zero_device)
    reported_loss["weighted_udrl_sft_loss"] = weighted_sft_loss.clone().detach()
    reported_loss["udrl_aux_samples"] = torch.tensor(float(sft_aux_samples), device=zero_device)
    reported_loss["udrl_aux_tokens"] = torch.tensor(float(sft_aux_tokens), device=zero_device)
    return reported_loss


def sft_aware_policy_loss_function(
    args: Any, batch: dict[str, Any], logits: torch.Tensor, sum_of_sample_mean
):
    """Mentor-style loss: policy loss on GRPO rows plus NLL on synthetic wrong-solution rows."""

    sft_domain_tag = getattr(args, "sft_domain_tag", SFT_DOMAIN_TAG)
    metadata = batch.get("metadata") or [{} for _ in batch["response_lengths"]]
    is_sft = [_is_sft_metadata(item, sft_domain_tag) for item in metadata]
    sft_loss_coef = float(
        getattr(args, "sft_loss_coef", _env_float("IFM_MENTOR_SFT_LOSS_COEF", 0.1))
    )

    if not any(is_sft):
        loss, reported_loss = policy_loss_function(args, batch, logits, sum_of_sample_mean)
        zero = logits.sum() * 0
        reported_loss = _add_mentor_metrics(
            dict(reported_loss),
            policy_loss=loss,
            sft_nll=zero,
            sft_loss_coef=sft_loss_coef,
            sft_aux_samples=0,
            sft_aux_tokens=0,
        )
        return loss, reported_loss

    loss_masks = batch["loss_masks"]
    total_lengths = batch["total_lengths"]
    response_lengths = batch["response_lengths"]
    max_seq_lens = batch.get("max_seq_lens")
    rl_loss_masks = [
        torch.zeros_like(mask) if sft else mask
        for sft, mask in zip(is_sft, loss_masks, strict=False)
    ]
    sft_loss_masks = [
        mask if sft else torch.zeros_like(mask)
        for sft, mask in zip(is_sft, loss_masks, strict=False)
    ]

    rl_batch = dict(batch)
    rl_batch["loss_masks"] = rl_loss_masks
    rl_reducer = get_sum_of_sample_mean(
        total_lengths,
        response_lengths,
        rl_loss_masks,
        args.calculate_per_token_loss,
        args.qkv_format,
        max_seq_lens,
    )

    policy_loss, reported_loss = policy_loss_function(args, rl_batch, logits, rl_reducer)
    reported_loss = dict(reported_loss)

    sft_reducer = get_sum_of_sample_mean(
        total_lengths,
        response_lengths,
        sft_loss_masks,
        args.calculate_per_token_loss,
        args.qkv_format,
        max_seq_lens,
    )
    sft_log_probs = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        with_entropy=False,
        max_seq_lens=max_seq_lens,
    )["log_probs"]
    sft_nll = -sft_reducer(torch.cat(sft_log_probs, dim=0))

    weighted_sft_loss = sft_loss_coef * sft_nll.to(policy_loss.dtype)
    loss = policy_loss + weighted_sft_loss

    sft_aux_samples = sum(1 for flag in is_sft if flag)
    sft_aux_tokens = sum(int(mask.sum().detach().item()) for mask in sft_loss_masks)
    reported_loss = _add_mentor_metrics(
        reported_loss,
        policy_loss=policy_loss,
        sft_nll=sft_nll,
        sft_loss_coef=sft_loss_coef,
        sft_aux_samples=sft_aux_samples,
        sft_aux_tokens=sft_aux_tokens,
    )
    return loss, reported_loss
