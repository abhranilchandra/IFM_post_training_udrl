from __future__ import annotations

from typing import Any


def _hydrate_sample(sample: Any) -> Any:
    metadata = sample.metadata or {}
    tokens = metadata.get("tokens")
    response_length = metadata.get("response_length")
    loss_mask = metadata.get("loss_mask")
    if tokens is None or response_length is None or loss_mask is None:
        raise ValueError(
            "Pretokenized Miles SFT samples require metadata.tokens, metadata.response_length, and metadata.loss_mask."
        )
    if len(loss_mask) != int(response_length):
        raise ValueError(f"loss_mask length {len(loss_mask)} != response_length {response_length}")
    sample.tokens = [int(token) for token in tokens]
    sample.response_length = int(response_length)
    sample.loss_mask = [int(mask) for mask in loss_mask]
    train_metadata = metadata.get("train_metadata")
    if train_metadata is not None:
        sample.train_metadata = dict(train_metadata)
    sample.reward = 0
    return sample


def generate_rollout(args, rollout_id, data_source=None, evaluation=False):
    if evaluation:
        return {}
    if data_source is None:
        raise ValueError("pretokenized_sft_rollout requires Miles to pass a data_source.")

    groups = data_source.get_samples(args.rollout_batch_size)
    for group in groups:
        for sample in group:
            _hydrate_sample(sample)
    return groups
