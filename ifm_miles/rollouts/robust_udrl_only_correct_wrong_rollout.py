from __future__ import annotations

from miles.utils.async_utils import run

from ifm_miles.robust_udrl import sanitize_udrl_rollout_groups
from ifm_miles.rollouts.udrl_only_correct_wrong_rollout import (
    _generate_rollout_async,
    _get_tokenizer,
)


async def _generate_robust_rollout_async(args, data_source):
    groups = await _generate_rollout_async(args, data_source)
    return sanitize_udrl_rollout_groups(groups, _get_tokenizer(args), udrl_only=True)


def generate_rollout(args, rollout_id, data_source, evaluation=False):
    del rollout_id
    if evaluation:
        return {}
    return run(_generate_robust_rollout_async(args, data_source))
