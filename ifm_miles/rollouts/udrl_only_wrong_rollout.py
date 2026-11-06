from __future__ import annotations

from miles.utils.async_utils import run

from ifm_miles.rollouts.grpo_udrl_rollout import _generate_rollout_async


def generate_rollout(args, rollout_id, data_source, evaluation=False):
    """Dedicated wrong-only UDRL entry point using the validated rollout implementation."""

    del rollout_id
    if evaluation:
        return {}
    return run(_generate_rollout_async(args, data_source))
