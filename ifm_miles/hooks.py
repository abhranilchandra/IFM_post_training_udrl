from __future__ import annotations

from argparse import Namespace
from typing import Any


def set_curr_iteration_for_loss_schedule(
    args: Namespace,
    rollout_id: int,
    step_id: int,
    model: Any,
    optimizer: Any,
    opt_param_scheduler: Any,
) -> None:
    """Expose the current rollout step to custom loss schedules.

    Miles does not populate `args.curr_iteration` before custom losses run.
    GRPO+UDRL loss schedules are rollout-based, so `rollout_id` is the stable
    iteration counter we want for lambda / policy-weight annealing.
    """

    iteration = max(int(rollout_id), 0)
    args.ifm_curr_iteration = iteration
    args.curr_iteration = iteration
    args.ifm_train_step_id = int(step_id)
