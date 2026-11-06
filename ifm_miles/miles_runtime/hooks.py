from __future__ import annotations

from typing import Any


def set_rollout_iteration(
    args: Any,
    rollout_id: int,
    step_id: int,
    model: Any,
    optimizer: Any,
    opt_param_scheduler: Any,
) -> None:
    del model, optimizer, opt_param_scheduler
    args.ifm_curr_rollout = max(int(rollout_id), 0)
    args.ifm_curr_train_step = max(int(step_id), 0)
