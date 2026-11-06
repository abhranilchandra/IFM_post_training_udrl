from __future__ import annotations

import os
from typing import Any

from ifm_miles.mentor_udrl import (
    convert_samples_to_train_data,
    sft_aware_policy_loss_function as fixed_weight_policy_loss_function,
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


def _schedule_iteration(args: Any) -> int:
    for name in ("ifm_curr_iteration", "curr_iteration", "iteration"):
        value = getattr(args, name, None)
        if value is not None:
            return max(int(value), 0)
    return 0


def _steps_per_epoch(args: Any) -> int:
    explicit = os.environ.get("IFM_MENTOR_SFT_STEPS_PER_EPOCH")
    if explicit and explicit.strip():
        return max(int(explicit), 1)

    num_rollout = int(getattr(args, "num_rollout", 0) or 0)
    num_epoch = int(getattr(args, "num_epoch", 0) or 0)
    if num_rollout > 0 and num_epoch > 0:
        return max((num_rollout + num_epoch - 1) // num_epoch, 1)

    return 1


def mentor_sft_loss_coefficient(args: Any, iteration: int | None = None) -> float:
    """Return the mentor SFT weight for the current Miles rollout update.

    The schedule deliberately changes only the scalar multiplying the existing
    mentor SFT NLL. Rollout construction, masks, GRPO, and batch composition are
    left to the previously validated implementation.
    """

    schedule = os.environ.get("IFM_UDRL_LAMBDA_SCHEDULE", "constant").strip().lower()
    fixed = _env_float("IFM_UDRL_LAMBDA", _env_float("IFM_MENTOR_SFT_LOSS_COEF", 0.1))
    if schedule in {"constant", "fixed", "off", "none"}:
        return fixed
    if schedule not in {"hold_then_linear", "hold-linear", "hold_linear"}:
        raise ValueError(
            f"Unsupported IFM_UDRL_LAMBDA_SCHEDULE={schedule!r}. Use constant or hold_then_linear."
        )

    start = _env_float("IFM_UDRL_LAMBDA_START", fixed)
    end = _env_float("IFM_UDRL_LAMBDA_END", 0.0)
    hold_epochs = max(_env_int("IFM_MENTOR_SFT_HOLD_EPOCHS", 1), 0)
    hold_steps = max(_env_int("IFM_MENTOR_SFT_HOLD_STEPS", hold_epochs * _steps_per_epoch(args)), 0)
    anneal_steps = max(_env_int("IFM_UDRL_LAMBDA_ANNEAL_STEPS", 1), 1)
    current = _schedule_iteration(args) if iteration is None else max(int(iteration), 0)

    if current < hold_steps:
        return start
    if anneal_steps == 1:
        return end

    progress = min(max((current - hold_steps) / (anneal_steps - 1), 0.0), 1.0)
    return start + (end - start) * progress


def sft_aware_policy_loss_function(args: Any, batch: dict[str, Any], logits, sum_of_sample_mean):
    """Apply the scheduled scalar to the existing mentor + Miles GRPO loss."""

    coefficient = mentor_sft_loss_coefficient(args)
    had_value = hasattr(args, "sft_loss_coef")
    previous = getattr(args, "sft_loss_coef", None)
    args.sft_loss_coef = coefficient
    try:
        return fixed_weight_policy_loss_function(args, batch, logits, sum_of_sample_mean)
    finally:
        if had_value:
            args.sft_loss_coef = previous
        else:
            delattr(args, "sft_loss_coef")
