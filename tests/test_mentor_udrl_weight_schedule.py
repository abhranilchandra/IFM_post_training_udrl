from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ifm_miles.mentor_udrl_weight_schedule import (
    mentor_sft_loss_coefficient,
    sft_aware_policy_loss_function,
)


def _args(iteration: int = 0) -> SimpleNamespace:
    return SimpleNamespace(ifm_curr_iteration=iteration, num_rollout=630, num_epoch=10)


def test_constant_mode_reproduces_fixed_weight() -> None:
    with patch.dict(
        os.environ,
        {"IFM_UDRL_LAMBDA_SCHEDULE": "constant", "IFM_UDRL_LAMBDA": "0.1"},
        clear=False,
    ):
        assert mentor_sft_loss_coefficient(_args(0)) == 0.1
        assert mentor_sft_loss_coefficient(_args(629)) == 0.1


def test_hold_one_epoch_then_anneal_over_epochs_two_and_three() -> None:
    env = {
        "IFM_UDRL_LAMBDA_SCHEDULE": "hold_then_linear",
        "IFM_UDRL_LAMBDA_START": "0.1",
        "IFM_UDRL_LAMBDA_END": "0.0",
        "IFM_UDRL_LAMBDA_ANNEAL_STEPS": "126",
    }
    with patch.dict(os.environ, env, clear=False):
        assert mentor_sft_loss_coefficient(_args(0)) == 0.1
        assert mentor_sft_loss_coefficient(_args(62)) == 0.1
        assert mentor_sft_loss_coefficient(_args(63)) == 0.1
        assert abs(mentor_sft_loss_coefficient(_args(125)) - 0.0504) < 1e-12
        assert mentor_sft_loss_coefficient(_args(188)) == 0.0
        assert mentor_sft_loss_coefficient(_args(189)) == 0.0
        assert mentor_sft_loss_coefficient(_args(629)) == 0.0


def test_wrapper_changes_only_coefficient_and_restores_args() -> None:
    args = _args(125)
    batch = {"sentinel": True}
    logits = torch.zeros(1)
    expected = (torch.tensor(2.0), {"loss": torch.tensor(2.0)})

    def fake_fixed_weight_loss(received_args, received_batch, received_logits, reducer):
        assert received_args.sft_loss_coef == mentor_sft_loss_coefficient(received_args)
        assert received_batch is batch
        assert received_logits is logits
        assert reducer == "reducer"
        return expected

    env = {
        "IFM_UDRL_LAMBDA_SCHEDULE": "hold_then_linear",
        "IFM_UDRL_LAMBDA_START": "0.1",
        "IFM_UDRL_LAMBDA_END": "0.0",
        "IFM_UDRL_LAMBDA_ANNEAL_STEPS": "126",
    }
    with (
        patch.dict(os.environ, env, clear=False),
        patch(
            "ifm_miles.mentor_udrl_weight_schedule.fixed_weight_policy_loss_function",
            side_effect=fake_fixed_weight_loss,
        ),
    ):
        assert sft_aware_policy_loss_function(args, batch, logits, "reducer") is expected

    assert not hasattr(args, "sft_loss_coef")
