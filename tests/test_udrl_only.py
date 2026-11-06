from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import torch

from miles.utils.types import Sample

from ifm_miles.mentor_udrl import SFT_DOMAIN_TAG
from ifm_miles.rollouts.udrl_only_correct_wrong_rollout import (
    build_correct_sft_prompt,
    build_outcome_sft_aux_sample,
)
from ifm_miles.udrl_only import udrl_only_nll_loss_function


class TinyTokenizer:
    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(ch) % 251 + 1 for ch in text]


def _args() -> SimpleNamespace:
    return SimpleNamespace(calculate_per_token_loss=False, qkv_format="thd", seq_length=1024)


def _reducer_factory(
    total_lengths, response_lengths, loss_masks, calculate_per_token_loss, qkv_format, max_seq_lens
):
    del total_lengths, calculate_per_token_loss, qkv_format, max_seq_lens

    def reduce(values):
        chunks = values.split(response_lengths, dim=0)
        return sum(
            (chunk * mask).sum() / torch.clamp_min(mask.sum(), 1)
            for chunk, mask in zip(chunks, loss_masks, strict=True)
        )

    return reduce


def test_udrl_only_loss_masks_original_rollouts_and_uses_both_aux_outcomes() -> None:
    logits = torch.ones(6, 3, requires_grad=True)
    batch = {
        "metadata": [
            {"domain": "grpo", "ifm_sample_role": "grpo"},
            {
                "domain": SFT_DOMAIN_TAG,
                "ifm_sample_role": "mentor_sft_aux",
                "ifm_udrl_outcome": "wrong",
            },
            {
                "domain": SFT_DOMAIN_TAG,
                "ifm_sample_role": "mentor_sft_aux",
                "ifm_udrl_outcome": "correct",
            },
        ],
        "loss_masks": [torch.ones(2), torch.ones(2), torch.ones(2)],
        "total_lengths": [4, 4, 4],
        "response_lengths": [2, 2, 2],
        "unconcat_tokens": [torch.tensor([1, 2, 3, 4])] * 3,
    }

    def fake_log_probs(*_args, **_kwargs):
        values = logits.sum(dim=-1)
        return {"log_probs": [values[:2], values[2:4], values[4:]]}

    with (
        patch("ifm_miles.udrl_only.get_sum_of_sample_mean", side_effect=_reducer_factory),
        patch("ifm_miles.udrl_only.get_log_probs_and_entropy", side_effect=fake_log_probs),
        patch.dict("os.environ", {"IFM_UDRL_ONLY_NLL_COEF": "1.0"}),
    ):
        loss, metrics = udrl_only_nll_loss_function(_args(), batch, logits, None)

    assert float(loss.detach()) == -6.0
    assert float(metrics["udrl_wrong_nll"]) == -3.0
    assert float(metrics["udrl_correct_nll"]) == -3.0
    assert float(metrics["grpo_policy_loss"]) == 0.0
    assert float(metrics["grpo_policy_weight"]) == 0.0
    assert float(metrics["udrl_aux_samples"]) == 2.0
    assert float(metrics["udrl_wrong_samples"]) == 1.0
    assert float(metrics["udrl_correct_samples"]) == 1.0

    loss.backward()
    assert torch.equal(logits.grad[:2], torch.zeros_like(logits.grad[:2]))
    assert torch.count_nonzero(logits.grad[2:]) > 0


def test_udrl_only_loss_is_differentiable_zero_when_no_aux_rows() -> None:
    logits = torch.ones(2, 3, requires_grad=True)
    batch = {
        "metadata": [{"domain": "grpo", "ifm_sample_role": "grpo"}],
        "loss_masks": [torch.ones(2)],
        "total_lengths": [4],
        "response_lengths": [2],
        "unconcat_tokens": [torch.tensor([1, 2, 3, 4])],
    }

    loss, metrics = udrl_only_nll_loss_function(_args(), batch, logits, None)

    assert float(loss.detach()) == 0.0
    assert float(metrics["udrl_aux_samples"]) == 0.0
    loss.backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits.grad))


def test_correct_and_wrong_aux_samples_use_distinct_outcome_prompts() -> None:
    source = Sample(
        group_index=4,
        index=9,
        prompt="actor prompt",
        tokens=[10, 11, 101, 102, 103],
        response="solution tokens",
        response_length=3,
        reward=1.0,
        loss_mask=[1, 1, 1],
        status=Sample.Status.COMPLETED,
    )
    row = {"problem": "What is 1+1?", "prompt": "Instruction plus problem."}

    correct = build_outcome_sft_aux_sample(_args(), source, TinyTokenizer(), row, is_correct=True)
    wrong = build_outcome_sft_aux_sample(_args(), source, TinyTokenizer(), row, is_correct=False)

    assert correct is not None
    assert wrong is not None
    assert "This is a correct way to solve it" in correct.prompt
    assert "This is an incorrect way to solve it" in wrong.prompt
    assert correct.train_metadata["ifm_udrl_outcome"] == "correct"
    assert wrong.train_metadata["ifm_udrl_outcome"] == "wrong"
    assert correct.tokens[-3:] == [101, 102, 103]
    assert wrong.tokens[-3:] == [101, 102, 103]
    assert correct.loss_mask == [1, 1, 1]
    assert wrong.loss_mask == [1, 1, 1]


def test_correct_prompt_contains_original_instruction() -> None:
    prompt = build_correct_sft_prompt("Solve 2+2 and put the answer in a box.")
    assert "Solve 2+2 and put the answer in a box." in prompt
    assert prompt.endswith("correct steps:")
