from types import SimpleNamespace
from unittest.mock import patch

from miles.utils.types import Sample
import torch

from ifm_miles.robust_udrl import sanitize_udrl_rollout_groups
from ifm_miles.udrl_anchored import anchored_udrl_only_loss_function


class TinyTokenizer:
    eos_token_id = 2


def _sample(role, tokens, outcome="wrong"):
    sample = Sample(
        tokens=list(tokens),
        response_length=len(tokens),
        loss_mask=[1] * len(tokens),
        status=Sample.Status.COMPLETED,
    )
    sample.train_metadata = {
        "ifm_sample_role": role,
        "ifm_udrl_outcome": outcome,
    }
    return sample


def test_udrl_only_drops_short_aux_and_zeros_source(monkeypatch, capsys):
    monkeypatch.setenv("IFM_UDRL_MIN_TARGET_TOKENS", "3")
    source = _sample("grpo", [8, 9, 2])
    short_aux = _sample("mentor_sft_aux", [2])

    result = sanitize_udrl_rollout_groups(
        [[source, short_aux]],
        TinyTokenizer(),
        udrl_only=True,
    )

    assert result == [[source]]
    assert source.loss_mask == [0, 0, 0]
    output = capsys.readouterr().out
    assert '"aux_dropped_short": 1' in output
    assert '"source_samples": 1' in output


def test_wrong_aux_masks_terminal_eos_but_correct_aux_keeps_it(monkeypatch):
    monkeypatch.setenv("IFM_UDRL_MIN_TARGET_TOKENS", "3")
    wrong = _sample("mentor_sft_aux", [8, 9, 2], "wrong")
    correct = _sample("mentor_sft_aux", [8, 9, 2], "correct")

    result = sanitize_udrl_rollout_groups(
        [[wrong, correct]],
        TinyTokenizer(),
        udrl_only=False,
    )

    assert result == [[wrong, correct]]
    assert wrong.loss_mask == [1, 1, 0]
    assert correct.loss_mask == [1, 1, 1]


def test_udrl_only_loss_adds_reference_kl_on_aux_tokens(monkeypatch):
    monkeypatch.setenv("IFM_UDRL_ONLY_NLL_COEF", "1.0")
    args = SimpleNamespace(
        calculate_per_token_loss=True,
        qkv_format="thd",
        use_kl_loss=True,
        kl_loss_coef=0.5,
        kl_loss_type="k3",
    )
    logits = torch.ones(4, 3, requires_grad=True)
    batch = {
        "metadata": [
            {"domain": "grpo", "ifm_sample_role": "grpo"},
            {
                "domain": "sft_synthetic",
                "ifm_sample_role": "mentor_sft_aux",
                "ifm_udrl_outcome": "wrong",
            },
        ],
        "loss_masks": [torch.zeros(2), torch.ones(2)],
        "total_lengths": [4, 4],
        "response_lengths": [2, 2],
        "unconcat_tokens": [torch.tensor([1, 2, 3, 4])] * 2,
        "ref_log_probs": [torch.zeros(2), torch.zeros(2)],
    }

    def reducer_factory(_total, response_lengths, masks, *_args):
        def reduce(values):
            chunks = values.split(response_lengths, dim=0)
            numerator = sum((chunk * mask).sum() for chunk, mask in zip(chunks, masks, strict=True))
            denominator = sum(mask.sum() for mask in masks).clamp_min(1)
            return numerator / denominator

        return reduce

    def fake_log_probs(*_args, **_kwargs):
        values = logits.sum(dim=-1)
        return {"log_probs": [values[:2], values[2:]]}

    with (
        patch("ifm_miles.udrl_anchored.get_sum_of_sample_mean", side_effect=reducer_factory),
        patch("ifm_miles.udrl_anchored.get_log_probs_and_entropy", side_effect=fake_log_probs),
        patch(
            "ifm_miles.udrl_anchored.compute_approx_kl",
            side_effect=lambda current, _reference, **_kwargs: current.square(),
        ),
    ):
        loss, metrics = anchored_udrl_only_loss_function(args, batch, logits, None)

    assert torch.isclose(metrics["udrl_only_nll"], torch.tensor(-3.0))
    assert torch.isclose(metrics["kl_loss"], torch.tensor(9.0))
    assert torch.isclose(loss.detach(), torch.tensor(1.5))
    assert float(metrics["udrl_aux_tokens"]) == 2.0
