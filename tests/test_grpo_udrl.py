from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from ifm_miles.grpo_udrl import (
    DEFAULT_CRITIQUE_TARGET,
    build_wrong_solution_critique_prompt,
    build_wrong_solution_prompt,
    convert_samples_to_train_data,
)
from ifm_miles.hooks import set_curr_iteration_for_loss_schedule
from ifm_miles.losses import _grpo_policy_weight, _udrl_lambda
from ifm_miles.mentor_udrl import (
    SFT_DOMAIN_TAG,
    build_mentor_sft_aux_sample,
    build_mentor_sft_prompt,
    convert_samples_to_train_data as convert_mentor_samples_to_train_data,
    sft_aware_policy_loss_function,
)
from ifm_miles.rollouts.grpo_udrl_rollout import _build_aux_sample
from ifm_miles.rollouts.grpo_udrl_persistent_rollout import (
    generate_rollout as generate_persistent_rollout,
)
from miles.utils.types import Sample
import torch


class TinyTokenizer:
    eos_token_id = 0
    pad_token = None
    eos_token = "<eos>"

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) % 251 + 1 for ch in text]


def make_args(**overrides):
    defaults = {
        "advantage_estimator": "grpo",
        "reward_key": None,
        "rewards_normalization": True,
        "grpo_std_normalization": True,
        "use_rollout_logprobs": False,
        "get_mismatch_metrics": False,
        "use_dynamic_global_batch_size": True,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class TestGrpoUdrl(unittest.TestCase):
    def test_persistent_rollout_uses_miles_background_event_loop(self):
        args = SimpleNamespace(rollout_batch_size=16)
        data_source = object()
        coroutine = object()
        generate_async = MagicMock(return_value=coroutine)

        with (
            patch(
                "ifm_miles.rollouts.grpo_udrl_persistent_rollout._generate_rollout_async",
                new=generate_async,
            ),
            patch(
                "ifm_miles.rollouts.grpo_udrl_persistent_rollout.run", return_value=[["sample"]]
            ) as run,
        ):
            result = generate_persistent_rollout(args, rollout_id=7, data_source=data_source)

        generate_async.assert_called_once_with(args, data_source)
        run.assert_called_once_with(coroutine)
        self.assertEqual(result, [["sample"]])

    def test_persistent_rollout_skips_generation_during_evaluation(self):
        with patch("ifm_miles.rollouts.grpo_udrl_persistent_rollout.run") as run:
            result = generate_persistent_rollout(
                object(), rollout_id=0, data_source=object(), evaluation=True
            )

        run.assert_not_called()
        self.assertEqual(result, {})

    def test_wrong_solution_prompt_uses_problem_and_tag(self):
        prompt = build_wrong_solution_prompt(
            "Compute 2+2.", "Here is a wrong way to solve this question."
        )
        self.assertIn("Compute 2+2.", prompt)
        self.assertIn("Here is a wrong way to solve this question.", prompt)
        self.assertTrue(prompt.endswith("Solution:"))

    def test_mentor_prompt_uses_original_instruction_as_context(self):
        prompt = build_mentor_sft_prompt("Solve 2+2. Final Answer: boxed.")
        self.assertIn("This was the original question with instruction:", prompt)
        self.assertIn("Solve 2+2. Final Answer: boxed.", prompt)
        self.assertTrue(prompt.endswith("incorrect steps:"))

    def test_mentor_aux_sample_keeps_sft_loss_mask_on_response(self):
        source = Sample(
            group_index=3,
            index=11,
            prompt="original",
            tokens=[10, 11, 101, 102, 103],
            response="wrong solution",
            response_length=3,
            reward=0.0,
            loss_mask=[1, 1, 1],
            status=Sample.Status.COMPLETED,
        )
        source.metadata = {"problem": "What is 1+1?"}
        row = {
            "problem": "What is 1+1?",
            "prompt": "Instruction plus problem.",
            "student_solution": "wrong solution",
        }

        aux = build_mentor_sft_aux_sample(
            SimpleNamespace(seq_length=512), source, TinyTokenizer(), row
        )

        self.assertIsNotNone(aux)
        self.assertEqual(aux.loss_mask, [1, 1, 1])
        self.assertEqual(aux.train_metadata["domain"], SFT_DOMAIN_TAG)
        self.assertEqual(aux.train_metadata["ifm_sample_role"], "mentor_sft_aux")
        self.assertLess(aux.group_index, 0)

    def test_mentor_converter_tags_domains(self):
        grpo = Sample(
            group_index=0, index=1, tokens=[1, 2, 3], response_length=1, reward=1.0, loss_mask=[1]
        )
        grpo.train_metadata = {"ifm_sample_role": "grpo", "ifm_grpo_group_index": 0}
        sft = Sample(
            group_index=-2, index=-2, tokens=[4, 5, 6], response_length=1, reward=0.0, loss_mask=[1]
        )
        sft.train_metadata = {"ifm_sample_role": "mentor_sft_aux", "domain": SFT_DOMAIN_TAG}

        out = convert_mentor_samples_to_train_data(make_args(), [grpo, sft])

        self.assertEqual(out["domains"], ["grpo", SFT_DOMAIN_TAG])
        self.assertEqual(out["metadata"][1]["domain"], SFT_DOMAIN_TAG)
        self.assertEqual(out["loss_masks"][1], [1])

    def test_mentor_loss_uses_installed_six_argument_reducer_api(self):
        args = SimpleNamespace(calculate_per_token_loss=False, qkv_format="thd")
        batch = {
            "metadata": [{"domain": "grpo"}, {"domain": SFT_DOMAIN_TAG}],
            "loss_masks": [torch.tensor([1.0, 1.0]), torch.tensor([1.0, 1.0])],
            "total_lengths": [4, 4],
            "response_lengths": [2, 2],
            "unconcat_tokens": [torch.tensor([1, 2, 3, 4]), torch.tensor([1, 2, 3, 4])],
        }
        logits = torch.ones(4, 3, requires_grad=True)

        def reducer_factory(
            total_lengths,
            response_lengths,
            loss_masks,
            calculate_per_token_loss,
            qkv_format,
            max_seq_lens,
        ):
            del total_lengths, calculate_per_token_loss, qkv_format, max_seq_lens

            def reduce(values):
                chunks = values.split(response_lengths, dim=0)
                return sum(
                    (chunk * mask).sum() / torch.clamp_min(mask.sum(), 1)
                    for chunk, mask in zip(chunks, loss_masks, strict=False)
                )

            return reduce

        def fake_policy_loss(_args, _batch, policy_logits, _reducer):
            zero = policy_logits.sum() * 0
            return zero, {"loss": zero.detach()}

        def fake_log_probs(*_args, **_kwargs):
            values = logits.sum(dim=-1)
            return {"log_probs": [values[:2], values[2:]]}

        with (
            patch("ifm_miles.mentor_udrl.get_sum_of_sample_mean", side_effect=reducer_factory),
            patch("ifm_miles.mentor_udrl.policy_loss_function", side_effect=fake_policy_loss),
            patch("ifm_miles.mentor_udrl.get_log_probs_and_entropy", side_effect=fake_log_probs),
            patch.dict(os.environ, {"IFM_MENTOR_SFT_LOSS_COEF": "0.1"}),
        ):
            loss, metrics = sft_aware_policy_loss_function(args, batch, logits, None)

        self.assertAlmostEqual(float(loss.detach()), -0.3, places=6)
        self.assertAlmostEqual(float(metrics["sft_nll"]), -3.0, places=6)
        loss.backward()
        self.assertIsNotNone(logits.grad)

        grpo_only_batch = dict(batch)
        grpo_only_batch["metadata"] = [{"domain": "grpo"}, {"domain": "grpo"}]
        with (
            patch("ifm_miles.mentor_udrl.policy_loss_function", side_effect=fake_policy_loss),
            patch.dict(os.environ, {"IFM_MENTOR_SFT_LOSS_COEF": "0.1"}),
        ):
            _, grpo_only_metrics = sft_aware_policy_loss_function(
                args,
                grpo_only_batch,
                logits,
                reducer_factory(
                    batch["total_lengths"],
                    batch["response_lengths"],
                    batch["loss_masks"],
                    False,
                    "thd",
                    None,
                ),
            )

        self.assertEqual(tuple(metrics), tuple(grpo_only_metrics))
        self.assertEqual(float(grpo_only_metrics["udrl_aux_samples"]), 0.0)

    def test_wrong_solution_critique_prompt_contains_attempt(self):
        prompt = build_wrong_solution_critique_prompt("Compute 2+2.", "2+2=5")
        self.assertIn("Compute 2+2.", prompt)
        self.assertIn("2+2=5", prompt)
        self.assertTrue(prompt.endswith("Critique:"))

    def test_converter_normalizes_only_grpo_samples(self):
        samples = []
        for group_index, rewards in [(0, [1.0, 0.0]), (1, [0.0, 0.0])]:
            for offset, reward in enumerate(rewards):
                sample = Sample(
                    group_index=group_index,
                    index=group_index * 10 + offset,
                    tokens=[1, 2, 3, 4],
                    response_length=2,
                    reward=reward,
                    loss_mask=[1, 1],
                )
                sample.train_metadata = {
                    "ifm_sample_role": "grpo",
                    "ifm_grpo_group_index": group_index,
                    "ifm_udrl_sft_loss_mask": [0, 0],
                }
                samples.append(sample)

        aux = Sample(
            group_index=0,
            index=997,
            tokens=[5, 6, 7],
            response_length=1,
            reward=0.0,
            loss_mask=[0],
        )
        aux.train_metadata = {
            "ifm_sample_role": "udrl_aux",
            "ifm_grpo_group_index": 0,
            "ifm_udrl_sft_loss_mask": [1],
        }
        samples.insert(2, aux)

        out = convert_samples_to_train_data(make_args(), samples)
        self.assertEqual(out["dynamic_global_batch_size"], 5)
        self.assertEqual(out["loss_masks"][2], [0])
        self.assertEqual(out["metadata"][2]["ifm_sample_role"], "udrl_aux")
        self.assertGreater(out["rewards"][0], 0)
        self.assertLess(out["rewards"][1], 0)
        self.assertEqual(out["rewards"][2], 0.0)
        self.assertEqual(out["rewards"][3], 0.0)
        self.assertEqual(out["rewards"][4], 0.0)

    def test_aux_sample_relabels_wrong_rollout_without_policy_mask(self):
        source = Sample(
            group_index=3,
            index=11,
            prompt="original",
            tokens=[10, 11, 101, 102, 103],
            response="wrong solution",
            response_length=3,
            reward=0.0,
            loss_mask=[1, 1, 1],
        )
        source.metadata = {"problem": "What is 1+1?"}
        row = {"problem": "What is 1+1?", "student_solution": "wrong solution"}

        aux = _build_aux_sample(
            SimpleNamespace(seq_length=512),
            source,
            TinyTokenizer(),
            row,
            "Here is a wrong way to solve this question.",
        )

        self.assertIsNotNone(aux)
        assert aux is not None
        self.assertEqual(aux.tokens[-3:], [101, 102, 103])
        self.assertEqual(aux.loss_mask, [0, 0, 0])
        self.assertEqual(aux.train_metadata["ifm_udrl_sft_loss_mask"], [1, 1, 1])
        self.assertEqual(aux.train_metadata["ifm_sample_role"], "udrl_aux")
        self.assertIn("Here is a wrong way", aux.prompt)

    def test_critique_aux_sample_trains_on_diagnosis_not_wrong_rollout(self):
        source = Sample(
            group_index=3,
            index=11,
            prompt="original",
            tokens=[10, 11, 101, 102, 103],
            response="wrong solution",
            response_length=3,
            reward=0.0,
            loss_mask=[1, 1, 1],
        )
        source.metadata = {"problem": "What is 1+1?"}
        row = {"problem": "What is 1+1?", "student_solution": "wrong solution"}

        with patch.dict(os.environ, {"IFM_UDRL_AUX_OBJECTIVE": "critique"}):
            aux = _build_aux_sample(
                SimpleNamespace(seq_length=512),
                source,
                TinyTokenizer(),
                row,
                "The final answer is wrong.",
            )

        self.assertIsNotNone(aux)
        assert aux is not None
        self.assertEqual(aux.response, "The final answer is wrong.")
        self.assertNotEqual(aux.tokens[-3:], [101, 102, 103])
        self.assertEqual(aux.loss_mask, [0] * aux.response_length)
        self.assertEqual(aux.train_metadata["ifm_udrl_sft_loss_mask"], [1] * aux.response_length)
        self.assertEqual(aux.train_metadata["ifm_udrl_aux_objective"], "critique")
        self.assertIn("wrong solution", aux.prompt)

    def test_critique_aux_can_use_fixed_default_target(self):
        source = Sample(
            group_index=3,
            index=11,
            prompt="original",
            tokens=[10, 11, 101, 102, 103],
            response="wrong solution",
            response_length=3,
            reward=0.0,
            loss_mask=[1, 1, 1],
        )
        row = {"problem": "What is 1+1?", "student_solution": "wrong solution"}

        with patch.dict(
            os.environ, {"IFM_UDRL_AUX_OBJECTIVE": "critique", "IFM_UDRL_CRITIQUE_USE_TAG": "0"}
        ):
            aux = _build_aux_sample(
                SimpleNamespace(seq_length=512), source, TinyTokenizer(), row, "ignored"
            )

        self.assertIsNotNone(aux)
        assert aux is not None
        self.assertEqual(aux.response, DEFAULT_CRITIQUE_TARGET)

    def test_loss_weight_schedules_can_shift_from_udrl_to_grpo(self):
        env = {
            "IFM_UDRL_LAMBDA_SCHEDULE": "linear",
            "IFM_UDRL_LAMBDA_START": "1.0",
            "IFM_UDRL_LAMBDA_END": "0.1",
            "IFM_UDRL_LAMBDA_ANNEAL_STEPS": "10",
            "IFM_GRPO_POLICY_WEIGHT_SCHEDULE": "linear",
            "IFM_GRPO_POLICY_WEIGHT_START": "0.1",
            "IFM_GRPO_POLICY_WEIGHT_END": "1.0",
            "IFM_GRPO_POLICY_WEIGHT_ANNEAL_STEPS": "10",
        }
        with patch.dict(os.environ, env):
            args = SimpleNamespace(curr_iteration=5)
            device = torch.device("cpu")
            self.assertAlmostEqual(float(_udrl_lambda(args, device)), 0.55, places=6)
            self.assertAlmostEqual(float(_grpo_policy_weight(args, device)), 0.55, places=6)

    def test_before_train_step_hook_exposes_rollout_iteration_for_schedules(self):
        args = SimpleNamespace()
        set_curr_iteration_for_loss_schedule(
            args, rollout_id=5, step_id=0, model=None, optimizer=None, opt_param_scheduler=None
        )
        self.assertEqual(args.ifm_curr_iteration, 5)
        self.assertEqual(args.curr_iteration, 5)

        env = {
            "IFM_GRPO_POLICY_WEIGHT_SCHEDULE": "linear",
            "IFM_GRPO_POLICY_WEIGHT_START": "0.1",
            "IFM_GRPO_POLICY_WEIGHT_END": "1.0",
            "IFM_GRPO_POLICY_WEIGHT_ANNEAL_STEPS": "10",
        }
        with patch.dict(os.environ, env):
            self.assertAlmostEqual(
                float(_grpo_policy_weight(args, torch.device("cpu"))), 0.55, places=6
            )


if __name__ == "__main__":
    unittest.main()
