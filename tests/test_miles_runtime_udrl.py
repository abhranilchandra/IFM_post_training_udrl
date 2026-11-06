from __future__ import annotations

from ifm_miles.paths import (
    PROJECT_ROOT as PORTABLE_PROJECT_ROOT,
    STORAGE_ROOT as PORTABLE_STORAGE_ROOT,
    DATA_ROOT as PORTABLE_DATA_ROOT,
    RUNTIME_PYTHON as PORTABLE_RUNTIME_PYTHON,
)

import json
import os
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from transformers import AutoTokenizer

from miles.rollout.base_types import GenerateFnInput
from miles.ray.rollout.train_data_conversion import split_train_data_by_dp_scheduled_raw
from miles.utils.types import Sample

from ifm_miles.miles_runtime.conversion import convert_samples_to_train_data
from ifm_miles.miles_runtime import objectives as runtime_objectives
from ifm_miles.miles_runtime.generate import (
    _build_aux_sample,
    _eos_ids,
    _udrl_aux_decision,
    _write_local_rollout,
)
from ifm_miles.miles_runtime.objectives import _lambda, _reported_rollout_constant
from ifm_miles.miles_runtime.prompts import udrl_prompt
from ifm_miles.miles_runtime.preflight import validate_udrl_miles_integration
from ifm_miles.miles_runtime.config import ConfigError


HF_CHECKPOINT = Path(
    os.environ.get("UDRL_TEST_BASE_TOKENIZER", PORTABLE_STORAGE_ROOT / "models/Qwen3-1.7B-Base")
)
needs_base_tokenizer = pytest.mark.skipif(
    not HF_CHECKPOINT.is_dir(),
    reason="Set UDRL_TEST_BASE_TOKENIZER to a downloaded Qwen3-1.7B-Base tokenizer",
)


def _config(tmp_path: Path, kind: str = "grpo_udrl") -> Path:
    examples = {
        "udrl_correct_wrong": "correct_and_wrong",
        "udrl_correct": "correct_only",
    }.get(kind, "wrong_only")
    data = {
        "model": {"prompt_mode": "base"},
        "training": {"max_seq_length": 4096},
        "objective": {
            "kind": kind,
            "udrl": {
                "examples": examples,
                "wrong_tag": "This is an incorrect way to solve it:",
                "correct_tag": "This is a correct way to solve it:",
                "min_target_tokens": 4,
                "drop_truncated": True,
                "drop_verification_errors": True,
                "mask_wrong_terminal_eos": True,
                "nll_coefficient": 1.0,
                "lambda_schedule": {
                    "mode": "hold_then_linear",
                    "start": 0.1,
                    "end": 0.0,
                    "hold_rollouts": 2,
                    "anneal_rollouts": 4,
                },
            },
        },
        "logging": {
            "custom_rollout_jsonl": False,
            "rollout_jsonl_directory": str(tmp_path / "rollouts"),
        },
    }
    path = tmp_path / f"{kind}.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _args(path: Path, **kwargs):
    defaults = dict(
        ifm_runtime_config=str(path),
        reward_key=None,
        rewards_normalization=True,
        advantage_estimator="grpo",
        grpo_std_normalization=True,
        use_rollout_logprobs=True,
        get_mismatch_metrics=False,
        use_dynamic_global_batch_size=False,
    )
    defaults.update(kwargs)
    return Namespace(**defaults)


def _sample(index: int, reward: float, *, aux: bool = False) -> Sample:
    role = "mentor_sft_aux" if aux else "grpo"
    sample = Sample(
        group_index=7,
        index=-(index + 1) if aux else index,
        rollout_id=index,
        tokens=[10, 11, 12, 13, 14],
        response_length=4,
        reward=0.0 if aux else reward,
        loss_mask=[1, 1, 1, 1],
        rollout_log_probs=[0.0] * 4,
        status=Sample.Status.COMPLETED,
    )
    sample.train_metadata = {
        "ifm_sample_role": role,
        "ifm_grpo_group_index": 7,
        "ifm_udrl_outcome": "wrong" if aux else None,
    }
    return sample


def test_reported_objective_constants_survive_miles_per_rollout_reduction():
    encoded = _reported_rollout_constant(
        1.0,
        [False, True, False, True],
        device=torch.device("cpu"),
    )

    # Miles sums the encoded microbatch values and divides by source rollouts.
    assert encoded.item() / 2 == pytest.approx(1.0)


def test_udrl_aux_rejects_unreliable_verifier_labels(tmp_path):
    config = yaml.safe_load(_config(tmp_path).read_text(encoding="utf-8"))

    allowed, reason = _udrl_aux_decision(
        config,
        {"verification_error": "math_verify exceeded 20s process timeout"},
        is_correct=False,
        evaluation=False,
    )

    assert allowed is False
    assert reason == "verification_error"


def test_udrl_aux_allows_verified_wrong_examples(tmp_path):
    config = yaml.safe_load(_config(tmp_path).read_text(encoding="utf-8"))

    allowed, reason = _udrl_aux_decision(
        config,
        {"verification_error": None},
        is_correct=False,
        evaluation=False,
    )

    assert allowed is True
    assert reason is None


def test_udrl_correct_only_selects_correct_and_rejects_wrong_rollouts(tmp_path):
    config = yaml.safe_load(_config(tmp_path, "udrl_correct").read_text(encoding="utf-8"))

    allowed_correct, correct_reason = _udrl_aux_decision(
        config,
        {"verification_error": None},
        is_correct=True,
        evaluation=False,
    )
    allowed_wrong, wrong_reason = _udrl_aux_decision(
        config,
        {"verification_error": None},
        is_correct=False,
        evaluation=False,
    )

    assert allowed_correct is True
    assert correct_reason is None
    assert allowed_wrong is False
    assert wrong_reason == "wrong_not_selected"


@pytest.mark.parametrize("is_correct", [False, True])
def test_udrl_correct_and_wrong_selects_both_verified_outcomes(tmp_path, is_correct):
    config = yaml.safe_load(_config(tmp_path, "udrl_correct_wrong").read_text(encoding="utf-8"))

    allowed, reason = _udrl_aux_decision(
        config,
        {"verification_error": None},
        is_correct=is_correct,
        evaluation=False,
    )

    assert allowed is True
    assert reason is None


def _write_udrl_miles_contract(
    root: Path,
    *,
    include_metadata: bool = True,
    include_reference_only_kl: bool = False,
) -> None:
    data = root / "miles/backends/training_utils/data.py"
    model = root / "miles/backends/megatron_utils/model.py"
    actor = root / "miles/backends/megatron_utils/actor.py"
    data.parent.mkdir(parents=True, exist_ok=True)
    model.parent.mkdir(parents=True, exist_ok=True)
    actor.parent.mkdir(parents=True, exist_ok=True)
    data.write_text(
        "def get_rollout_data():\n    return 'advantage_loss_masks'\n",
        encoding="utf-8",
    )
    model.write_text(
        "def train_one_step():\n    return 'metadata'\n"
        if include_metadata
        else "def train_one_step():\n    return None\n",
        encoding="utf-8",
    )
    actor.write_text(
        "def train_actor(self):\n    return self.args.use_kl_loss\n"
        if include_reference_only_kl
        else "def train_actor(self):\n    return None\n",
        encoding="utf-8",
    )


def test_udrl_miles_handoff_contract_is_checked_before_launch(tmp_path):
    miles_root = tmp_path / "miles"
    _write_udrl_miles_contract(miles_root)
    config = {
        "objective": {"kind": "grpo_udrl"},
        "runtime": {"miles_root": str(miles_root)},
    }

    assert validate_udrl_miles_integration(config)["contracts"] == 2

    _write_udrl_miles_contract(miles_root, include_metadata=False)
    with pytest.raises(ConfigError, match="cannot carry UDRL fields"):
        validate_udrl_miles_integration(config)


def test_pure_grpo_does_not_require_udrl_miles_handoff(tmp_path):
    config = {
        "objective": {"kind": "grpo"},
        "runtime": {"miles_root": str(tmp_path / "missing")},
    }

    assert validate_udrl_miles_integration(config) == {"skipped": True}


def test_udrl_only_kl_requires_reference_only_miles_handoff(tmp_path):
    miles_root = tmp_path / "miles"
    config = {
        "objective": {
            "kind": "udrl_wrong",
            "kl": {"enabled": True},
        },
        "runtime": {"miles_root": str(miles_root)},
    }
    _write_udrl_miles_contract(miles_root)
    with pytest.raises(ConfigError, match="reference forward"):
        validate_udrl_miles_integration(config)

    _write_udrl_miles_contract(miles_root, include_reference_only_kl=True)
    assert validate_udrl_miles_integration(config)["contracts"] == 3


def test_converter_normalizes_only_sources_and_preserves_compact_ids(tmp_path):
    args = _args(_config(tmp_path))
    source_a = _sample(10, 1.0)
    aux_a = _sample(10, 0.0, aux=True)
    source_b = _sample(11, 0.0)
    aux_b = _sample(11, 0.0, aux=True)

    data = convert_samples_to_train_data(args, [source_a, aux_a, source_b, aux_b])

    assert data["rollout_ids"] == [10, 10, 11, 11]
    assert data["rewards"][0] == pytest.approx(2**-0.5, rel=1e-5)
    assert data["rewards"][2] == pytest.approx(-(2**-0.5), rel=1e-5)
    assert data["rewards"][1] == data["rewards"][3] == 0.0
    assert data["rollout_mask_sums"] == [4, 4, 4, 4]
    assert data["advantage_loss_masks"] == [
        [1, 1, 1, 1],
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        [0, 0, 0, 0],
    ]


@pytest.mark.parametrize("kind", ["udrl_wrong", "udrl_correct_wrong", "udrl_correct"])
def test_udrl_only_converter_masks_source_tokens(tmp_path, kind):
    args = _args(_config(tmp_path, kind))
    source = _sample(1, 0.0)
    aux = _sample(1, 0.0, aux=True)

    data = convert_samples_to_train_data(args, [source, aux])

    assert data["loss_masks"][0] == [0, 0, 0, 0]
    assert data["loss_masks"][1] == [1, 1, 1, 1]
    assert data["advantage_loss_masks"] == [[1, 1, 1, 1], [0, 0, 0, 0]]


@pytest.mark.parametrize("source_anchor", [True, False])
def test_udrl_only_source_kl_anchor_uses_original_source_masks(
    monkeypatch, tmp_path, source_anchor
):
    config_path = _config(tmp_path, "udrl_wrong")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["objective"]["udrl"]["source_kl_anchor"] = source_anchor
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    args = _args(
        config_path,
        use_kl_loss=True,
        kl_loss_coef=0.001,
        kl_loss_type="k3",
    )
    logits = torch.ones(4, 3, requires_grad=True)
    source_mask = torch.tensor([1, 1], dtype=torch.int32)
    zero_mask = torch.zeros(2, dtype=torch.int32)
    aux_mask = torch.tensor([1, 1], dtype=torch.int32)
    batch = {
        "metadata": [
            {"ifm_sample_role": "grpo"},
            {"ifm_sample_role": "mentor_sft_aux", "ifm_udrl_outcome": "wrong"},
        ],
        "loss_masks": [zero_mask, aux_mask],
        "advantage_loss_masks": [source_mask, zero_mask],
        "total_lengths": [4, 4],
        "response_lengths": [2, 2],
        "unconcat_tokens": [torch.tensor([1, 2, 3, 4])] * 2,
        "ref_log_probs": [torch.zeros(2), torch.zeros(2)],
    }
    zero = logits.sum() * 0
    monkeypatch.setattr(
        runtime_objectives,
        "get_log_probs_and_entropy",
        lambda *_args, **_kwargs: {"log_probs": [zero.repeat(2), zero.repeat(2)]},
    )
    monkeypatch.setattr(
        runtime_objectives,
        "_aux_terms",
        lambda *_args, **_kwargs: (zero + 1.0, zero + 1.0, zero, zero + 2.0, zero),
    )
    captured = []

    def fake_reference_kl(_args, _batch, _log_probs, masks, _zero):
        captured.append(masks)
        return zero + 3.0

    monkeypatch.setattr(runtime_objectives, "_reference_kl", fake_reference_kl)

    loss, metrics = runtime_objectives.udrl_only_loss_function(args, batch, logits, None)

    expected = 1.005 if source_anchor else 1.002
    assert float(loss.detach()) == pytest.approx(expected)
    assert float(metrics["udrl_source_kl_loss"]) == (3.0 if source_anchor else 0.0)
    assert float(metrics["weighted_udrl_source_kl_loss"]) == pytest.approx(
        0.003 if source_anchor else 0.0
    )
    assert captured == ([[source_mask, zero_mask]] if source_anchor else [])


def test_compact_udrl_siblings_preserve_rollout_global_batch_semantics(tmp_path):
    args = _args(
        _config(tmp_path),
        global_batch_size=2,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=16,
        balance_data=False,
        balance_by_flops=False,
        use_tis=True,
    )
    samples = [
        _sample(10, 1.0),
        _sample(10, 0.0, aux=True),
        _sample(11, 0.0),
        _sample(11, 0.0, aux=True),
    ]
    data = convert_samples_to_train_data(args, samples)

    shards = split_train_data_by_dp_scheduled_raw(
        args,
        data,
        train_parallel_config={
            "dp_size": 2,
            "cp_size": 1,
            "vpp_size": 1,
            "microbatch_group_size_per_vp_stage": None,
        },
    )

    assert shards[0]["num_rollouts"] == [2]
    assert all("rollout_log_probs" in shard for shard in shards)
    assert all("advantage_loss_masks" in shard for shard in shards)
    assert sorted(index for shard in shards for index in shard["partition"]) == list(range(4))
    sharded_metadata = [item for shard in shards for item in shard["metadata"]]
    assert sum(item["ifm_sample_role"] == "mentor_sft_aux" for item in sharded_metadata) == 2


def test_miles_advantage_computation_uses_source_only_masks(monkeypatch):
    from miles.backends.training_utils import loss as loss_module

    captured = {}
    source_mask = torch.tensor([1, 1], dtype=torch.int32)
    aux_mask = torch.tensor([1, 1], dtype=torch.int32)
    source_only_masks = [source_mask, torch.zeros_like(aux_mask)]

    def fake_compute_advantages(**kwargs):
        captured["compute_masks"] = kwargs["loss_masks"]
        values = [torch.zeros(2), torch.zeros(2)]
        return values, values

    def fake_normalize(_args, advantages, masks, *_rest):
        captured["normalize_masks"] = masks
        return advantages

    monkeypatch.setattr(loss_module, "compute_advantages", fake_compute_advantages)
    monkeypatch.setattr(loss_module, "normalize_advantages", fake_normalize)
    args = Namespace(
        use_rollout_logprobs=False,
        kl_coef=0.0,
        kl_loss_type="k3",
        use_opd=False,
        normalize_advantages=True,
    )
    rollout_data = {
        "log_probs": [torch.zeros(2), torch.zeros(2)],
        "ref_log_probs": None,
        "rewards": [1.0, 0.0],
        "values": None,
        "response_lengths": [2, 2],
        "loss_masks": [source_mask, aux_mask],
        "advantage_loss_masks": source_only_masks,
        "total_lengths": [3, 3],
    }

    loss_module.compute_advantages_and_returns(args, rollout_data)

    assert captured["compute_masks"] is source_only_masks
    assert captured["normalize_masks"] is source_only_masks


@needs_base_tokenizer
def test_aux_prompt_is_masked_and_wrong_terminal_eos_is_not_a_target(tmp_path):
    config_path = _config(tmp_path)
    tokenizer = AutoTokenizer.from_pretrained(HF_CHECKPOINT, trust_remote_code=True)
    prompt = "Problem: add 1 and 1. Solution:"
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    response_tokens = tokenizer.encode(
        "We add the values and obtain two.", add_special_tokens=False
    )
    response_tokens = response_tokens + [tokenizer.eos_token_id]
    source = Sample(
        group_index=3,
        index=9,
        rollout_id=9,
        prompt=prompt,
        tokens=prompt_ids + response_tokens,
        response_length=len(response_tokens),
        response="We add the values and obtain two.",
        reward=0.0,
        status=Sample.Status.COMPLETED,
    )
    state = SimpleNamespace(tokenizer=tokenizer, processor=None, args=_args(config_path))
    input = GenerateFnInput(state=state, sample=source, sampling_params={}, evaluation=False)

    aux = _build_aux_sample(input, source, prompt, is_correct=False)

    assert aux is not None
    assert aux.rollout_id == source.rollout_id
    assert len(aux.loss_mask) == aux.response_length
    assert len(aux.tokens) > aux.response_length
    assert aux.loss_mask[-1] == 0
    assert sum(aux.loss_mask) == aux.response_length - 1


@needs_base_tokenizer
def test_wrong_aux_masks_generation_config_terminal_not_exposed_by_tokenizer(tmp_path):
    config_path = _config(tmp_path)
    tokenizer = AutoTokenizer.from_pretrained(HF_CHECKPOINT, trust_remote_code=True)
    alternate_eos = 151645
    assert alternate_eos != tokenizer.eos_token_id
    model_root = tmp_path / "model"
    model_root.mkdir()
    (model_root / "config.json").write_text('{"eos_token_id": 151643}\n', encoding="utf-8")
    (model_root / "generation_config.json").write_text(
        '{"eos_token_id": [151645, 151643]}\n', encoding="utf-8"
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["model"]["hf_checkpoint"] = str(model_root)
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    prompt = "Problem: add 1 and 1. Solution:"
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    response_tokens = tokenizer.encode(
        "We add the values and obtain two.", add_special_tokens=False
    ) + [alternate_eos]
    source = Sample(
        group_index=3,
        index=10,
        rollout_id=10,
        prompt=prompt,
        tokens=prompt_ids + response_tokens,
        response_length=len(response_tokens),
        response="We add the values and obtain two.",
        reward=0.0,
        status=Sample.Status.COMPLETED,
    )
    state = SimpleNamespace(tokenizer=tokenizer, processor=None, args=_args(config_path))
    input = GenerateFnInput(state=state, sample=source, sampling_params={}, evaluation=False)

    aux = _build_aux_sample(input, source, prompt, is_correct=False)

    assert aux is not None
    assert aux.tokens[-1] == alternate_eos
    assert aux.loss_mask[-1] == 0
    assert aux.train_metadata["ifm_udrl_terminal_token_id"] == alternate_eos
    assert aux.train_metadata["ifm_udrl_configured_eos_ids"] == [151643, 151645]
    assert aux.train_metadata["ifm_udrl_terminal_eos_masked"] is True


def test_qwen_instruct_eos_union_includes_endoftext(tmp_path):
    model_root = tmp_path / "qwen-instruct"
    model_root.mkdir()
    (model_root / "config.json").write_text('{"eos_token_id": 151645}\n', encoding="utf-8")
    (model_root / "generation_config.json").write_text(
        '{"eos_token_id": [151645, 151643]}\n', encoding="utf-8"
    )

    eos_ids = _eos_ids(SimpleNamespace(eos_token_id=151645), str(model_root))

    assert eos_ids == {151643, 151645}


@needs_base_tokenizer
def test_correct_aux_uses_correct_tag_and_keeps_terminal_eos_as_target(tmp_path):
    config_path = _config(tmp_path, "udrl_correct")
    tokenizer = AutoTokenizer.from_pretrained(HF_CHECKPOINT, trust_remote_code=True)
    prompt = "Problem: add 1 and 1. Solution:"
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    response_tokens = tokenizer.encode(
        "We add the values and obtain two.", add_special_tokens=False
    ) + [tokenizer.eos_token_id]
    source = Sample(
        group_index=3,
        index=9,
        rollout_id=9,
        prompt=prompt,
        tokens=prompt_ids + response_tokens,
        response_length=len(response_tokens),
        response="We add the values and obtain two.",
        reward=1.0,
        status=Sample.Status.COMPLETED,
    )
    state = SimpleNamespace(tokenizer=tokenizer, processor=None, args=_args(config_path))
    input = GenerateFnInput(
        state=state,
        sample=source,
        sampling_params={},
        evaluation=False,
    )

    aux = _build_aux_sample(input, source, prompt, is_correct=True)

    assert aux is not None
    assert aux.train_metadata["ifm_udrl_outcome"] == "correct"
    assert aux.train_metadata["ifm_udrl_terminal_eos_masked"] is False
    assert aux.loss_mask[-1] == 1
    assert sum(aux.loss_mask) == aux.response_length
    assert "This is a correct way to solve it:" in str(aux.prompt)


@needs_base_tokenizer
def test_drop_truncated_rejects_aux_prompt_induced_target_prefix(tmp_path):
    config_path = _config(tmp_path)
    tokenizer = AutoTokenizer.from_pretrained(HF_CHECKPOINT, trust_remote_code=True)
    prompt = "Problem: add 1 and 1. Solution:"
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    response_tokens = tokenizer.encode(
        "First add one and one, then carefully report the result as two.",
        add_special_tokens=False,
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    aux_prompt = udrl_prompt(
        prompt,
        config["objective"]["udrl"]["wrong_tag"],
        model_prompt_mode="base",
        tokenizer=tokenizer,
    )
    aux_prompt_length = len(tokenizer.encode(aux_prompt, add_special_tokens=False))
    retained_target_tokens = max(4, len(response_tokens) - 1)
    assert retained_target_tokens < len(response_tokens)
    config["training"]["max_seq_length"] = aux_prompt_length + retained_target_tokens
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    source = Sample(
        group_index=3,
        index=9,
        rollout_id=9,
        prompt=prompt,
        tokens=prompt_ids + response_tokens,
        response_length=len(response_tokens),
        response=tokenizer.decode(response_tokens),
        reward=0.0,
        status=Sample.Status.COMPLETED,
    )
    state = SimpleNamespace(tokenizer=tokenizer, processor=None, args=_args(config_path))
    input = GenerateFnInput(state=state, sample=source, sampling_params={}, evaluation=False)

    assert _build_aux_sample(input, source, prompt, is_correct=False) is None


def test_custom_rollout_log_shards_include_hostname(monkeypatch, tmp_path):
    source = _sample(3, 1.0)
    source.metadata = {"problem": "1 + 1"}
    aux = _sample(3, 0.0, aux=True)
    aux.train_metadata.update(
        {
            "ifm_udrl_terminal_token_id": 151643,
            "ifm_udrl_configured_eos_ids": [151643, 151645],
            "ifm_udrl_terminal_eos_masked": True,
        }
    )
    config = {
        "logging": {
            "custom_rollout_jsonl": True,
            "rollout_jsonl_directory": str(tmp_path),
        }
    }
    monkeypatch.setattr(
        "ifm_miles.miles_runtime.generate.socket.gethostname",
        lambda: "gpu-node.example",
    )
    monkeypatch.setattr("ifm_miles.miles_runtime.generate.os.getpid", lambda: 4321)

    _write_local_rollout(config, source, aux)

    path = tmp_path / "rollouts_gpu-node_pid4321.jsonl"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["udrl_terminal_token_id"] == 151643
    assert record["udrl_configured_eos_ids"] == [151643, 151645]
    assert record["udrl_terminal_eos_masked"] is True


@pytest.mark.parametrize(
    ("rollout", "expected"),
    [(0, 0.1), (1, 0.1), (2, 0.1), (4, 0.05), (6, 0.0), (20, 0.0)],
)
def test_lambda_schedule(tmp_path, rollout, expected):
    args = _args(_config(tmp_path), ifm_curr_rollout=rollout)
    assert _lambda(args) == pytest.approx(expected)


def test_lambda_schedule_can_decay_uniformly_across_the_full_run(tmp_path):
    config_path = _config(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    schedule = config["objective"]["udrl"]["lambda_schedule"]
    schedule["hold_rollouts"] = 0
    schedule["anneal_rollouts"] = 1179
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    expected = {
        0: 0.1,
        118: 0.1 * (1.0 - 118 / 1179),
        589: 0.1 * (1.0 - 589 / 1179),
        1061: 0.1 * (1.0 - 1061 / 1179),
        1179: 0.0,
    }
    values = []
    for rollout, coefficient in expected.items():
        value = _lambda(_args(config_path, ifm_curr_rollout=rollout))
        assert value == pytest.approx(coefficient)
        values.append(value)
    assert values == sorted(values, reverse=True)
