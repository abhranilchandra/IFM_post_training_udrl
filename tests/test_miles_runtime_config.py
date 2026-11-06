from __future__ import annotations

import copy
import json
from pathlib import Path
import signal
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file

from ifm_miles.miles_runtime.command import build_train_argv, runtime_environment, write_manifest
from ifm_miles.miles_runtime.config import ConfigError, dump_config, load_config
from ifm_miles.miles_runtime.container import pyxis_args
from ifm_miles.miles_runtime.launcher import (
    RayCluster,
    _acquire_run_lock,
    _assert_parent_run_lock,
    _gpu_preflight_argv,
    _host_worker_script,
    _ray_job_argv,
    _ray_ports,
    _ray_resources_ready,
    _release_run_lock,
    _slurm_hosts,
    _start_retentions,
    _transient_ray_job_submit_error,
    launch_slurm_container_cluster,
    launch_under_parent_lock,
    submit,
)
from ifm_miles.miles_runtime.slurm_node import _ray_argv
from ifm_miles.miles_runtime.preflight import (
    prepare_prompt_data,
    required_free_gpu_memory_gib,
    validate_container_identity,
    validate_prompt_data_snapshot,
)
from ifm_miles.miles_runtime.resource_plan import (
    _checkpoint_weight_files,
    _model_metadata,
    build_resource_plan,
)
from ifm_miles.miles_runtime.runtime_identity import freeze_runtime_identities
from ifm_miles.miles_runtime.source_snapshot import (
    create_source_snapshot,
    freeze_resolved_config,
    sha256_file,
    validate_resolved_config_snapshot,
    validate_source_snapshot,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT_ROOT / "configs/miles_runtime/qwen3_1p7b_grpo_sync_4node.yaml"
ALL_QWEN_PROFILES = sorted((PROJECT_ROOT / "configs/miles_runtime").glob("qwen*.yaml"))


def _write_committed_checkpoint(directory: Path, iteration: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "latest_checkpointed_iteration.txt").write_text(str(iteration), encoding="utf-8")
    iteration_dir = directory / f"iter_{iteration:07d}"
    iteration_dir.mkdir()
    (iteration_dir / ".metadata").write_bytes(b"committed")


def _write_tiny_hf_checkpoint(directory: Path, model_config: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(model_config), encoding="utf-8")
    save_file(
        {"model.embed_tokens.weight": np.zeros((2, 3), dtype=np.float32)},
        str(directory / "model.safetensors"),
    )


def test_run_root_lock_rejects_a_concurrent_launcher(tmp_path):
    config = {"run": {"root": str(tmp_path), "name": "lock-test"}}
    first = _acquire_run_lock(config)
    try:
        with pytest.raises(RuntimeError, match="already owned"):
            _acquire_run_lock(config)
    finally:
        _release_run_lock(first)

    second = _acquire_run_lock(config)
    _release_run_lock(second)


def test_head_agent_accepts_same_slurm_job_parent_lock(monkeypatch, tmp_path):
    config = {"run": {"root": str(tmp_path), "name": "lock-test"}}
    monkeypatch.setenv("SLURM_JOB_ID", "2107001")
    parent = _acquire_run_lock(config)
    captured = {}
    try:

        def fake_launch(candidate, **kwargs):
            captured["config"] = candidate
            captured.update(kwargs)
            return 17

        monkeypatch.setattr("ifm_miles.miles_runtime.launcher._launch_prepared", fake_launch)
        assert (
            launch_under_parent_lock(
                config,
                ray_address="10.0.0.1:27001",
                ray_api_address="http://10.0.0.1:47001",
            )
            == 17
        )
    finally:
        _release_run_lock(parent)

    assert captured == {
        "config": config,
        "validate_miles": True,
        "ray_address": "10.0.0.1:27001",
        "ray_api_address": "http://10.0.0.1:47001",
    }


def test_head_agent_rejects_missing_parent_lock(monkeypatch, tmp_path):
    config = {"run": {"root": str(tmp_path), "name": "lock-test"}}
    monkeypatch.setenv("SLURM_JOB_ID", "2107001")

    with pytest.raises(RuntimeError, match="does not hold"):
        _assert_parent_run_lock(config)


def test_head_agent_rejects_different_slurm_job_parent_lock(monkeypatch, tmp_path):
    config = {"run": {"root": str(tmp_path), "name": "lock-test"}}
    monkeypatch.setenv("SLURM_JOB_ID", "2107001")
    parent = _acquire_run_lock(config)
    try:
        monkeypatch.setenv("SLURM_JOB_ID", "2107002")
        with pytest.raises(RuntimeError, match="different Slurm job"):
            _assert_parent_run_lock(config)
    finally:
        _release_run_lock(parent)


def test_head_agent_rejects_different_run_parent_lock(monkeypatch, tmp_path):
    owner = {"run": {"root": str(tmp_path), "name": "owner"}}
    candidate = {"run": {"root": str(tmp_path), "name": "candidate"}}
    monkeypatch.setenv("SLURM_JOB_ID", "2107001")
    parent = _acquire_run_lock(owner)
    try:
        with pytest.raises(RuntimeError, match="different run"):
            _assert_parent_run_lock(candidate)
    finally:
        _release_run_lock(parent)


def test_ray_cluster_resources_must_match_the_slurm_allocation_exactly():
    expected = {"expected_nodes": 2, "expected_gpus": 8, "expected_cpus": 128}

    assert _ray_resources_ready({"nodes": 2, "gpus": 8, "cpus": 128}, **expected)
    assert not _ray_resources_ready({"nodes": 1, "gpus": 4, "cpus": 64}, **expected)
    with pytest.raises(RuntimeError, match="outside this Slurm allocation"):
        _ray_resources_ready({"nodes": 3, "gpus": 12, "cpus": 192}, **expected)


def test_container_cluster_launcher_honors_the_run_root_lock(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path}"])
    first = _acquire_run_lock(config)
    try:
        with pytest.raises(RuntimeError, match="already owned"):
            launch_slurm_container_cluster(config, prepared=True)
    finally:
        _release_run_lock(first)


@pytest.mark.parametrize("profile", ALL_QWEN_PROFILES, ids=lambda path: path.stem)
def test_all_qwen_profiles_resolve(profile, tmp_path):
    config = load_config(
        profile,
        [f"run.root={tmp_path / profile.stem}", "logging.wandb_mode=offline"],
    )

    assert config["topology"]["actor_gpus"] > 0
    assert config["topology"]["rollout_gpus"] > 0
    assert config["topology"]["separation"] in {"gpu", "node"}
    argv = build_train_argv(config)
    plan = build_resource_plan(config)
    assert "--colocate" not in argv
    assert argv[argv.index("--sglang-cuda-graph-max-bs-decode") + 1] == str(
        config["rollout"]["cuda_graph_max_batch_size"]
    )
    assert plan["memory"]["guard_passed"] is True
    assert plan["memory"]["estimated_actor_peak_gib"] < plan["memory"]["safe_gpu_budget_gib"]
    assert plan["memory"]["estimated_rollout_peak_gib"] < plan["memory"]["safe_gpu_budget_gib"]


def test_live_free_memory_guard_covers_sglang_static_reservation(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path}"])

    required = required_free_gpu_memory_gib(config)

    assert required == pytest.approx(
        config["runtime"]["gpu_memory_gib"] * config["rollout"]["mem_fraction_static"]
    )


def test_four_node_profile_is_disaggregated_and_balanced(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path}"])

    assert config["topology"]["actor_gpus"] == 8
    assert config["topology"]["rollout_gpus"] == 24
    assert config["topology"]["rollout_engines"] == 24
    assert config["topology"]["actor_nodes"] == 1
    assert config["topology"]["rollout_nodes"] == 3
    assert config["topology"]["separation"] == "node"
    assert config["training"]["rollouts_per_epoch"] == 118
    assert config["training"]["num_rollouts"] == 1180


def test_eight_node_profile_biases_capacity_to_rollouts(tmp_path):
    profile = PROJECT_ROOT / "configs/miles_runtime/qwen3_1p7b_grpo_fully_async_8node.yaml"
    config = load_config(profile, [f"run.root={tmp_path}"])

    assert config["topology"]["actor_gpus"] == 8
    assert config["topology"]["rollout_gpus"] == 56
    assert config["topology"]["rollout_engines"] == 56
    assert config["topology"]["rollout_nodes"] == 7
    assert config["topology"]["separation"] == "node"
    assert config["runtime"]["mode"] == "fully_async"


def test_batch_invariant_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="batch invariant"):
        load_config(CONFIG, [f"run.root={tmp_path}", "training.global_batch_size=128"])


def test_ray_cpu_headroom_is_required_per_node(tmp_path):
    with pytest.raises(ConfigError, match=r"runtime\.gpus_per_node \+ 4"):
        load_config(
            CONFIG,
            [f"run.root={tmp_path}", "runtime.cpus_per_node=11"],
        )

    config = load_config(
        CONFIG,
        [f"run.root={tmp_path / 'accepted'}", "runtime.cpus_per_node=12"],
    )
    assert config["runtime"]["cpus_per_node"] == 12


@pytest.mark.parametrize("algorithm", ["grpo", "gspo", "reinforce_plus_plus_baseline"])
def test_singleton_normalized_group_objective_is_rejected(tmp_path, algorithm):
    with pytest.raises(ConfigError, match="centers every singleton group to zero"):
        load_config(
            CONFIG,
            [
                f"run.root={tmp_path}",
                f"training.algorithm={algorithm}",
                "rollout.samples_per_prompt=1",
                "training.global_batch_size=64",
                "training.num_steps_per_rollout=1",
            ],
        )


@pytest.mark.parametrize(
    "overrides",
    [
        ["training.algorithm=reinforce_plus_plus"],
        ["objective.kind=udrl_wrong"],
        ["training.rewards_normalization=false"],
    ],
)
def test_supported_singleton_rollout_objectives_remain_available(tmp_path, overrides):
    config = load_config(
        CONFIG,
        [
            f"run.root={tmp_path}",
            "rollout.samples_per_prompt=1",
            "training.global_batch_size=64",
            "training.num_steps_per_rollout=1",
            *overrides,
        ],
    )

    assert config["rollout"]["samples_per_prompt"] == 1


def test_dynamic_batch_must_fit_one_full_sequence(tmp_path):
    with pytest.raises(ConfigError, match="fit at least one max-length sequence"):
        load_config(
            CONFIG,
            [f"run.root={tmp_path}", "training.max_tokens_per_gpu=2048"],
        )


def test_context_parallel_group_shares_dynamic_token_capacity(tmp_path):
    config = load_config(
        CONFIG,
        [
            f"run.root={tmp_path}",
            "topology.context_parallel=2",
            "training.max_tokens_per_gpu=2048",
        ],
    )

    assert config["topology"]["context_parallel"] == 2
    assert config["training"]["max_seq_length"] == 4096

    plan = build_resource_plan(config)
    assert plan["topology"]["actor_world_model_parallel"] == 2
    assert plan["topology"]["actor_parameter_shard_parallel"] == 1
    assert plan["memory"]["actor_model_shard_gib"] == pytest.approx(
        plan["model"]["weight_bytes"] / 1024**3
    )


def test_unknown_override_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="Unknown config key"):
        load_config(CONFIG, [f"run.root={tmp_path}", "training.global_bach_size=256"])


def test_runtime_pythonpath_does_not_inherit_legacy_checkouts(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHONPATH", "/legacy/miles:/legacy/sglang")
    config = load_config(CONFIG, [f"run.root={tmp_path}"])

    pythonpath = runtime_environment(config)["PYTHONPATH"].split(":")

    assert "/legacy/miles" not in pythonpath
    assert "/legacy/sglang" not in pythonpath
    assert config["runtime"]["miles_root"] in pythonpath


def test_extra_miles_args_cannot_bypass_validated_batch_or_topology(tmp_path):
    config = load_config(
        CONFIG,
        [
            f"run.root={tmp_path}",
            "extra_miles_args=[--global-batch-size, 1]",
        ],
    )

    with pytest.raises(ConfigError, match="config-owned flag --global-batch-size"):
        build_train_argv(config)


@pytest.mark.parametrize(
    "hidden_flag", ["--colocate", "--global-batch-size=1", "--no-offload-train"]
)
def test_model_args_cannot_hide_runtime_owned_flags(tmp_path, hidden_flag):
    config = load_config(CONFIG, [f"run.root={tmp_path / 'run'}"])
    original = Path(config["model"]["model_args_file"]).read_text(encoding="utf-8")
    hidden = tmp_path / "hidden_runtime_flag_model_args.sh"
    hidden.write_text(
        original.replace(")\n", f"  {hidden_flag}\n)\n"),
        encoding="utf-8",
    )
    config["model"]["model_args_file"] = str(hidden)

    with pytest.raises(ConfigError, match="model arguments may describe architecture only"):
        build_train_argv(config)


def test_non_overlapping_extra_miles_args_remain_available(tmp_path):
    config = load_config(
        CONFIG,
        [f"run.root={tmp_path}", "extra_miles_args=[--check-for-large-grads]"],
    )

    assert "--check-for-large-grads" in build_train_argv(config)


@pytest.mark.parametrize(
    ("override", "flag"),
    [
        ("runtime.sbatch_extra=['--gres=gpu:1']", "--gres"),
        ("runtime.sbatch_extra=['--partition=other']", "--partition"),
        ("runtime.sbatch_extra=['--gpus-per-node=1']", "--gpus-per-node"),
        ("runtime.sbatch_extra=['--mem-per-gpu=8G']", "--mem-per-gpu"),
        ("runtime.sbatch_extra=['--container-image=other.sqsh']", "--container-image"),
        ("runtime.sbatch_extra=['--array=0-3']", "--array"),
        ("runtime.sbatch_extra=['--requeue']", "--requeue"),
        ("runtime.sbatch_extra=['--no-requeue']", "--no-requeue"),
        ("runtime.sbatch_extra=['-N1']", "-N"),
        ("runtime.srun_extra=['--nodes=1']", "--nodes"),
        ("runtime.srun_extra=['--gpus-per-task=2']", "--gpus-per-task"),
        ("runtime.srun_extra=['--container-image=other.sqsh']", "--container-image"),
    ],
)
def test_scheduler_extra_args_cannot_override_validated_resources(tmp_path, override, flag):
    with pytest.raises(ConfigError, match=flag):
        load_config(CONFIG, [f"run.root={tmp_path}", override])


def test_non_overlapping_scheduler_hints_remain_available(tmp_path):
    config = load_config(
        CONFIG,
        [f"run.root={tmp_path}", "runtime.sbatch_extra=['--constraint=h200']"],
    )

    assert config["runtime"]["sbatch_extra"] == ["--constraint=h200"]


@pytest.mark.parametrize(
    ("overrides", "flag"),
    [
        (["objective.kl.enabled=false", "extra_miles_args=[--use-kl-loss]"], "--use-kl-loss"),
        (["extra_miles_args=[--fully-async]"], "--fully-async"),
        (["extra_miles_args=[--offload-train]"], "--offload-train"),
        (["extra_miles_args=[--eval-num-gpus, 2]"], "--eval-num-gpus"),
        (["extra_miles_args=[--critic-num-nodes, 2]"], "--critic-num-nodes"),
        (["extra_miles_args=[--rollout-external]"], "--rollout-external"),
        (["extra_miles_args=[--debug-train-only]"], "--debug-train-only"),
        (["extra_miles_args=[--no-balance-data]"], "--no-balance-data"),
        (["logging.wandb=false", "extra_miles_args=[--use-wandb]"], "--use-wandb"),
        (
            ["extra_miles_args=[--rollout-submission-granularity=sample]"],
            "--rollout-submission-granularity",
        ),
        (["extra_miles_args=[--sglang-dtype, float32]"], "--sglang-dtype"),
    ],
)
def test_extra_miles_args_cannot_enable_config_owned_conditional_modes(tmp_path, overrides, flag):
    config = load_config(CONFIG, [f"run.root={tmp_path}", *overrides])

    with pytest.raises(ConfigError, match=flag):
        build_train_argv(config)


def test_unknown_transformer_implementation_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="training.transformer_impl"):
        load_config(
            CONFIG,
            [f"run.root={tmp_path}", "training.transformer_impl=unsupported"],
        )


def test_unknown_training_precision_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="training.precision"):
        load_config(
            CONFIG,
            [f"run.root={tmp_path}", "training.precision=fp8"],
        )


def test_rollout_dtype_matches_training_precision_and_is_explicit(tmp_path):
    bf16 = load_config(CONFIG, [f"run.root={tmp_path / 'bf16'}"])
    fp16 = load_config(
        CONFIG,
        [f"run.root={tmp_path / 'fp16'}", "training.precision=fp16"],
    )

    assert bf16["rollout"]["dtype"] == "bfloat16"
    assert fp16["rollout"]["dtype"] == "float16"
    bf16_argv = build_train_argv(bf16)
    fp16_argv = build_train_argv(fp16)
    assert bf16_argv[bf16_argv.index("--sglang-dtype") + 1] == "bfloat16"
    assert fp16_argv[fp16_argv.index("--sglang-dtype") + 1] == "float16"
    assert build_resource_plan(bf16)["memory"]["rollout_dtype"] == "bfloat16"


def test_unknown_rollout_dtype_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="rollout.dtype"):
        load_config(
            CONFIG,
            [f"run.root={tmp_path}", "rollout.dtype=float32"],
        )


def test_explicit_udrl_rollout_schedule_is_preserved(tmp_path):
    config = load_config(
        CONFIG,
        [
            f"run.root={tmp_path}",
            "objective.udrl.lambda_schedule.hold_rollouts=7",
            "objective.udrl.lambda_schedule.anneal_rollouts=11",
        ],
    )

    schedule = config["objective"]["udrl"]["lambda_schedule"]
    assert schedule["hold_rollouts"] == 7
    assert schedule["anneal_rollouts"] == 11


def test_reward_order_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="correct_reward"):
        load_config(
            CONFIG,
            [
                f"run.root={tmp_path}",
                "objective.correct_reward=0",
                "objective.wrong_reward=1",
            ],
        )


def test_render_uses_native_scheduler_and_current_runtime(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path}"])
    Path(config["run"]["root"]).mkdir(parents=True, exist_ok=True)
    from ifm_miles.miles_runtime.config import dump_config

    dump_config(config, config["resolved_config_path"])
    argv = build_train_argv(config)

    assert argv[0] == "/usr/bin/python3"
    assert "--colocate" not in argv
    assert "--sglang-disable-cuda-graph" not in argv
    assert argv[argv.index("--sglang-cuda-graph-max-bs-decode") + 1] == "64"
    assert argv[argv.index("--sglang-router-policy") + 1] == "round_robin"
    assert argv[argv.index("--sglang-dtype") + 1] == "bfloat16"
    assert argv[argv.index("--log-probs-chunk-size") + 1] == "512"
    assert argv[argv.index("--start-rollout-id") + 1] == "0"
    assert argv[argv.index("--transformer-impl") + 1] == "transformer_engine"
    assert "--bf16" in argv
    assert argv[argv.index("--attention-backend") + 1] == "flash"
    assert "--calculate-per-token-loss" not in argv
    assert argv.count("--eps-clip") == 1
    assert argv[argv.index("--custom-generate-function-path") + 1].endswith("generate.generate")


def test_dump_config_refuses_to_mutate_an_existing_snapshot(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path}"])
    destination = Path(config["resolved_config_path"])
    dump_config(config, destination)
    changed = copy.deepcopy(config)
    changed["run"]["name"] = "different"

    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        dump_config(changed, destination)


def test_per_token_loss_reduction_remains_an_explicit_ablation(tmp_path):
    config = load_config(
        CONFIG,
        [f"run.root={tmp_path}", "training.calculate_per_token_loss=true"],
    )

    assert "--calculate-per-token-loss" in build_train_argv(config)


def test_entropy_observation_uses_native_miles_rollout_entropy(tmp_path):
    config = load_config(
        CONFIG,
        [f"run.root={tmp_path}", "training.observe_training_entropy=true"],
    )
    argv = build_train_argv(config)

    assert "--use-rollout-entropy" in argv
    assert "--observe-training-entropy" not in argv


def test_resume_uses_checkpoint_rollout_id(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path}"])
    checkpoint_dir = Path(config["checkpoint"]["directory"])
    _write_committed_checkpoint(checkpoint_dir, 8)
    argv = build_train_argv(config)

    assert argv[argv.index("--load") + 1] == str(checkpoint_dir)
    assert "--start-rollout-id" not in argv
    assert argv.count("--use-checkpoint-opt-param-scheduler") == 1


def test_auto_resume_ignores_an_uncommitted_tracker(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path}"])
    checkpoint_dir = Path(config["checkpoint"]["directory"])
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "latest_checkpointed_iteration.txt").write_text("8", encoding="utf-8")

    argv = build_train_argv(config)

    assert argv[argv.index("--load") + 1] == config["model"]["initial_load"]
    assert argv[argv.index("--start-rollout-id") + 1] == "0"
    assert "--use-checkpoint-opt-param-scheduler" not in argv


def test_explicit_checkpoint_scheduler_resume_flag_is_not_duplicated(tmp_path):
    config = load_config(
        CONFIG,
        [
            f"run.root={tmp_path}",
            "extra_miles_args=[--use-checkpoint-opt-param-scheduler]",
        ],
    )
    _write_committed_checkpoint(Path(config["checkpoint"]["directory"]), 8)

    assert build_train_argv(config).count("--use-checkpoint-opt-param-scheduler") == 1


def test_fully_async_adds_behavior_policy_correction(tmp_path):
    profile = PROJECT_ROOT / "configs/miles_runtime/qwen3_1p7b_grpo_fully_async_8node.yaml"
    config = load_config(profile, [f"run.root={tmp_path}"])
    Path(config["run"]["root"]).mkdir(parents=True, exist_ok=True)
    from ifm_miles.miles_runtime.config import dump_config

    dump_config(config, config["resolved_config_path"])
    argv = build_train_argv(config)

    assert argv[1].endswith("train_async.py")
    assert "--fully-async" in argv
    assert "--use-tis" in argv
    assert "--use-rollout-logprobs" not in argv
    assert argv[argv.index("--pause-generation-mode") + 1] == "in_place"


def test_async_pipeline_uses_native_one_rollout_ahead_entrypoint(tmp_path):
    profile = PROJECT_ROOT / "configs/miles_runtime/qwen3_1p7b_grpo_async_pipeline_4node.yaml"
    config = load_config(profile, [f"run.root={tmp_path}"])
    argv = build_train_argv(config)

    assert config["runtime"]["mode"] == "async_pipeline"
    assert argv[1].endswith("train_async.py")
    assert "--fully-async" not in argv
    assert "--use-tis" in argv
    assert argv[argv.index("--pause-generation-mode") + 1] == "in_place"


def test_sync_multi_step_training_defaults_to_tis(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path}"])
    argv = build_train_argv(config)
    plan = build_resource_plan(config)

    assert config["runtime"]["mode"] == "sync"
    assert config["training"]["num_steps_per_rollout"] > 1
    assert "--use-tis" in argv
    assert plan["batching"]["behavior_policy_correction"] == "tis"


def test_sync_multi_step_correction_can_be_an_explicit_ablation(tmp_path):
    config = load_config(
        CONFIG,
        [f"run.root={tmp_path}", "training.async_behavior_correction=none"],
    )
    argv = build_train_argv(config)

    assert "--use-tis" not in argv
    assert "--use-rollout-logprobs" not in argv
    assert "--keep-old-actor" not in argv
    assert build_resource_plan(config)["batching"]["behavior_policy_correction"] == "none"


def test_async_training_rejects_no_behavior_policy_correction(tmp_path):
    profile = PROJECT_ROOT / "configs/miles_runtime/qwen3_1p7b_grpo_fully_async_8node.yaml"
    with pytest.raises(ConfigError, match="Asynchronous rollout requires"):
        load_config(
            profile,
            [f"run.root={tmp_path}", "training.async_behavior_correction=none"],
        )


def test_kl_can_be_disabled_without_loading_a_reference_model(tmp_path):
    config = load_config(
        CONFIG,
        [
            f"run.root={tmp_path}",
            "objective.kl.enabled=false",
            "model.ref_load=null",
        ],
    )
    argv = build_train_argv(config)

    assert "--use-kl-loss" not in argv
    assert "--kl-loss-coef" not in argv
    assert "--ref-load" not in argv


@pytest.mark.parametrize(
    ("algorithm", "extra_flag"),
    [
        ("gspo", None),
        ("reinforce_plus_plus", "--normalize-advantages"),
        ("reinforce_plus_plus_baseline", "--normalize-advantages"),
    ],
)
def test_native_miles_policy_estimators_are_selectable(tmp_path, algorithm, extra_flag):
    config = load_config(
        CONFIG,
        [f"run.root={tmp_path / algorithm}", f"training.algorithm={algorithm}"],
    )
    argv = build_train_argv(config)

    assert argv[argv.index("--advantage-estimator") + 1] == algorithm
    if extra_flag:
        assert extra_flag in argv


def test_native_algorithm_controls_are_typed_and_rendered(tmp_path):
    config = load_config(
        CONFIG,
        [
            f"run.root={tmp_path}",
            "training.discount_factor=0.97",
            "training.gae_lambda=0.91",
            "training.normalize_advantages=true",
            "training.rewards_normalization=false",
            "training.grpo_std_normalization=false",
            "training.tis_clip_low=0.5",
            "training.tis_clip_high=1.5",
        ],
    )
    argv = build_train_argv(config)

    assert argv[argv.index("--gamma") + 1] == "0.97"
    assert argv[argv.index("--lambd") + 1] == "0.91"
    assert argv[argv.index("--tis-clip-low") + 1] == "0.5"
    assert argv[argv.index("--tis-clip") + 1] == "1.5"
    assert "--normalize-advantages" in argv
    assert "--disable-rewards-normalization" in argv
    assert "--disable-grpo-std-normalization" in argv


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("training.discount_factor=1.1", "discount_factor"),
        ("training.gae_lambda=-0.1", "gae_lambda"),
        ("training.normalize_advantages=sometimes", "normalize_advantages"),
        ("training.tis_clip_low=3", "tis_clip_low"),
    ],
)
def test_invalid_native_algorithm_controls_are_rejected(tmp_path, override, message):
    with pytest.raises(ConfigError, match=message):
        load_config(CONFIG, [f"run.root={tmp_path}", override])


def test_reinforce_plus_plus_cannot_disable_required_advantage_normalization(tmp_path):
    with pytest.raises(ConfigError, match="requires normalize_advantages"):
        load_config(
            CONFIG,
            [
                f"run.root={tmp_path}",
                "training.algorithm=reinforce_plus_plus",
                "training.normalize_advantages=false",
            ],
        )


def test_ppo_renders_native_shared_critic_controls(tmp_path):
    config = load_config(
        CONFIG,
        [
            f"run.root={tmp_path}",
            "training.algorithm=ppo",
            "training.critic.learning_rate=2e-6",
            "training.critic.critic_only_steps=2",
            "training.critic.value_clip=0.15",
        ],
    )
    argv = build_train_argv(config)

    assert argv[argv.index("--advantage-estimator") + 1] == "ppo"
    assert argv[argv.index("--critic-load") + 1] == config["model"]["initial_load"]
    assert argv[argv.index("--critic-save") + 1] == str(tmp_path) + "/checkpoints_critic"
    assert float(argv[argv.index("--critic-lr") + 1]) == pytest.approx(2e-6)
    assert argv[argv.index("--num-critic-only-steps") + 1] == "2"
    assert argv[argv.index("--value-clip") + 1] == "0.15"
    assert "--no-offload-train" not in argv
    assert "--offload-train" not in argv
    assert build_resource_plan(config)["batching"]["train_model_offload_effective"] is True


def test_ppo_resume_selects_matching_actor_and_critic_checkpoints(tmp_path):
    config = load_config(
        CONFIG,
        [f"run.root={tmp_path}", "training.algorithm=ppo"],
    )
    actor_dir = Path(config["checkpoint"]["directory"])
    critic_dir = Path(config["training"]["critic"]["save"])
    _write_committed_checkpoint(actor_dir, 8)
    _write_committed_checkpoint(critic_dir, 8)

    argv = build_train_argv(config)

    assert argv[argv.index("--load") + 1] == str(actor_dir)
    assert argv[argv.index("--critic-load") + 1] == str(critic_dir)


def test_ppo_resume_rejects_a_missing_critic_checkpoint(tmp_path):
    config = load_config(
        CONFIG,
        [f"run.root={tmp_path}", "training.algorithm=ppo"],
    )
    actor_dir = Path(config["checkpoint"]["directory"])
    _write_committed_checkpoint(actor_dir, 8)

    with pytest.raises(FileNotFoundError, match="matching critic checkpoint"):
        build_train_argv(config)


def test_ppo_resume_rejects_mismatched_actor_and_critic_iterations(tmp_path):
    config = load_config(
        CONFIG,
        [f"run.root={tmp_path}", "training.algorithm=ppo"],
    )
    actor_dir = Path(config["checkpoint"]["directory"])
    critic_dir = Path(config["training"]["critic"]["save"])
    _write_committed_checkpoint(actor_dir, 8)
    _write_committed_checkpoint(critic_dir, 7)

    with pytest.raises(RuntimeError, match="different iterations"):
        build_train_argv(config)


def test_explicit_train_offload_policy_is_rendered_and_planned(tmp_path):
    enabled = load_config(
        CONFIG,
        [f"run.root={tmp_path / 'enabled'}", "training.offload_train=true"],
    )
    disabled_ppo = load_config(
        CONFIG,
        [
            f"run.root={tmp_path / 'disabled'}",
            "training.algorithm=ppo",
            "training.offload_train=false",
        ],
    )

    assert "--offload-train" in build_train_argv(enabled)
    assert "--no-offload-train" in build_train_argv(disabled_ppo)
    enabled_plan = build_resource_plan(enabled)
    disabled_plan = build_resource_plan(disabled_ppo)
    assert enabled_plan["batching"]["train_model_offload_effective"] is True
    assert disabled_plan["batching"]["train_model_offload_effective"] is False
    assert (
        disabled_plan["memory"]["estimated_actor_peak_gib"]
        > enabled_plan["memory"]["estimated_actor_peak_gib"]
    )


def test_unknown_train_offload_policy_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="training.offload_train"):
        load_config(
            CONFIG,
            [f"run.root={tmp_path}", "training.offload_train=sometimes"],
        )


def test_async_behavior_policy_correction_is_selectable(tmp_path):
    profile = PROJECT_ROOT / "configs/miles_runtime/qwen3_1p7b_grpo_fully_async_8node.yaml"
    config = load_config(
        profile,
        [f"run.root={tmp_path}", "training.async_behavior_correction=rollout_logprobs"],
    )
    Path(config["run"]["root"]).mkdir(parents=True, exist_ok=True)
    from ifm_miles.miles_runtime.config import dump_config

    dump_config(config, config["resolved_config_path"])
    argv = build_train_argv(config)

    assert "--use-rollout-logprobs" in argv
    assert "--use-tis" not in argv


def test_training_driver_is_submitted_through_ray_job_without_secrets(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path}"])
    Path(config["run"]["root"]).mkdir(parents=True, exist_ok=True)
    from ifm_miles.miles_runtime.config import dump_config

    dump_config(config, config["resolved_config_path"])
    train_argv = build_train_argv(config)
    cluster = SimpleNamespace(api_address="http://10.0.0.1:8265")
    argv = _ray_job_argv(config, cluster, train_argv, "ifm-test-123")

    assert argv[3:5] == ["job", "submit"]
    assert argv[argv.index("--address") + 1] == cluster.api_address
    assert argv[argv.index("--submission-id") + 1] == "ifm-test-123"
    assert train_argv[0] in argv
    assert "WANDB_API_KEY" not in " ".join(argv)


def test_ray_job_submit_agent_registration_error_is_retryable():
    assert _transient_ray_job_submit_error(
        "Request failed with status code 500: No available agent to submit job, "
        "please try again later."
    )
    assert not _transient_ray_job_submit_error("training process exited with status 1")


def test_power_of_two_router_is_rejected_before_submission(tmp_path):
    with pytest.raises(ConfigError, match="dynamic router"):
        load_config(
            CONFIG,
            [f"run.root={tmp_path}", "rollout.router_policy=power_of_two"],
        )


def test_single_node_uses_disjoint_actor_and_rollout_gpus(tmp_path):
    profile = PROJECT_ROOT / "configs/miles_runtime/qwen3_1p7b_grpo_sync_1node_smoke.yaml"
    config = load_config(profile, [f"run.root={tmp_path}"])

    assert config["topology"]["actor_gpus"] == 1
    assert config["topology"]["rollout_gpus"] == 1
    assert config["topology"]["separation"] == "gpu"


def test_single_node_train_only_replay_allocates_all_gpus_to_actor(tmp_path):
    config = load_config(
        CONFIG,
        [
            f"run.root={tmp_path}",
            "runtime.nodes=1",
            "runtime.gpus_per_node=8",
            "runtime.train_only_replay=true",
            "topology.actor_nodes=1",
            "topology.actor_gpus_per_node=8",
            "topology.rollout_nodes=1",
            "topology.rollout_gpus_per_node=8",
            "topology.rollout_gpus=8",
            'extra_miles_args=[--load-debug-rollout-data,"/tmp/{rollout_id}.pt"]',
        ],
    )

    assert config["topology"]["actor_gpus"] == 8
    assert config["topology"]["total_gpus"] == 8
    assert build_resource_plan(config)["topology"]["rollout_workers_active"] is False


def test_train_only_replay_requires_native_miles_replay_argument(tmp_path):
    with pytest.raises(ConfigError, match="--load-debug-rollout-data"):
        load_config(
            CONFIG,
            [f"run.root={tmp_path}", "runtime.train_only_replay=true"],
        )


def test_unwired_in_job_eval_gpus_are_rejected(tmp_path):
    with pytest.raises(ConfigError, match="not wired to an in-job evaluation fleet"):
        load_config(
            CONFIG,
            [f"run.root={tmp_path}", "topology.eval_gpus=1"],
        )


def test_packed_multi_node_partial_actor_shape_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="cannot guarantee a partial actor allocation"):
        load_config(
            CONFIG,
            [
                f"run.root={tmp_path}",
                "topology.strict_role_separation=false",
                "topology.actor_nodes=2",
                "topology.actor_gpus_per_node=4",
                "topology.rollout_nodes=3",
                "topology.rollout_gpus_per_node=8",
                "topology.rollout_gpus=24",
                "runtime.allow_idle_gpus=true",
            ],
        )


def test_rollout_tensor_parallel_engine_cannot_straddle_nodes(tmp_path):
    with pytest.raises(ConfigError, match="must fit within one physical node"):
        load_config(
            CONFIG,
            [
                f"run.root={tmp_path}",
                "topology.rollout_gpus_per_engine=3",
            ],
        )


def test_single_node_host_discovery_does_not_require_scontrol(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_NODELIST", "fs-mbz-gpu-[770-771]")
    monkeypatch.setattr("socket.gethostname", lambda: "fs-mbz-gpu-770.example")

    assert _slurm_hosts(1) == ["fs-mbz-gpu-770"]


def test_strict_multinode_separation_rejects_partial_actor_nodes(tmp_path):
    with pytest.raises(ConfigError, match="whole nodes"):
        load_config(
            CONFIG,
            [f"run.root={tmp_path}", "topology.actor_gpus_per_node=4"],
        )


def test_container_execution_renders_explicit_pyxis_boundary(tmp_path):
    image = tmp_path / "miles.sqsh"
    image.touch()
    config = load_config(
        CONFIG,
        [
            f"run.root={tmp_path / 'run'}",
            "runtime.execution=container",
            f"runtime.container_image={image}",
            "runtime.python=/usr/bin/python3",
            "runtime.partition=lowprio",
            "runtime.qos=lowprio",
        ],
    )

    args = pyxis_args(config, forward_env=True)
    assert f"--container-image={image}" in args
    assert "--container-mounts=/mnt/weka:/mnt/weka" in args
    assert "--container-readonly" in args
    assert "--no-container-mount-home" in args
    assert any(value.startswith("--container-env=") and "PYTHONPATH" in value for value in args)
    forwarded = next(value for value in args if value.startswith("--container-env="))
    assert "PYTHONSAFEPATH" in forwarded
    assert "PYTHONDONTWRITEBYTECODE" in forwarded
    assert "SLURM_RESTART_COUNT" in forwarded
    assert "IFM_RAY_CLIENT_SERVER_PORT" in forwarded
    assert config["runtime"]["partition"] == "lowprio"
    assert config["runtime"]["qos"] == "lowprio"


def test_container_identity_uses_matching_fresh_checksum_sidecar(tmp_path):
    image = tmp_path / "miles.sqsh"
    image.write_bytes(b"pinned image")
    expected = "a" * 64
    Path(str(image) + ".sha256").write_text(f"{expected}  {image}\n", encoding="utf-8")
    config = load_config(
        CONFIG,
        [
            f"run.root={tmp_path / 'run'}",
            f"runtime.container_image={image}",
            f"runtime.container_image_sha256={expected}",
        ],
    )

    report = validate_container_identity(config)

    assert report["sha256"] == expected
    assert report["full_hash_reused"] is True


def test_container_identity_rejects_a_mismatched_checksum_sidecar(tmp_path):
    image = tmp_path / "miles.sqsh"
    image.write_bytes(b"changed image")
    Path(str(image) + ".sha256").write_text(f"{'b' * 64}  {image}\n", encoding="utf-8")
    config = load_config(
        CONFIG,
        [
            f"run.root={tmp_path / 'run'}",
            f"runtime.container_image={image}",
            f"runtime.container_image_sha256={'a' * 64}",
        ],
    )

    with pytest.raises(ConfigError, match="sidecar reports"):
        validate_container_identity(config)


def test_submission_source_snapshot_is_content_addressed_and_reusable(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path / 'run'}"])

    manifest = create_source_snapshot(config)
    snapshot = Path(config["runtime"]["source_snapshot"])

    assert snapshot.name == config["runtime"]["source_snapshot_sha256"]
    assert manifest["sha256"] == snapshot.name
    assert Path(config["model"]["model_args_file"]).is_relative_to(snapshot)
    assert Path(config["runtime"]["python_overlay"]).is_relative_to(snapshot)
    assert (Path(config["runtime"]["python_overlay"]) / "math_verify/__init__.py").is_file()
    assert config["runtime"]["container_workdir"] == str(snapshot)
    assert not list(snapshot.rglob("__pycache__"))
    assert runtime_environment(config)["PYTHONPATH"].split(":", 1)[0] == str(snapshot)
    assert runtime_environment(config)["PYTHONSAFEPATH"] == "1"
    assert create_source_snapshot(config) == manifest
    assert validate_source_snapshot(config) == manifest


def test_runtime_uses_run_specific_node_local_triton_cache(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path / 'run'}"])
    first = runtime_environment(config)["TRITON_CACHE_DIR"]

    assert first.startswith("/tmp/ifm_miles_triton/")
    assert first == runtime_environment(config)["TRITON_CACHE_DIR"]

    config["run"]["root"] = str(tmp_path / "different-run")
    assert runtime_environment(config)["TRITON_CACHE_DIR"] != first


def test_submission_source_snapshot_detects_post_submit_changes(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path / 'run'}"])
    manifest = create_source_snapshot(config)
    snapshot = Path(config["runtime"]["source_snapshot"])
    target = snapshot / manifest["files"][0]["path"]
    target.write_text(target.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="file changed"):
        validate_source_snapshot(config)


def test_checkpoint_retention_uses_snapshotted_watcher(monkeypatch, tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path / 'run'}"])
    create_source_snapshot(config)
    commands = []

    class Process:
        pass

    monkeypatch.setattr(
        "ifm_miles.miles_runtime.launcher.subprocess.Popen",
        lambda argv, **_kwargs: commands.append(argv) or Process(),
    )

    _start_retentions(config, {})

    watcher = Path(commands[0][1])
    assert watcher.is_relative_to(Path(config["runtime"]["source_snapshot"]))


def test_prompt_data_and_resolved_config_are_content_addressed(tmp_path):
    source = tmp_path / "math.jsonl"
    source.write_text(
        '{"problem":"one","solution":"1"}\n{"problem":"two","solution":"2"}\n',
        encoding="utf-8",
    )
    config = load_config(
        CONFIG,
        [
            f"run.root={tmp_path / 'run'}",
            f"data.train_jsonl={source}",
            "data.limit=2",
            "data.sample_mode=first",
            "logging.wandb_mode=offline",
        ],
    )
    create_source_snapshot(config)
    checkout_identities = freeze_runtime_identities(config)
    first_prompt = prepare_prompt_data(config)
    second_prompt = prepare_prompt_data(config)
    config_record = freeze_resolved_config(config)
    manifest_path = write_manifest(
        config,
        ["python", "train.py"],
        filename="test_manifest.json",
        phase="test",
    )

    assert first_prompt == second_prompt
    assert Path(first_prompt["path"]).parent.name == "prompt_snapshots"
    assert sha256_file(Path(first_prompt["path"])) == first_prompt["sha256"]
    assert Path(config_record["path"]).parent.name == config_record["semantic_sha256"]
    assert validate_resolved_config_snapshot(config)["sha256"] == config_record["sha256"]
    reloaded = load_config(config_record["path"])
    assert reloaded["resolved_config_path"] == config_record["path"]
    assert reloaded["data"]["prompt_jsonl"] == first_prompt["path"]
    assert reloaded["runtime"]["checkout_identities"] == checkout_identities
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["phase"] == "test"
    assert manifest["artifacts"]["resolved_config_sha256"] == config_record["sha256"]
    assert manifest["artifacts"]["prompt_snapshot_sha256"] == first_prompt["sha256"]


def test_prompt_snapshot_detects_queue_time_mutation(tmp_path):
    source = tmp_path / "math.jsonl"
    source.write_text('{"problem":"one","solution":"1"}\n', encoding="utf-8")
    config = load_config(
        CONFIG,
        [
            f"run.root={tmp_path / 'run'}",
            f"data.train_jsonl={source}",
            "data.sample_mode=first",
        ],
    )
    prepare_prompt_data(config)
    prompt_snapshot = Path(config["data"]["prompt_jsonl"])
    prompt_snapshot.write_text(
        prompt_snapshot.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="Prompt snapshot changed"):
        validate_prompt_data_snapshot(config)


def test_frozen_config_does_not_depend_on_original_training_jsonl(tmp_path):
    source = tmp_path / "math.jsonl"
    source.write_text(
        '{"problem":"one","solution":"1"}\n{"problem":"two","solution":"2"}\n',
        encoding="utf-8",
    )
    config = load_config(
        CONFIG,
        [
            f"run.root={tmp_path / 'run'}",
            f"data.train_jsonl={source}",
            "data.limit=2",
            "data.sample_mode=first",
        ],
    )
    create_source_snapshot(config)
    prompt_record = prepare_prompt_data(config)
    config_record = freeze_resolved_config(config)
    source.unlink()

    reloaded = load_config(config_record["path"])

    assert reloaded["data"]["rows"] == 2
    assert reloaded["data"]["prompt_jsonl"] == prompt_record["path"]
    assert validate_prompt_data_snapshot(reloaded) == prompt_record


def test_resolved_config_snapshot_detects_queue_time_mutation(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path / 'run'}"])
    create_source_snapshot(config)
    record = freeze_resolved_config(config)
    path = Path(record["path"])
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Resolved config snapshot changed"):
        validate_resolved_config_snapshot(config)


@pytest.mark.parametrize(
    ("requeue", "scheduler_flag"),
    [(True, "--requeue"), (False, "--no-requeue")],
)
def test_submit_passes_frozen_config_sha_to_slurm_entry(
    monkeypatch, tmp_path, requeue, scheduler_flag
):
    config = load_config(
        CONFIG,
        [
            f"run.root={tmp_path / 'run'}",
            f"runtime.requeue={str(requeue).lower()}",
        ],
    )
    create_source_snapshot(config)
    record = freeze_resolved_config(config)
    captured = {}

    def fake_run(argv, **_kwargs):
        captured["argv"] = argv
        return SimpleNamespace(stdout="2109999\n")

    monkeypatch.setattr("ifm_miles.miles_runtime.launcher.prepare_submission", lambda _config: None)
    monkeypatch.setattr(
        "ifm_miles.miles_runtime.launcher.build_train_argv",
        lambda _config: ["python", "train.py"],
    )
    monkeypatch.setattr(
        "ifm_miles.miles_runtime.launcher.write_manifest",
        lambda _config, argv, **kwargs: captured.update(
            {"manifest_argv": argv, "manifest_kwargs": kwargs}
        ),
    )
    monkeypatch.setattr("ifm_miles.miles_runtime.launcher.subprocess.run", fake_run)

    assert submit(config) == "2109999"
    entry_index = next(
        index
        for index, value in enumerate(captured["argv"])
        if str(value).endswith("scripts/miles_runtime/slurm_entry.sh")
    )
    assert captured["argv"][entry_index + 1] == record["path"]
    assert captured["argv"][entry_index + 2] == record["sha256"]
    assert captured["argv"][entry_index + 3] == config["runtime"]["source_snapshot"]
    assert scheduler_flag in captured["argv"]
    other_flag = "--no-requeue" if scheduler_flag == "--requeue" else "--requeue"
    assert other_flag not in captured["argv"]
    assert captured["manifest_argv"] == ["python", "train.py"]
    assert captured["manifest_kwargs"] == {
        "filename": "submission_manifest.json",
        "phase": "submission",
    }


def test_slurm_entry_rejects_a_changed_config_before_runtime_start(tmp_path):
    config_path = tmp_path / "resolved_config.yaml"
    config_path.write_text("version: 1\n", encoding="utf-8")
    entry = PROJECT_ROOT / "scripts/miles_runtime/slurm_entry.sh"

    result = subprocess.run(
        [
            "bash",
            str(entry),
            str(config_path),
            "0" * 64,
            str(PROJECT_ROOT),
            str(PROJECT_ROOT),
            "/does/not/exist/runtime-python",
            "/does/not/exist/host-python",
            "host",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "resolved config SHA-256 mismatch" in result.stderr


def test_slurm_entry_accepts_explicit_source_root_contract(tmp_path):
    config_path = tmp_path / "resolved_config.yaml"
    config_path.write_text("version: 1\n", encoding="utf-8")
    entry = PROJECT_ROOT / "scripts/miles_runtime/slurm_entry.sh"

    result = subprocess.run(
        [
            "bash",
            str(entry),
            str(config_path),
            sha256_file(config_path),
            str(tmp_path),
            str(PROJECT_ROOT),
            "/bin/true",
            "/bin/true",
            "host",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_slurm_entry_bootstrap_does_not_preload_a_runtime_checkout():
    entry = PROJECT_ROOT / "scripts/miles_runtime/slurm_entry.sh"
    contents = entry.read_text(encoding="utf-8")

    assert 'export PYTHONPATH="$SOURCE_ROOT:$PROJECT_ROOT"' in contents
    assert "$PROJECT_ROOT/third_party/miles_runtime" not in contents


def test_container_submission_uses_one_pinned_task_per_node(monkeypatch, tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path / 'run'}"])
    monkeypatch.setenv("SLURM_JOB_ID", "2107001")
    monkeypatch.setattr("ifm_miles.miles_runtime.launcher._port_is_available", lambda _port: True)
    monkeypatch.setattr(
        "ifm_miles.miles_runtime.launcher._slurm_hosts",
        lambda _count: [f"node-{index}" for index in range(4)],
    )
    captured = {}

    def fake_run(argv, **kwargs):
        captured["lock_owner"] = _assert_parent_run_lock(config)
        captured["argv"] = argv
        captured["env"] = kwargs["env"]
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("ifm_miles.miles_runtime.launcher.subprocess.run", fake_run)

    assert launch_slurm_container_cluster(config, prepared=True) == 0
    argv = captured["argv"]
    assert argv[:3] == ["srun", "--nodes", "4"]
    assert argv[argv.index("--ntasks") + 1] == "4"
    assert argv[argv.index("--ntasks-per-node") + 1] == "1"
    assert "--kill-on-bad-exit=1" in argv
    assert any(value.startswith("--container-image=") for value in argv)
    assert "ifm_miles.miles_runtime.slurm_node" in argv
    assert captured["lock_owner"]["slurm_job_id"] == "2107001"
    assert captured["lock_owner"]["run_name"] == config["run"]["name"]
    assert captured["env"]["IFM_RAY_PORT"] == "27001"
    assert "IFM_RAY_CLIENT_SERVER_PORT" not in captured["env"]
    assert captured["env"]["IFM_RAY_DASHBOARD_PORT"] == "47001"


def test_container_submission_targets_the_held_allocation(monkeypatch, tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path / 'run'}"])
    monkeypatch.setenv("SLURM_JOB_ID", "2107001")
    monkeypatch.setenv("IFM_HELD_ALLOCATION_JOB_ID", "2107001")
    monkeypatch.setattr("ifm_miles.miles_runtime.launcher._port_is_available", lambda _port: True)
    monkeypatch.setattr(
        "ifm_miles.miles_runtime.launcher._slurm_hosts",
        lambda _count: [f"node-{index}" for index in range(4)],
    )
    captured = {}

    def fake_run(argv, **_kwargs):
        captured["argv"] = argv
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("ifm_miles.miles_runtime.launcher.subprocess.run", fake_run)

    assert launch_slurm_container_cluster(config, prepared=True) == 0
    assert captured["argv"][:4] == ["srun", "--jobid=2107001", "--nodes", "4"]


def test_container_submission_rejects_a_different_held_job(monkeypatch, tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path / 'run'}"])
    monkeypatch.setenv("SLURM_JOB_ID", "2107001")
    monkeypatch.setenv("IFM_HELD_ALLOCATION_JOB_ID", "2107002")

    with pytest.raises(RuntimeError, match="does not match"):
        launch_slurm_container_cluster(config, prepared=True)


def test_ppo_retention_watches_actor_and_critic_checkpoint_trees(monkeypatch, tmp_path):
    config = load_config(
        CONFIG,
        [f"run.root={tmp_path}", "training.algorithm=ppo"],
    )
    commands = []

    class _Process:
        pass

    def fake_popen(argv, **_kwargs):
        commands.append(argv)
        return _Process()

    monkeypatch.setattr("ifm_miles.miles_runtime.launcher.subprocess.Popen", fake_popen)

    processes = _start_retentions(config, {})

    assert len(processes) == 2
    watched = [command[command.index("--checkpoint-dir") + 1] for command in commands]
    assert watched == [
        config["checkpoint"]["directory"],
        config["training"]["critic"]["save"],
    ]


def test_ray_ports_are_job_scoped_and_overridable(monkeypatch, tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path}"])
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setattr("ifm_miles.miles_runtime.launcher._port_is_available", lambda _port: True)
    assert _ray_ports(config) == (22345, None, 42345)

    config["runtime"]["ray_port"] = 25000
    config["runtime"]["ray_client_server_port"] = 25001
    config["runtime"]["ray_dashboard_port"] = 25002
    assert _ray_ports(config) == (25000, 25001, 25002)


def test_auto_ray_ports_skip_occupied_candidates(monkeypatch, tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path}"])
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setattr(
        "ifm_miles.miles_runtime.launcher._port_is_available",
        lambda port: port not in {22345, 42345},
    )

    assert _ray_ports(config) == (22346, None, 42346)


def test_ray_ports_reject_default_worker_range_even_after_config_mutation(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path}"])
    config["runtime"]["ray_port"] = 18_748

    with pytest.raises(RuntimeError, match="worker-port range"):
        _ray_ports(config)


@pytest.mark.parametrize("key", ["ray_port", "ray_client_server_port", "ray_dashboard_port"])
def test_config_rejects_fixed_ray_component_port_in_worker_range(tmp_path, key):
    with pytest.raises(ConfigError, match="worker-port range"):
        load_config(CONFIG, [f"run.root={tmp_path}", f"runtime.{key}=18748"])


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("ray_port", "ray_client_server_port"),
        ("ray_port", "ray_dashboard_port"),
        ("ray_client_server_port", "ray_dashboard_port"),
    ],
)
def test_config_rejects_duplicate_fixed_ray_component_ports(tmp_path, left, right):
    with pytest.raises(ConfigError, match="must differ"):
        load_config(
            CONFIG,
            [f"run.root={tmp_path}", f"runtime.{left}=25000", f"runtime.{right}=25000"],
        )


def test_ray_ports_reject_duplicates_after_config_mutation(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path}"])
    config["runtime"]["ray_port"] = 25000
    config["runtime"]["ray_client_server_port"] = 25000

    with pytest.raises(RuntimeError, match="must differ"):
        _ray_ports(config)


def test_resource_plan_separates_microbatched_activations_from_resident_data(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path}"])
    plan = build_resource_plan(config)

    assert plan["model"]["parameter_count"] > 1_000_000_000
    assert plan["model"]["dtype"] == "bf16"
    assert plan["model"]["weight_bytes"] == plan["model"]["parameter_count"] * 2
    assert plan["model"]["validated_megatron_architecture"]["--hidden-size"] == 2048
    assert plan["batching"]["optimizer_steps_per_rollout"] == 4
    assert plan["batching"]["synthetic_aux_rows_upper_per_rollout"] == 0
    assert plan["batching"]["global_batch_changes_activation_peak"] is False
    assert plan["batching"]["global_batch_changes_resident_data_memory"] is True
    assert plan["memory"]["resident_training_data_upper_gib_per_actor_rank"] > 0
    assert plan["memory"]["estimated_actor_peak_gib"] < plan["memory"]["safe_gpu_budget_gib"]
    assert plan["memory"]["estimated_rollout_peak_gib"] < plan["memory"]["safe_gpu_budget_gib"]


def test_resource_plan_accounts_for_larger_rollout_batches(tmp_path):
    baseline = load_config(CONFIG, [f"run.root={tmp_path / 'baseline'}"])
    larger = load_config(
        CONFIG,
        [
            f"run.root={tmp_path / 'larger'}",
            "rollout.batch_size=128",
            "training.global_batch_size=512",
        ],
    )

    baseline_plan = build_resource_plan(baseline)
    larger_plan = build_resource_plan(larger)

    assert larger_plan["memory"][
        "resident_training_data_upper_gib_per_actor_rank"
    ] == pytest.approx(
        2 * baseline_plan["memory"]["resident_training_data_upper_gib_per_actor_rank"]
    )
    assert (
        larger_plan["memory"]["estimated_actor_peak_gib"]
        > baseline_plan["memory"]["estimated_actor_peak_gib"]
    )


def test_resource_plan_rejects_batch_residency_that_would_oom(tmp_path):
    config = load_config(
        CONFIG,
        [
            f"run.root={tmp_path}",
            "rollout.batch_size=1000000",
            "training.global_batch_size=4000000",
        ],
    )

    with pytest.raises(ConfigError, match="OOM guard rejected"):
        build_resource_plan(config)


def test_non_adam_optimizer_memory_is_not_assumed_dp_sharded(tmp_path):
    adam = load_config(CONFIG, [f"run.root={tmp_path / 'adam'}"])
    sgd = load_config(
        CONFIG,
        [f"run.root={tmp_path / 'sgd'}", "training.optimizer=sgd"],
    )

    adam_plan = build_resource_plan(adam)
    sgd_plan = build_resource_plan(sgd)

    assert adam_plan["batching"]["optimizer_state_is_distributed"] is True
    assert sgd_plan["batching"]["optimizer_state_is_distributed"] is False
    assert (
        sgd_plan["memory"]["estimated_actor_peak_gib"]
        > adam_plan["memory"]["estimated_actor_peak_gib"]
    )


def test_udrl_resource_plan_accounts_for_synthetic_training_rows(tmp_path):
    profile = PROJECT_ROOT / "configs/miles_runtime/qwen3_1p7b_grpo_udrl_sync_1node_smoke.yaml"
    config = load_config(profile, [f"run.root={tmp_path}"])
    plan = build_resource_plan(config)

    generated = plan["batching"]["generated_samples_per_rollout"]
    assert plan["batching"]["synthetic_aux_rows_upper_per_rollout"] == generated
    assert plan["batching"]["training_rows_upper_per_rollout"] == 2 * generated
    assert plan["batching"]["worst_case_dynamic_microbatches_per_rollout"] == 2


def test_resource_plan_rejects_unsafe_rollout_kv_budget(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path}"])
    config["rollout"]["max_total_tokens"] = 10_000_000

    with pytest.raises(ConfigError, match="rollout estimate"):
        build_resource_plan(config)


def test_resource_plan_rejects_context_beyond_model_limit(tmp_path):
    config = load_config(
        CONFIG,
        [
            f"run.root={tmp_path}",
            "training.max_seq_length=65536",
            "training.max_tokens_per_gpu=65536",
        ],
    )

    with pytest.raises(ConfigError, match="max_position_embeddings"):
        build_resource_plan(config)


def test_cuda_graph_capture_must_cover_admitted_decode_requests(tmp_path):
    with pytest.raises(ConfigError, match="must cover"):
        load_config(
            CONFIG,
            [
                f"run.root={tmp_path}",
                "rollout.max_running_requests=32",
                "rollout.cuda_graph_max_batch_size=16",
            ],
        )


def test_rollout_admission_limits_are_positive_and_normalized(tmp_path):
    config = load_config(
        CONFIG,
        [
            f"run.root={tmp_path}",
            "rollout.server_concurrency='8'",
            "rollout.max_total_tokens='32768'",
            "rollout.max_running_requests='16'",
            "rollout.cuda_graph_max_batch_size='16'",
        ],
    )

    for key in (
        "server_concurrency",
        "max_total_tokens",
        "max_running_requests",
        "cuda_graph_max_batch_size",
    ):
        assert isinstance(config["rollout"][key], int)


@pytest.mark.parametrize(
    "override",
    [
        "rollout.server_concurrency=0",
        "rollout.max_total_tokens=0",
        "rollout.max_running_requests=0",
    ],
)
def test_rollout_admission_limits_reject_nonpositive_values(tmp_path, override):
    with pytest.raises(ConfigError, match="must be positive"):
        load_config(CONFIG, [f"run.root={tmp_path}", override])


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (["runtime.exclusive='yes'"], "runtime.exclusive"),
        (["runtime.requeue='yes'"], "runtime.requeue"),
        (["topology.strict_role_separation='false'"], "strict_role_separation"),
        (["rollout.shuffle=1"], "rollout.shuffle"),
        (["rollout.cuda_graph='false'"], "rollout.cuda_graph"),
        (["logging.wandb='yes'"], "logging.wandb"),
        (["runtime.nodes=1.5"], "runtime.nodes"),
        (["runtime.ray_port=18000.5"], "runtime.ray_port"),
        (["data.limit=2.5"], "data.limit"),
        (["training.global_batch_size=4.5"], "global_batch_size"),
        (["rollout.top_k=1.5"], "rollout.top_k"),
        (["training.critic.critic_only_steps=-1"], "critic_only_steps"),
        (["training.critic.lr_warmup_iterations=-1"], "lr_warmup_iterations"),
        (["training.learning_rate=.nan"], "learning_rate"),
        (["training.gradient_clip=-0.1"], "gradient_clip"),
        (["training.optimizer=unsupported"], "training.optimizer"),
        (["training.lr_decay_style=unsupported"], "lr_decay_style"),
        (["training.attention_backend=unsupported"], "attention_backend"),
        (["training.critic.learning_rate=-1e-6"], "critic.learning_rate"),
        (["training.critic.value_clip=0"], "critic.value_clip"),
        (["training.algorithm=ppo", "model.megatron_to_hf_mode=bridge"], "incompatible"),
        (["rollout.temperature=-0.1"], "rollout.temperature"),
        (["rollout.temperature=.inf"], "rollout.temperature"),
        (["rollout.top_p=0"], "rollout.top_p"),
        (["rollout.top_p=1.1"], "rollout.top_p"),
        (["rollout.top_k=0"], "rollout.top_k"),
        (["rollout.top_k=-2"], "rollout.top_k"),
        (["rollout.mem_fraction_static=.nan"], "mem_fraction_static"),
        (["rollout.submission_granularity=trajectory"], "submission_granularity"),
        (["rollout.max_weight_staleness=-1"], "max_weight_staleness"),
        (["rollout.buffer_capacity_factor=0"], "buffer_capacity_factor"),
        (["rollout.max_response_length=4096"], "at least one prompt token"),
        (
            ["runtime.mode=fully_async", "rollout.async_max_concurrent_samples=8"],
            "at least samples_per_prompt",
        ),
        (["objective.kl.coefficient=.nan"], "objective.kl.coefficient"),
        (["objective.udrl.source_kl_anchor=1"], "source_kl_anchor"),
        (["objective.udrl.nll_coefficient=.inf"], "nll_coefficient"),
        (["objective.udrl.lambda_schedule.start=.nan"], "lambda_schedule.start"),
        (["objective.udrl.lambda_schedule.hold_epochs=-1"], "hold_epochs"),
        (["objective.udrl.lambda_schedule.anneal_epochs=0"], "anneal_epochs"),
        (["verification.workers=0"], "verification.workers"),
        (["verification.tasks_per_child=2.5"], "tasks_per_child"),
        (["verification.timeout_seconds=.inf"], "verification.timeout_seconds"),
        (["checkpoint.retain_resumable=1"], "latest two checkpoints"),
        (["checkpoint.start_rollout_id=1.5"], "start_rollout_id"),
        (["checkpoint.resume=1"], "checkpoint.resume"),
        (["checkpoint.retention_poll_seconds=0"], "retention_poll_seconds"),
        (["logging.gpu_telemetry_interval_seconds=0"], "gpu_telemetry_interval_seconds"),
        (["logging.wandb_project=''"], "wandb_project"),
        (["data.metadata_key=problem"], "must differ"),
        (["runtime.minimum_gpu_memory_gib=141"], "minimum_gpu_memory_gib"),
        (["topology.expert_tensor_parallel=3"], "expert TP"),
    ],
)
def test_invalid_runtime_values_fail_before_submission(tmp_path, overrides, message):
    with pytest.raises(ConfigError, match=message):
        load_config(CONFIG, [f"run.root={tmp_path}", *overrides])


def test_numeric_values_are_normalized_without_forcing_symmetric_clipping(tmp_path):
    config = load_config(
        CONFIG,
        [
            f"run.root={tmp_path}",
            "runtime.cpus_per_node='64'",
            "rollout.temperature='0.8'",
            "rollout.top_p='0.95'",
            "training.gradient_clip=0",
            "training.policy_clip_low=0.3",
            "training.policy_clip_high=0.1",
            "verification.timeout_seconds='15'",
        ],
    )

    assert config["runtime"]["cpus_per_node"] == 64
    assert config["rollout"]["temperature"] == pytest.approx(0.8)
    assert config["rollout"]["top_p"] == pytest.approx(0.95)
    assert config["training"]["gradient_clip"] == 0.0
    assert config["training"]["policy_clip_low"] == pytest.approx(0.3)
    assert config["training"]["policy_clip_high"] == pytest.approx(0.1)
    assert config["verification"]["timeout_seconds"] == pytest.approx(15.0)


def test_resource_plan_requires_exact_safetensor_parameter_metadata(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"hidden_size": 8, "num_attention_heads": 1, "num_hidden_layers": 1}',
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="No safetensor weights"):
        _model_metadata(str(tmp_path), "bf16")


def test_model_metadata_accepts_gemma2_explicit_head_geometry(tmp_path):
    _write_tiny_hf_checkpoint(
        tmp_path,
        {
            "model_type": "gemma2",
            "hidden_size": 2304,
            "intermediate_size": 9216,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "num_hidden_layers": 26,
            "max_position_embeddings": 8192,
            "rope_theta": 10000.0,
            "vocab_size": 256000,
            "rms_norm_eps": 1e-6,
        },
    )

    metadata = _model_metadata(
        str(tmp_path),
        "bf16",
        str(PROJECT_ROOT / "configs/model_args/gemma2_2b.sh"),
    )

    assert metadata["model_type"] == "gemma2"
    assert metadata["parameter_count"] == 6
    assert metadata["head_dim"] == 256
    assert metadata["kv_heads"] == 4
    assert metadata["kv_bytes_per_token"] == 26 * 4 * 256 * 2 * 2


def test_model_metadata_rejects_missing_decoder_geometry_as_config_error(tmp_path):
    _write_tiny_hf_checkpoint(
        tmp_path,
        {"hidden_size": 8, "num_attention_heads": 2},
    )

    with pytest.raises(ConfigError, match="num_hidden_layers.*missing"):
        _model_metadata(str(tmp_path), "bf16")


def test_model_metadata_rejects_impossible_derived_head_geometry(tmp_path):
    _write_tiny_hf_checkpoint(
        tmp_path,
        {
            "hidden_size": 10,
            "num_attention_heads": 3,
            "num_hidden_layers": 1,
        },
    )

    with pytest.raises(ConfigError, match="hidden_size must be divisible"):
        _model_metadata(str(tmp_path), "bf16")


def test_model_metadata_rejects_invalid_grouped_query_geometry(tmp_path):
    _write_tiny_hf_checkpoint(
        tmp_path,
        {
            "hidden_size": 16,
            "num_attention_heads": 4,
            "num_key_value_heads": 3,
            "num_hidden_layers": 1,
        },
    )

    with pytest.raises(ConfigError, match="num_key_value_heads must divide"):
        _model_metadata(str(tmp_path), "bf16")


def test_model_args_explicit_kv_channels_match_derived_hf_head_dim(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    _write_tiny_hf_checkpoint(
        checkpoint,
        {
            "hidden_size": 12,
            "num_attention_heads": 3,
            "num_hidden_layers": 1,
        },
    )
    model_args = tmp_path / "model_args.sh"
    model_args.write_text(
        "MODEL_ARGS=(--num-layers 1 --hidden-size 12 --num-attention-heads 3 --kv-channels 5)\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="derived HF head_dim=4"):
        _model_metadata(str(checkpoint), "bf16", str(model_args))


@pytest.mark.parametrize("contents", ["{", "[]"])
def test_model_metadata_rejects_invalid_config_document(tmp_path, contents):
    (tmp_path / "config.json").write_text(contents, encoding="utf-8")

    with pytest.raises(ConfigError, match="Model config"):
        _model_metadata(str(tmp_path), "bf16")


def test_hf_safetensor_index_excludes_unrelated_adapter_files(tmp_path):
    shard = tmp_path / "model-00001-of-00001.safetensors"
    adapter = tmp_path / "adapter_model.safetensors"
    shard.write_bytes(b"model")
    adapter.write_bytes(b"adapter")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.weight": shard.name}}),
        encoding="utf-8",
    )

    assert _checkpoint_weight_files(tmp_path) == [shard]


def test_unindexed_multiple_safetensors_are_rejected_as_ambiguous(tmp_path):
    (tmp_path / "weights-1.safetensors").write_bytes(b"one")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"two")

    with pytest.raises(ConfigError, match="membership is ambiguous"):
        _checkpoint_weight_files(tmp_path)


def test_resource_plan_rejects_model_args_from_a_different_architecture(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path / 'run'}"])
    original = Path(config["model"]["model_args_file"]).read_text(encoding="utf-8")
    mismatched = tmp_path / "wrong_model_args.sh"
    mismatched.write_text(
        original.replace("--hidden-size 2048", "--hidden-size 1024"),
        encoding="utf-8",
    )
    config["model"]["model_args_file"] = str(mismatched)

    with pytest.raises(ConfigError, match="do not match"):
        build_resource_plan(config)


def test_resource_plan_reports_nonnumeric_model_arguments_cleanly(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path / 'run'}"])
    original = Path(config["model"]["model_args_file"]).read_text(encoding="utf-8")
    malformed = tmp_path / "malformed_model_args.sh"
    malformed.write_text(
        original.replace("--hidden-size 2048", "--hidden-size invalid"),
        encoding="utf-8",
    )
    config["model"]["model_args_file"] = str(malformed)

    with pytest.raises(ConfigError, match="not a valid int"):
        build_resource_plan(config)


def test_resource_plan_accepts_equals_form_model_arguments(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path / 'run'}"])
    original = Path(config["model"]["model_args_file"]).read_text(encoding="utf-8")
    equals_form = tmp_path / "equals_model_args.sh"
    equals_form.write_text(
        original.replace("--hidden-size 2048", "--hidden-size=2048"),
        encoding="utf-8",
    )
    config["model"]["model_args_file"] = str(equals_form)

    assert build_resource_plan(config)["model"]["hidden_size"] == 2048


def test_resource_plan_rejects_a_mismatched_vocabulary(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path / 'run'}"])
    original = Path(config["model"]["model_args_file"]).read_text(encoding="utf-8")
    mismatched = tmp_path / "wrong_vocab_model_args.sh"
    mismatched.write_text(
        original.replace("--vocab-size 151936", "--vocab-size 151935"),
        encoding="utf-8",
    )
    config["model"]["model_args_file"] = str(mismatched)

    with pytest.raises(ConfigError, match="vocab_size"):
        build_resource_plan(config)


def test_resource_plan_rejects_missing_required_model_architecture_flag(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path / 'run'}"])
    original = Path(config["model"]["model_args_file"]).read_text(encoding="utf-8")
    incomplete = tmp_path / "incomplete_model_args.sh"
    incomplete.write_text(
        original.replace("  --hidden-size 2048\n", ""),
        encoding="utf-8",
    )
    config["model"]["model_args_file"] = str(incomplete)

    with pytest.raises(ConfigError, match="--hidden-size is missing"):
        build_resource_plan(config)


def test_node_agent_starts_job_scoped_blocking_ray_process(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path}"])
    argv = _ray_argv(
        config,
        rank=0,
        head_ip="10.0.0.1",
        port=22000,
        client_server_port=32000,
        dashboard_port=42000,
        temp_dir=tmp_path / "ray",
    )

    assert argv[:4] == ["/usr/bin/python3", "-m", "ray.scripts.scripts", "start"]
    assert "--head" in argv
    assert argv[argv.index("--ray-client-server-port") + 1] == "32000"
    assert "--block" in argv
    assert "stop" not in argv


def test_node_agent_omits_unused_ray_client_server(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path}"])
    argv = _ray_argv(
        config,
        rank=0,
        head_ip="10.0.0.1",
        port=22000,
        client_server_port=None,
        dashboard_port=42000,
        temp_dir=tmp_path / "ray",
    )

    assert "--ray-client-server-port" not in argv


def test_host_ray_cleanup_terminates_only_owned_processes(monkeypatch):
    class Process:
        def __init__(self, pid):
            self.pid = pid
            self.terminated = False

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout):
            assert timeout > 0
            return 0

        def kill(self):
            raise AssertionError("graceful fake processes should not need SIGKILL")

    class Handle:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    cluster = RayCluster.__new__(RayCluster)
    cluster.telemetry_process = Process(100)
    cluster.worker_processes = [Process(101)]
    cluster.worker_logs = [Handle()]
    cluster.head_process = Process(102)
    cluster.head_log = Handle()
    signals = []
    monkeypatch.setattr(
        "ifm_miles.miles_runtime.launcher.os.killpg", lambda pid, sig: signals.append((pid, sig))
    )
    monkeypatch.setattr(
        "ifm_miles.miles_runtime.launcher.subprocess.run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("cleanup must not invoke global ray stop")
        ),
    )

    cluster.stop()

    assert cluster.telemetry_process.terminated is True
    assert cluster.worker_processes[0].terminated is True
    assert signals == [(102, signal.SIGTERM)]
    assert cluster.worker_logs[0].closed is True
    assert cluster.head_log.closed is True


def test_host_worker_gpu_preflight_uses_frozen_config(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path}"])

    assert _gpu_preflight_argv(config) == [
        "/usr/bin/python3",
        "-m",
        "ifm_miles.miles_runtime.cli",
        "validate-gpu",
        config["resolved_config_path"],
    ]


def test_host_worker_aborts_before_ray_when_gpu_preflight_fails(tmp_path):
    config = load_config(CONFIG, [f"run.root={tmp_path}"])
    script = _host_worker_script(
        config,
        {"PYTHONPATH": "/runtime"},
        worker_tmp="/tmp/ray worker",
        telemetry_dir=tmp_path / "telemetry",
        ray_address="10.0.0.1:20000",
    )

    assert script.startswith("set -euo pipefail;")
    assert script.index("validate-gpu") < script.index("gpu_telemetry")
    assert script.index("validate-gpu") < script.index("ray.scripts.scripts start")


def test_custom_rollout_logger_imports_against_pinned_miles():
    from ifm_miles.miles_runtime.rollout_logging import log_rollout_data

    assert callable(log_rollout_data)
