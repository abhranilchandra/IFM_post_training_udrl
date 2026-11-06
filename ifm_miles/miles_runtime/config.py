from __future__ import annotations

import copy
import math
import os
from pathlib import Path
from typing import Any

import yaml

from ifm_miles.paths import DATA_ROOT as PORTABLE_DATA_ROOT
from ifm_miles.paths import RUNTIME_PYTHON as PORTABLE_RUNTIME_PYTHON
from ifm_miles.paths import STORAGE_ROOT as PORTABLE_STORAGE_ROOT


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# The pinned Ray runtime reserves this range for workers unless explicitly configured.
RAY_DEFAULT_WORKER_PORT_MIN = 10_002
RAY_DEFAULT_WORKER_PORT_MAX = 19_999

SBATCH_OWNED_FLAGS = {
    "-a",
    "-A",
    "-c",
    "-G",
    "-J",
    "-N",
    "-n",
    "-o",
    "-p",
    "-q",
    "-t",
    "--account",
    "--array",
    "--container-entrypoint",
    "--container-env",
    "--container-image",
    "--container-mount-home",
    "--container-mounts",
    "--container-name",
    "--container-readonly",
    "--container-remap-root",
    "--container-save",
    "--container-workdir",
    "--container-writable",
    "--cpus-per-gpu",
    "--cpus-per-task",
    "--exclusive",
    "--gres",
    "--gpus",
    "--gpus-per-node",
    "--gpus-per-socket",
    "--gpus-per-task",
    "--job-name",
    "--mem",
    "--mem-per-cpu",
    "--mem-per-gpu",
    "--nodes",
    "--ntasks",
    "--ntasks-per-core",
    "--ntasks-per-gpu",
    "--ntasks-per-node",
    "--ntasks-per-socket",
    "--no-container-entrypoint",
    "--no-container-mount-home",
    "--no-container-remap-root",
    "--output",
    "--overcommit",
    "--oversubscribe",
    "--parsable",
    "--partition",
    "--qos",
    "--requeue",
    "--no-requeue",
    "--time",
}

SRUN_OWNED_FLAGS = {
    "-c",
    "-G",
    "-N",
    "-n",
    "--container-entrypoint",
    "--container-env",
    "--container-image",
    "--container-mount-home",
    "--container-mounts",
    "--container-name",
    "--container-readonly",
    "--container-remap-root",
    "--container-save",
    "--container-workdir",
    "--container-writable",
    "--cpus-per-gpu",
    "--cpus-per-task",
    "--exclusive",
    "--gres",
    "--gpus",
    "--gpus-per-node",
    "--gpus-per-socket",
    "--gpus-per-task",
    "--kill-on-bad-exit",
    "--label",
    "--mem",
    "--mem-per-cpu",
    "--mem-per-gpu",
    "--no-container-entrypoint",
    "--no-container-mount-home",
    "--no-container-remap-root",
    "--nodes",
    "--ntasks",
    "--ntasks-per-core",
    "--ntasks-per-gpu",
    "--ntasks-per-node",
    "--ntasks-per-socket",
    "--overcommit",
    "--overlap",
    "--oversubscribe",
    "--unbuffered",
    "--wait",
}


class ConfigError(ValueError):
    pass


DEFAULTS: dict[str, Any] = {
    "version": 1,
    "source_config_path": None,
    "resolved_config_path": None,
    "run": {
        "name": None,
        "root": None,
        "seed": 42,
    },
    "runtime": {
        "execution": "host",
        "mode": "sync",
        "nodes": 1,
        "gpus_per_node": 8,
        "cpus_per_node": 64,
        "host_python": PORTABLE_RUNTIME_PYTHON,
        "python": PORTABLE_RUNTIME_PYTHON,
        "miles_root": str(PROJECT_ROOT / "third_party/miles_runtime_udrl_kl"),
        "sglang_root": str(PROJECT_ROOT / "third_party/sglang_runtime"),
        "megatron_root": str(PROJECT_ROOT / "third_party/Megatron_runtime"),
        "python_overlay": str(PROJECT_ROOT / "third_party/python_overlay"),
        "container_image": None,
        "container_image_digest": None,
        "container_image_sha256": None,
        "container_mounts": [
            f"{p}:{p}"
            for p in dict.fromkeys((PROJECT_ROOT, PORTABLE_STORAGE_ROOT, PORTABLE_DATA_ROOT))
        ],
        "container_workdir": str(PROJECT_ROOT),
        "container_readonly": True,
        "container_mount_home": False,
        "container_entrypoint": False,
        "container_env": [],
        "source_snapshot": None,
        "source_snapshot_sha256": None,
        "checkout_identities": None,
        "model_artifact_identities": None,
        "partition": None,
        "qos": None,
        "account": None,
        "exclusive": True,
        "requeue": True,
        "memory": None,
        "time_limit": "12:00:00",
        "ray_port": "auto",
        # Miles uses Ray's Jobs HTTP API, not the optional Ray Client server.
        # Keep that extra listener disabled unless a caller explicitly requests it.
        "ray_client_server_port": None,
        "ray_dashboard_port": "auto",
        "ray_start_timeout_seconds": 900,
        "ray_shutdown_timeout_seconds": 60,
        "require_cuda": True,
        "minimum_compute_capability": 9.0,
        "minimum_gpu_memory_gib": 100.0,
        "minimum_free_gpu_memory_gib": 100.0,
        "gpu_memory_gib": 140.0,
        "gpu_memory_safety_fraction": 0.85,
        "allow_idle_gpus": False,
        # Miles' native rollout-data replay starts only the actor role. The
        # rollout topology is retained solely because Miles still parses it.
        "train_only_replay": False,
        "sbatch_extra": [],
        "srun_extra": [],
    },
    "topology": {
        "actor_nodes": "auto",
        "actor_gpus_per_node": "auto",
        "rollout_nodes": "auto",
        "rollout_gpus_per_node": "auto",
        "rollout_gpus": "auto",
        "rollout_gpus_per_engine": 1,
        "eval_gpus": 0,
        "strict_role_separation": True,
        "tensor_parallel": 1,
        "pipeline_parallel": 1,
        "context_parallel": 1,
        "expert_parallel": 1,
        "expert_tensor_parallel": 1,
        "weight_transfer": "broadcast",
        "actor_gpus": None,
        "total_gpus": None,
        "rollout_engines": None,
        "data_parallel": None,
        "separation": None,
    },
    "model": {
        "hf_checkpoint": None,
        "initial_load": None,
        "ref_load": None,
        "model_args_file": None,
        "prompt_mode": "base",
        "megatron_to_hf_mode": "raw",
    },
    "data": {
        "train_jsonl": None,
        "prompt_jsonl": None,
        "limit": None,
        "sample_mode": "random",
        "seed": 42,
        "input_key": "problem",
        "metadata_key": "metadata",
        "rows": None,
    },
    "training": {
        "algorithm": "grpo",
        "global_batch_size": 256,
        "num_steps_per_rollout": 4,
        "num_epochs": 10,
        "num_rollouts": None,
        "max_seq_length": 4096,
        "max_tokens_per_gpu": 4096,
        "log_probs_chunk_size": 512,
        "optimizer": "adam",
        "learning_rate": 1.0e-6,
        "min_learning_rate": 1.0e-7,
        "lr_decay_style": "cosine",
        "lr_warmup_fraction": 0.03,
        "weight_decay": 0.0,
        "adam_beta1": 0.9,
        "adam_beta2": 0.95,
        "gradient_clip": 1.0,
        "offload_train": "auto",
        "policy_clip_low": 0.2,
        "policy_clip_high": 0.2,
        "dual_clip": None,
        "precision": "bf16",
        "transformer_impl": "transformer_engine",
        "attention_backend": None,
        "recompute_granularity": None,
        "recompute_method": "uniform",
        "recompute_num_layers": 1,
        "calculate_per_token_loss": False,
        "balance_data": True,
        "entropy_coefficient": 0.0,
        "observe_training_entropy": False,
        "discount_factor": 1.0,
        "gae_lambda": 1.0,
        "normalize_advantages": "auto",
        "rewards_normalization": True,
        "grpo_std_normalization": True,
        "async_behavior_correction": "tis",
        "tis_clip_low": 0.0,
        "tis_clip_high": 2.0,
        "critic": {
            "load": None,
            "save": None,
            "learning_rate": None,
            "lr_warmup_iterations": 0,
            "value_clip": 0.2,
            "critic_only_steps": 0,
        },
        "rollouts_per_epoch": None,
    },
    "rollout": {
        "batch_size": 64,
        "samples_per_prompt": 16,
        "max_response_length": 2048,
        "dtype": "match_training",
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": -1,
        "shuffle": True,
        "router_policy": "round_robin",
        "server_concurrency": 64,
        "mem_fraction_static": 0.85,
        "max_total_tokens": 262144,
        "max_running_requests": 256,
        "cuda_graph": True,
        "cuda_graph_max_batch_size": "auto",
        "submission_granularity": None,
        "async_max_concurrent_samples": None,
        "max_weight_staleness": 1,
        "buffer_capacity_factor": 2.0,
    },
    "objective": {
        "kind": "grpo",
        "correct_reward": 1.0,
        "wrong_reward": 0.0,
        "fallback_exact": True,
        "fallback_normalized": True,
        "kl": {
            "enabled": True,
            "coefficient": 0.001,
            "type": "k3",
        },
        "udrl": {
            "examples": "wrong_only",
            "source": "online",
            "cache_root": None,
            "cache_wait_seconds": 172800,
            # Preserve the historical online relabeling layout by default. Final
            # comparison runs opt into the same assistant-prefill layout used by
            # the offline UDRL datasets.
            "prompt_layout": "legacy_user_relabel",
            "wrong_tag": "This is an incorrect way to solve it. The solution may have one or more incorrect steps:",
            "correct_tag": "This is a correct way to solve it. The solution has correct steps:",
            "min_target_tokens": 32,
            "drop_truncated": True,
            "drop_verification_errors": True,
            "mask_wrong_terminal_eos": True,
            "source_kl_anchor": True,
            "nll_coefficient": 1.0,
            "lambda_schedule": {
                "mode": "hold_then_linear",
                "start": 0.1,
                "end": 0.0,
                "hold_epochs": 1.0,
                "anneal_epochs": 2.0,
                "hold_rollouts": None,
                "anneal_rollouts": None,
            },
        },
    },
    "verification": {
        "workers": 16,
        "tasks_per_child": 256,
        "timeout_seconds": 20.0,
    },
    "checkpoint": {
        "directory": None,
        "resume": "auto",
        "start_rollout_id": "auto",
        "save_interval": "epoch",
        "retain_resumable": 2,
        "retention_poll_seconds": 30,
    },
    "logging": {
        "wandb": True,
        "wandb_mode": "online",
        "wandb_project": "ifm-miles",
        "wandb_team": None,
        "wandb_key_file": "~/.wandb_api_key",
        "dump_details": True,
        "custom_rollout_jsonl": True,
        "gpu_telemetry_interval_seconds": 10,
        "directory": None,
        "wandb_directory": None,
        "dump_directory": None,
        "rollout_jsonl_directory": None,
    },
    "extra_miles_args": [],
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _reject_unknown_keys(config: dict[str, Any], schema: dict[str, Any], prefix: str = "") -> None:
    for key, value in config.items():
        dotted = f"{prefix}.{key}" if prefix else key
        if key not in schema:
            raise ConfigError(f"Unknown config key: {dotted}")
        if isinstance(value, dict) and isinstance(schema[key], dict):
            _reject_unknown_keys(value, schema[key], dotted)


def _load_with_extends(path: Path, seen: set[Path]) -> dict[str, Any]:
    path = path.expanduser().resolve()
    if path in seen:
        raise ConfigError(f"Cyclic config inheritance involving {path}")
    seen.add(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError as exc:
        raise ConfigError(f"Config does not exist: {path}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Top-level config must be a mapping: {path}")

    parents = raw.pop("extends", [])
    if isinstance(parents, str):
        parents = [parents]
    if not isinstance(parents, list):
        raise ConfigError("extends must be a path or list of paths")

    merged: dict[str, Any] = {}
    for parent in parents:
        parent_path = Path(os.path.expandvars(str(parent))).expanduser()
        if not parent_path.is_absolute():
            parent_path = path.parent / parent_path
        merged = _deep_merge(merged, _load_with_extends(parent_path, seen))
    seen.remove(path)
    return _deep_merge(merged, raw)


def _set_dotted(config: dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    node = config
    for part in parts[:-1]:
        child = node.setdefault(part, {})
        if not isinstance(child, dict):
            raise ConfigError(f"Cannot override {key}: {part} is not a mapping")
        node = child
    node[parts[-1]] = value


def _expand_path(value: Any, *, relative_to: Path | None = None) -> Any:
    if value is None:
        return None
    path = Path(os.path.expandvars(str(value))).expanduser()
    if relative_to is not None and not path.is_absolute():
        path = relative_to / path
    # Preserve venv interpreter symlinks: resolving .venv/bin/python to the
    # base interpreter would bypass the venv's local site-packages.
    return os.path.abspath(path)


def _positive_int(value: Any, name: str) -> int:
    parsed = _integral_int(value, name)
    if parsed <= 0:
        raise ConfigError(f"{name} must be positive, got {parsed}")
    return parsed


def _nonnegative_int(value: Any, name: str) -> int:
    parsed = _integral_int(value, name)
    if parsed < 0:
        raise ConfigError(f"{name} cannot be negative, got {parsed}")
    return parsed


def _integral_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ConfigError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        raise ConfigError(f"{name} must be an integer, got {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must be an integer, got {value!r}") from exc
    if not isinstance(value, (str, bytes)) and parsed != value:
        raise ConfigError(f"{name} must be an integer, got {value!r}")
    return parsed


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{name} must be true or false")
    return value


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ConfigError(f"{name} must be a finite number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(parsed):
        raise ConfigError(f"{name} must be finite, got {parsed}")
    return parsed


def _reject_owned_scheduler_flags(values: list[Any], owned: set[str], name: str) -> None:
    for value in values:
        token = str(value)
        long_name = token.split("=", 1)[0] if token.startswith("--") else None
        short_name = next(
            (
                flag
                for flag in owned
                if flag.startswith("-") and not flag.startswith("--") and token.startswith(flag)
            ),
            None,
        )
        blocked = long_name if long_name in owned else short_name
        if blocked:
            raise ConfigError(
                f"runtime.{name} cannot override config-owned scheduler flag {blocked}"
            )


def _resolve_topology(config: dict[str, Any]) -> None:
    runtime = config["runtime"]
    for name in (
        "container_readonly",
        "container_mount_home",
        "container_entrypoint",
        "exclusive",
        "requeue",
        "require_cuda",
        "allow_idle_gpus",
        "train_only_replay",
    ):
        _require_bool(runtime[name], f"runtime.{name}")
    train_only_replay = runtime["train_only_replay"]
    if train_only_replay and "--load-debug-rollout-data" not in {
        str(value) for value in config["extra_miles_args"]
    }:
        raise ConfigError(
            "runtime.train_only_replay=true requires Miles' --load-debug-rollout-data argument"
        )
    topology = config["topology"]
    nodes = _positive_int(runtime["nodes"], "runtime.nodes")
    gpus_per_node = _positive_int(runtime["gpus_per_node"], "runtime.gpus_per_node")
    runtime["nodes"] = nodes
    runtime["gpus_per_node"] = gpus_per_node
    runtime["cpus_per_node"] = _positive_int(runtime["cpus_per_node"], "runtime.cpus_per_node")
    minimum_cpus_per_node = gpus_per_node + 4
    if runtime["cpus_per_node"] < minimum_cpus_per_node:
        raise ConfigError(
            "runtime.cpus_per_node must be at least runtime.gpus_per_node + 4 "
            f"({minimum_cpus_per_node}) because Miles reserves one Ray CPU per GPU "
            "placement bundle and needs control-plane CPU headroom"
        )

    if topology["actor_nodes"] == "auto":
        topology["actor_nodes"] = 1 if nodes <= 2 else 2
    if topology["actor_gpus_per_node"] == "auto":
        topology["actor_gpus_per_node"] = (
            max(1, gpus_per_node // 2) if nodes == 1 else gpus_per_node
        )

    actor_nodes = _positive_int(topology["actor_nodes"], "topology.actor_nodes")
    actor_gpus_per_node = _positive_int(
        topology["actor_gpus_per_node"], "topology.actor_gpus_per_node"
    )
    if actor_nodes > nodes:
        raise ConfigError("topology.actor_nodes cannot exceed runtime.nodes")
    if actor_gpus_per_node > gpus_per_node:
        raise ConfigError("topology.actor_gpus_per_node cannot exceed runtime.gpus_per_node")

    total_gpus = nodes * gpus_per_node
    actor_gpus = actor_nodes * actor_gpus_per_node
    eval_gpus = _nonnegative_int(topology["eval_gpus"] or 0, "topology.eval_gpus")
    topology["eval_gpus"] = eval_gpus
    if eval_gpus:
        raise ConfigError(
            "topology.eval_gpus is not wired to an in-job evaluation fleet; keep it at zero "
            "and run the existing checkpoint evaluation separately"
        )

    strict = _require_bool(topology["strict_role_separation"], "topology.strict_role_separation")
    if topology["rollout_nodes"] == "auto":
        topology["rollout_nodes"] = 1 if nodes == 1 else nodes - actor_nodes
    rollout_nodes = _positive_int(topology["rollout_nodes"], "topology.rollout_nodes")

    if topology["rollout_gpus_per_node"] == "auto":
        if nodes == 1:
            topology["rollout_gpus_per_node"] = total_gpus - actor_gpus - eval_gpus
        else:
            topology["rollout_gpus_per_node"] = gpus_per_node
    rollout_gpus_per_node = _positive_int(
        topology["rollout_gpus_per_node"], "topology.rollout_gpus_per_node"
    )
    if rollout_gpus_per_node > gpus_per_node:
        raise ConfigError("topology.rollout_gpus_per_node cannot exceed runtime.gpus_per_node")

    expected_rollout_gpus = rollout_nodes * rollout_gpus_per_node
    if topology["rollout_gpus"] == "auto":
        topology["rollout_gpus"] = expected_rollout_gpus
    rollout_gpus = _positive_int(topology["rollout_gpus"], "topology.rollout_gpus")
    if rollout_gpus != expected_rollout_gpus:
        raise ConfigError(
            "topology.rollout_gpus must equal rollout_nodes * rollout_gpus_per_node "
            f"({expected_rollout_gpus}), got {rollout_gpus}"
        )

    if nodes == 1:
        if actor_nodes != 1 or rollout_nodes != 1:
            raise ConfigError("Single-node runs require actor_nodes=rollout_nodes=1")
        topology["separation"] = "gpu"
    elif strict:
        if actor_gpus_per_node != gpus_per_node or rollout_gpus_per_node != gpus_per_node:
            raise ConfigError(
                "Strict multi-node role separation requires actor and rollout roles to use "
                "whole nodes; set both *_gpus_per_node to runtime.gpus_per_node"
            )
        if actor_nodes + rollout_nodes > nodes:
            raise ConfigError(
                "Strict role separation requires actor_nodes + rollout_nodes <= runtime.nodes"
            )
        topology["separation"] = "node"
    else:
        if actor_nodes > 1 and actor_gpus_per_node != gpus_per_node:
            raise ConfigError(
                "Packed multi-node placement cannot guarantee a partial actor allocation on "
                "every node; use one partial actor node or whole actor nodes"
            )
        topology["separation"] = "packed_gpu"

    engine_gpus = _positive_int(
        topology["rollout_gpus_per_engine"], "topology.rollout_gpus_per_engine"
    )
    topology["rollout_gpus_per_engine"] = engine_gpus
    if rollout_gpus % engine_gpus:
        raise ConfigError("topology.rollout_gpus must be divisible by rollout_gpus_per_engine")
    for first_gpu in range(actor_gpus, actor_gpus + rollout_gpus, engine_gpus):
        last_gpu = first_gpu + engine_gpus - 1
        if first_gpu // gpus_per_node != last_gpu // gpus_per_node:
            raise ConfigError(
                "Each tensor-parallel rollout engine must fit within one physical node under "
                "Miles' packed placement; adjust rollout_gpus_per_engine or the actor split"
            )

    # --load-debug-rollout-data makes Miles set debug_train_only internally,
    # so no rollout workers are placed even though their parse-time topology
    # arguments remain mandatory.
    used = actor_gpus + eval_gpus if train_only_replay else actor_gpus + rollout_gpus + eval_gpus
    if used > total_gpus:
        raise ConfigError(f"Topology requests {used} GPUs but allocation has {total_gpus}")
    if used < total_gpus and not runtime["allow_idle_gpus"]:
        raise ConfigError(
            f"Topology uses {used}/{total_gpus} GPUs; set runtime.allow_idle_gpus=true to allow this"
        )

    topology["actor_nodes"] = actor_nodes
    topology["actor_gpus_per_node"] = actor_gpus_per_node
    topology["rollout_nodes"] = rollout_nodes
    topology["rollout_gpus_per_node"] = rollout_gpus_per_node
    topology["rollout_gpus"] = rollout_gpus
    topology["actor_gpus"] = actor_gpus
    topology["total_gpus"] = total_gpus
    topology["rollout_engines"] = rollout_gpus // engine_gpus
    for key in (
        "tensor_parallel",
        "pipeline_parallel",
        "context_parallel",
        "expert_parallel",
        "expert_tensor_parallel",
    ):
        topology[key] = _positive_int(topology[key], f"topology.{key}")


def _count_rows(path: str, limit: int | None) -> int:
    source = Path(path)
    if not source.is_file():
        raise ConfigError(f"Training JSONL does not exist: {source}")
    with source.open("rb") as handle:
        count = sum(1 for line in handle if line.strip())
    return min(count, int(limit)) if limit is not None else count


def _resolve_derived(config: dict[str, Any], config_path: Path) -> None:
    run = config["run"]
    runtime = config["runtime"]
    model = config["model"]
    data = config["data"]
    training = config["training"]
    rollout = config["rollout"]
    checkpoint = config["checkpoint"]
    logging = config["logging"]

    if not run["name"]:
        raise ConfigError("run.name is required")
    if not run["root"]:
        raise ConfigError("run.root is required")
    run["root"] = _expand_path(run["root"], relative_to=config_path.parent)
    run["seed"] = _nonnegative_int(run["seed"], "run.seed")

    runtime["execution"] = str(runtime["execution"]).lower()
    runtime["container_mounts"] = [
        os.path.expandvars(str(mount)) for mount in runtime["container_mounts"]
    ]
    runtime["host_python"] = _expand_path(runtime["host_python"], relative_to=PROJECT_ROOT)
    if runtime["execution"] == "host":
        runtime["python"] = _expand_path(runtime["python"], relative_to=PROJECT_ROOT)
    else:
        runtime["python"] = os.path.expandvars(str(runtime["python"]))
    for key in ("miles_root", "sglang_root", "megatron_root", "python_overlay"):
        runtime[key] = _expand_path(runtime[key], relative_to=PROJECT_ROOT)
    if runtime["container_image"]:
        runtime["container_image"] = _expand_path(
            runtime["container_image"], relative_to=config_path.parent
        )
    if runtime["source_snapshot"]:
        runtime["source_snapshot"] = _expand_path(runtime["source_snapshot"])
    if runtime["container_workdir"]:
        runtime["container_workdir"] = _expand_path(
            runtime["container_workdir"], relative_to=PROJECT_ROOT
        )
    for key in ("hf_checkpoint", "initial_load", "ref_load", "model_args_file"):
        value = model.get(key)
        if value and (
            str(value).startswith((".", "/", "~", "$"))
            or Path(os.path.expandvars(str(value))).exists()
        ):
            model[key] = _expand_path(value, relative_to=config_path.parent)
    critic = training["critic"]
    for key in ("load", "save"):
        if critic[key]:
            critic[key] = _expand_path(critic[key], relative_to=config_path.parent)
    if not model["hf_checkpoint"] or not model["initial_load"]:
        raise ConfigError("model.hf_checkpoint and model.initial_load are required")
    if config["objective"]["kl"]["enabled"] and not model["ref_load"]:
        raise ConfigError("model.ref_load is required when objective.kl.enabled=true")
    if not model["model_args_file"]:
        raise ConfigError("model.model_args_file is required for the Megatron backend")

    if not data["train_jsonl"]:
        raise ConfigError("data.train_jsonl is required")
    data["train_jsonl"] = _expand_path(data["train_jsonl"], relative_to=config_path.parent)
    data["prompt_jsonl"] = _expand_path(
        data["prompt_jsonl"] or Path(run["root"]) / "data/prompts.jsonl",
        relative_to=config_path.parent,
    )
    if data["limit"] is not None:
        data["limit"] = _positive_int(data["limit"], "data.limit")
    data["seed"] = _nonnegative_int(data["seed"], "data.seed")
    frozen_prompt = (
        runtime.get("source_snapshot")
        and data.get("rows") is not None
        and Path(data["prompt_jsonl"]).parent.name == "prompt_snapshots"
    )
    if frozen_prompt:
        data["rows"] = _positive_int(data["rows"], "data.rows")
    else:
        data["rows"] = _count_rows(data["train_jsonl"], data["limit"])
    if data["rows"] <= 0:
        raise ConfigError("Selected training dataset is empty")

    batch_size = _positive_int(rollout["batch_size"], "rollout.batch_size")
    samples_per_prompt = _positive_int(rollout["samples_per_prompt"], "rollout.samples_per_prompt")
    rollout["batch_size"] = batch_size
    rollout["samples_per_prompt"] = samples_per_prompt
    rollout["max_response_length"] = _positive_int(
        rollout["max_response_length"], "rollout.max_response_length"
    )
    for key in ("server_concurrency", "max_total_tokens", "max_running_requests"):
        rollout[key] = _positive_int(rollout[key], f"rollout.{key}")
    global_batch = _positive_int(training["global_batch_size"], "training.global_batch_size")
    steps = _positive_int(training["num_steps_per_rollout"], "training.num_steps_per_rollout")
    training["global_batch_size"] = global_batch
    training["num_steps_per_rollout"] = steps
    training["num_epochs"] = _positive_int(training["num_epochs"], "training.num_epochs")
    for key in ("max_seq_length", "max_tokens_per_gpu", "log_probs_chunk_size"):
        training[key] = _positive_int(training[key], f"training.{key}")
    generated = batch_size * samples_per_prompt
    trained = global_batch * steps
    if generated != trained:
        raise ConfigError(
            "Miles batch invariant violated: rollout.batch_size * rollout.samples_per_prompt "
            f"is {generated}, but training.global_batch_size * training.num_steps_per_rollout is {trained}"
        )
    training["rollouts_per_epoch"] = math.ceil(data["rows"] / batch_size)
    if training["num_rollouts"] is None:
        training["num_rollouts"] = training["rollouts_per_epoch"] * _positive_int(
            training["num_epochs"], "training.num_epochs"
        )
    else:
        training["num_rollouts"] = _positive_int(training["num_rollouts"], "training.num_rollouts")

    checkpoint["directory"] = _expand_path(
        checkpoint["directory"] or Path(run["root"]) / "checkpoints",
        relative_to=config_path.parent,
    )
    if training["algorithm"] == "ppo" and not critic["save"]:
        critic["save"] = checkpoint["directory"].rstrip("/") + "_critic"
    if checkpoint["save_interval"] == "epoch":
        checkpoint["save_interval"] = training["rollouts_per_epoch"]
    checkpoint["save_interval"] = _positive_int(
        checkpoint["save_interval"], "checkpoint.save_interval"
    )
    start_rollout_id = checkpoint["start_rollout_id"]
    if start_rollout_id != "auto" and start_rollout_id is not None:
        checkpoint["start_rollout_id"] = _nonnegative_int(
            start_rollout_id, "checkpoint.start_rollout_id"
        )

    logging["wandb_key_file"] = _expand_path(logging["wandb_key_file"])
    logging["directory"] = str(Path(run["root"]) / "logs")
    logging["wandb_directory"] = str(Path(run["root"]) / "wandb")
    logging["dump_directory"] = str(Path(run["root"]) / "dump")
    logging["rollout_jsonl_directory"] = str(Path(run["root"]) / "data/rollout_jsonl")
    config["resolved_config_path"] = _expand_path(
        config["resolved_config_path"] or Path(run["root"]) / "resolved_config.yaml",
        relative_to=config_path.parent,
    )

    schedule = config["objective"]["udrl"]["lambda_schedule"]
    schedule["hold_epochs"] = _finite_float(
        schedule["hold_epochs"], "objective.udrl.lambda_schedule.hold_epochs"
    )
    schedule["anneal_epochs"] = _finite_float(
        schedule["anneal_epochs"], "objective.udrl.lambda_schedule.anneal_epochs"
    )
    if schedule["hold_epochs"] < 0:
        raise ConfigError("objective.udrl.lambda_schedule.hold_epochs cannot be negative")
    if schedule["anneal_epochs"] <= 0:
        raise ConfigError("objective.udrl.lambda_schedule.anneal_epochs must be positive")
    if schedule["hold_rollouts"] is None:
        schedule["hold_rollouts"] = max(
            0, round(schedule["hold_epochs"] * training["rollouts_per_epoch"])
        )
    else:
        schedule["hold_rollouts"] = _nonnegative_int(
            schedule["hold_rollouts"],
            "objective.udrl.lambda_schedule.hold_rollouts",
        )
    if schedule["anneal_rollouts"] is None:
        schedule["anneal_rollouts"] = max(
            1, round(schedule["anneal_epochs"] * training["rollouts_per_epoch"])
        )
    else:
        schedule["anneal_rollouts"] = _positive_int(
            schedule["anneal_rollouts"],
            "objective.udrl.lambda_schedule.anneal_rollouts",
        )


def validate_config(config: dict[str, Any]) -> None:
    version = _integral_int(config["version"], "version")
    if version != 1:
        raise ConfigError(f"Unsupported config version: {config['version']}")
    config["version"] = version
    mode = config["runtime"]["mode"]
    if mode not in {"sync", "async_pipeline", "fully_async"}:
        raise ConfigError("runtime.mode must be sync, async_pipeline, or fully_async")
    runtime = config["runtime"]
    if runtime["execution"] not in {"host", "container"}:
        raise ConfigError("runtime.execution must be host or container")
    if runtime["execution"] == "container":
        if not runtime["container_image"]:
            raise ConfigError("runtime.container_image is required for container execution")
        if not isinstance(runtime["container_mounts"], list):
            raise ConfigError("runtime.container_mounts must be a list")
        if not isinstance(runtime["container_env"], list):
            raise ConfigError("runtime.container_env must be a list")
        for mount in runtime["container_mounts"]:
            source = str(mount).split(":", 1)[0]
            if not source.startswith("/") or not Path(source).exists():
                raise ConfigError(f"Container mount source does not exist: {source}")
    source_snapshot = runtime["source_snapshot"]
    source_digest = runtime["source_snapshot_sha256"]
    if (source_snapshot is None) != (source_digest is None):
        raise ConfigError(
            "runtime.source_snapshot and runtime.source_snapshot_sha256 must be set together"
        )
    if source_snapshot is not None:
        if not Path(source_snapshot).is_dir():
            raise ConfigError(f"runtime.source_snapshot does not exist: {source_snapshot}")
        digest = str(source_digest).lower()
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ConfigError(
                "runtime.source_snapshot_sha256 must be a 64-character SHA-256 digest"
            )
        manifest = Path(source_snapshot) / "source_snapshot_manifest.json"
        if not manifest.is_file():
            raise ConfigError(f"Source snapshot manifest is missing: {manifest}")
    checkout_identities = runtime["checkout_identities"]
    if checkout_identities is not None:
        expected_checkout_names = {"miles", "sglang", "megatron"}
        expected_record_keys = {
            "root",
            "commit",
            "tracked_diff_sha256",
            "untracked_tree_sha256",
            "untracked_file_count",
            "submodule_status_sha256",
            "status_sha256",
            "dirty",
        }
        if not isinstance(checkout_identities, dict):
            raise ConfigError("runtime.checkout_identities must be null or a mapping")
        if checkout_identities.get("format_version") != 1:
            raise ConfigError("runtime.checkout_identities has an unsupported format_version")
        checkouts = checkout_identities.get("checkouts")
        if not isinstance(checkouts, dict) or set(checkouts) != expected_checkout_names:
            raise ConfigError(
                "runtime.checkout_identities.checkouts must contain miles, sglang, and megatron"
            )
        runtime_roots = {
            "miles": runtime["miles_root"],
            "sglang": runtime["sglang_root"],
            "megatron": runtime["megatron_root"],
        }
        for name, record in checkouts.items():
            if not isinstance(record, dict) or set(record) != expected_record_keys:
                raise ConfigError(
                    f"runtime.checkout_identities.checkouts.{name} has invalid fields"
                )
            if Path(str(record["root"])).resolve() != Path(runtime_roots[name]).resolve():
                raise ConfigError(
                    f"runtime.checkout_identities.checkouts.{name}.root does not match runtime.{name}_root"
                )
            if not isinstance(record["dirty"], bool):
                raise ConfigError(
                    f"runtime.checkout_identities.checkouts.{name}.dirty must be true or false"
                )
            if (
                isinstance(record["untracked_file_count"], bool)
                or not isinstance(record["untracked_file_count"], int)
                or record["untracked_file_count"] < 0
            ):
                raise ConfigError(
                    f"runtime.checkout_identities.checkouts.{name}.untracked_file_count "
                    "must be a non-negative integer"
                )
            for field in (
                "commit",
                "tracked_diff_sha256",
                "untracked_tree_sha256",
                "submodule_status_sha256",
                "status_sha256",
            ):
                digest = str(record[field]).lower()
                expected_length = 40 if field == "commit" else 64
                if len(digest) != expected_length:
                    raise ConfigError(
                        f"runtime.checkout_identities.checkouts.{name}.{field} has invalid length"
                    )
                if any(character not in "0123456789abcdef" for character in digest):
                    raise ConfigError(
                        f"runtime.checkout_identities.checkouts.{name}.{field} is not hexadecimal"
                    )
    model_artifact_identities = runtime["model_artifact_identities"]
    if model_artifact_identities is not None:
        expected_record_keys = {
            "path",
            "exists",
            "kind",
            "tree_sha256",
            "file_count",
            "directory_count",
            "symlink_count",
            "total_bytes",
        }
        if not isinstance(model_artifact_identities, dict):
            raise ConfigError("runtime.model_artifact_identities must be null or a mapping")
        if model_artifact_identities.get("format_version") != 1:
            raise ConfigError("runtime.model_artifact_identities has an unsupported format_version")
        artifacts = model_artifact_identities.get("artifacts")
        if not isinstance(artifacts, dict) or not artifacts:
            raise ConfigError(
                "runtime.model_artifact_identities.artifacts must be a non-empty mapping"
            )
        for role, record in artifacts.items():
            if not isinstance(role, str) or not role:
                raise ConfigError(
                    "runtime.model_artifact_identities artifact roles must be non-empty strings"
                )
            if not isinstance(record, dict) or set(record) != expected_record_keys:
                raise ConfigError(
                    f"runtime.model_artifact_identities.artifacts.{role} has invalid fields"
                )
            if not isinstance(record["exists"], bool):
                raise ConfigError(
                    f"runtime.model_artifact_identities.artifacts.{role}.exists must be true or false"
                )
            if record["kind"] not in {"file", "directory", "missing"}:
                raise ConfigError(
                    f"runtime.model_artifact_identities.artifacts.{role}.kind is invalid"
                )
            digest = str(record["tree_sha256"]).lower()
            if len(digest) != 64 or any(
                character not in "0123456789abcdef" for character in digest
            ):
                raise ConfigError(
                    f"runtime.model_artifact_identities.artifacts.{role}.tree_sha256 is invalid"
                )
            for field in (
                "file_count",
                "directory_count",
                "symlink_count",
                "total_bytes",
            ):
                value = record[field]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ConfigError(
                        f"runtime.model_artifact_identities.artifacts.{role}.{field} "
                        "must be a non-negative integer"
                    )
    if not Path(runtime["python_overlay"]).is_dir():
        raise ConfigError(
            f"runtime.python_overlay does not exist: {runtime['python_overlay']}; "
            "install requirements-miles-runtime-overlay.txt into that directory"
        )
    for key in ("ray_port", "ray_client_server_port", "ray_dashboard_port"):
        value = runtime[key]
        if value == "auto":
            continue
        if key == "ray_client_server_port" and value is None:
            continue
        value = _integral_int(value, f"runtime.{key}")
        if not 1024 <= value <= 65535:
            raise ConfigError(f"runtime.{key} must be between 1024 and 65535")
        if RAY_DEFAULT_WORKER_PORT_MIN <= value <= RAY_DEFAULT_WORKER_PORT_MAX:
            raise ConfigError(
                f"runtime.{key}={value} overlaps Ray's default worker-port range "
                f"{RAY_DEFAULT_WORKER_PORT_MIN}-{RAY_DEFAULT_WORKER_PORT_MAX}"
            )
        runtime[key] = value
    fixed_ray_ports = {
        key: runtime[key]
        for key in ("ray_port", "ray_client_server_port", "ray_dashboard_port")
        if runtime[key] not in {"auto", None}
    }
    if len(set(fixed_ray_ports.values())) != len(fixed_ray_ports):
        raise ConfigError("fixed Ray GCS, client-server, and dashboard ports must differ")
    runtime["ray_start_timeout_seconds"] = _positive_int(
        runtime["ray_start_timeout_seconds"], "runtime.ray_start_timeout_seconds"
    )
    runtime["ray_shutdown_timeout_seconds"] = _positive_int(
        runtime["ray_shutdown_timeout_seconds"], "runtime.ray_shutdown_timeout_seconds"
    )
    if not isinstance(runtime["sbatch_extra"], list) or not isinstance(runtime["srun_extra"], list):
        raise ConfigError("runtime.sbatch_extra and runtime.srun_extra must be lists")
    _reject_owned_scheduler_flags(runtime["sbatch_extra"], SBATCH_OWNED_FLAGS, "sbatch_extra")
    _reject_owned_scheduler_flags(runtime["srun_extra"], SRUN_OWNED_FLAGS, "srun_extra")
    if not isinstance(config["extra_miles_args"], list):
        raise ConfigError("extra_miles_args must be a list")
    runtime["minimum_compute_capability"] = _finite_float(
        runtime["minimum_compute_capability"], "runtime.minimum_compute_capability"
    )
    if runtime["minimum_compute_capability"] <= 0:
        raise ConfigError("runtime.minimum_compute_capability must be positive")
    for name in (
        "minimum_gpu_memory_gib",
        "minimum_free_gpu_memory_gib",
        "gpu_memory_gib",
    ):
        runtime[name] = _finite_float(runtime[name], f"runtime.{name}")
    if any(
        runtime[name] <= 0
        for name in (
            "minimum_gpu_memory_gib",
            "minimum_free_gpu_memory_gib",
            "gpu_memory_gib",
        )
    ):
        raise ConfigError("runtime GPU memory values must be positive")
    if runtime["minimum_gpu_memory_gib"] > runtime["gpu_memory_gib"]:
        raise ConfigError("runtime.minimum_gpu_memory_gib cannot exceed runtime.gpu_memory_gib")
    if runtime["minimum_free_gpu_memory_gib"] > runtime["gpu_memory_gib"]:
        raise ConfigError(
            "runtime.minimum_free_gpu_memory_gib cannot exceed runtime.gpu_memory_gib"
        )
    runtime["gpu_memory_safety_fraction"] = _finite_float(
        runtime["gpu_memory_safety_fraction"], "runtime.gpu_memory_safety_fraction"
    )
    if not 0 < runtime["gpu_memory_safety_fraction"] < 1:
        raise ConfigError("runtime.gpu_memory_safety_fraction must be between 0 and 1")

    topology = config["topology"]
    _require_bool(topology["strict_role_separation"], "topology.strict_role_separation")
    if topology["weight_transfer"] not in {"broadcast", "p2p", "disk-delta"}:
        raise ConfigError("topology.weight_transfer must be broadcast, p2p, or disk-delta")

    objective_kind = config["objective"]["kind"]
    if objective_kind not in {
        "grpo",
        "grpo_udrl",
        "udrl_wrong",
        "udrl_correct_wrong",
        "udrl_correct",
    }:
        raise ConfigError(f"Unsupported objective.kind: {objective_kind}")
    examples = config["objective"]["udrl"]["examples"]
    if examples not in {"wrong_only", "correct_and_wrong", "correct_only"}:
        raise ConfigError(
            "objective.udrl.examples must be wrong_only, correct_and_wrong, or correct_only"
        )
    if objective_kind == "udrl_wrong" and examples != "wrong_only":
        raise ConfigError("udrl_wrong requires objective.udrl.examples=wrong_only")
    if objective_kind == "udrl_correct_wrong" and examples != "correct_and_wrong":
        raise ConfigError("udrl_correct_wrong requires objective.udrl.examples=correct_and_wrong")
    if objective_kind == "udrl_correct" and examples != "correct_only":
        raise ConfigError("udrl_correct requires objective.udrl.examples=correct_only")
    for name in ("fallback_exact", "fallback_normalized"):
        _require_bool(config["objective"][name], f"objective.{name}")
    kl_config = config["objective"]["kl"]
    _require_bool(kl_config["enabled"], "objective.kl.enabled")
    if kl_config["type"] not in {"k1", "k2", "k3", "low_var_kl"}:
        raise ConfigError("objective.kl.type must be k1, k2, k3, or low_var_kl")
    udrl_config = config["objective"]["udrl"]
    if udrl_config["source"] not in {"online", "epoch_frozen"}:
        raise ConfigError("objective.udrl.source must be online or epoch_frozen")
    if udrl_config["source"] == "epoch_frozen":
        if objective_kind != "grpo_udrl":
            raise ConfigError("epoch_frozen UDRL requires objective.kind=grpo_udrl")
        if udrl_config["examples"] != "wrong_only":
            raise ConfigError("epoch_frozen UDRL currently requires wrong_only targets")
        if not str(udrl_config["cache_root"] or "").strip():
            raise ConfigError("epoch_frozen UDRL requires objective.udrl.cache_root")
        if config["training"]["num_steps_per_rollout"] != 1:
            raise ConfigError("epoch_frozen UDRL requires one joint optimizer step per rollout")
        udrl_config["cache_wait_seconds"] = _positive_int(
            udrl_config["cache_wait_seconds"], "objective.udrl.cache_wait_seconds"
        )
    if udrl_config["prompt_layout"] not in {
        "legacy_user_relabel",
        "offline_assistant_prefill",
    }:
        raise ConfigError(
            "objective.udrl.prompt_layout must be legacy_user_relabel or offline_assistant_prefill"
        )
    if (
        objective_kind != "grpo"
        and udrl_config["prompt_layout"] == "offline_assistant_prefill"
        and config["model"]["prompt_mode"] != "instruct"
    ):
        raise ConfigError(
            "objective.udrl.prompt_layout=offline_assistant_prefill requires "
            "model.prompt_mode=instruct"
        )
    for name in (
        "drop_truncated",
        "drop_verification_errors",
        "mask_wrong_terminal_eos",
        "source_kl_anchor",
    ):
        _require_bool(udrl_config[name], f"objective.udrl.{name}")
    udrl_config["min_target_tokens"] = _positive_int(
        udrl_config["min_target_tokens"], "objective.udrl.min_target_tokens"
    )
    if objective_kind != "grpo":
        for name in ("wrong_tag", "correct_tag"):
            if not str(udrl_config[name]).strip():
                raise ConfigError(f"objective.udrl.{name} cannot be empty")
    correct_reward = _finite_float(
        config["objective"]["correct_reward"], "objective.correct_reward"
    )
    wrong_reward = _finite_float(config["objective"]["wrong_reward"], "objective.wrong_reward")
    if correct_reward <= wrong_reward:
        raise ConfigError("objective.correct_reward must be greater than objective.wrong_reward")

    prompt_mode = config["model"]["prompt_mode"]
    if prompt_mode not in {"base", "instruct", "raw"}:
        raise ConfigError("model.prompt_mode must be base, instruct, or raw")
    if config["model"]["megatron_to_hf_mode"] not in {"raw", "bridge"}:
        raise ConfigError("model.megatron_to_hf_mode must be raw or bridge")
    data = config["data"]
    if data["sample_mode"] not in {"first", "random"}:
        raise ConfigError("data.sample_mode must be first or random")
    for name in ("input_key", "metadata_key"):
        if not str(data[name]).strip():
            raise ConfigError(f"data.{name} cannot be empty")
    if data["input_key"] == data["metadata_key"]:
        raise ConfigError("data.input_key and data.metadata_key must differ")

    algorithm = config["training"]["algorithm"]
    allowed_algorithms = {
        "grpo",
        "gspo",
        "reinforce_plus_plus",
        "reinforce_plus_plus_baseline",
        "ppo",
    }
    if algorithm not in allowed_algorithms:
        raise ConfigError(f"Unsupported training.algorithm: {algorithm}")
    if algorithm == "ppo" and objective_kind != "grpo":
        raise ConfigError(
            "PPO critic training is currently supported only with objective.kind=grpo"
        )
    correction = config["training"]["async_behavior_correction"]
    if correction not in {"none", "tis", "rollout_logprobs", "old_actor"}:
        raise ConfigError(
            "training.async_behavior_correction must be none, tis, rollout_logprobs, or old_actor"
        )
    if mode in {"async_pipeline", "fully_async"} and correction == "none":
        raise ConfigError(
            "Asynchronous rollout requires an explicit behavior-policy correction; "
            "training.async_behavior_correction cannot be none"
        )
    training = config["training"]
    for name in (
        "calculate_per_token_loss",
        "balance_data",
        "observe_training_entropy",
        "rewards_normalization",
        "grpo_std_normalization",
    ):
        _require_bool(training[name], f"training.{name}")
    if (
        objective_kind in {"grpo", "grpo_udrl"}
        and algorithm in {"grpo", "gspo", "reinforce_plus_plus_baseline"}
        and training["rewards_normalization"]
        and int(config["rollout"]["samples_per_prompt"]) == 1
    ):
        raise ConfigError(
            f"training.algorithm={algorithm} with rewards_normalization=true and "
            "rollout.samples_per_prompt=1 centers every singleton group to zero; "
            "use at least two samples, disable reward normalization as an explicit "
            "ablation, or choose a non-group estimator"
        )
    policy_clip_low = _finite_float(training["policy_clip_low"], "training.policy_clip_low")
    policy_clip_high = _finite_float(training["policy_clip_high"], "training.policy_clip_high")
    training["policy_clip_low"] = policy_clip_low
    training["policy_clip_high"] = policy_clip_high
    if policy_clip_low <= 0 or policy_clip_high <= 0:
        raise ConfigError("training policy clip values must be positive")
    if training["dual_clip"] is not None:
        training["dual_clip"] = _finite_float(training["dual_clip"], "training.dual_clip")
        if training["dual_clip"] <= 0:
            raise ConfigError("training.dual_clip must be positive")
    if training["transformer_impl"] not in {"transformer_engine", "local"}:
        raise ConfigError("training.transformer_impl must be transformer_engine or local")
    if training["precision"] not in {"bf16", "fp16"}:
        raise ConfigError("training.precision must be bf16 or fp16")
    rollout_dtype = str(config["rollout"]["dtype"]).lower()
    if rollout_dtype == "match_training":
        rollout_dtype = {"bf16": "bfloat16", "fp16": "float16"}[training["precision"]]
    if rollout_dtype not in {"bfloat16", "float16"}:
        raise ConfigError("rollout.dtype must be match_training, bfloat16, or float16")
    config["rollout"]["dtype"] = rollout_dtype
    if training["optimizer"] not in {"adam", "sgd", "muon", "dist_muon"}:
        raise ConfigError("training.optimizer must be adam, sgd, muon, or dist_muon")
    if training["lr_decay_style"] not in {
        "constant",
        "linear",
        "cosine",
        "inverse-square-root",
        "WSD",
    }:
        raise ConfigError(
            "training.lr_decay_style must be constant, linear, cosine, inverse-square-root, or WSD"
        )
    if training["attention_backend"] not in {
        None,
        "auto",
        "flash",
        "fused",
        "unfused",
        "local",
    }:
        raise ConfigError(
            "training.attention_backend must be null, auto, flash, fused, unfused, or local"
        )
    if training["offload_train"] != "auto" and not isinstance(training["offload_train"], bool):
        raise ConfigError("training.offload_train must be auto, true, or false")
    if training["normalize_advantages"] != "auto" and not isinstance(
        training["normalize_advantages"], bool
    ):
        raise ConfigError("training.normalize_advantages must be auto, true, or false")
    if (
        algorithm in {"reinforce_plus_plus", "reinforce_plus_plus_baseline"}
        and training["normalize_advantages"] is False
    ):
        raise ConfigError(
            f"training.algorithm={algorithm} requires normalize_advantages=true or auto"
        )
    training["learning_rate"] = _finite_float(training["learning_rate"], "training.learning_rate")
    if training["learning_rate"] <= 0:
        raise ConfigError("training.learning_rate must be positive")
    training["gradient_clip"] = _finite_float(training["gradient_clip"], "training.gradient_clip")
    if training["gradient_clip"] < 0:
        raise ConfigError("training.gradient_clip cannot be negative")
    min_learning_rate = _finite_float(training["min_learning_rate"], "training.min_learning_rate")
    training["min_learning_rate"] = min_learning_rate
    learning_rate = training["learning_rate"]
    if min_learning_rate < 0 or min_learning_rate > learning_rate:
        raise ConfigError("training.min_learning_rate must be between zero and learning_rate")
    warmup = _finite_float(training["lr_warmup_fraction"], "training.lr_warmup_fraction")
    training["lr_warmup_fraction"] = warmup
    if not 0 <= warmup <= 1:
        raise ConfigError("training.lr_warmup_fraction must be between 0 and 1")
    training["weight_decay"] = _finite_float(training["weight_decay"], "training.weight_decay")
    if training["weight_decay"] < 0:
        raise ConfigError("training.weight_decay cannot be negative")
    for name in ("adam_beta1", "adam_beta2"):
        value = _finite_float(training[name], f"training.{name}")
        training[name] = value
        if not 0 <= value < 1:
            raise ConfigError(f"training.{name} must be between 0 (inclusive) and 1")
    training["entropy_coefficient"] = _finite_float(
        training["entropy_coefficient"], "training.entropy_coefficient"
    )
    if training["entropy_coefficient"] < 0:
        raise ConfigError("training.entropy_coefficient cannot be negative")
    training["discount_factor"] = _finite_float(
        training["discount_factor"], "training.discount_factor"
    )
    if not 0 <= training["discount_factor"] <= 1:
        raise ConfigError("training.discount_factor must be between 0 and 1")
    training["gae_lambda"] = _finite_float(training["gae_lambda"], "training.gae_lambda")
    if not 0 <= training["gae_lambda"] <= 1:
        raise ConfigError("training.gae_lambda must be between 0 and 1")
    tis_clip_low = _finite_float(training["tis_clip_low"], "training.tis_clip_low")
    tis_clip_high = _finite_float(training["tis_clip_high"], "training.tis_clip_high")
    training["tis_clip_low"] = tis_clip_low
    training["tis_clip_high"] = tis_clip_high
    if tis_clip_low < 0:
        raise ConfigError("training.tis_clip_low cannot be negative")
    if tis_clip_high <= 0:
        raise ConfigError("training.tis_clip_high must be positive")
    if tis_clip_low > tis_clip_high:
        raise ConfigError("training.tis_clip_low cannot exceed training.tis_clip_high")
    if training["recompute_granularity"] not in {None, "full", "selective"}:
        raise ConfigError("training.recompute_granularity must be null, full, or selective")
    if training["recompute_method"] not in {"uniform", "block"}:
        raise ConfigError("training.recompute_method must be uniform or block")
    training["recompute_num_layers"] = _positive_int(
        training["recompute_num_layers"], "training.recompute_num_layers"
    )
    critic = training["critic"]
    critic["lr_warmup_iterations"] = _nonnegative_int(
        critic["lr_warmup_iterations"], "training.critic.lr_warmup_iterations"
    )
    critic["critic_only_steps"] = _nonnegative_int(
        critic["critic_only_steps"], "training.critic.critic_only_steps"
    )
    if critic["learning_rate"] is not None:
        critic["learning_rate"] = _finite_float(
            critic["learning_rate"], "training.critic.learning_rate"
        )
        if critic["learning_rate"] <= 0:
            raise ConfigError("training.critic.learning_rate must be positive")
    critic["value_clip"] = _finite_float(critic["value_clip"], "training.critic.value_clip")
    if critic["value_clip"] <= 0:
        raise ConfigError("training.critic.value_clip must be positive")
    if algorithm == "ppo" and config["model"]["megatron_to_hf_mode"] == "bridge":
        raise ConfigError(
            "training.algorithm=ppo is incompatible with model.megatron_to_hf_mode=bridge"
        )
    actor_sequence_capacity = int(training["max_tokens_per_gpu"]) * int(
        config["topology"]["context_parallel"]
    )
    if actor_sequence_capacity < int(training["max_seq_length"]):
        raise ConfigError(
            "training.max_tokens_per_gpu * topology.context_parallel must fit at least one "
            "max-length sequence when dynamic batching"
        )
    if int(config["rollout"]["max_total_tokens"]) < int(training["max_seq_length"]):
        raise ConfigError("rollout.max_total_tokens must fit at least one max-length request")

    topology = config["topology"]
    model_parallel = (
        int(topology["tensor_parallel"])
        * int(topology["pipeline_parallel"])
        * int(topology["context_parallel"])
    )
    if topology["actor_gpus"] % model_parallel:
        raise ConfigError("Actor GPU count must be divisible by TP * PP * CP")
    data_parallel = topology["actor_gpus"] // model_parallel
    topology["data_parallel"] = data_parallel
    expert_model_parallel = (
        int(topology["expert_tensor_parallel"])
        * int(topology["expert_parallel"])
        * int(topology["pipeline_parallel"])
    )
    if topology["actor_gpus"] % expert_model_parallel:
        raise ConfigError("Actor GPU count must be divisible by expert TP * EP * PP")
    global_batch = int(config["training"]["global_batch_size"])
    if global_batch < data_parallel or global_batch % data_parallel:
        raise ConfigError(
            f"training.global_batch_size={global_batch} must be a multiple of actor DP={data_parallel}"
        )

    max_response = int(config["rollout"]["max_response_length"])
    max_seq = int(config["training"]["max_seq_length"])
    max_tokens = int(config["training"]["max_tokens_per_gpu"])
    if max_response >= max_seq:
        raise ConfigError(
            "rollout.max_response_length must be smaller than training.max_seq_length "
            "so at least one prompt token fits"
        )
    if max_seq > max_tokens * int(topology["context_parallel"]):
        raise ConfigError(
            "training.max_tokens_per_gpu * topology.context_parallel must be at least "
            "max_seq_length so one packed sample always fits"
        )
    rollout = config["rollout"]
    for name in ("shuffle", "cuda_graph"):
        _require_bool(rollout[name], f"rollout.{name}")
    rollout["temperature"] = _finite_float(rollout["temperature"], "rollout.temperature")
    if rollout["temperature"] < 0:
        raise ConfigError("rollout.temperature cannot be negative")
    rollout["top_p"] = _finite_float(rollout["top_p"], "rollout.top_p")
    if not 0 < rollout["top_p"] <= 1:
        raise ConfigError("rollout.top_p must be between 0 (exclusive) and 1")
    rollout["top_k"] = _integral_int(rollout["top_k"], "rollout.top_k")
    if rollout["top_k"] != -1 and rollout["top_k"] < 1:
        raise ConfigError("rollout.top_k must be -1 or a positive integer")
    rollout["mem_fraction_static"] = _finite_float(
        rollout["mem_fraction_static"], "rollout.mem_fraction_static"
    )
    if not 0 < rollout["mem_fraction_static"] < 1:
        raise ConfigError("rollout.mem_fraction_static must be between 0 and 1")
    if int(config["rollout"]["max_total_tokens"]) < max_seq:
        raise ConfigError("rollout.max_total_tokens must be at least training.max_seq_length")
    if rollout["submission_granularity"] not in {None, "group", "sample"}:
        raise ConfigError("rollout.submission_granularity must be null, group, or sample")
    if rollout["async_max_concurrent_samples"] is not None:
        rollout["async_max_concurrent_samples"] = _positive_int(
            rollout["async_max_concurrent_samples"],
            "rollout.async_max_concurrent_samples",
        )
    if rollout["max_weight_staleness"] is not None:
        rollout["max_weight_staleness"] = _nonnegative_int(
            rollout["max_weight_staleness"], "rollout.max_weight_staleness"
        )
    elif mode == "fully_async":
        raise ConfigError("rollout.max_weight_staleness is required in fully_async mode")
    rollout["buffer_capacity_factor"] = _finite_float(
        rollout["buffer_capacity_factor"], "rollout.buffer_capacity_factor"
    )
    if rollout["buffer_capacity_factor"] <= 0:
        raise ConfigError("rollout.buffer_capacity_factor must be positive")
    if math.floor(rollout["buffer_capacity_factor"] * rollout["batch_size"]) < 1:
        raise ConfigError("rollout.buffer_capacity_factor creates a zero-capacity async buffer")
    if mode == "fully_async" and rollout["async_max_concurrent_samples"] is not None:
        if rollout["async_max_concurrent_samples"] < rollout["samples_per_prompt"]:
            raise ConfigError(
                "rollout.async_max_concurrent_samples must be at least samples_per_prompt"
            )

    cuda_graph_max_batch_size = rollout["cuda_graph_max_batch_size"]
    if cuda_graph_max_batch_size == "auto":
        cuda_graph_max_batch_size = int(config["rollout"]["max_running_requests"])
        rollout["cuda_graph_max_batch_size"] = cuda_graph_max_batch_size
    cuda_graph_max_batch_size = _positive_int(
        cuda_graph_max_batch_size, "rollout.cuda_graph_max_batch_size"
    )
    rollout["cuda_graph_max_batch_size"] = cuda_graph_max_batch_size
    if rollout["cuda_graph"] and cuda_graph_max_batch_size < int(rollout["max_running_requests"]):
        raise ConfigError(
            "rollout.cuda_graph_max_batch_size must cover rollout.max_running_requests"
        )

    router_policy = config["rollout"]["router_policy"]
    allowed_router_policies = {"random", "round_robin", "cache_aware", "manual"}
    if router_policy == "power_of_two":
        raise ConfigError(
            "rollout.router_policy=power_of_two cannot start with Miles' dynamic router: "
            "sglang-router requires two workers at process startup, while Miles registers "
            "rollout engines after the router is ready; use round_robin or cache_aware"
        )
    if router_policy not in allowed_router_policies:
        choices = ", ".join(sorted(allowed_router_policies))
        raise ConfigError(f"rollout.router_policy must be one of: {choices}")

    schedule = config["objective"]["udrl"]["lambda_schedule"]
    if schedule["mode"] not in {"constant", "fixed", "hold_then_linear"}:
        raise ConfigError(
            "objective.udrl.lambda_schedule.mode must be constant or hold_then_linear"
        )
    udrl_config["nll_coefficient"] = _finite_float(
        udrl_config["nll_coefficient"], "objective.udrl.nll_coefficient"
    )
    if udrl_config["nll_coefficient"] < 0:
        raise ConfigError("objective.udrl.nll_coefficient cannot be negative")
    schedule["start"] = _finite_float(schedule["start"], "objective.udrl.lambda_schedule.start")
    schedule["end"] = _finite_float(schedule["end"], "objective.udrl.lambda_schedule.end")
    if schedule["start"] < 0 or schedule["end"] < 0:
        raise ConfigError("objective.udrl.lambda_schedule weights cannot be negative")
    kl_config["coefficient"] = _finite_float(kl_config["coefficient"], "objective.kl.coefficient")
    if kl_config["coefficient"] < 0:
        raise ConfigError("objective.kl.coefficient cannot be negative")

    verification = config["verification"]
    verification["workers"] = _positive_int(verification["workers"], "verification.workers")
    verification["tasks_per_child"] = _positive_int(
        verification["tasks_per_child"], "verification.tasks_per_child"
    )
    verification["timeout_seconds"] = _finite_float(
        verification["timeout_seconds"], "verification.timeout_seconds"
    )
    if verification["timeout_seconds"] <= 0:
        raise ConfigError("verification.timeout_seconds must be positive")

    checkpoint = config["checkpoint"]
    if checkpoint["resume"] is not None and not isinstance(checkpoint["resume"], (bool, str)):
        raise ConfigError(
            "checkpoint.resume must be auto, a boolean, a mode string, or a checkpoint path"
        )
    checkpoint["retain_resumable"] = _positive_int(
        checkpoint["retain_resumable"], "checkpoint.retain_resumable"
    )
    if checkpoint["retain_resumable"] < 2:
        raise ConfigError(
            "checkpoint.retain_resumable must retain at least the latest two checkpoints"
        )
    checkpoint["retention_poll_seconds"] = _positive_int(
        checkpoint["retention_poll_seconds"], "checkpoint.retention_poll_seconds"
    )

    logging = config["logging"]
    for name in ("wandb", "dump_details", "custom_rollout_jsonl"):
        _require_bool(logging[name], f"logging.{name}")
    logging["gpu_telemetry_interval_seconds"] = _positive_int(
        logging["gpu_telemetry_interval_seconds"],
        "logging.gpu_telemetry_interval_seconds",
    )
    if logging["wandb_mode"] not in {"online", "offline"}:
        raise ConfigError("logging.wandb_mode must be online or offline")
    if logging["wandb"] and not str(logging["wandb_project"]).strip():
        raise ConfigError("logging.wandb_project cannot be empty when W&B is enabled")
    if logging["wandb"] and logging["wandb_mode"] == "online":
        key_file = Path(logging["wandb_key_file"])
        if not key_file.is_file() or key_file.stat().st_size == 0:
            raise ConfigError(f"Online W&B logging requires a non-empty key file: {key_file}")

    runtime_paths = {
        "runtime.host_python": runtime["host_python"],
        "runtime.miles_root": runtime["miles_root"],
        "runtime.sglang_root": runtime["sglang_root"],
        "runtime.megatron_root": runtime["megatron_root"],
        "runtime.container_image": runtime["container_image"]
        if runtime["execution"] == "container"
        else None,
        "model.hf_checkpoint": config["model"]["hf_checkpoint"],
        "model.initial_load": config["model"]["initial_load"],
        "model.ref_load": config["model"]["ref_load"]
        if config["objective"]["kl"]["enabled"]
        else None,
        "model.model_args_file": config["model"]["model_args_file"],
    }
    if runtime["execution"] == "host":
        runtime_paths["runtime.python"] = runtime["python"]
    for path_name, path in runtime_paths.items():
        if path and str(path).startswith("/") and not Path(path).exists():
            raise ConfigError(f"{path_name} does not exist: {path}")


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    raw = _load_with_extends(config_path, set())
    config = _deep_merge(DEFAULTS, raw)
    for override in overrides or []:
        if "=" not in override:
            raise ConfigError(f"Override must have key=value form: {override}")
        key, raw_value = override.split("=", 1)
        _set_dotted(config, key, yaml.safe_load(raw_value))
    _reject_unknown_keys(config, DEFAULTS)
    config["source_config_path"] = config.get("source_config_path") or str(config_path)
    _resolve_topology(config)
    _resolve_derived(config, config_path)
    validate_config(config)
    return config


def dump_config(config: dict[str, Any], path: str | Path) -> None:
    destination = Path(path)
    serialized = yaml.safe_dump(config, sort_keys=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_text(encoding="utf-8") == serialized:
            return
        raise RuntimeError(
            f"Refusing to overwrite an existing resolved config with different content: "
            f"{destination}"
        )
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    temporary.write_text(serialized, encoding="utf-8")
    try:
        temporary.replace(destination)
    except FileExistsError:
        temporary.unlink(missing_ok=True)
        if destination.read_text(encoding="utf-8") != serialized:
            raise RuntimeError(f"A different resolved config appeared while writing: {destination}")
