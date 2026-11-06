from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from safetensors import safe_open

from ifm_miles.miles_runtime.command import _model_args
from ifm_miles.miles_runtime.config import ConfigError


GIB = 1024**3


def _dtype_bytes(name: str | None) -> int:
    normalized = str(name or "bfloat16").lower()
    if normalized in {"float32", "fp32"}:
        return 4
    if normalized in {"float64", "fp64"}:
        return 8
    return 2


def _safetensor_parameter_count(weight_files: list[Path]) -> int:
    count = 0
    try:
        for path in weight_files:
            with safe_open(path, framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    count += math.prod(handle.get_slice(key).get_shape())
    except Exception as exc:
        raise ConfigError(f"Could not inspect safetensor headers: {exc}") from exc
    return count


def _checkpoint_weight_files(root: Path) -> list[Path]:
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            names = sorted(set(index["weight_map"].values()))
        except (json.JSONDecodeError, KeyError, AttributeError) as exc:
            raise ConfigError(f"Invalid Hugging Face safetensor index: {index_path}") from exc
        files = []
        for name in names:
            relative = Path(str(name))
            if relative.is_absolute() or ".." in relative.parts:
                raise ConfigError(f"Unsafe safetensor path in {index_path}: {relative}")
            path = root / relative
            if not path.is_file():
                raise ConfigError(f"Safetensor shard listed by {index_path} is missing: {path}")
            files.append(path)
        return files
    single_file = root / "model.safetensors"
    if single_file.is_file():
        return [single_file]
    candidates = sorted(root.glob("*.safetensors"))
    if len(candidates) > 1:
        raise ConfigError(
            f"Multiple safetensor files found under {root} without "
            "model.safetensors.index.json; exact model membership is ambiguous"
        )
    return candidates


def _flag_values(argv: list[str]) -> dict[str, str | bool]:
    values: dict[str, str | bool] = {}
    index = 0
    while index < len(argv):
        token = argv[index]
        if not token.startswith("--"):
            index += 1
            continue
        if "=" in token:
            name, value = token.split("=", 1)
            values[name] = value
            index += 1
            continue
        if index + 1 < len(argv) and not argv[index + 1].startswith("--"):
            values[token] = argv[index + 1]
            index += 2
        else:
            values[token] = True
            index += 1
    return values


def _positive_model_int(model_config: dict[str, Any], key: str) -> int:
    if key not in model_config:
        raise ConfigError(
            f"Unsupported Hugging Face decoder config: required field {key!r} is missing"
        )
    value = model_config[key]
    if isinstance(value, bool):
        raise ConfigError(f"Hugging Face {key} must be a positive integer, got {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Hugging Face {key} must be a positive integer, got {value!r}") from exc
    if parsed <= 0 or (isinstance(value, float) and not value.is_integer()):
        raise ConfigError(f"Hugging Face {key} must be a positive integer, got {value!r}")
    return parsed


def _decoder_geometry(model_config: dict[str, Any]) -> dict[str, int | None]:
    hidden_size = _positive_model_int(model_config, "hidden_size")
    attention_heads = _positive_model_int(model_config, "num_attention_heads")
    layers = _positive_model_int(model_config, "num_hidden_layers")

    explicit_head_dim = model_config.get("head_dim")
    if explicit_head_dim is None:
        if hidden_size % attention_heads:
            raise ConfigError(
                "Hugging Face hidden_size must be divisible by num_attention_heads when "
                "head_dim is omitted: "
                f"hidden_size={hidden_size}, num_attention_heads={attention_heads}"
            )
        head_dim = hidden_size // attention_heads
    else:
        head_dim = _positive_model_int(model_config, "head_dim")

    if model_config.get("num_key_value_heads") is None:
        kv_heads = attention_heads
    else:
        kv_heads = _positive_model_int(model_config, "num_key_value_heads")
    if kv_heads > attention_heads or attention_heads % kv_heads:
        raise ConfigError(
            "Hugging Face num_key_value_heads must divide num_attention_heads: "
            f"num_attention_heads={attention_heads}, num_key_value_heads={kv_heads}"
        )

    max_positions = None
    if model_config.get("max_position_embeddings") is not None:
        max_positions = _positive_model_int(model_config, "max_position_embeddings")
    return {
        "hidden_size": hidden_size,
        "attention_heads": attention_heads,
        "layers": layers,
        "head_dim": head_dim,
        "kv_heads": kv_heads,
        "max_position_embeddings": max_positions,
    }


def _validate_model_args(
    model_config: dict[str, Any],
    model_args_file: str,
    *,
    derived_head_dim: int,
    derived_kv_heads: int,
) -> dict[str, int | float]:
    flags = _flag_values(_model_args(model_args_file))
    comparisons = (
        ("num_hidden_layers", "--num-layers", int),
        ("hidden_size", "--hidden-size", int),
        ("intermediate_size", "--ffn-hidden-size", int),
        ("num_attention_heads", "--num-attention-heads", int),
        ("num_key_value_heads", "--num-query-groups", int),
        ("head_dim", "--kv-channels", int),
        ("rope_theta", "--rotary-base", float),
        ("vocab_size", "--vocab-size", int),
        ("rms_norm_eps", "--norm-epsilon", float),
    )
    resolved: dict[str, int | float] = {}
    mismatches = []
    for config_key, flag, converter in comparisons:
        expected = model_config.get(config_key)
        actual = flags.get(flag)
        if expected is None:
            continue
        if actual in {None, True}:
            mismatches.append(f"{flag} is missing but HF {config_key}={expected}")
            continue
        try:
            expected_value = converter(expected)
            actual_value = converter(actual)
        except (TypeError, ValueError):
            mismatches.append(
                f"{flag}={actual!r} or HF {config_key}={expected!r} is not a valid "
                f"{converter.__name__}"
            )
            continue
        resolved[flag] = actual_value
        if expected_value != actual_value:
            mismatches.append(f"{flag}={actual_value} but HF {config_key}={expected_value}")
    # Some HF families omit these values because they are derivable. If a
    # model-args file states them explicitly, still prove that they agree.
    for config_key, flag, expected in (
        ("head_dim", "--kv-channels", derived_head_dim),
        ("num_key_value_heads", "--num-query-groups", derived_kv_heads),
    ):
        actual = flags.get(flag)
        if model_config.get(config_key) is not None or actual in {None, True}:
            continue
        try:
            actual_value = int(actual)
        except (TypeError, ValueError):
            mismatches.append(f"{flag}={actual!r} is not a valid integer")
            continue
        resolved[flag] = actual_value
        if actual_value != expected:
            mismatches.append(f"{flag}={actual_value} but derived HF {config_key}={expected}")
    if mismatches:
        raise ConfigError(
            "Megatron model arguments do not match the Hugging Face checkpoint: "
            + "; ".join(mismatches)
        )
    return resolved


def _model_metadata(
    checkpoint: str, precision: str, model_args_file: str | None = None
) -> dict[str, Any]:
    root = Path(checkpoint)
    config_path = root / "config.json"
    try:
        model_config = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"Model config is missing: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Model config is not valid JSON: {config_path}") from exc
    if not isinstance(model_config, dict):
        raise ConfigError(f"Model config must contain a JSON object: {config_path}")
    geometry = _decoder_geometry(model_config)
    architecture = {}
    if model_args_file:
        architecture = _validate_model_args(
            model_config,
            model_args_file,
            derived_head_dim=int(geometry["head_dim"]),
            derived_kv_heads=int(geometry["kv_heads"]),
        )

    weight_files = _checkpoint_weight_files(root)
    if not weight_files:
        raise ConfigError(
            f"No safetensor weights found under {root}; exact parameter metadata is required "
            "for the pre-submit OOM guard"
        )
    checkpoint_weight_bytes = sum(path.stat().st_size for path in weight_files)
    parameter_count = _safetensor_parameter_count(weight_files)
    if parameter_count <= 0:
        raise ConfigError(f"Safetensor checkpoint has no parameters: {root}")
    dtype_bytes = _dtype_bytes(precision)
    weight_bytes = parameter_count * dtype_bytes
    hidden_size = int(geometry["hidden_size"])
    attention_heads = int(geometry["attention_heads"])
    head_dim = int(geometry["head_dim"])
    kv_heads = int(geometry["kv_heads"])
    layers = int(geometry["layers"])
    kv_bytes_per_token = layers * kv_heads * head_dim * 2 * dtype_bytes
    return {
        "model_type": model_config.get("model_type"),
        "dtype": precision,
        "dtype_bytes": dtype_bytes,
        "parameter_count": parameter_count,
        "weight_bytes": weight_bytes,
        "checkpoint_weight_bytes": checkpoint_weight_bytes,
        "layers": layers,
        "hidden_size": hidden_size,
        "attention_heads": attention_heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": geometry["max_position_embeddings"],
        "kv_bytes_per_token": kv_bytes_per_token,
        "validated_megatron_architecture": architecture,
    }


def build_resource_plan(config: dict[str, Any]) -> dict[str, Any]:
    runtime = config["runtime"]
    topology = config["topology"]
    training = config["training"]
    rollout = config["rollout"]
    metadata = _model_metadata(
        config["model"]["hf_checkpoint"],
        str(training["precision"]),
        config["model"]["model_args_file"],
    )
    model_context_limit = metadata.get("max_position_embeddings")
    if model_context_limit is not None and int(training["max_seq_length"]) > int(
        model_context_limit
    ):
        raise ConfigError(
            f"training.max_seq_length={training['max_seq_length']} exceeds the model's "
            f"max_position_embeddings={model_context_limit}"
        )

    generated_samples = int(rollout["batch_size"]) * int(rollout["samples_per_prompt"])
    synthetic_aux_rows_upper = generated_samples if config["objective"]["kind"] != "grpo" else 0
    training_rows_upper = generated_samples + synthetic_aux_rows_upper
    generated_tokens_upper = training_rows_upper * int(training["max_seq_length"])
    actor_dp = int(topology["data_parallel"])
    world_model_parallel = (
        int(topology["tensor_parallel"])
        * int(topology["pipeline_parallel"])
        * int(topology["context_parallel"])
    )
    parameter_shard_parallel = int(topology["tensor_parallel"]) * int(topology["pipeline_parallel"])
    actor_steps = generated_samples // int(training["global_batch_size"])
    behavior_correction_effective = (
        str(training["async_behavior_correction"])
        if (
            config["runtime"]["mode"] in {"async_pipeline", "fully_async"}
            or (config["objective"]["kind"] in {"grpo", "grpo_udrl"} and actor_steps > 1)
        )
        else "none"
    )
    computes_advantages = config["objective"]["kind"] in {"grpo", "grpo_udrl"}
    resident_bytes_per_token = 8 + 4  # token ids and the ordinary loss mask
    if config["objective"]["kind"] != "grpo":
        resident_bytes_per_token += 4  # optional source-only advantage mask
    if computes_advantages:
        if behavior_correction_effective == "rollout_logprobs":
            resident_bytes_per_token += 4
        else:
            resident_bytes_per_token += 4  # actor-scored old-policy log probs
        if behavior_correction_effective == "tis":
            resident_bytes_per_token += 4
        resident_bytes_per_token += 8  # advantages and returns
        if str(training["algorithm"]) == "ppo":
            resident_bytes_per_token += 4  # critic values shipped to the actor
    if config["objective"]["kl"]["enabled"]:
        resident_bytes_per_token += 4
    resident_rows_per_actor_rank = math.ceil(training_rows_upper / actor_dp)
    resident_rollout_data_bytes = (
        resident_rows_per_actor_rank * int(training["max_seq_length"]) * resident_bytes_per_token
    )
    dynamic_microbatches_upper = math.ceil(
        generated_tokens_upper
        / (int(training["max_tokens_per_gpu"]) * actor_dp * int(topology["context_parallel"]))
    )

    weight_bytes = int(metadata["weight_bytes"])
    # Context parallelism shards sequence activations, not dense parameters.
    actor_model_shard = weight_bytes / parameter_shard_parallel
    optimizer_is_distributed = str(training["optimizer"]) == "adam"
    optimizer_shard = (
        6 * actor_model_shard / actor_dp if optimizer_is_distributed else 8 * actor_model_shard
    )
    actor_static = 2 * actor_model_shard + optimizer_shard
    if config["objective"]["kl"]["enabled"]:
        actor_static += actor_model_shard
    activation_bytes = (
        int(training["max_tokens_per_gpu"])
        * int(metadata["hidden_size"])
        * math.ceil(int(metadata["layers"]) / int(topology["pipeline_parallel"]))
        * 16
        * int(metadata["dtype_bytes"])
        / 2
    )
    offload_setting = training["offload_train"]
    offload_train_effective = offload_setting is True or (
        offload_setting == "auto" and training["algorithm"] == "ppo"
    )
    critic_static = 0.0
    if training["algorithm"] == "ppo":
        critic_static = 2 * actor_model_shard + optimizer_shard
    actor_resident = (
        actor_static + critic_static
        if critic_static and not offload_train_effective
        else max(actor_static, critic_static)
    )
    actor_estimate = (actor_resident + activation_bytes + resident_rollout_data_bytes) * 1.20

    rollout_tp = int(topology["rollout_gpus_per_engine"])
    rollout_model_shard = weight_bytes / rollout_tp
    rollout_kv_shard = (
        int(rollout["max_total_tokens"]) * int(metadata["kv_bytes_per_token"]) / rollout_tp
    )
    rollout_estimate = (rollout_model_shard + rollout_kv_shard + 4 * GIB) * 1.15

    gpu_capacity = float(runtime["gpu_memory_gib"]) * GIB
    safe_capacity = gpu_capacity * float(runtime["gpu_memory_safety_fraction"])
    failures = []
    if weight_bytes and actor_estimate > safe_capacity:
        failures.append(
            f"actor estimate {actor_estimate / GIB:.1f} GiB exceeds safe GPU budget "
            f"{safe_capacity / GIB:.1f} GiB"
        )
    if weight_bytes and rollout_estimate > safe_capacity:
        failures.append(
            f"rollout estimate {rollout_estimate / GIB:.1f} GiB exceeds safe GPU budget "
            f"{safe_capacity / GIB:.1f} GiB"
        )
    if failures:
        raise ConfigError("OOM guard rejected the resource plan: " + "; ".join(failures))

    return {
        "model": metadata,
        "batching": {
            "algorithm": str(training["algorithm"]),
            "prompts_per_rollout": int(rollout["batch_size"]),
            "samples_per_prompt": int(rollout["samples_per_prompt"]),
            "generated_samples_per_rollout": generated_samples,
            "synthetic_aux_rows_upper_per_rollout": synthetic_aux_rows_upper,
            "training_rows_upper_per_rollout": training_rows_upper,
            "global_batch_size": int(training["global_batch_size"]),
            "optimizer_steps_per_rollout": actor_steps,
            "behavior_policy_correction": behavior_correction_effective,
            "max_tokens_per_actor_gpu_microbatch": int(training["max_tokens_per_gpu"]),
            "worst_case_dynamic_microbatches_per_rollout": dynamic_microbatches_upper,
            "global_batch_changes_activation_peak": False,
            "global_batch_changes_resident_data_memory": True,
            "train_model_offload_setting": offload_setting,
            "train_model_offload_effective": offload_train_effective,
            "optimizer_state_is_distributed": optimizer_is_distributed,
        },
        "topology": {
            "actor_gpus": int(topology["actor_gpus"]),
            "actor_data_parallel": actor_dp,
            "actor_world_model_parallel": world_model_parallel,
            "actor_parameter_shard_parallel": parameter_shard_parallel,
            "rollout_gpus": int(topology["rollout_gpus"]),
            "rollout_workers_active": not bool(runtime["train_only_replay"]),
            "rollout_engines": int(topology["rollout_engines"]),
            "rollout_tensor_parallel": rollout_tp,
            "rollout_cuda_graph_max_batch_size": int(rollout["cuda_graph_max_batch_size"]),
            "separation": topology["separation"],
        },
        "memory": {
            "rollout_dtype": str(rollout["dtype"]),
            "configured_gpu_capacity_gib": gpu_capacity / GIB,
            "safe_gpu_budget_gib": safe_capacity / GIB,
            "estimated_actor_peak_gib": actor_estimate / GIB,
            "actor_model_shard_gib": actor_model_shard / GIB,
            "resident_training_data_upper_gib_per_actor_rank": (resident_rollout_data_bytes / GIB),
            "resident_training_data_bytes_per_max_length_token": (resident_bytes_per_token),
            "estimated_rollout_peak_gib": rollout_estimate / GIB,
            "rollout_kv_cache_gib_per_engine": (
                int(rollout["max_total_tokens"]) * int(metadata["kv_bytes_per_token"])
            )
            / GIB,
            "guard_passed": not failures,
            "estimate_is_conservative": True,
        },
    }


def write_resource_plan(config: dict[str, Any]) -> dict[str, Any]:
    plan = build_resource_plan(config)
    output = Path(config["run"]["root"]) / "resource_plan.json"
    output.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return plan
