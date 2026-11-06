from __future__ import annotations

import hashlib
from importlib import metadata as importlib_metadata
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
from typing import Any

from ifm_miles.miles_runtime.config import ConfigError


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_OWNED_EXTRA_FLAGS = {
    "--actor-num-gpus-per-node",
    "--actor-num-nodes",
    "--advantage-estimator",
    "--async-data-buffer-capacity-factor",
    "--async-max-concurrent-samples",
    "--attention-backend",
    "--balance-data",
    "--bf16",
    "--calculate-per-token-loss",
    "--colocate",
    "--context-parallel-size",
    "--critic-num-gpus-per-node",
    "--critic-num-nodes",
    "--critic-load",
    "--critic-lr",
    "--critic-lr-warmup-iters",
    "--critic-save",
    "--custom-convert-samples-to-train-data-path",
    "--custom-generate-function-path",
    "--custom-loss-function-path",
    "--custom-megatron-before-train-step-hook-path",
    "--disable-compute-advantages-and-returns",
    "--disable-grpo-std-normalization",
    "--disable-rewards-normalization",
    "--disable-rollout-trim-samples",
    "--disable-wandb-random-suffix",
    "--debug-rollout-only",
    "--debug-train-only",
    "--dump-details",
    "--entropy-coef",
    "--eps-clip",
    "--eps-clip-c",
    "--eps-clip-high",
    "--expert-model-parallel-size",
    "--expert-tensor-parallel-size",
    "--eval-num-gpus",
    "--eval-num-gpus-per-engine",
    "--fp16",
    "--fully-async",
    "--gamma",
    "--global-batch-size",
    "--hf-checkpoint",
    "--ifm-runtime-config",
    "--input-key",
    "--keep-old-actor",
    "--kl-loss-coef",
    "--kl-loss-type",
    "--lambd",
    "--load",
    "--log-probs-chunk-size",
    "--loss-type",
    "--max-weight-staleness",
    "--max-tokens-per-gpu",
    "--megatron-to-hf-mode",
    "--metadata-key",
    "--n-samples-per-prompt",
    "--no-offload-train",
    "--normalize-advantages",
    "--num-critic-only-steps",
    "--num-gpus-per-node",
    "--num-rollout",
    "--num-steps-per-rollout",
    "--use-rollout-entropy",
    "--offload",
    "--offload-train",
    "--pause-generation-mode",
    "--pipeline-model-parallel-size",
    "--prompt-data",
    "--recompute-granularity",
    "--recompute-method",
    "--recompute-num-layers",
    "--ref-load",
    "--rollout-batch-size",
    "--rollout-max-context-len",
    "--rollout-max-prompt-len",
    "--rollout-max-response-len",
    "--rollout-external",
    "--rollout-external-engine-addrs",
    "--rollout-num-gpus",
    "--rollout-num-gpus-per-engine",
    "--rollout-seed",
    "--rollout-shuffle",
    "--rollout-submission-granularity",
    "--rollout-temperature",
    "--rollout-top-k",
    "--rollout-top-p",
    "--save",
    "--save-interval",
    "--seq-length",
    "--sequence-parallel",
    "--sglang-cuda-graph-max-bs-decode",
    "--sglang-disable-cuda-graph",
    "--sglang-dtype",
    "--sglang-max-running-requests",
    "--sglang-max-total-tokens",
    "--sglang-mem-fraction-static",
    "--sglang-router-policy",
    "--sglang-server-concurrency",
    "--start-rollout-id",
    "--tensor-model-parallel-size",
    "--tis-clip",
    "--tis-clip-low",
    "--transformer-impl",
    "--update-weight-transfer-mode",
    "--use-kl-loss",
    "--use-rollout-logprobs",
    "--use-tis",
    "--use-wandb",
    "--value-clip",
    "--wandb-dir",
    "--wandb-group",
    "--wandb-mode",
    "--wandb-project",
    "--wandb-team",
}


def _flag(argv: list[str], name: str, value: Any | None = None) -> None:
    argv.append(name)
    if value is not None:
        argv.append(str(value))


def _append_extra_miles_args(argv: list[str], extra: list[Any]) -> None:
    managed = {value.split("=", 1)[0] for value in argv if value.startswith("--")}
    for value in extra:
        token = str(value)
        if token.startswith("--"):
            name = token.split("=", 1)[0]
            positive_alias = f"--{name[5:]}" if name.startswith("--no-") else None
            if (
                name in managed
                or name in CONFIG_OWNED_EXTRA_FLAGS
                or positive_alias in managed
                or positive_alias in CONFIG_OWNED_EXTRA_FLAGS
            ):
                raise ConfigError(
                    f"extra_miles_args cannot override config-owned flag {name}; "
                    "set its typed YAML field instead"
                )
    argv.extend(str(value) for value in extra)


def _extra_has_flag(extra: list[Any], name: str) -> bool:
    return any(
        str(value).startswith("--") and str(value).split("=", 1)[0] == name for value in extra
    )


def _model_args(path: str) -> list[str]:
    script = 'source "$1"; printf "%s\\0" "${MODEL_ARGS[@]}"'
    result = subprocess.run(
        ["bash", "-c", script, "bash", path],
        check=True,
        capture_output=True,
    )
    return [item.decode("utf-8") for item in result.stdout.split(b"\0") if item]


def _validate_model_arg_ownership(model_args: list[str]) -> None:
    for token in model_args:
        if not token.startswith("--"):
            continue
        name = token.split("=", 1)[0]
        positive_alias = f"--{name[5:]}" if name.startswith("--no-") else None
        if name in CONFIG_OWNED_EXTRA_FLAGS or positive_alias in CONFIG_OWNED_EXTRA_FLAGS:
            raise ConfigError(
                f"model.model_args_file contains config-owned flag {name}; "
                "model arguments may describe architecture only"
            )


def _checkpoint_iteration(directory: Path) -> int | None:
    tracker = directory / "latest_checkpointed_iteration.txt"
    try:
        value = tracker.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    return int(value) if value.isdigit() else None


def _has_checkpoint(directory: Path) -> bool:
    iteration = _checkpoint_iteration(directory)
    if iteration is None or not directory.is_dir():
        return False
    for candidate in directory.glob("iter_*"):
        suffix = candidate.name.removeprefix("iter_")
        if (
            suffix.isdigit()
            and int(suffix) == iteration
            and candidate.is_dir()
            and not candidate.is_symlink()
            and (candidate / ".metadata").is_file()
        ):
            return True
    return False


def select_load_path(config: dict[str, Any]) -> str:
    checkpoint = config["checkpoint"]
    resume = checkpoint["resume"]
    checkpoint_dir = Path(checkpoint["directory"])
    if resume == "auto":
        return (
            str(checkpoint_dir)
            if _has_checkpoint(checkpoint_dir)
            else config["model"]["initial_load"]
        )
    if resume in {False, "never", "off", None}:
        return config["model"]["initial_load"]
    if resume in {True, "required", "on"}:
        if not _has_checkpoint(checkpoint_dir):
            raise FileNotFoundError(
                f"Resume requested but no checkpoint is present in {checkpoint_dir}"
            )
        return str(checkpoint_dir)
    candidate = Path(os.path.expandvars(str(resume))).expanduser().resolve()
    if not _has_checkpoint(candidate):
        raise FileNotFoundError(
            f"Explicit resume directory has no committed checkpoint: {candidate}"
        )
    return str(candidate)


def select_start_rollout_id(config: dict[str, Any], load_path: str) -> int | None:
    value = config["checkpoint"]["start_rollout_id"]
    if value != "auto":
        return None if value is None else int(value)

    checkpoint_dir = Path(config["checkpoint"]["directory"]).resolve()
    selected = Path(load_path).resolve()
    return None if selected == checkpoint_dir and _has_checkpoint(checkpoint_dir) else 0


def select_critic_load_path(config: dict[str, Any], actor_load_path: str) -> str:
    critic = config["training"]["critic"]
    if critic["load"]:
        return str(critic["load"])

    checkpoint_dir = Path(config["checkpoint"]["directory"]).resolve()
    actor_load = Path(actor_load_path).resolve()
    if actor_load == checkpoint_dir and _has_checkpoint(checkpoint_dir):
        critic_checkpoint = Path(critic["save"])
        if not _has_checkpoint(critic_checkpoint):
            raise FileNotFoundError(
                "PPO actor resume checkpoint exists but the matching critic checkpoint is missing: "
                f"{critic_checkpoint}"
            )
        actor_iteration = _checkpoint_iteration(checkpoint_dir)
        critic_iteration = _checkpoint_iteration(critic_checkpoint)
        if actor_iteration != critic_iteration:
            raise RuntimeError(
                "PPO actor and critic checkpoints are at different iterations: "
                f"actor={actor_iteration}, critic={critic_iteration}"
            )
        return str(critic_checkpoint)
    return actor_load_path


def runtime_environment(config: dict[str, Any]) -> dict[str, str]:
    runtime = config["runtime"]
    logging = config["logging"]
    verification = config["verification"]
    run_cache_id = hashlib.sha256(str(config["run"]["root"]).encode("utf-8")).hexdigest()[:16]
    triton_cache_dir = f"/tmp/ifm_miles_triton/{run_cache_id}"
    roots = [
        *([runtime["source_snapshot"]] if runtime.get("source_snapshot") else []),
        str(PROJECT_ROOT),
        runtime["python_overlay"],
        runtime["miles_root"],
        str(Path(runtime["sglang_root"]) / "python"),
        runtime["megatron_root"],
    ]
    return {
        "PYTHONPATH": ":".join(roots),
        "MILES_EXPERIMENTAL_ROLLOUT_REFACTOR": "1",
        "IFM_MATH_VERIFY_WORKERS": str(verification["workers"]),
        "IFM_MATH_VERIFY_TASKS_PER_CHILD": str(verification["tasks_per_child"]),
        "IFM_MATH_VERIFY_OVERALL_TIMEOUT_SECONDS": str(verification["timeout_seconds"]),
        "PYTHONUNBUFFERED": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONSAFEPATH": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "1"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "1"),
        "CUDA_DEVICE_MAX_CONNECTIONS": os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "1"),
        "NCCL_NVLS_ENABLE": os.environ.get("NCCL_NVLS_ENABLE", "1"),
        "RAY_DEDUP_LOGS": "0",
        # Triton's compile-time atomic renames are unreliable on shared Weka.
        "TRITON_CACHE_DIR": triton_cache_dir,
        "WANDB_MODE": str(logging["wandb_mode"]),
        "WANDB_DIR": str(logging["wandb_directory"]),
        "WANDB_DATA_DIR": str(Path(logging["wandb_directory"]) / "data"),
        "WANDB_CACHE_DIR": str(Path(logging["wandb_directory"]) / "cache"),
    }


def train_script(config: dict[str, Any]) -> str:
    name = "train.py" if config["runtime"]["mode"] == "sync" else "train_async.py"
    return str(Path(config["runtime"]["miles_root"]) / name)


def build_train_argv(config: dict[str, Any]) -> list[str]:
    runtime = config["runtime"]
    topology = config["topology"]
    model = config["model"]
    data = config["data"]
    training = config["training"]
    rollout = config["rollout"]
    objective = config["objective"]
    checkpoint = config["checkpoint"]
    logging = config["logging"]
    resolved_config = config["resolved_config_path"]

    load_path = select_load_path(config)
    checkpoint_dir = Path(checkpoint["directory"]).resolve()
    is_checkpoint_resume = Path(load_path).resolve() == checkpoint_dir and _has_checkpoint(
        checkpoint_dir
    )
    argv = [runtime["python"], train_script(config)]
    model_args = _model_args(model["model_args_file"])
    _validate_model_arg_ownership(model_args)
    argv.extend(model_args)

    for name, value in (
        ("--actor-num-nodes", topology["actor_nodes"]),
        ("--actor-num-gpus-per-node", topology["actor_gpus_per_node"]),
        ("--num-gpus-per-node", runtime["gpus_per_node"]),
        ("--rollout-num-gpus", topology["rollout_gpus"]),
        ("--rollout-num-gpus-per-engine", topology["rollout_gpus_per_engine"]),
        ("--tensor-model-parallel-size", topology["tensor_parallel"]),
        ("--pipeline-model-parallel-size", topology["pipeline_parallel"]),
        ("--context-parallel-size", topology["context_parallel"]),
        ("--expert-model-parallel-size", topology["expert_parallel"]),
        ("--expert-tensor-parallel-size", topology["expert_tensor_parallel"]),
        ("--update-weight-transfer-mode", topology["weight_transfer"]),
    ):
        _flag(argv, name, value)

    for name, value in (
        ("--hf-checkpoint", model["hf_checkpoint"]),
        ("--load", load_path),
        ("--save", checkpoint["directory"]),
        ("--save-interval", checkpoint["save_interval"]),
        ("--megatron-to-hf-mode", model["megatron_to_hf_mode"]),
    ):
        _flag(argv, name, value)
    if (start_rollout_id := select_start_rollout_id(config, load_path)) is not None:
        _flag(argv, "--start-rollout-id", start_rollout_id)
    if objective["kl"]["enabled"]:
        _flag(argv, "--ref-load", model["ref_load"])

    for name, value in (
        ("--prompt-data", data["prompt_jsonl"]),
        ("--input-key", data["input_key"]),
        ("--metadata-key", data["metadata_key"]),
        ("--rollout-seed", config["run"]["seed"]),
        ("--num-rollout", training["num_rollouts"]),
        ("--rollout-batch-size", rollout["batch_size"]),
        ("--n-samples-per-prompt", rollout["samples_per_prompt"]),
        ("--rollout-max-response-len", rollout["max_response_length"]),
        ("--rollout-max-context-len", training["max_seq_length"]),
        ("--rollout-max-prompt-len", training["max_seq_length"] - rollout["max_response_length"]),
        ("--rollout-temperature", rollout["temperature"]),
        ("--rollout-top-p", rollout["top_p"]),
        ("--rollout-top-k", rollout["top_k"]),
        ("--global-batch-size", training["global_batch_size"]),
        ("--num-steps-per-rollout", training["num_steps_per_rollout"]),
        ("--custom-generate-function-path", "ifm_miles.miles_runtime.generate.generate"),
        (
            "--custom-rollout-log-function-path",
            "ifm_miles.miles_runtime.rollout_logging.log_rollout_data",
        ),
        ("--ifm-runtime-config", resolved_config),
    ):
        _flag(argv, name, value)
    if rollout["shuffle"]:
        _flag(argv, "--rollout-shuffle")
    _flag(argv, "--log-passrate")

    for name, value in (
        ("--sglang-router-policy", rollout["router_policy"]),
        ("--sglang-server-concurrency", rollout["server_concurrency"]),
        ("--sglang-dtype", rollout["dtype"]),
        ("--sglang-mem-fraction-static", rollout["mem_fraction_static"]),
        ("--sglang-max-total-tokens", rollout["max_total_tokens"]),
        ("--sglang-max-running-requests", rollout["max_running_requests"]),
    ):
        _flag(argv, name, value)
    if not rollout["cuda_graph"]:
        _flag(argv, "--sglang-disable-cuda-graph")
    else:
        _flag(
            argv,
            "--sglang-cuda-graph-max-bs-decode",
            rollout["cuda_graph_max_batch_size"],
        )
    if rollout["submission_granularity"]:
        _flag(argv, "--rollout-submission-granularity", rollout["submission_granularity"])

    for name, value in (
        ("--advantage-estimator", training["algorithm"]),
        ("--entropy-coef", training["entropy_coefficient"]),
        ("--gamma", training["discount_factor"]),
        ("--lambd", training["gae_lambda"]),
        ("--tis-clip-low", training["tis_clip_low"]),
        ("--tis-clip", training["tis_clip_high"]),
        ("--max-tokens-per-gpu", training["max_tokens_per_gpu"]),
        ("--log-probs-chunk-size", training["log_probs_chunk_size"]),
        ("--seq-length", training["max_seq_length"]),
        ("--optimizer", training["optimizer"]),
        ("--lr", training["learning_rate"]),
        ("--min-lr", training["min_learning_rate"]),
        ("--lr-decay-style", training["lr_decay_style"]),
        ("--lr-warmup-fraction", training["lr_warmup_fraction"]),
        ("--weight-decay", training["weight_decay"]),
        ("--adam-beta1", training["adam_beta1"]),
        ("--adam-beta2", training["adam_beta2"]),
        ("--clip-grad", training["gradient_clip"]),
        ("--eps-clip", training["policy_clip_low"]),
        ("--eps-clip-high", training["policy_clip_high"]),
    ):
        _flag(argv, name, value)
    _flag(argv, "--use-dynamic-batch-size")
    if training["balance_data"]:
        _flag(argv, "--balance-data")
    if training["calculate_per_token_loss"]:
        _flag(argv, "--calculate-per-token-loss")
    if training["observe_training_entropy"]:
        # Miles computes and reports policy entropy during its native actor
        # scoring pass when this switch is enabled.
        _flag(argv, "--use-rollout-entropy")
    normalize_advantages = training["normalize_advantages"]
    if normalize_advantages == "auto":
        normalize_advantages = training["algorithm"] in {
            "reinforce_plus_plus",
            "reinforce_plus_plus_baseline",
        }
    if normalize_advantages:
        _flag(argv, "--normalize-advantages")
    if not training["rewards_normalization"]:
        _flag(argv, "--disable-rewards-normalization")
    if not training["grpo_std_normalization"]:
        _flag(argv, "--disable-grpo-std-normalization")
    if training["dual_clip"] is not None:
        _flag(argv, "--eps-clip-c", training["dual_clip"])
    if training["algorithm"] == "ppo":
        critic = training["critic"]
        critic_load = select_critic_load_path(config, load_path)
        for name, value in (
            ("--critic-load", critic_load),
            ("--critic-save", critic["save"]),
            ("--critic-lr", critic["learning_rate"]),
            ("--critic-lr-warmup-iters", critic["lr_warmup_iterations"]),
            ("--value-clip", critic["value_clip"]),
            ("--num-critic-only-steps", critic["critic_only_steps"]),
        ):
            if value is not None:
                _flag(argv, name, value)

    if objective["kl"]["enabled"]:
        _flag(argv, "--use-kl-loss")
        _flag(argv, "--kl-loss-coef", objective["kl"]["coefficient"])
        _flag(argv, "--kl-loss-type", objective["kl"]["type"])

    kind = objective["kind"]
    if kind == "grpo":
        _flag(argv, "--loss-type", "policy_loss")
    else:
        _flag(argv, "--disable-rollout-trim-samples")
        _flag(
            argv,
            "--custom-convert-samples-to-train-data-path",
            "ifm_miles.miles_runtime.conversion.convert_samples_to_train_data",
        )
        _flag(argv, "--loss-type", "custom_loss")
        loss_path = (
            "ifm_miles.miles_runtime.objectives.grpo_udrl_loss_function"
            if kind == "grpo_udrl"
            else "ifm_miles.miles_runtime.objectives.udrl_only_loss_function"
        )
        _flag(argv, "--custom-loss-function-path", loss_path)
        _flag(
            argv,
            "--custom-megatron-before-train-step-hook-path",
            "ifm_miles.miles_runtime.hooks.set_rollout_iteration",
        )
        if kind in {"udrl_wrong", "udrl_correct_wrong", "udrl_correct"}:
            _flag(argv, "--disable-compute-advantages-and-returns")

    mode = runtime["mode"]
    needs_behavior_correction = mode in {"async_pipeline", "fully_async"} or (
        kind in {"grpo", "grpo_udrl"} and int(training["num_steps_per_rollout"]) > 1
    )
    if needs_behavior_correction and training["async_behavior_correction"] != "none":
        correction_flag = {
            "tis": "--use-tis",
            "rollout_logprobs": "--use-rollout-logprobs",
            "old_actor": "--keep-old-actor",
        }[training["async_behavior_correction"]]
        _flag(argv, correction_flag)
    if mode in {"async_pipeline", "fully_async"}:
        _flag(argv, "--pause-generation-mode", "in_place")
    if mode == "fully_async":
        _flag(argv, "--fully-async")
        _flag(argv, "--max-weight-staleness", rollout["max_weight_staleness"])
        _flag(argv, "--async-data-buffer-capacity-factor", rollout["buffer_capacity_factor"])
        if rollout["async_max_concurrent_samples"] is not None:
            _flag(argv, "--async-max-concurrent-samples", rollout["async_max_concurrent_samples"])

    argv.extend(
        [
            "--transformer-impl",
            str(training["transformer_impl"]),
            f"--{training['precision']}",
            "--no-rope-fusion",
            "--no-persist-layer-norm",
            "--no-gradient-accumulation-fusion",
            "--no-masked-softmax-fusion",
            "--train-memory-margin-bytes",
            "0",
            "--attention-dropout",
            "0.0",
            "--hidden-dropout",
            "0.0",
            "--accumulate-allreduce-grads-in-fp32",
            "--attention-softmax-in-fp32",
        ]
    )
    if int(topology["tensor_parallel"]) > 1:
        _flag(argv, "--sequence-parallel")
    if training["attention_backend"]:
        _flag(argv, "--attention-backend", training["attention_backend"])
    if training["recompute_granularity"]:
        _flag(argv, "--recompute-granularity", training["recompute_granularity"])
        _flag(argv, "--recompute-method", training["recompute_method"])
        _flag(argv, "--recompute-num-layers", training["recompute_num_layers"])

    offload_train = training["offload_train"]
    if offload_train is True:
        _flag(argv, "--offload-train")
    elif offload_train is False:
        _flag(argv, "--no-offload-train")

    if logging["wandb"]:
        argv.extend(
            [
                "--use-wandb",
                "--wandb-mode",
                str(logging["wandb_mode"]),
                "--wandb-dir",
                str(logging["wandb_directory"]),
                "--wandb-project",
                str(logging["wandb_project"]),
                "--wandb-group",
                str(config["run"]["name"]),
                "--disable-wandb-random-suffix",
            ]
        )
        if logging["wandb_team"]:
            _flag(argv, "--wandb-team", logging["wandb_team"])
    if logging["dump_details"]:
        _flag(argv, "--dump-details", logging["dump_directory"])

    extra_miles_args = config.get("extra_miles_args", [])
    if is_checkpoint_resume and not _extra_has_flag(
        extra_miles_args, "--use-checkpoint-opt-param-scheduler"
    ):
        # Without this, Megatron can advance cosine decay by the resumed rollout
        # index instead of preserving the scheduler stored with the optimizer.
        _flag(argv, "--use-checkpoint-opt-param-scheduler")
    _append_extra_miles_args(argv, extra_miles_args)
    return argv


def command_string(argv: list[str]) -> str:
    return shlex.join(argv)


def write_manifest(
    config: dict[str, Any],
    argv: list[str],
    *,
    filename: str = "run_manifest.json",
    phase: str = "runtime",
) -> Path:
    root = Path(config["run"]["root"])
    path = root / filename
    resolved_config = Path(config["resolved_config_path"])
    prompt_snapshot = Path(config["data"]["prompt_jsonl"])

    def file_sha256(source: Path) -> str | None:
        if not source.is_file():
            return None
        digest = hashlib.sha256()
        with source.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
        return digest.hexdigest()

    runtimes = {}
    for name, checkout in (
        ("miles", config["runtime"]["miles_root"]),
        ("sglang", config["runtime"]["sglang_root"]),
        ("megatron", config["runtime"]["megatron_root"]),
    ):
        commit_result = subprocess.run(
            ["git", "-C", checkout, "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
        diff_result = subprocess.run(
            ["git", "-C", checkout, "diff", "--binary", "--no-ext-diff", "HEAD", "--"],
            check=False,
            capture_output=True,
        )
        status_result = subprocess.run(
            ["git", "-C", checkout, "status", "--short"],
            check=False,
            capture_output=True,
            text=True,
        )
        patch_path = None
        patch_sha256 = None
        if diff_result.returncode == 0 and diff_result.stdout:
            patch_dir = root / "runtime_patches"
            patch_dir.mkdir(parents=True, exist_ok=True)
            patch_file = patch_dir / f"{name}.patch"
            patch_file.write_bytes(diff_result.stdout)
            patch_path = str(patch_file)
            patch_sha256 = hashlib.sha256(diff_result.stdout).hexdigest()
        runtimes[name] = {
            "commit": commit_result.stdout.strip() if commit_result.returncode == 0 else None,
            "status": status_result.stdout.splitlines() if status_result.returncode == 0 else None,
            "patch": patch_path,
            "patch_sha256": patch_sha256,
        }
    package_versions = {}
    for package in ("torch", "ray", "sglang", "transformers", "wandb", "math-verify"):
        try:
            package_versions[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            package_versions[package] = None

    payload = {
        "phase": phase,
        "run_name": config["run"]["name"],
        "source_config": config["source_config_path"],
        "resolved_config": config["resolved_config_path"],
        "artifacts": {
            "resolved_config_sha256": file_sha256(resolved_config),
            "prompt_snapshot": str(prompt_snapshot),
            "prompt_snapshot_sha256": file_sha256(prompt_snapshot),
            "source_snapshot": config["runtime"].get("source_snapshot"),
            "source_snapshot_sha256": config["runtime"].get("source_snapshot_sha256"),
            "model_artifact_identities": config["runtime"].get("model_artifact_identities"),
        },
        "command": argv,
        "command_shell": command_string(argv),
        "load_path": select_load_path(config),
        "runtimes": runtimes,
        "topology": config["topology"],
        "runtime": {
            "execution": config["runtime"]["execution"],
            "partition": config["runtime"]["partition"],
            "qos": config["runtime"]["qos"],
            "container_image": config["runtime"]["container_image"],
            "container_image_digest": config["runtime"]["container_image_digest"],
            "container_image_sha256": config["runtime"]["container_image_sha256"],
            "container_mounts": config["runtime"]["container_mounts"],
            "container_readonly": config["runtime"]["container_readonly"],
            "source_snapshot": config["runtime"].get("source_snapshot"),
            "source_snapshot_sha256": config["runtime"].get("source_snapshot_sha256"),
            "checkout_identities": config["runtime"].get("checkout_identities"),
            "model_artifact_identities": config["runtime"].get("model_artifact_identities"),
        },
        "environment": {
            "python": platform.python_version(),
            "packages": package_versions,
        },
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
