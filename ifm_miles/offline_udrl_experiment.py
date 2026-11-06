"""Unified, resumable Slurm workflows for fixed and iterative offline UDRL SFT."""

from __future__ import annotations

from ifm_miles.paths import (
    PROJECT_ROOT as PORTABLE_PROJECT_ROOT,
    STORAGE_ROOT as PORTABLE_STORAGE_ROOT,
    DATA_ROOT as PORTABLE_DATA_ROOT,
    RUNTIME_PYTHON as PORTABLE_RUNTIME_PYTHON,
)

import argparse
import ast
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Iterable

from ifm_miles.math_passk import atomic_write_json
from ifm_miles.eval_llm_judge import JudgeOptions


PROJECT_ROOT_DEFAULT = str(PORTABLE_PROJECT_ROOT)
STORAGE_ROOT_DEFAULT = str(PORTABLE_STORAGE_ROOT)
SOURCE_PROTOCOL_HASH = "338fe2b2eb00ee36836c49d523cb407cf6323b2ac5a8a74a9a758a6666bd717b"
SOURCE_CORRECT_TAG = "This is a correct way to solve it. The solution has correct steps:"
SOURCE_WRONG_TAG = (
    "This is an incorrect way to solve it. The solution may have one or more incorrect steps:"
)
CORRECT_TAG = "Here is a correct way to solve it. The solution has correct steps:"
WRONG_TAG = (
    "Here is an incorrect way to solve it. The solution may have one or more incorrect steps:"
)
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
LOSS_RE = re.compile(r"(?:log_utils|model)\.py:\d+ - step (\d+): (\{.*'train/loss'.*\})")
LOSS_START_RE = re.compile(r"(?:log_utils|model)\.py:\d+ - step \d+: \{.*'train/loss'")
SRUN_LABEL_RE = re.compile(r"^\s*\d+:\s?")
ITERATIVE_WORKFLOWS = frozenset({"iterative_wrong", "iterative_correct", "iterative_mixed"})


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def env_int(name: str, default: int) -> int:
    return int(env(name, str(default)))


def env_float(name: str, default: float) -> float:
    return float(env(name, str(default)))


def is_iterative(workflow: str) -> bool:
    return workflow in ITERATIVE_WORKFLOWS


def describe_source(path: str, fallback: dict[str, Any] | None = None) -> dict[str, Any]:
    """Describe actual source bytes; historical hashes are only missing-file defaults."""
    source_path = Path(path)
    if not source_path.is_file():
        if fallback is not None:
            return {**fallback, "path": path}
        raise FileNotFoundError(source_path)
    digest = hashlib.sha256()
    counts = {"correct": 0, "wrong": 0}
    protocols: set[str] = set()
    tags: dict[str, str] = {}
    with source_path.open("rb") as handle:
        for line in handle:
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            outcome = row["outcome"]
            if outcome not in counts:
                raise ValueError(f"Unexpected outcome in {source_path}: {outcome}")
            counts[outcome] += 1
            protocols.add(row["protocol_hash"])
            tag = row["outcome_tag"]
            if outcome in tags and tags[outcome] != tag:
                raise ValueError(f"Mixed {outcome} source tags in {source_path}")
            tags[outcome] = tag
    if len(protocols) != 1 or not sum(counts.values()):
        raise ValueError(f"Expected nonempty, single-protocol source: {source_path}")
    return {
        "path": str(source_path),
        "sha256": digest.hexdigest(),
        "rows": sum(counts.values()),
        "correct_rows": counts["correct"],
        "wrong_rows": counts["wrong"],
        "protocol_hash": protocols.pop(),
        "source_tags": tags,
    }


def make_config(workflow: str, variant: str) -> dict[str, Any]:
    project = env("PROJECT_ROOT", PROJECT_ROOT_DEFAULT)
    storage = env("STORAGE_ROOT", STORAGE_ROOT_DEFAULT)
    dataset_root = env("DATASET_ROOT", str(PORTABLE_DATA_ROOT / "offline/math"))
    sources = {
        "wrong": {
            "path": f"{dataset_root}/offline_udrl_wrong_trainable.jsonl",
            "sha256": "8edc2edb9e9c74872b1aa6f78f7f49cb293e2f64ff2596f6d40cef128c878fe8",
            "rows": 1952,
            "correct_rows": 0,
            "wrong_rows": 1952,
        },
        "correct": {
            "path": f"{dataset_root}/offline_udrl_correct_1952_one_per_question_trainable.jsonl",
            "sha256": "cb47f5886cd011af459ef1a400dd7f9b683b43d469cd3ea1d4721aaea5a4e4fb",
            "rows": 1952,
            "correct_rows": 1952,
            "wrong_rows": 0,
        },
        "mixed": {
            "path": f"{dataset_root}/offline_udrl_correct_1952_and_wrong_1952_trainable.jsonl",
            "sha256": "e18c8ae00bc4a370c8787dea51ed755a31279a9e7bb34d33f02f2e3cf04134e2",
            "rows": 3904,
            "correct_rows": 1952,
            "wrong_rows": 1952,
        },
        "full_mixed": {
            "path": f"{dataset_root}/offline_udrl_correct_and_wrong_trainable.jsonl",
            "sha256": "e5ae521c5d89595263857157366b6565a2e6f0e4d49022622e3527620d4bd1c1",
            "rows": 94619,
            "correct_rows": 92667,
            "wrong_rows": 1952,
        },
    }
    source_key = {
        "iterative_wrong": "wrong",
        "iterative_correct": "correct",
        "iterative_mixed": "mixed",
        "full_mixed": "full_mixed",
    }.get(workflow, variant)
    for key in {source_key, "wrong"}:
        if key in sources:
            path = (
                env("SOURCE_JSONL", sources[key]["path"])
                if key == source_key
                else sources[key]["path"]
            )
            sources[key] = describe_source(path, sources[key])
    if workflow == "iterative_wrong":
        source = sources["wrong"]
        batch_size = env_int("TRAIN_BATCH_SIZE", 256)
        scheduled_rows = None
        wrong_per_batch = batch_size
        run_name = env(
            "RUN_NAME", "offline_udrl_wrong_iterative_regeneration_qwen3_4b_math7500_10epoch_v1"
        )
        rollout_shuffle = True
    elif workflow == "iterative_correct":
        source = sources["correct"]
        batch_size = env_int("TRAIN_BATCH_SIZE", 256)
        scheduled_rows = None
        wrong_per_batch = 0
        run_name = env(
            "RUN_NAME",
            "offline_udrl_correct_iterative_regeneration_qwen3_4b_math7500_10epoch_v1",
        )
        rollout_shuffle = True
    elif workflow == "iterative_mixed":
        source = sources["mixed"]
        batch_size = env_int("TRAIN_BATCH_SIZE", 256)
        if batch_size % 2:
            raise ValueError("Iterative mixed workflow requires an even TRAIN_BATCH_SIZE")
        scheduled_rows = None
        wrong_per_batch = env_int("WRONG_PER_BATCH", batch_size // 2)
        if wrong_per_batch != batch_size // 2:
            raise ValueError(
                "Iterative mixed workflow requires exactly half correct and half wrong per batch"
            )
        run_name = env(
            "RUN_NAME",
            "offline_udrl_balanced_mixed_iterative_regeneration_qwen3_4b_math7500_10epoch_v1",
        )
        rollout_shuffle = False
    elif workflow == "full_mixed":
        source = sources["full_mixed"]
        batch_size = env_int("TRAIN_BATCH_SIZE", 256)
        wrong_per_batch = env_int("WRONG_PER_BATCH", 6)
        batches = max(
            math.ceil(source["correct_rows"] / (batch_size - wrong_per_batch)),
            math.ceil(source["wrong_rows"] / wrong_per_batch),
        )
        scheduled_rows = batches * batch_size
        run_name = env("RUN_NAME", "offline_udrl_full_correct_wrong_qwen3_4b_math7500_10epoch_v1")
        rollout_shuffle = False
    elif workflow == "fixed":
        if variant not in {"wrong", "correct", "mixed"}:
            raise ValueError("Fixed workflow variant must be wrong, correct, or mixed")
        source = sources[variant]
        batch_size = env_int("TRAIN_BATCH_SIZE", 32)
        wrong_per_batch = {"wrong": batch_size, "correct": 0, "mixed": batch_size // 2}[variant]
        if variant == "mixed":
            if batch_size % 2:
                raise ValueError("Balanced mixed training needs an even batch size")
            scheduled_rows = (
                max(
                    math.ceil(source["correct_rows"] / (batch_size - wrong_per_batch)),
                    math.ceil(source["wrong_rows"] / wrong_per_batch),
                )
                * batch_size
            )
        else:
            scheduled_rows = math.ceil(source["rows"] / batch_size) * batch_size
        run_name = env("RUN_NAME", f"offline_udrl_{variant}_qwen3_4b_math7500_10epoch_v1")
        rollout_shuffle = variant != "mixed"
    else:
        raise ValueError(f"Unknown workflow: {workflow}")

    # A new dataset can bootstrap iterative wrong-only training from its own
    # verified base-model rollouts, without inheriting the MATH7500 source.
    if workflow == "iterative_wrong" and os.environ.get("INITIAL_WRONG_DATA"):
        source = {
            "path": env("INITIAL_WRONG_DATA", ""),
            "sha256": env("INITIAL_WRONG_SHA256", ""),
            "rows": env_int("INITIAL_WRONG_ROWS", 0),
            "correct_rows": 0,
            "wrong_rows": env_int("INITIAL_WRONG_ROWS", 0),
        }
        source = describe_source(source["path"], source)
        expected_sha = os.environ.get("INITIAL_WRONG_SHA256")
        if expected_sha and source["sha256"] != expected_sha:
            raise ValueError("INITIAL_WRONG_SHA256 does not match source bytes")

    correct_subset_rows = env_int("CORRECT_SUBSET_ROWS", 1952)
    if batch_size < 1:
        raise ValueError("TRAIN_BATCH_SIZE must be positive")
    if workflow == "iterative_correct" and correct_subset_rows < 1:
        raise ValueError("CORRECT_SUBSET_ROWS must be positive")
    if scheduled_rows is not None and (scheduled_rows < 1 or scheduled_rows % batch_size):
        raise ValueError("Training rows must be positive and divisible by TRAIN_BATCH_SIZE")
    if source["correct_rows"] and source["wrong_rows"]:
        if not 1 <= wrong_per_batch < batch_size:
            raise ValueError("Mixed workflows require 1 <= WRONG_PER_BATCH < TRAIN_BATCH_SIZE")

    run_root = env("RUN_ROOT", f"{storage}/runs/{run_name}")
    total_epochs = env_int("TOTAL_EPOCHS", 10)
    steps_per_epoch = scheduled_rows // batch_size if scheduled_rows is not None else None
    total_steps = total_epochs * steps_per_epoch if steps_per_epoch is not None else None
    source_tags = source.get("source_tags", {})
    train_nodes = env_int(
        "TRAIN_NODES", 4 if workflow != "fixed" else (1 if variant == "wrong" else 4)
    )
    train_start = env_int("TRAIN_NODE_OFFSET", 0)
    separate_eval = env("IFM_EVAL_HELD_ALLOCATION_JOB_ID", "") or env("EVAL_ALLOCATION_JSON", "")
    eval_start = env_int("EVAL_NODE_OFFSET", 0 if separate_eval else train_start + train_nodes)
    return {
        "workflow": workflow,
        "variant": variant,
        "project_root": project,
        "storage_root": storage,
        "run_name": run_name,
        "run_root": run_root,
        "base_model": env("BASE_MODEL", f"{storage}/models/Qwen3-4B-Instruct-2507"),
        "base_torch_dist": env(
            "BASE_TORCH_DIST",
            f"{storage}/checkpoints/qwen3_4b_instruct_2507_torch_dist",
        ),
        "miles_root": env("MILES_ROOT", f"{project}/third_party/miles_runtime_udrl_kl"),
        "megatron_root": env("MEGATRON_ROOT", f"{project}/third_party/Megatron-LM"),
        "model_args_file": env(
            "MODEL_ARGS_FILE", f"{project}/configs/model_args/qwen3_4b_instruct_2507.sh"
        ),
        "container_image": env(
            "CONTAINER_IMAGE", f"{storage}/containers/radixark-miles-cu12-9b8275d6.sqsh"
        ),
        "verifier_python": env("VERIFIER_PYTHON", "/usr/bin/python3"),
        "evaluation_grading": JudgeOptions.from_env().public(),
        "math500_data": env(
            "MATH500_DATA", str(PORTABLE_DATA_ROOT / "benchmarks/math500_test.jsonl")
        ),
        "math7500_data": env(
            "MATH7500_DATA", str(PORTABLE_DATA_ROOT / "benchmarks/math7500_train.jsonl")
        ),
        "allocation_json": env("ALLOCATION_JSON", ""),
        "allocation_lock": env("ALLOCATION_LOCK", f"{run_root}/allocation.lock"),
        "job_id": env("IFM_HELD_ALLOCATION_JOB_ID", env("SLURM_JOB_ID", "")),
        "source": source,
        "source_protocol_hash": env(
            "INITIAL_WRONG_PROTOCOL_HASH", source.get("protocol_hash", SOURCE_PROTOCOL_HASH)
        ),
        "source_correct_tag": env(
            "SOURCE_CORRECT_TAG", source_tags.get("correct", SOURCE_CORRECT_TAG)
        ),
        "source_wrong_tag": env("SOURCE_WRONG_TAG", source_tags.get("wrong", SOURCE_WRONG_TAG)),
        "selection_wrong_reference": {
            **sources["wrong"],
            "protocol_hash": sources["wrong"].get("protocol_hash", SOURCE_PROTOCOL_HASH),
            "wrong_tag": sources["wrong"].get("source_tags", {}).get("wrong", SOURCE_WRONG_TAG),
        },
        "correct_tag": env("CORRECT_TAG", CORRECT_TAG),
        "wrong_tag": env("WRONG_TAG", WRONG_TAG),
        "selection_seed": env_int("SELECTION_SEED", 42),
        "correct_subset_rows": correct_subset_rows,
        "batch_size": batch_size,
        "scheduled_rows": scheduled_rows,
        "wrong_per_batch": wrong_per_batch,
        "rollout_shuffle": rollout_shuffle,
        "steps_per_epoch": steps_per_epoch,
        "total_epochs": total_epochs,
        "start_epoch": env_int("START_EPOCH", 1),
        "end_epoch": env_int("END_EPOCH", total_epochs),
        "total_steps": total_steps,
        "lr_warmup_iters": (
            env_int("LR_WARMUP_ITERS", math.ceil(total_steps * 0.03))
            if total_steps is not None
            else None
        ),
        "max_seq_length": env_int("MAX_SEQ_LENGTH", 4096),
        "max_prompt_length": env_int("ROLLOUT_MAX_PROMPT_LEN", 2048),
        "max_tokens_per_gpu": env_int("MAX_TOKENS_PER_GPU", 32768),
        "learning_rate": env_float("LEARNING_RATE", 1e-6),
        "min_learning_rate": env_float("MIN_LEARNING_RATE", 1e-7),
        "rollout_seed": env_int("ROLLOUT_SEED", 42),
        "train_nodes": train_nodes,
        "train_node_offset": train_start,
        "eval_nodes": env_int("EVAL_NODES", 2),
        "eval_node_offset": eval_start,
        "gpus_per_node": env_int("GPUS_PER_NODE", 8),
        "eval_cpus_per_task": env_int("EVAL_CPUS_PER_TASK", 8),
        "eval_samples": env_int("EVAL_SAMPLES", 16),
        "eval_temperature": env_float("EVAL_TEMPERATURE", 1.0),
        "eval_top_p": env_float("EVAL_TOP_P", 0.95),
        "eval_top_k": env_int("EVAL_TOP_K", -1),
        "eval_seed": env_int("EVAL_SEED", 42),
        "eval_max_new_tokens": env_int("EVAL_MAX_NEW_TOKENS", 2048),
        "eval_max_model_len": env_int("EVAL_MAX_MODEL_LEN", 4096),
        "test_dataset_name": env("TEST_DATASET_NAME", "math500_test"),
        "train_dataset_name": env("TRAIN_DATASET_NAME", "math7500_train"),
        "test_eval_dir": env("TEST_EVAL_DIR", "math500"),
        "train_eval_dir": env("TRAIN_EVAL_DIR", "math7500_train"),
        "test_expected_rows": env_int("TEST_EXPECTED_ROWS", 500),
        "train_expected_rows": env_int("TRAIN_EXPECTED_ROWS", 7500),
        "eval_job_id": env("IFM_EVAL_HELD_ALLOCATION_JOB_ID", ""),
        "eval_allocation_json": env("EVAL_ALLOCATION_JSON", ""),
        "ood_eval_script": env("OOD_EVAL_SCRIPT", ""),
        "eval_problem_chunk_size": env_int("EVAL_PROBLEM_CHUNK_SIZE", 4),
        "eval_mem_fraction": env_float("EVAL_MEM_FRACTION", 0.85),
        "eval_max_total_tokens": env_int("EVAL_MAX_TOTAL_TOKENS", 262144),
        "eval_max_running_requests": env_int("EVAL_MAX_RUNNING_REQUESTS", 64),
        "eval_max_attempts": env_int("EVAL_MAX_ATTEMPTS", 3),
        "ray_port": env_int(
            "RAY_PORT",
            {
                "iterative_wrong": 6381,
                "full_mixed": 6382,
                "iterative_mixed": 6411,
                "iterative_correct": 6412,
            }.get(workflow, 6383),
        ),
        # Ray Jobs is submitted locally from the head node, so exposing the
        # dashboard on every interface is unnecessary.  Loopback also avoids
        # MetricsHead startup failures seen on some long-lived allocations.
        "ray_dashboard_host": env("RAY_DASHBOARD_HOST", "127.0.0.1"),
        "ray_dashboard_port": env_int(
            "RAY_DASHBOARD_PORT",
            {
                "iterative_wrong": 8267,
                "full_mixed": 8268,
                "iterative_mixed": 8291,
                "iterative_correct": 8292,
            }.get(workflow, 8269),
        ),
    }


def required_paths(config: dict[str, Any]) -> list[str]:
    paths = [
        config["source"]["path"],
        f"{config['base_model']}/config.json",
        config["base_torch_dist"],
        config["math500_data"],
        config["math7500_data"],
        f"{config['miles_root']}/train_async.py",
        config["model_args_file"],
        config["container_image"],
    ]
    if config["workflow"] == "iterative_correct":
        paths.append(config["selection_wrong_reference"]["path"])
    return paths


def resolve_allocation(config: dict[str, Any]) -> tuple[str, list[str]]:
    job_id = config["job_id"]
    allocation_path = Path(config["allocation_json"])
    if not job_id and allocation_path.is_file():
        job_id = str(json.loads(allocation_path.read_text())["job_id"])
    if not job_id:
        raise RuntimeError("Set IFM_HELD_ALLOCATION_JOB_ID or provide a valid allocation JSON")
    shown = subprocess.check_output(["scontrol", "show", "job", "-o", job_id], text=True)
    match = re.search(r"(?:^| )NodeList=([^ ]+)", shown)
    if not match or match.group(1) == "(null)":
        raise RuntimeError(f"Slurm job {job_id} has no live NodeList")
    hosts = subprocess.check_output(
        ["scontrol", "show", "hostnames", match.group(1)], text=True
    ).splitlines()
    return job_id, [host for host in hosts if host]


def task_environment(config: dict[str, Any]) -> dict[str, str]:
    pythonpath = ":".join(
        [
            config["project_root"],
            str(Path(config["project_root"]) / "third_party/python_overlay"),
            config["miles_root"],
            config["megatron_root"],
            os.environ.get("PYTHONPATH", ""),
        ]
    ).rstrip(":")
    return {
        "PYTHONPATH": pythonpath,
        "PYTHONUNBUFFERED": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }


def stream_command(command: list[str], log_path: Path, *, append: bool = False) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with log_path.open(mode, encoding="utf-8") as log:
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        result = process.wait()
    if result:
        raise subprocess.CalledProcessError(result, command)


def srun_prefix(config: dict[str, Any], job_id: str | None = None) -> list[str]:
    return [
        "srun",
        f"--jobid={job_id or config['job_id']}",
        "--overlap",
        "--kill-on-bad-exit=1",
        "--wait=0",
        "--unbuffered",
    ]


def container_args(config: dict[str, Any]) -> list[str]:
    return [
        f"--container-image={config['container_image']}",
        "--container-mounts="
        + ",".join(
            f"{p}:{p}"
            for p in dict.fromkeys(
                (config["project_root"], config["storage_root"], str(PORTABLE_DATA_ROOT))
            )
        ),
        f"--container-workdir={config['project_root']}",
        "--container-readonly",
        "--no-container-mount-home",
        "--no-container-entrypoint",
    ]


def worker_command(config: dict[str, Any], config_path: Path, *arguments: str) -> list[str]:
    assignments = [f"{key}={value}" for key, value in task_environment(config).items()]
    return [
        *container_args(config),
        "env",
        *assignments,
        "/usr/bin/python3",
        "-m",
        "ifm_miles.offline_udrl_experiment",
        arguments[0],
        "--config",
        str(config_path),
        *arguments[1:],
    ]


def run_one_node(
    config: dict[str, Any], config_path: Path, host: str, log_path: Path, *arguments: str
) -> None:
    job_id = config.get("eval_job_id") if host in config.get("eval_hosts", []) else config["job_id"]
    command = [
        *srun_prefix(config, job_id),
        "--nodes=1",
        "--ntasks=1",
        "--ntasks-per-node=1",
        "--cpus-per-task=8",
        f"--nodelist={host}",
        *worker_command(config, config_path, *arguments),
    ]
    stream_command(command, log_path)


def load_config(path: str) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise TypeError("Workflow config must be a JSON object")
    return config


def load_model_args(path: str) -> list[str]:
    script = 'source "$1"; printf "%s\\0" "${MODEL_ARGS[@]}"'
    output = subprocess.check_output(["bash", "-c", script, "_", path])
    return [item.decode() for item in output.split(b"\0") if item]


def ray_temp_dir(job_id: str, workflow: str, epoch: int, rank: int, rendezvous: Path) -> str:
    """Return a short, attempt-isolated Ray temp root for a training node."""
    attempt = hashlib.sha256(rendezvous.name.encode("utf-8")).hexdigest()[:8]
    job = hashlib.sha256(job_id.encode("utf-8")).hexdigest()[:6]
    workflow_id = {
        "iterative_wrong": "iw",
        "iterative_correct": "ic",
        "iterative_mixed": "im",
        "full_mixed": "fm",
    }.get(workflow, "fx")
    return f"/tmp/ifm_{job}_{workflow_id}_{epoch}_{rank}_{attempt}"


def ray_dashboard_host(config: dict[str, Any]) -> str:
    """Read the dashboard bind host while supporting pre-option configs."""
    return str(config.get("ray_dashboard_host", "127.0.0.1"))


def train_node(
    config: dict[str, Any],
    epoch: int,
    rendezvous: Path,
    head_host: str,
    prepared: str,
    epoch_plan_path: str,
) -> None:
    rank = int(os.environ.get("SLURM_PROCID", "0")) + int(
        os.environ.get("IFM_TRAIN_RANK_OFFSET", "0")
    )
    job_id = os.environ.get("SLURM_JOB_ID", config["job_id"])
    node_ip = subprocess.check_output(["hostname", "-I"], text=True).split()[0]
    run_root = Path(config["run_root"])
    epoch_plan = json.loads(Path(epoch_plan_path).read_text())
    os.environ.update(task_environment(config))
    os.environ.update(
        {
            "CUDA_DEVICE_MAX_CONNECTIONS": os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "1"),
            "NCCL_IBEXT_DISABLE": os.environ.get("NCCL_IBEXT_DISABLE", "1"),
            "NCCL_NVLS_ENABLE": os.environ.get("NCCL_NVLS_ENABLE", "1"),
            "NCCL_CUMEM_ENABLE": os.environ.get("NCCL_CUMEM_ENABLE", "1"),
            "PYTORCH_CUDA_ALLOC_CONF": os.environ.get(
                "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
            ),
            "RAY_DEDUP_LOGS": "0",
            "HF_HOME": str(run_root / "cache/huggingface"),
            "XDG_CACHE_HOME": str(run_root / "cache"),
        }
    )
    subprocess.run(["ray", "stop", "--force"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # A failed Ray dashboard can leave an unusable session under its temp
    # root.  The rendezvous name is unique per training attempt, so including
    # it prevents retries from inheriting stale dashboard/session state.
    temp_dir = ray_temp_dir(job_id, config["workflow"], epoch, rank, rendezvous)
    if rank == 0:
        ray_command = [
            "ray",
            "start",
            "--head",
            "--node-ip-address",
            node_ip,
            "--port",
            str(config["ray_port"]),
            "--num-gpus",
            str(config["gpus_per_node"]),
            "--temp-dir",
            temp_dir,
            "--disable-usage-stats",
            f"--dashboard-host={ray_dashboard_host(config)}",
            "--dashboard-port",
            str(config["ray_dashboard_port"]),
        ]
        subprocess.check_call(ray_command)
    else:
        ray_command = [
            "ray",
            "start",
            "--address",
            f"{head_host}:{config['ray_port']}",
            "--node-ip-address",
            node_ip,
            "--num-gpus",
            str(config["gpus_per_node"]),
            "--temp-dir",
            temp_dir,
            "--disable-usage-stats",
        ]
        for attempt in range(30):
            if subprocess.run(ray_command).returncode == 0:
                break
            if attempt == 29:
                raise RuntimeError(f"Ray worker {rank} could not join {head_host}")
            time.sleep(2)
    rendezvous.mkdir(parents=True, exist_ok=True)
    (rendezvous / f"node_{rank}.ready").touch()

    done = rendezvous / "training.done"
    if rank != 0:
        while not done.exists():
            time.sleep(5)
        subprocess.run(
            ["ray", "stop", "--force"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        return

    try:
        for _attempt in range(120):
            if len(list(rendezvous.glob("node_*.ready"))) == config["train_nodes"]:
                break
            time.sleep(2)
        else:
            raise RuntimeError("Not all Ray training nodes became ready")

        model_args = load_model_args(config["model_args_file"])
        runtime_env = {
            "env_vars": {
                key: os.environ[key]
                for key in (
                    "PYTHONPATH",
                    "CUDA_DEVICE_MAX_CONNECTIONS",
                    "NCCL_IBEXT_DISABLE",
                    "NCCL_NVLS_ENABLE",
                    "NCCL_CUMEM_ENABLE",
                    "PYTORCH_CUDA_ALLOC_CONF",
                    "TRANSFORMERS_OFFLINE",
                    "HF_HUB_OFFLINE",
                    "TOKENIZERS_PARALLELISM",
                    "HF_HOME",
                    "XDG_CACHE_HOME",
                )
            }
        }
        target_rollouts = int(epoch_plan["target_steps"])
        command = [
            "ray",
            "job",
            "submit",
            f"--address=http://127.0.0.1:{config['ray_dashboard_port']}",
            f"--runtime-env-json={json.dumps(runtime_env, separators=(',', ':'))}",
            "--",
            "/usr/bin/python3",
            f"{config['miles_root']}/train_async.py",
            "--actor-num-nodes",
            str(config["train_nodes"]),
            "--actor-num-gpus-per-node",
            str(config["gpus_per_node"]),
            "--num-gpus-per-node",
            str(config["gpus_per_node"]),
            *model_args,
            "--hf-checkpoint",
            config["base_model"],
            "--ref-load",
            config["base_torch_dist"],
            "--load",
            str(run_root / "checkpoints"),
            "--save",
            str(run_root / "checkpoints"),
            "--save-interval",
            str(target_rollouts),
            "--save-hf",
            str(run_root / "hf/rollout_{rollout_id}"),
            "--megatron-to-hf-mode",
            "raw",
            "--rollout-function-path",
            "ifm_miles.rollouts.pretokenized_sft_rollout.generate_rollout",
            "--prompt-data",
            prepared,
            "--input-key",
            "prompt",
            "--metadata-key",
            "metadata",
        ]
        if config["rollout_shuffle"]:
            command.append("--rollout-shuffle")
        command.extend(
            [
                "--rollout-seed",
                str(config["rollout_seed"]),
                "--num-rollout",
                str(target_rollouts),
                "--rollout-batch-size",
                str(config["batch_size"]),
                "--n-samples-per-prompt",
                "1",
                "--global-batch-size",
                str(config["batch_size"]),
                "--rollout-max-prompt-len",
                str(config["max_prompt_length"]),
                "--rollout-max-context-len",
                str(config["max_seq_length"]),
                "--seq-length",
                str(config["max_seq_length"]),
                "--loss-type",
                "sft_loss",
                "--calculate-per-token-loss",
                "--disable-compute-advantages-and-returns",
                "--debug-train-only",
                "--tensor-model-parallel-size",
                "1",
                "--pipeline-model-parallel-size",
                "1",
                "--context-parallel-size",
                "1",
                "--expert-model-parallel-size",
                "1",
                "--expert-tensor-parallel-size",
                "1",
                "--use-dynamic-batch-size",
                "--balance-data",
                "--max-tokens-per-gpu",
                str(config["max_tokens_per_gpu"]),
                "--optimizer",
                "adam",
                "--lr",
                str(config["learning_rate"]),
                "--min-lr",
                str(config["min_learning_rate"]),
                "--lr-decay-style",
                "cosine",
                "--lr-decay-iters",
                str(epoch_plan["projected_total_steps"]),
                "--lr-warmup-iters",
                str(epoch_plan["lr_warmup_iters"]),
                "--weight-decay",
                "0.0",
                "--adam-beta1",
                "0.9",
                "--adam-beta2",
                "0.95",
                "--clip-grad",
                "1.0",
                "--transformer-impl",
                "transformer_engine",
                "--bf16",
                "--no-rope-fusion",
                "--no-persist-layer-norm",
                "--no-gradient-accumulation-fusion",
                "--no-masked-softmax-fusion",
                "--attention-dropout",
                "0.0",
                "--hidden-dropout",
                "0.0",
                "--accumulate-allreduce-grads-in-fp32",
                "--attention-softmax-in-fp32",
                "--attention-backend",
                "flash",
                "--recompute-granularity",
                "full",
                "--recompute-method",
                "uniform",
                "--recompute-num-layers",
                "1",
                "--log-interval",
                "1",
                "--dump-details",
                str(run_root / "dump"),
            ]
        )
        if is_iterative(config["workflow"]):
            command.append("--override-opt-param-scheduler")
        else:
            command.append("--use-checkpoint-opt-param-scheduler")
        subprocess.check_call(command)
    finally:
        done.touch()
        time.sleep(5)
        subprocess.run(
            ["ray", "stop", "--force"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )


def eval_worker(
    config: dict[str, Any], epoch: int, eval_shards: int, attempt: int, epoch_plan_path: str
) -> None:
    shard_index = int(os.environ["SLURM_PROCID"]) + int(os.environ.get("IFM_EVAL_RANK_OFFSET", "0"))
    if not 0 <= shard_index < eval_shards:
        raise ValueError(f"Evaluation shard index {shard_index} outside {eval_shards} shards")
    local_index = int(os.environ.get("SLURM_LOCALID", shard_index % config["gpus_per_node"]))
    job_key = int(os.environ.get("SLURM_JOB_ID", config["job_id"]))
    port = (
        16000 + (job_key % 20) * 2048 + ((epoch - 1) % 10) * 192 + (attempt - 1) * 64 + local_index
    )
    epoch_plan = json.loads(Path(epoch_plan_path).read_text())
    rollout_id = int(epoch_plan["rollout_id"])
    model = Path(config["run_root"]) / f"hf/rollout_{rollout_id}"
    epoch_dir = Path(
        config.get("eval_output_root") or Path(config["run_root"]) / f"evals/epoch_{epoch:02d}"
    )
    os.environ.update(task_environment(config))
    os.environ["HF_HOME"] = str(Path(config["run_root"]) / "cache/huggingface")
    os.environ["XDG_CACHE_HOME"] = str(Path(config["run_root"]) / "cache")
    os.environ["IFM_MATH_VERIFY_INTERNAL_TIMEOUTS"] = "1"

    for dataset, name, relative, offset in (
        (
            config["math500_data"],
            config["test_dataset_name"],
            f"{config['test_eval_dir']}/shards",
            0,
        ),
        (
            config["math7500_data"],
            config["train_dataset_name"],
            f"{config['train_eval_dir']}/shards",
            32,
        ),
    ):
        scope = config.get("eval_dataset_scope", "all")
        if scope not in {"all", "train", "test"}:
            raise ValueError(f"Unknown evaluation dataset scope: {scope}")
        if scope == "train" and name != config["train_dataset_name"]:
            continue
        if scope == "test" and name != config["test_dataset_name"]:
            continue
        args = [
            "--model",
            str(model),
            "--dataset",
            dataset,
            "--dataset-name",
            name,
            "--output-dir",
            str(epoch_dir / relative),
            "--samples-per-prompt",
            str(config["eval_samples"]),
            "--max-new-tokens",
            str(config["eval_max_new_tokens"]),
            "--max-model-len",
            str(config["eval_max_model_len"]),
            "--dtype",
            "bfloat16",
            "--temperature",
            str(config["eval_temperature"]),
            "--top-p",
            str(config["eval_top_p"]),
            "--top-k",
            str(config["eval_top_k"]),
            "--prompt-mode",
            "instruct",
            "--seed",
            str(config["eval_seed"]),
            "--num-shards",
            str(eval_shards),
            "--shard-index",
            str(shard_index),
            "--problem-chunk-size",
            str(config["eval_problem_chunk_size"]),
            "--mem-fraction-static",
            str(config["eval_mem_fraction"]),
            "--max-total-tokens",
            str(config["eval_max_total_tokens"]),
            "--max-running-requests",
            str(config["eval_max_running_requests"]),
            "--dist-init-port",
            str(port + offset),
        ]
        subprocess.check_call(
            [
                "/usr/bin/python3",
                "-m",
                "ifm_miles.eval_math_passk_sglang",
                *args,
                "--skip-evaluation",
            ]
        )
        subprocess.check_call(
            [
                config["verifier_python"],
                "-m",
                "ifm_miles.eval_math_passk_sglang",
                *args,
                "--skip-generation",
            ]
        )


def summarize_worker(config: dict[str, Any], epoch: int, eval_shards: int) -> None:
    epoch_dir = Path(
        config.get("eval_output_root") or Path(config["run_root"]) / f"evals/epoch_{epoch:02d}"
    )
    os.environ.update(task_environment(config))
    for relative, name, problems in (
        (config["test_eval_dir"], config["test_dataset_name"], config["test_expected_rows"]),
        (config["train_eval_dir"], config["train_dataset_name"], config["train_expected_rows"]),
    ):
        scope = config.get("eval_dataset_scope", "all")
        if scope not in {"all", "train", "test"}:
            raise ValueError(f"Unknown evaluation dataset scope: {scope}")
        if scope == "train" and name != config["train_dataset_name"]:
            continue
        if scope == "test" and name != config["test_dataset_name"]:
            continue
        root = epoch_dir / relative
        subprocess.check_call(
            [
                "/usr/bin/python3",
                "-m",
                "ifm_miles.summarize_math_passk_shards",
                "--input-dir",
                str(root / "shards"),
                "--output-json",
                str(root / "summary.json"),
                "--problem-metrics-jsonl",
                str(root / "problem_metrics.jsonl"),
                "--dataset-name",
                name,
                "--expected-problems",
                str(problems),
                "--expected-shards",
                str(eval_shards),
                "--samples-per-prompt",
                str(config["eval_samples"]),
            ]
        )


def module_worker(config: dict[str, Any], module: str, arguments: Iterable[str]) -> None:
    os.environ.update(task_environment(config))
    subprocess.check_call(["/usr/bin/python3", "-m", module, *arguments])


def json_complete(path: Path) -> bool:
    try:
        return bool(json.loads(path.read_text()).get("complete"))
    except (FileNotFoundError, json.JSONDecodeError, AttributeError):
        return False


def sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_static(config: dict[str, Any], config_path: Path, train_host: str) -> str:
    run_root = Path(config["run_root"])
    prepared = run_root / "data/offline_udrl_trainable_miles.jsonl"
    summary = run_root / "data/PREPARATION_SUMMARY.json"
    if json_complete(summary) and prepared.is_file():
        payload = json.loads(summary.read_text())
        if payload.get("output_rows") == config["scheduled_rows"] and payload.get(
            "output_sha256"
        ) == sha256(prepared):
            return str(prepared)

    source = config["source"]
    outcomes = []
    if source["correct_rows"]:
        outcomes.append("correct")
    if source["wrong_rows"]:
        outcomes.append("wrong")
    arguments = [
        "module-worker",
        "--module",
        "ifm_miles.prepare_offline_udrl_outcomes_sft",
        "--",
        "--input-jsonl",
        source["path"],
        "--output-jsonl",
        str(prepared),
        "--summary-json",
        str(summary),
        "--tokenizer-name-or-path",
        config["base_model"],
        "--outcomes",
        *outcomes,
        "--expected-input-rows",
        str(source["rows"]),
        "--expected-output-rows",
        str(config["scheduled_rows"]),
        "--expected-correct-rows",
        str(source["correct_rows"]),
        "--expected-wrong-rows",
        str(source["wrong_rows"]),
        "--expected-input-sha256",
        source["sha256"],
        "--expected-protocol-hash",
        config["source_protocol_hash"],
        "--correct-tag",
        config["correct_tag"],
        "--wrong-tag",
        config["wrong_tag"],
        "--expected-source-correct-tag",
        config["source_correct_tag"],
        "--expected-source-wrong-tag",
        config["source_wrong_tag"],
        "--max-seq-length",
        str(config["max_seq_length"]),
        "--batch-size",
        str(config["batch_size"]),
        "--wrong-per-batch",
        str(config["wrong_per_batch"]),
    ]
    run_one_node(config, config_path, train_host, run_root / "logs/prepare.log", *arguments)
    return str(prepared)


def iterative_source(config: dict[str, Any], epoch: int) -> dict[str, Any]:
    if epoch == 1:
        return {
            "path": config["source"]["path"],
            "sha256": config["source"]["sha256"],
            "rows": config["source"]["rows"],
            "correct_rows": config["source"]["correct_rows"],
            "wrong_rows": config["source"]["wrong_rows"],
            "protocol_hash": config["source_protocol_hash"],
            "correct_tag": config["source_correct_tag"],
            "wrong_tag": config["source_wrong_tag"],
        }
    output_dir = Path(config["run_root"]) / f"datasets/after_epoch_{epoch - 1:02d}"
    manifest_path = output_dir / "MANIFEST.json"
    if not json_complete(manifest_path):
        raise RuntimeError(f"Previous epoch dataset manifest is incomplete: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if config["workflow"] == "iterative_wrong":
        artifact = manifest["artifacts"]["offline_udrl_wrong_trainable"]
        correct_rows = 0
        wrong_rows = int(artifact["rows"])
    else:
        datasets_path = output_dir / "EPOCH_DATASETS.json"
        if not json_complete(datasets_path):
            raise RuntimeError(f"Previous epoch selections are incomplete: {datasets_path}")
        datasets = json.loads(datasets_path.read_text())
        artifact_key = {
            "iterative_correct": "next_training_correct",
            "iterative_mixed": "next_training_mixed",
        }[config["workflow"]]
        artifact = datasets[artifact_key]
        correct_rows = int(artifact["correct_rows"])
        wrong_rows = int(artifact["wrong_rows"])
    return {
        "path": artifact["path"],
        "sha256": artifact["sha256"],
        "rows": artifact["rows"],
        "correct_rows": correct_rows,
        "wrong_rows": wrong_rows,
        "protocol_hash": manifest["protocol_hash"],
        "correct_tag": manifest["prompt_tags"]["correct"],
        "wrong_tag": manifest["prompt_tags"]["wrong"],
    }


def prepare_iterative(
    config: dict[str, Any],
    config_path: Path,
    train_host: str,
    epoch: int,
    source_override: dict[str, Any] | None = None,
) -> str:
    run_root = Path(config["run_root"])
    epoch_root = run_root / f"training_inputs/epoch_{epoch:02d}"
    variant = {
        "iterative_wrong": "wrong",
        "iterative_correct": "correct",
        "iterative_mixed": "mixed",
    }[config["workflow"]]
    prepared = epoch_root / f"{variant}_prepared_miles.jsonl"
    prepared_summary = epoch_root / "PREPARATION_SUMMARY.json"
    source = source_override if source_override is not None else iterative_source(config, epoch)
    correct_slots = config["batch_size"] - config["wrong_per_batch"]
    required_batches: list[int] = []
    if source["correct_rows"]:
        required_batches.append(math.ceil(int(source["correct_rows"]) / correct_slots))
    if source["wrong_rows"]:
        required_batches.append(math.ceil(int(source["wrong_rows"]) / config["wrong_per_batch"]))
    if not required_batches:
        raise RuntimeError(f"Epoch {epoch} has no trainable source rows")
    expected_output_rows = max(required_batches) * config["batch_size"]
    outcomes = [outcome for outcome in ("correct", "wrong") if int(source[f"{outcome}_rows"]) > 0]

    if not (json_complete(prepared_summary) and prepared.is_file()):
        arguments = [
            "module-worker",
            "--module",
            "ifm_miles.prepare_offline_udrl_outcomes_sft",
            "--",
            "--input-jsonl",
            source["path"],
            "--output-jsonl",
            str(prepared),
            "--summary-json",
            str(prepared_summary),
            "--tokenizer-name-or-path",
            config["base_model"],
            "--outcomes",
            *outcomes,
            "--expected-input-rows",
            str(source["rows"]),
            "--expected-output-rows",
            str(expected_output_rows),
            "--expected-correct-rows",
            str(source["correct_rows"]),
            "--expected-wrong-rows",
            str(source["wrong_rows"]),
            "--expected-input-sha256",
            source["sha256"],
            "--expected-protocol-hash",
            source["protocol_hash"],
            "--correct-tag",
            config["correct_tag"],
            "--wrong-tag",
            config["wrong_tag"],
            "--expected-source-correct-tag",
            source["correct_tag"],
            "--expected-source-wrong-tag",
            source["wrong_tag"],
            "--max-seq-length",
            str(config["max_seq_length"]),
            "--batch-size",
            str(config["batch_size"]),
            "--wrong-per-batch",
            str(config["wrong_per_batch"]),
        ]
        run_one_node(
            config,
            config_path,
            train_host,
            run_root / f"logs/prepare_epoch_{epoch:02d}.log",
            *arguments,
        )
    return str(prepared)


def create_epoch_plan(
    config: dict[str, Any], epoch: int, prepared: str
) -> tuple[Path, dict[str, Any]]:
    run_root = Path(config["run_root"])
    plan_path = run_root / f"epoch_plans/epoch_{epoch:02d}.json"
    summary_path = (
        run_root / f"training_inputs/epoch_{epoch:02d}/PREPARATION_SUMMARY.json"
        if is_iterative(config["workflow"])
        else run_root / "data/PREPARATION_SUMMARY.json"
    )
    preparation = json.loads(summary_path.read_text())
    epoch_steps = int(preparation["output_rows"]) // config["batch_size"]
    if is_iterative(config["workflow"]):
        if epoch == 1:
            start_steps = 0
            warmup_iters = math.ceil(epoch_steps * config["total_epochs"] * 0.03)
        else:
            previous_path = run_root / f"epoch_plans/epoch_{epoch - 1:02d}.json"
            previous = json.loads(previous_path.read_text())
            start_steps = int(previous["target_steps"])
            warmup_iters = int(previous["lr_warmup_iters"])
        target_steps = start_steps + epoch_steps
        projected_total_steps = target_steps + (config["total_epochs"] - epoch) * epoch_steps
    else:
        start_steps = (epoch - 1) * epoch_steps
        target_steps = epoch * epoch_steps
        projected_total_steps = int(config["total_steps"])
        warmup_iters = int(config["lr_warmup_iters"])
    plan = {
        "created_at_utc": now(),
        "complete": True,
        "epoch": epoch,
        "prepared_data": prepared,
        "prepared_sha256": preparation["output_sha256"],
        "source_rows": preparation["source_rows"],
        "scheduled_rows": preparation["output_rows"],
        "tail_padding_rows": sum(int(value) for value in preparation["reused_rows"].values()),
        "batch_size": config["batch_size"],
        "epoch_steps": epoch_steps,
        "start_steps": start_steps,
        "target_steps": target_steps,
        "rollout_id": target_steps - 1,
        "projected_total_steps": projected_total_steps,
        "lr_warmup_iters": warmup_iters,
        "scheduler_policy": (
            "online cosine horizon: after each regeneration, project remaining epochs at the "
            "current epoch size; preserve optimizer progress and the epoch-1 3% warmup"
            if is_iterative(config["workflow"])
            else "fixed cosine horizon"
        ),
    }
    if json_complete(plan_path):
        existing = json.loads(plan_path.read_text())
        comparable = {key: value for key, value in plan.items() if key != "created_at_utc"}
        existing_comparable = {
            key: value for key, value in existing.items() if key != "created_at_utc"
        }
        if comparable != existing_comparable:
            raise RuntimeError(f"Existing epoch plan conflicts with current inputs: {plan_path}")
        return plan_path, existing
    atomic_write_json(plan_path, plan)
    return plan_path, plan


def build_iterative_datasets(
    config: dict[str, Any], config_path: Path, eval_host: str, epoch: int, eval_shards: int
) -> None:
    run_root = Path(config["run_root"])
    output_dir = run_root / f"datasets/after_epoch_{epoch:02d}"
    manifest_path = output_dir / "MANIFEST.json"
    if not json_complete(manifest_path):
        arguments = [
            "module-worker",
            "--module",
            "ifm_miles.build_offline_udrl_datasets",
            "--",
            "--input-dir",
            str(run_root / f"evals/epoch_{epoch:02d}/{config['train_eval_dir']}/shards"),
            "--output-dir",
            str(output_dir),
            "--dataset",
            config["math7500_data"],
            "--dataset-name",
            config["train_dataset_name"],
            "--expected-problems",
            str(config["train_expected_rows"]),
            "--expected-shards",
            str(eval_shards),
            "--samples-per-prompt",
            str(config["eval_samples"]),
            "--expected-temperature",
            str(config["eval_temperature"]),
            "--expected-top-p",
            str(config["eval_top_p"]),
            "--prompt-mode",
            "instruct",
            "--correct-tag",
            config["correct_tag"],
            "--wrong-tag",
            config["wrong_tag"],
            "--min-target-tokens",
            "32",
        ]
        run_one_node(
            config,
            config_path,
            eval_host,
            run_root / f"logs/build_datasets_epoch_{epoch:02d}.log",
            *arguments,
        )
    manifest = json.loads(manifest_path.read_text())
    correct = manifest["artifacts"]["offline_udrl_correct_trainable"]
    wrong = manifest["artifacts"]["offline_udrl_wrong_trainable"]
    correct_rows = int(correct["rows"])
    wrong_rows = int(wrong["rows"])
    if config["workflow"] in {"iterative_wrong", "iterative_mixed"} and wrong_rows == 0:
        raise RuntimeError(f"Epoch {epoch} produced zero trainable wrong targets")
    if config["workflow"] in {"iterative_correct", "iterative_mixed"} and correct_rows == 0:
        raise RuntimeError(f"Epoch {epoch} produced zero trainable correct targets")

    def counted_artifact(
        artifact: dict[str, Any], *, selected_correct: int, selected_wrong: int
    ) -> dict[str, Any]:
        return {
            **artifact,
            "correct_rows": selected_correct,
            "wrong_rows": selected_wrong,
        }

    def build_subset(
        output: Path,
        summary: Path,
        selected_size: int | None,
        *,
        wrong_reference: dict[str, Any],
        wrong_protocol_hash: str,
        wrong_tag: str,
        mixed_output: Path | None = None,
    ) -> dict[str, Any]:
        if (
            json_complete(summary)
            and output.is_file()
            and (mixed_output is None or mixed_output.is_file())
        ):
            return json.loads(summary.read_text())
        args = [
            "module-worker",
            "--module",
            "ifm_miles.build_one_correct_per_question_subset",
            "--",
            "--correct-jsonl",
            correct["path"],
            "--wrong-jsonl",
            wrong_reference["path"],
            "--output-jsonl",
            str(output),
            "--summary-json",
            str(summary),
            "--random-seed",
            str(config["selection_seed"]),
            "--expected-correct-sha256",
            correct["sha256"],
            "--expected-wrong-sha256",
            wrong_reference["sha256"],
            "--expected-correct-rows",
            str(correct["rows"]),
            "--expected-wrong-rows",
            str(wrong_reference["rows"]),
            "--expected-correct-protocol-hash",
            manifest["protocol_hash"],
            "--expected-wrong-protocol-hash",
            wrong_protocol_hash,
            "--correct-tag",
            config["correct_tag"],
            "--wrong-tag",
            wrong_tag,
        ]
        if selected_size is not None:
            args.extend(["--selected-size", str(selected_size)])
        if mixed_output is not None:
            args.extend(["--mixed-output-jsonl", str(mixed_output)])
        run_one_node(
            config,
            config_path,
            eval_host,
            run_root / f"logs/{summary.stem}_epoch_{epoch:02d}.log",
            *args,
        )
        return json.loads(summary.read_text())

    one_per: dict[str, Any] | None = None
    matched: dict[str, Any] | None = None
    if correct_rows:
        one_per = build_subset(
            output_dir / "offline_udrl_correct_one_per_question_trainable.jsonl",
            output_dir / "offline_udrl_correct_one_per_question_trainable.summary.json",
            None,
            wrong_reference=wrong,
            wrong_protocol_hash=manifest["protocol_hash"],
            wrong_tag=config["wrong_tag"],
        )
        unique_correct = int(one_per["selected"]["rows"])
        if config["workflow"] != "iterative_mixed":
            matched = build_subset(
                output_dir / "offline_udrl_correct_matched_wrong_or_all_unique_trainable.jsonl",
                output_dir
                / "offline_udrl_correct_matched_wrong_or_all_unique_trainable.summary.json",
                min(wrong_rows, unique_correct),
                wrong_reference=wrong,
                wrong_protocol_hash=manifest["protocol_hash"],
                wrong_tag=config["wrong_tag"],
            )

    next_training_correct: dict[str, Any] | None = None
    next_training_mixed: dict[str, Any] | None = None
    selection_reference = "current epoch trainable wrong targets"
    if config["workflow"] == "iterative_correct":
        reference = config["selection_wrong_reference"]
        selection_reference = "fixed original offline wrong-only source"
        selected = build_subset(
            output_dir / "offline_udrl_correct_original_wrong_overlap_1952_trainable.jsonl",
            output_dir / "offline_udrl_correct_original_wrong_overlap_1952_trainable.summary.json",
            int(config["correct_subset_rows"]),
            wrong_reference=reference,
            wrong_protocol_hash=reference["protocol_hash"],
            wrong_tag=reference["wrong_tag"],
        )
        next_training_correct = counted_artifact(
            selected["artifact"],
            selected_correct=int(selected["artifact"]["rows"]),
            selected_wrong=0,
        )
    elif config["workflow"] == "iterative_mixed":
        mixed_output = output_dir / "offline_udrl_balanced_correct_wrong_trainable.jsonl"
        matched = build_subset(
            output_dir / "offline_udrl_correct_matched_wrong_trainable.jsonl",
            output_dir / "offline_udrl_correct_matched_wrong_trainable.summary.json",
            wrong_rows,
            wrong_reference=wrong,
            wrong_protocol_hash=manifest["protocol_hash"],
            wrong_tag=config["wrong_tag"],
            mixed_output=mixed_output,
        )
        if matched["mixed_artifact"] is None:
            raise RuntimeError(f"Epoch {epoch} did not publish its balanced mixed artifact")
        next_training_mixed = counted_artifact(
            matched["mixed_artifact"],
            selected_correct=wrong_rows,
            selected_wrong=wrong_rows,
        )

    epoch_plan = json.loads((run_root / f"epoch_plans/epoch_{epoch:02d}.json").read_text())
    payload: dict[str, Any] = {
        "created_at_utc": now(),
        "complete": True,
        "workflow": config["workflow"],
        "epoch": epoch,
        "checkpoint": str(run_root / f"hf/rollout_{epoch_plan['rollout_id']}"),
        "sampling": {
            "samples_per_prompt": config["eval_samples"],
            "temperature": config["eval_temperature"],
            "top_p": config["eval_top_p"],
            "top_k": config["eval_top_k"],
            "seed": config["eval_seed"],
        },
        "full_correct_trainable": counted_artifact(
            correct, selected_correct=correct_rows, selected_wrong=0
        ),
        "full_wrong_trainable": counted_artifact(
            wrong, selected_correct=0, selected_wrong=wrong_rows
        ),
        "selection_reference": selection_reference,
        "prompt_tags": {
            "correct": config["correct_tag"],
            "wrong": config["wrong_tag"],
        },
        "terminal_eos_policy": {"correct_masked": False, "wrong_masked": True},
    }
    if one_per is not None:
        payload["correct_one_per_question"] = counted_artifact(
            one_per["artifact"],
            selected_correct=int(one_per["artifact"]["rows"]),
            selected_wrong=0,
        )
    if matched is not None:
        payload["correct_matched_wrong_or_all_unique"] = counted_artifact(
            matched["artifact"],
            selected_correct=int(matched["artifact"]["rows"]),
            selected_wrong=0,
        )
    if next_training_correct is not None:
        payload["next_training_correct"] = next_training_correct
    if next_training_mixed is not None:
        payload["next_training_mixed"] = next_training_mixed
    atomic_write_json(output_dir / "EPOCH_DATASETS.json", payload)


def checkpoint_iteration(run_root: Path) -> int:
    path = run_root / "checkpoints/latest_checkpointed_iteration.txt"
    try:
        return int(path.read_text().strip())
    except (FileNotFoundError, ValueError):
        return -1


def hf_complete(model: Path) -> bool:
    return (
        (model / ".complete").is_file()
        and (model / "config.json").stat().st_size > 0
        and any(path.stat().st_size > 0 for path in model.glob("*.safetensors"))
    )


def summary_complete(path: Path, problems: int, model: Path) -> bool:
    try:
        payload = json.loads(path.read_text())
        return (
            payload.get("complete") is True
            and payload.get("metrics", {}).get("problems") == problems
            and payload.get("model") == str(model)
            and payload.get("integrity", {}).get("shard_summaries_complete") is True
        )
    except (FileNotFoundError, json.JSONDecodeError, AttributeError):
        return False


def record_status(run_root: Path, epoch: int, stage: str, detail: str) -> None:
    path = run_root / "STATUS.tsv"
    if not path.exists():
        path.write_text("timestamp_utc\tepoch\tstage\tdetail\n", encoding="utf-8")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{now()}\t{epoch}\t{stage}\t{detail}\n")
    print(f"[{now()}] epoch={epoch} stage={stage} {detail}", flush=True)


def extract_loss_metrics(log_path: Path, output_path: Path, epoch: int) -> dict[str, Any]:
    by_step: dict[int, dict[str, float]] = {}

    def capture(candidate: str) -> bool:
        match = LOSS_RE.search(candidate)
        if not match:
            return False
        try:
            metrics = ast.literal_eval(match.group(2))
            step = int(metrics["train/step"])
            by_step[step] = {
                "step": step,
                "loss": float(metrics["train/loss"]),
                "grad_norm": float(metrics["train/grad_norm"]),
                "learning_rate": float(metrics["train/lr-pg_0"]),
            }
        except (SyntaxError, ValueError, KeyError, TypeError):
            return False
        return True

    pending: str | None = None
    with log_path.open(encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = ANSI_RE.sub("", raw)
            if capture(line):
                pending = None
                continue
            if pending is not None:
                joined = pending.rstrip("\n") + SRUN_LABEL_RE.sub("", line)
                if capture(joined):
                    pending = None
                    continue
                pending = joined if len(joined) < 4096 else None
            if LOSS_START_RE.search(line):
                pending = line
    records = [by_step[key] for key in sorted(by_step)]
    if not records:
        raise RuntimeError(f"No per-step train/loss records found in {log_path}")
    losses = [record["loss"] for record in records]
    payload = {
        "created_at_utc": now(),
        "complete": True,
        "epoch": epoch,
        "source_log": str(log_path),
        "steps": len(records),
        "first_step": records[0]["step"],
        "last_step": records[-1]["step"],
        "loss": {
            "first": losses[0],
            "last": losses[-1],
            "min": min(losses),
            "max": max(losses),
            "mean": sum(losses) / len(losses),
        },
        "records": records,
    }
    atomic_write_json(output_path, payload)
    return payload


def run_training(
    config: dict[str, Any],
    config_path: Path,
    epoch: int,
    prepared: str,
    epoch_plan_path: Path,
    epoch_plan: dict[str, Any],
    train_hosts: list[str],
) -> None:
    run_root = Path(config["run_root"])
    rollout_id = int(epoch_plan["rollout_id"])
    target = int(epoch_plan["target_steps"])
    model = run_root / f"hf/rollout_{rollout_id}"
    log_path = run_root / f"logs/train_epoch_{epoch:02d}.log"
    if checkpoint_iteration(run_root) >= rollout_id:
        record_status(
            run_root,
            epoch,
            "train_reused",
            f"checkpoint_rollout_id={checkpoint_iteration(run_root)}",
        )
    else:
        rendezvous = run_root / f"rendezvous/epoch_{epoch:02d}_{int(time.time())}_{os.getpid()}"
        rendezvous.mkdir(parents=True)
        command = [
            *srun_prefix(config),
            f"--nodes={config['train_nodes']}",
            f"--ntasks={config['train_nodes']}",
            "--ntasks-per-node=1",
            "--cpus-per-task=64",
            f"--gres=gpu:{config['gpus_per_node']}",
            f"--nodelist={','.join(train_hosts)}",
            "--gpu-bind=none",
            "--label",
            *worker_command(
                config,
                config_path,
                "train-node",
                "--epoch",
                str(epoch),
                "--rendezvous",
                str(rendezvous),
                "--head-host",
                train_hosts[0],
                "--prepared-data",
                prepared,
                "--epoch-plan",
                str(epoch_plan_path),
            ),
        ]
        record_status(
            run_root,
            epoch,
            "train_start",
            f"target_rollouts={target} batch={config['batch_size']} nodes={','.join(train_hosts)}",
        )
        stream_command(command, log_path)
        current = checkpoint_iteration(run_root)
        if current != rollout_id:
            raise RuntimeError(
                f"Epoch {epoch} ended at checkpoint {current}, expected {rollout_id}"
            )
        record_status(run_root, epoch, "train_complete", f"checkpoint_rollout_id={current}")
    if not hf_complete(model):
        raise RuntimeError(f"HF export is missing or incomplete: {model}")
    metrics_path = run_root / f"training_metrics/epoch_{epoch:02d}.json"
    if log_path.is_file() and not json_complete(metrics_path):
        metrics = extract_loss_metrics(log_path, metrics_path, epoch)
        record_status(
            run_root,
            epoch,
            "loss_recorded",
            f"first={metrics['loss']['first']:.8g} last={metrics['loss']['last']:.8g} mean={metrics['loss']['mean']:.8g}",
        )


def run_evaluation(
    config: dict[str, Any],
    config_path: Path,
    epoch: int,
    epoch_plan_path: Path,
    epoch_plan: dict[str, Any],
    eval_hosts: list[str],
) -> None:
    from ifm_miles.eval_llm_judge import JudgeOptions, report

    grading = JudgeOptions.from_public(config.get("evaluation_grading"))
    grading.validate()
    run_root = Path(config["run_root"])
    rollout_id = int(epoch_plan["rollout_id"])
    model = run_root / f"hf/rollout_{rollout_id}"
    epoch_dir = run_root / f"evals/epoch_{epoch:02d}"
    math_summary = epoch_dir / config["test_eval_dir"] / "summary.json"
    train_summary = epoch_dir / config["train_eval_dir"] / "summary.json"
    eval_shards = config["eval_nodes"] * config["gpus_per_node"]
    if summary_complete(math_summary, config["test_expected_rows"], model) and summary_complete(
        train_summary, config["train_expected_rows"], model
    ):
        record_status(run_root, epoch, "eval_reused", "both summaries already complete")
    else:
        log_path = run_root / f"logs/eval_epoch_{epoch:02d}.log"
        record_status(
            run_root,
            epoch,
            "eval_start",
            f"shards={eval_shards} temperature={config['eval_temperature']} top_p={config['eval_top_p']}",
        )
        for attempt in range(1, config["eval_max_attempts"] + 1):
            command = [
                *srun_prefix(config, config.get("eval_job_id")),
                f"--nodes={config['eval_nodes']}",
                f"--ntasks={eval_shards}",
                f"--ntasks-per-node={config['gpus_per_node']}",
                f"--cpus-per-task={config['eval_cpus_per_task']}",
                "--gpus-per-task=1",
                f"--nodelist={','.join(eval_hosts)}",
                "--gpu-bind=single:1",
                "--label",
                *worker_command(
                    config,
                    config_path,
                    "eval-worker",
                    "--epoch",
                    str(epoch),
                    "--eval-shards",
                    str(eval_shards),
                    "--attempt",
                    str(attempt),
                    "--epoch-plan",
                    str(epoch_plan_path),
                ),
            ]
            try:
                stream_command(command, log_path, append=attempt > 1)
                break
            except subprocess.CalledProcessError:
                if attempt == config["eval_max_attempts"]:
                    raise
                record_status(
                    run_root, epoch, "eval_retry", f"attempt={attempt}; resuming shard groups"
                )
                time.sleep(10)
        run_one_node(
            config,
            config_path,
            eval_hosts[0],
            run_root / f"logs/summarize_epoch_{epoch:02d}.log",
            "summarize-worker",
            "--epoch",
            str(epoch),
            "--eval-shards",
            str(eval_shards),
        )
        if not summary_complete(
            math_summary, config["test_expected_rows"], model
        ) or not summary_complete(train_summary, config["train_expected_rows"], model):
            raise RuntimeError(f"Epoch {epoch} summaries failed completeness validation")
        record_status(
            run_root, epoch, "eval_complete", f"test={math_summary} train={train_summary}"
        )

    math_report = report(math_summary.parent, grading)
    train_report = report(train_summary.parent, grading)
    results = {
        "created_at_utc": now(),
        "complete": True,
        "epoch": epoch,
        "grading_mode": grading.mode,
        "evaluation_reports": {
            config["test_dataset_name"]: str(math_report),
            config["train_dataset_name"]: str(train_report),
        },
        "protocol": {
            "samples_per_prompt": config["eval_samples"],
            "temperature": config["eval_temperature"],
            "top_p": config["eval_top_p"],
            "top_k": config["eval_top_k"],
            "seed": config["eval_seed"],
        },
        config["test_dataset_name"]: json.loads(math_report.read_text())["metrics"],
        config["train_dataset_name"]: json.loads(train_report.read_text())["metrics"],
    }
    atomic_write_json(epoch_dir / "RESULTS.json", results)
    for label in (config["test_dataset_name"], config["train_dataset_name"]):
        metrics = results[label]
        print(
            f"EPOCH {epoch} {label}: accuracy={metrics['sample_accuracy']:.6f} "
            f"pass@1={metrics['pass@1']:.6f} pass@16={metrics['pass@16']:.6f}",
            flush=True,
        )


def validate_layout(
    config: dict[str, Any], hosts: list[str], eval_host_pool: list[str] | None = None
) -> tuple[list[str], list[str]]:
    start = config["start_epoch"]
    end = config["end_epoch"]
    if not 1 <= start <= end <= config["total_epochs"]:
        raise ValueError("Require 1 <= START_EPOCH <= END_EPOCH <= TOTAL_EPOCHS")
    train_start = config["train_node_offset"]
    eval_start = config["eval_node_offset"]
    train = hosts[train_start : train_start + config["train_nodes"]]
    evaluate = (eval_host_pool or hosts)[eval_start : eval_start + config["eval_nodes"]]
    if len(train) != config["train_nodes"] or len(evaluate) != config["eval_nodes"]:
        raise ValueError("Requested node slice is outside the allocation")
    if set(train) & set(evaluate):
        raise ValueError("Training and evaluation node slices must be disjoint")
    if not 1 <= config["eval_max_attempts"] <= 3:
        raise ValueError("EVAL_MAX_ATTEMPTS must be between 1 and 3")
    return train, evaluate


def run_workflow(workflow: str, variant: str) -> None:
    config = make_config(workflow, variant)
    missing = [path for path in required_paths(config) if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(f"Required paths are missing: {missing}")
    job_id, hosts = resolve_allocation(config)
    config["job_id"] = job_id
    config["hosts"] = hosts
    eval_host_pool = hosts
    if config["eval_job_id"] or config["eval_allocation_json"]:
        eval_job_id, eval_host_pool = resolve_allocation(
            {
                **config,
                "job_id": config["eval_job_id"],
                "allocation_json": config["eval_allocation_json"],
            }
        )
        config["eval_job_id"] = eval_job_id
    else:
        config["eval_job_id"] = job_id
    train_hosts, eval_hosts = validate_layout(config, hosts, eval_host_pool)
    config["eval_hosts"] = eval_hosts
    run_root = Path(config["run_root"])
    for name in (
        "cache",
        "checkpoints",
        "data",
        "datasets",
        "dump",
        "epoch_plans",
        "evals",
        "hf",
        "logs",
        "rendezvous",
        "training_inputs",
        "training_metrics",
    ):
        (run_root / name).mkdir(parents=True, exist_ok=True)
    config_path = run_root / "WORKFLOW_CONFIG.json"
    atomic_write_json(config_path, config)

    lock_path = Path(config["allocation_lock"])
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process holds {lock_path}") from exc
        record_status(
            run_root,
            0,
            "resources",
            f"job_id={job_id} train_nodes={','.join(train_hosts)} eval_nodes={','.join(eval_hosts)}",
        )
        record_status(
            run_root,
            0,
            "protocol",
            f"batch={config['batch_size']} rows_per_epoch={config['scheduled_rows'] or 'dynamic_all_rows'} steps_per_epoch={config['steps_per_epoch'] or 'dynamic'} temp={config['eval_temperature']} top_p={config['eval_top_p']}",
        )
        static_prepared = None
        if not is_iterative(workflow):
            static_prepared = prepare_static(config, config_path, train_hosts[0])
            record_status(run_root, 0, "prepare_complete", f"prepared_data={static_prepared}")

        for epoch in range(config["start_epoch"], config["end_epoch"] + 1):
            prepared = static_prepared
            if is_iterative(workflow):
                prepared = prepare_iterative(config, config_path, train_hosts[0], epoch)
                record_status(run_root, epoch, "prepare_complete", f"prepared_data={prepared}")
            assert prepared is not None
            epoch_plan_path, epoch_plan = create_epoch_plan(config, epoch, prepared)
            record_status(
                run_root,
                epoch,
                "epoch_plan",
                f"source_rows={epoch_plan['source_rows']} padding={epoch_plan['tail_padding_rows']} steps={epoch_plan['epoch_steps']} target={epoch_plan['target_steps']}",
            )
            run_training(
                config, config_path, epoch, prepared, epoch_plan_path, epoch_plan, train_hosts
            )
            run_evaluation(config, config_path, epoch, epoch_plan_path, epoch_plan, eval_hosts)
            if is_iterative(workflow):
                build_iterative_datasets(
                    config,
                    config_path,
                    eval_hosts[0],
                    epoch,
                    config["eval_nodes"] * config["gpus_per_node"],
                )
                record_status(
                    run_root,
                    epoch,
                    "datasets_complete",
                    f"path={run_root / f'datasets/after_epoch_{epoch:02d}'}",
                )
            if os.environ.get("EVAL_OOD", "0") == "1":
                from ifm_miles.evaluation import evaluate_ood_suites, settings_for_offline

                model = run_root / f"hf/rollout_{epoch_plan['rollout_id']}"
                output = run_root / f"evals/epoch_{epoch:02d}"
                evaluate_ood_suites(settings_for_offline(config, eval_hosts), model, output)
                record_status(run_root, epoch, "ood_complete", f"path={output}")
            elif config["ood_eval_script"]:
                model = run_root / f"hf/rollout_{epoch_plan['rollout_id']}"
                output = run_root / f"evals/epoch_{epoch:02d}"
                subprocess.check_call(
                    ["bash", config["ood_eval_script"]],
                    env={
                        **os.environ,
                        "MODEL_DIR": str(model),
                        "OUTPUT_DIR": str(output),
                        "ALLOCATION_JSON": config["eval_allocation_json"]
                        or config["allocation_json"],
                        "EVAL_NODE_OFFSET": str(config["eval_node_offset"]),
                    },
                )
                record_status(run_root, epoch, "ood_complete", f"path={output}")
        record_status(
            run_root,
            config["end_epoch"],
            "workflow_complete",
            f"completed requested epochs {config['start_epoch']}-{config['end_epoch']}",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run")
    workflow_choices = [*sorted(ITERATIVE_WORKFLOWS), "full_mixed", "fixed"]
    run.add_argument("workflow", choices=workflow_choices)
    run.add_argument("--variant", default="wrong", choices=["wrong", "correct", "mixed"])
    plan = subparsers.add_parser("plan")
    plan.add_argument("workflow", choices=workflow_choices)
    plan.add_argument("--variant", default="wrong", choices=["wrong", "correct", "mixed"])
    for name in ("train-node", "eval-worker", "summarize-worker"):
        worker = subparsers.add_parser(name)
        worker.add_argument("--config", required=True)
        worker.add_argument("--epoch", type=int, required=True)
        if name == "train-node":
            worker.add_argument("--rendezvous", required=True)
            worker.add_argument("--head-host", required=True)
            worker.add_argument("--prepared-data", required=True)
            worker.add_argument("--epoch-plan", required=True)
        else:
            worker.add_argument("--eval-shards", type=int, required=True)
            if name == "eval-worker":
                worker.add_argument("--attempt", type=int, required=True)
                worker.add_argument("--epoch-plan", required=True)
    module = subparsers.add_parser("module-worker")
    module.add_argument("--config", required=True)
    module.add_argument("--module", required=True)
    module.add_argument("arguments", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "run":
        run_workflow(args.workflow, args.variant)
    elif args.command == "plan":
        print(json.dumps(make_config(args.workflow, args.variant), indent=2, sort_keys=True))
    elif args.command == "train-node":
        train_node(
            load_config(args.config),
            args.epoch,
            Path(args.rendezvous),
            args.head_host,
            args.prepared_data,
            args.epoch_plan,
        )
    elif args.command == "eval-worker":
        eval_worker(
            load_config(args.config),
            args.epoch,
            args.eval_shards,
            args.attempt,
            args.epoch_plan,
        )
    elif args.command == "summarize-worker":
        summarize_worker(load_config(args.config), args.epoch, args.eval_shards)
    elif args.command == "module-worker":
        arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
        module_worker(load_config(args.config), args.module, arguments)


if __name__ == "__main__":
    main()
