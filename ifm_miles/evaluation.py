"""Portable container-based checkpoint evaluation and epoch-cache refresh.

The generation, verifier, shard schema, and pass@k calculation are the original
experiment implementations. This module only replaces site-specific shell
orchestration and interpreter paths.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import yaml

from ifm_miles import offline_udrl_experiment as base
from ifm_miles.eval_llm_judge import JudgeOptions, add_arguments, apply_arguments, report
from ifm_miles.math_passk import atomic_write_json
from ifm_miles.paths import DATA_ROOT, PROJECT_ROOT, RUNTIME_PYTHON, STORAGE_ROOT

OOD_NAMES = (
    "aime_2024",
    "aime_2025",
    "aime_2026",
    "hmmt_feb_2025",
    "hmmt_feb_2026",
    "imo_answerbench",
)


def settings() -> dict[str, Any]:
    return {
        "evaluation_grading": JudgeOptions.from_env().public(),
        "project_root": str(PROJECT_ROOT),
        "storage_root": str(STORAGE_ROOT),
        "miles_root": os.environ.get(
            "MILES_ROOT", str(PROJECT_ROOT / "third_party/miles_runtime_udrl_kl")
        ),
        "megatron_root": os.environ.get(
            "MEGATRON_ROOT", str(PROJECT_ROOT / "third_party/Megatron-LM")
        ),
        "container_image": os.environ.get(
            "CONTAINER_IMAGE", str(STORAGE_ROOT / "containers/radixark-miles-cu12-9b8275d6.sqsh")
        ),
        "job_id": os.environ.get("HELD_JOB_ID")
        or os.environ.get("IFM_EVAL_HELD_ALLOCATION_JOB_ID")
        or os.environ.get("SLURM_JOB_ID", ""),
        "allocation_json": os.environ.get("EVAL_ALLOCATION_JSON")
        or os.environ.get("ALLOCATION_JSON", ""),
        "nodes": int(os.environ.get("EVAL_NODES", os.environ.get("NODES", "2"))),
        "gpus_per_node": int(
            os.environ.get("EVAL_GPUS_PER_NODE", os.environ.get("GPUS_PER_NODE", "8"))
        ),
        "node_offset": int(os.environ.get("EVAL_NODE_OFFSET", "0")),
        "cpus_per_gpu": int(os.environ.get("CPUS_PER_GPU", "8")),
        "samples": int(os.environ.get("SAMPLES", os.environ.get("EVAL_SAMPLES", "16"))),
        "temperature": float(
            os.environ.get("TEMPERATURE", os.environ.get("EVAL_TEMPERATURE", "1.0"))
        ),
        "top_p": float(os.environ.get("TOP_P", os.environ.get("EVAL_TOP_P", "0.95"))),
        "top_k": int(os.environ.get("TOP_K", os.environ.get("EVAL_TOP_K", "-1"))),
        "seed": int(os.environ.get("SEED", os.environ.get("EVAL_SEED", "42"))),
        "max_new_tokens": int(os.environ.get("MAX_NEW_TOKENS", "2048")),
        "max_model_len": int(os.environ.get("MAX_MODEL_LEN", "4096")),
        "problem_chunk_size": int(os.environ.get("PROBLEM_CHUNK_SIZE", "4")),
        "max_running_requests": int(os.environ.get("MAX_RUNNING_REQUESTS", "32")),
        "max_total_tokens": int(os.environ.get("MAX_TOTAL_TOKENS", "262144")),
        "mem_fraction_static": float(os.environ.get("MEM_FRACTION_STATIC", "0.85")),
        "base_model": os.environ.get(
            "BASE_MODEL", str(STORAGE_ROOT / "models/Qwen3-4B-Instruct-2507")
        ),
        "prompt_mode": os.environ.get("PROMPT_MODE", "instruct"),
    }


def resolve_hosts(config: dict) -> tuple[str, list[str]]:
    job, hosts = base.resolve_allocation(config)
    explicit = (
        config.get("selected_hosts")
        or os.environ.get("HELD_NODELIST")
        or os.environ.get("EVAL_NODELIST")
    )
    if explicit:
        selected = explicit.split(",") if isinstance(explicit, str) else explicit
    else:
        offset = config["node_offset"]
        selected = hosts[offset : offset + config["nodes"]]
    if (
        len(selected) != config["nodes"]
        or len(set(selected)) != len(selected)
        or not set(selected) <= set(hosts)
    ):
        raise ValueError("Evaluation node selection is invalid for the live allocation")
    return job, selected


def settings_for_offline(config: dict, hosts: list[str]) -> dict:
    return {
        **settings(),
        **{
            key: config[key]
            for key in (
                "project_root",
                "storage_root",
                "miles_root",
                "megatron_root",
                "container_image",
                "base_model",
            )
        },
        "job_id": config["eval_job_id"],
        "allocation_json": config["eval_allocation_json"] or config["allocation_json"],
        "nodes": len(hosts),
        "gpus_per_node": config["gpus_per_node"],
        "node_offset": 0,
        "selected_hosts": hosts,
        "samples": config["eval_samples"],
        "temperature": config["eval_temperature"],
        "top_p": config["eval_top_p"],
        "top_k": config["eval_top_k"],
        "seed": config["eval_seed"],
        "evaluation_grading": config.get("evaluation_grading", JudgeOptions.from_env().public()),
    }


def container_command(config: dict, job: str, hosts: list[str], *, gpus: int = 1) -> list[str]:
    return [
        "srun",
        f"--jobid={job}",
        "--overlap",
        "--exact",
        "--exclusive",
        "--nodes=1",
        "--ntasks=1",
        "--cpus-per-task=16",
        f"--gres=gpu:{gpus}",
        f"--nodelist={hosts[0]}",
        "--kill-on-bad-exit=1",
        "--unbuffered",
        *base.container_args(config),
        "env",
        *[f"{k}={v}" for k, v in base.task_environment(config).items()],
        "/usr/bin/python3",
    ]


@contextmanager
def optimizer_read_lock(checkpoint: Path):
    lock_root = checkpoint.parent if checkpoint.name.startswith("iter_") else checkpoint
    lock_root.mkdir(parents=True, exist_ok=True)
    with (lock_root / ".optimizer_retention.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def export_checkpoint(config: dict, checkpoint: Path, output: Path) -> Path:
    if base.hf_complete(output):
        return output
    if not (checkpoint / ".metadata").is_file():
        raise FileNotFoundError(f"Checkpoint metadata missing: {checkpoint}")
    job, hosts = resolve_hosts(config)
    output.mkdir(parents=True, exist_ok=True)
    prefix = container_command(config, job, hosts)
    with optimizer_read_lock(checkpoint):
        subprocess.run(
            [
                *prefix,
                str(Path(config["miles_root"]) / "tools/convert_torch_dist_to_hf.py"),
                "--input-dir",
                str(checkpoint),
                "--output-dir",
                str(output),
                "--origin-hf-dir",
                config["base_model"],
                "--force",
            ],
            check=True,
        )
        subprocess.run(
            [
                *prefix,
                "-m",
                "ifm_miles.repair_gemma2_hf_export",
                "--export-dir",
                str(output),
                "--origin-hf-dir",
                config["base_model"],
            ],
            check=True,
        )
    if not (output / "config.json").is_file() or not any(output.glob("*.safetensors")):
        raise RuntimeError(f"HF export incomplete: {output}")
    (output / ".complete").write_text(base.now() + "\n")
    (output / ".ifm_export_complete").write_text(base.now() + "\n")
    return output


def worker(config_path: Path) -> None:
    config = json.loads(config_path.read_text())
    rank = int(os.environ["SLURM_PROCID"])
    os.environ.update(IFM_ENABLE_STUDENT_MATH_VERIFY="1", IFM_MATH_VERIFY_INTERNAL_TIMEOUTS="1")
    os.environ.update(
        OMP_NUM_THREADS=str(config["cpus_per_gpu"]),
        MKL_NUM_THREADS=str(config["cpus_per_gpu"]),
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    port = 15000 + int(os.environ.get("SLURM_JOB_ID", "0")) % 500 * 32 + rank
    common = [
        "--model",
        config["model"],
        "--dataset",
        config["dataset"],
        "--dataset-name",
        config["dataset_name"],
        "--output-dir",
        config["output"] + "/shards",
        "--num-shards",
        str(config["nodes"] * config["gpus_per_node"]),
        "--shard-index",
        str(rank),
        "--samples-per-prompt",
        str(config["samples"]),
        "--prompt-mode",
        config["prompt_mode"],
        "--dtype",
        "bfloat16",
        "--dist-init-port",
        str(port),
    ]
    for field in (
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "max_new_tokens",
        "max_model_len",
        "problem_chunk_size",
        "max_running_requests",
        "max_total_tokens",
        "mem_fraction_static",
    ):
        common.extend(["--" + field.replace("_", "-"), str(config[field])])
    # Separate processes release the generation engine before CPU verification.
    for stage in ("--skip-evaluation", "--skip-generation"):
        subprocess.run(
            [sys.executable, "-m", "ifm_miles.eval_math_passk_sglang", *common, stage], check=True
        )


def evaluate_dataset(
    config: dict, model: Path, dataset: Path, name: str, expected_rows: int, output: Path
) -> Path:
    grading = JudgeOptions.from_public(config.get("evaluation_grading"))
    grading.validate()
    config = {
        **config,
        "model": str(model.resolve()),
        "dataset": str(dataset.resolve()),
        "dataset_name": name,
        "expected_rows": expected_rows,
        "output": str(output.resolve()),
    }
    if config["max_model_len"] <= config["max_new_tokens"]:
        raise ValueError("max_model_len must leave room for the prompt beyond max_new_tokens")
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "EVALUATION_CONFIG.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        generation_settings = lambda value: {
            key: item for key, item in value.items() if key != "evaluation_grading"
        }
        if generation_settings(previous) != generation_settings(config):
            raise RuntimeError(
                f"Evaluation output already belongs to a different model/protocol: {output}"
            )
    atomic_write_json(config_path, config)
    summary = output / "summary.json"
    if base.summary_complete(summary, expected_rows, model.resolve()):
        return report(output, grading)
    job, hosts = resolve_hosts(config)
    prefix = [
        "srun",
        f"--jobid={job}",
        "--overlap",
        "--exact",
        "--exclusive",
        f"--nodes={len(hosts)}",
        f"--ntasks={len(hosts) * config['gpus_per_node']}",
        f"--ntasks-per-node={config['gpus_per_node']}",
        f"--cpus-per-task={config['cpus_per_gpu']}",
        "--gpus-per-task=1",
        "--gpu-bind=single:1",
        f"--nodelist={','.join(hosts)}",
        "--kill-on-bad-exit=1",
        "--unbuffered",
        *base.container_args(config),
        "env",
        *[f"{k}={v}" for k, v in base.task_environment(config).items()],
        "/usr/bin/python3",
        "-m",
        "ifm_miles.evaluation",
        "worker",
        "--config",
        str(config_path),
    ]
    attempts = int(os.environ.get("EVAL_MAX_ATTEMPTS", "3"))
    if not 1 <= attempts <= 3:
        raise ValueError("EVAL_MAX_ATTEMPTS must be between one and three")
    for attempt in range(attempts):
        result = subprocess.run(prefix)
        if result.returncode == 0:
            break
        if attempt + 1 == attempts:
            raise subprocess.CalledProcessError(result.returncode, prefix)
        time.sleep(10)
    subprocess.run(
        [
            RUNTIME_PYTHON,
            "-m",
            "ifm_miles.summarize_math_passk_shards",
            "--input-dir",
            str(output / "shards"),
            "--output-json",
            str(summary),
            "--problem-metrics-jsonl",
            str(output / "problem_metrics.jsonl"),
            "--dataset-name",
            name,
            "--expected-problems",
            str(expected_rows),
            "--expected-shards",
            str(config["nodes"] * config["gpus_per_node"]),
            "--samples-per-prompt",
            str(config["samples"]),
        ],
        check=True,
    )
    if not base.summary_complete(summary, expected_rows, model.resolve()):
        raise RuntimeError(f"Evaluation summary did not pass completeness checks: {summary}")
    return report(output, grading)


def evaluate_ood_suites(config: dict, model: Path, output: Path, *, both: bool = True) -> None:
    from ood_eval.eval_ood import checked_data

    data_root = Path(os.environ.get("OOD_DATA_ROOT", DATA_ROOT / "ood"))
    names = os.environ.get("DATASETS", "all")
    names = OOD_NAMES if names == "all" else names.split(",")
    if not set(names) <= set(OOD_NAMES):
        raise ValueError("Unknown OOD dataset selection")
    suites = (
        [("ood_standard", 2048, 4096, 32, 4), ("ood_long_16k", 16384, 20480, 8, 1)]
        if both
        else [
            (
                "",
                config["max_new_tokens"],
                config["max_model_len"],
                config["max_running_requests"],
                config["problem_chunk_size"],
            )
        ]
    )
    for suite, new, context, requests, chunk in suites:
        for name in names:
            dataset, rows = checked_data(name, data_root)
            evaluate_dataset(
                {
                    **config,
                    "max_new_tokens": new,
                    "max_model_len": context,
                    "max_running_requests": requests,
                    "problem_chunk_size": chunk,
                },
                model,
                dataset,
                name,
                rows,
                output / suite / name,
            )


def read_online_config(root: Path, timeout: int = 172800) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for name in ("run_manifest.json", "held_allocation_manifest.json", "render_manifest.json"):
            manifest_path = root / name
            if not manifest_path.is_file():
                continue
            manifest = json.loads(manifest_path.read_text())
            path = Path(manifest["resolved_config"])
            if not path.is_file():
                continue
            expected = manifest.get("artifacts", {}).get("resolved_config_sha256")
            if expected and base.sha256(path) != expected:
                raise RuntimeError("Saved online configuration checksum mismatch")
            return yaml.safe_load(path.read_text())
        print(f"Waiting for training's saved configuration: {root}", flush=True)
        time.sleep(20)
    raise TimeoutError(f"No saved online configuration appeared: {root}")


def publish_joint_cache(
    online: dict,
    epoch: int,
    manifest: Path,
    checkpoint: Path,
    source_iteration: int,
    summary: Path | None = None,
) -> dict:
    from ifm_miles.miles_runtime.joint_cache import publish

    return publish(
        argparse.Namespace(
            run_root=online["run"]["root"],
            manifest=str(manifest),
            dataset=online["data"]["train_jsonl"],
            epoch=epoch,
            checkpoint=str(checkpoint),
            source_checkpoint_iteration=source_iteration,
            train_eval_summary=str(summary) if summary else None,
            tokenizer=online["model"]["hf_checkpoint"],
            wrong_tag=online["objective"]["udrl"]["wrong_tag"],
            max_seq_length=online["training"]["max_seq_length"],
            max_new_tokens=online["rollout"]["max_response_length"],
            min_target_tokens=online["objective"]["udrl"]["min_target_tokens"],
            samples_per_prompt=online["rollout"]["samples_per_prompt"],
            temperature=online["rollout"]["temperature"],
            top_p=online["rollout"]["top_p"],
        )
    )


def follow_epochs(config: dict, *, joint: bool = False) -> None:
    root = Path(os.environ["RUN_ROOT"])
    online = read_online_config(root)
    kind = os.environ.get(
        "TRAIN_KIND",
        "omni" if "omni" in Path(online["data"]["train_jsonl"]).name.lower() else "math",
    )
    config = {
        **config,
        "base_model": online["model"]["hf_checkpoint"],
        "prompt_mode": online["model"].get("prompt_mode", "instruct"),
    }
    train = Path(online["data"]["train_jsonl"])
    test = Path(
        os.environ.get(
            "TEST_JSONL",
            str(
                DATA_ROOT
                / "benchmarks"
                / ("omnimath_test_396.jsonl" if kind == "omni" else "math500_test.jsonl")
            ),
        )
    )
    train_name = "omni_math_train" if kind == "omni" else "math7500_train"
    test_name = "omni_math_test" if kind == "omni" else "math500_test"
    train_rows = sum(1 for line in train.open() if line.strip())
    test_rows = sum(1 for line in test.open() if line.strip())
    cycles = int(online["training"]["rollouts_per_epoch"])
    epochs = int(online["training"]["num_epochs"])
    total = int(online["training"]["num_rollouts"])
    every_checkpoint = os.environ.get("EVAL_EVERY_CHECKPOINTS", "0") == "1" and not joint
    interval = int(online["checkpoint"]["save_interval"]) if every_checkpoint else cycles
    checkpoint_root = root / "checkpoints"
    if joint and not (root / "frozen_caches/epoch_01/READY.json").is_file():
        manifest = Path(
            os.environ.get(
                "BOOTSTRAP_MANIFEST",
                str(
                    DATA_ROOT
                    / "offline"
                    / ("omnimath" if kind == "omni" else "math")
                    / "MANIFEST.json"
                ),
            )
        )
        publish_joint_cache(online, 1, manifest, Path(online["model"]["ref_load"]), -1)
    for target in range(interval, total + 1, interval):
        epoch = (target + cycles - 1) // cycles
        iteration = target - 1
        checkpoint = checkpoint_root / f"iter_{iteration:07d}"
        deadline = time.monotonic() + int(os.environ.get("CHECKPOINT_WAIT_SECONDS", "172800"))
        while (
            base.checkpoint_iteration(root) < iteration or not (checkpoint / ".metadata").is_file()
        ):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"No committed checkpoint {iteration} before deadline")
            train_pid = os.environ.get("TRAINING_PID")
            if train_pid:
                try:
                    os.kill(int(train_pid), 0)
                except ProcessLookupError as exc:
                    raise RuntimeError(
                        f"Training controller exited before checkpoint {iteration}"
                    ) from exc
            print(f"Waiting for checkpoint {iteration} (epoch {target / cycles:g})", flush=True)
            time.sleep(20)
        label = f"checkpoint_{target // interval:03d}" if every_checkpoint else f"epoch_{epoch:02d}"
        output = root / "evals" / label
        model = export_checkpoint(config, checkpoint, root / "hf_checkpoints" / label)
        cap = int(online["rollout"]["max_response_length"])
        in_domain = {
            **config,
            "max_new_tokens": cap,
            "max_model_len": int(online["training"]["max_seq_length"]),
        }
        evaluate_dataset(in_domain, model, train, train_name, train_rows, output / train_name)
        # Regeneration and frozen training caches consume only the original
        # symbolic grades. The selected reporting mode cannot change rewards.
        train_summary = output / train_name / "summary.json"
        if joint and epoch < epochs:
            source = root / "frozen_caches" / f"epoch_{epoch + 1:02d}" / "source"
            if not base.json_complete(source / "MANIFEST.json"):
                subprocess.run(
                    [
                        RUNTIME_PYTHON,
                        "-m",
                        "ifm_miles.build_offline_udrl_datasets",
                        "--input-dir",
                        str(output / train_name / "shards"),
                        "--output-dir",
                        str(source),
                        "--dataset",
                        str(train),
                        "--dataset-name",
                        train_name,
                        "--expected-problems",
                        str(train_rows),
                        "--expected-shards",
                        str(config["nodes"] * config["gpus_per_node"]),
                        "--samples-per-prompt",
                        str(config["samples"]),
                        "--expected-temperature",
                        str(config["temperature"]),
                        "--expected-top-p",
                        str(config["top_p"]),
                        "--prompt-mode",
                        "instruct",
                        "--correct-tag",
                        base.CORRECT_TAG,
                        "--wrong-tag",
                        online["objective"]["udrl"]["wrong_tag"],
                        "--min-target-tokens",
                        str(online["objective"]["udrl"]["min_target_tokens"]),
                    ],
                    check=True,
                )
            publish_joint_cache(
                online, epoch + 1, source / "MANIFEST.json", checkpoint, iteration, train_summary
            )
        evaluate_dataset(in_domain, model, test, test_name, test_rows, output / test_name)
        if os.environ.get("EVAL_OOD", "1" if kind == "omni" else "0") == "1":
            evaluate_ood_suites(config, model, output)
        base.record_status(
            root, epoch, "evaluation_complete", f"checkpoint={iteration} output={output}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("dataset", "ood", "follow", "worker"))
    parser.add_argument("action", nargs="?", choices=("plan", "run"), default="plan")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--joint", action="store_true")
    add_arguments(parser)
    args = parser.parse_args()
    apply_arguments(args)
    if args.command == "worker":
        worker(args.config)
        return
    config = settings()
    if args.action == "plan":
        print(
            json.dumps(
                {
                    **config,
                    "model": os.environ.get("MODEL_DIR"),
                    "dataset": os.environ.get("DATASET"),
                    "output": os.environ.get("OUTPUT_DIR"),
                    "ood": args.command == "ood",
                },
                indent=2,
            )
        )
        return
    if args.command == "follow":
        follow_epochs(config, joint=args.joint)
        return
    model = Path(os.environ.get("MODEL_DIR", ""))
    output = Path(os.environ["OUTPUT_DIR"])
    raw = os.environ.get("TORCH_DIST_CHECKPOINT")
    if raw:
        model = export_checkpoint(config, Path(raw), output / "exported_model")
    if not (model / "config.json").is_file():
        raise FileNotFoundError(
            "Set MODEL_DIR to an HF checkpoint or TORCH_DIST_CHECKPOINT to a saved iteration"
        )
    if args.command == "ood":
        evaluate_ood_suites(config, model, output, both=False)
    else:
        dataset = Path(os.environ["DATASET"])
        rows = int(os.environ.get("EXPECTED_PROBLEMS", "0")) or sum(
            1 for line in dataset.open() if line.strip()
        )
        evaluate_dataset(
            config, model, dataset, os.environ.get("DATASET_NAME", dataset.stem), rows, output
        )


if __name__ == "__main__":
    main()
