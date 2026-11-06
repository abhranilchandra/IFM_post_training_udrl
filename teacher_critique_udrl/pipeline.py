"""Regenerate on training nodes; serialize checkpoint reporting on eval nodes."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time
from typing import Any, Callable

from ifm_miles import offline_udrl_experiment as base
from ifm_miles.math_passk import atomic_write_json


def generate_training_rollouts(
    config: dict[str, Any],
    epoch: int,
    plan_path: Path,
    plan: dict[str, Any],
    train_hosts: list[str],
) -> None:
    """Generate/verify one complete train pool from the epoch's immutable HF export."""
    root = Path(config["run_root"])
    model = root / f"hf/rollout_{plan['rollout_id']}"
    if not base.hf_complete(model):
        raise RuntimeError(f"Regeneration requires a complete frozen export: {model}")
    generation_root = root / f"regeneration/after_epoch_{epoch:02d}"
    train_root = generation_root / config["train_eval_dir"]
    summary = train_root / "summary.json"
    report_train = root / f"evals/epoch_{epoch:02d}" / config["train_eval_dir"]
    # Preserve already completed train evaluation on a resume or boundary handoff.
    if base.summary_complete(report_train / "summary.json", config["train_expected_rows"], model):
        return
    shards = len(train_hosts) * config["gpus_per_node"]
    generation = {**config, "eval_dataset_scope": "train", "eval_output_root": str(generation_root)}
    config_path = root / f"pipeline_configs/generate_epoch_{epoch:02d}.json"
    atomic_write_json(config_path, generation)
    groups = config.get("train_job_groups") or [
        {"job_id": config["job_id"], "hosts": train_hosts, "rank_offset": 0}
    ]
    if not base.summary_complete(summary, config["train_expected_rows"], model):
        base.record_status(
            root,
            epoch,
            "regeneration_start",
            f"checkpoint={model} shards={shards} nodes={','.join(train_hosts)}",
        )
        for attempt in range(1, config["eval_max_attempts"] + 1):
            processes = []
            try:
                for index, group in enumerate(groups):
                    hosts = group["hosts"]
                    command = [
                        *base.srun_prefix(config, group["job_id"]),
                        f"--nodes={len(hosts)}",
                        f"--ntasks={len(hosts) * config['gpus_per_node']}",
                        f"--ntasks-per-node={config['gpus_per_node']}",
                        f"--cpus-per-task={config['eval_cpus_per_task']}",
                        "--gpus-per-task=1",
                        f"--nodelist={','.join(hosts)}",
                        "--gpu-bind=single:1",
                        "--label",
                        *base.worker_command(
                            generation,
                            config_path,
                            "eval-worker",
                            "--epoch",
                            str(epoch),
                            "--eval-shards",
                            str(shards),
                            "--attempt",
                            str(attempt),
                            "--epoch-plan",
                            str(plan_path),
                        ),
                    ]
                    command.insert(
                        command.index("env") + 1,
                        f"IFM_EVAL_RANK_OFFSET={group['rank_offset'] * config['gpus_per_node']}",
                    )
                    log = root / f"logs/regenerate_epoch_{epoch:02d}_group_{index}.log"
                    handle = log.open("a", encoding="utf-8")
                    processes.append(
                        (subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT), handle)
                    )
                while True:
                    states = [process.poll() for process, _ in processes]
                    if any(code is not None and code != 0 for code in states):
                        raise RuntimeError(f"Regeneration group failed: {states}")
                    if all(code == 0 for code in states):
                        break
                    time.sleep(5)
                break
            except BaseException as exc:
                for process, _ in processes:
                    if process.poll() is None:
                        process.terminate()
                for process, _ in processes:
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                if not isinstance(exc, Exception) or attempt == config["eval_max_attempts"]:
                    raise
                base.record_status(
                    root, epoch, "regeneration_retry", f"attempt={attempt} error={exc}"
                )
                time.sleep(10)
            finally:
                for _, handle in processes:
                    handle.close()
        base.run_one_node(
            generation,
            config_path,
            train_hosts[0],
            root / f"logs/summarize_regeneration_epoch_{epoch:02d}.log",
            "summarize-worker",
            "--epoch",
            str(epoch),
            "--eval-shards",
            str(shards),
        )
    if not base.summary_complete(summary, config["train_expected_rows"], model):
        raise RuntimeError(f"Incomplete train-generation summary: {summary}")
    report_train.parent.mkdir(parents=True, exist_ok=True)
    if report_train.exists() or report_train.is_symlink():
        if report_train.resolve() != train_root.resolve():
            raise RuntimeError(f"Refusing to replace an existing train evaluation: {report_train}")
    else:
        report_train.symlink_to(train_root, target_is_directory=True)
    manifest = {
        "complete": True,
        "epoch": epoch,
        "checkpoint": str(model),
        "generation_root": str(generation_root),
        "shards": shards,
        "train_hosts": train_hosts,
        "source_summary_sha256": base.sha256(summary),
        "train_score_policy": "reuse the same complete gold-verified rollouts; no duplicate sampling",
    }
    atomic_write_json(generation_root / "GENERATION_MANIFEST.json", manifest)
    base.record_status(root, epoch, "regeneration_complete", f"shards={shards} summary={summary}")


def generation_shards(config: dict[str, Any], epoch: int) -> int:
    """Read the actual shard count, including a resumed pre-overlap train pool."""
    root = Path(config["run_root"])
    manifest = root / f"regeneration/after_epoch_{epoch:02d}/GENERATION_MANIFEST.json"
    if manifest.exists():
        return int(json.loads(manifest.read_text())["shards"])
    summary = root / f"evals/epoch_{epoch:02d}" / config["train_eval_dir"] / "summary.json"
    return int(json.loads(summary.read_text())["integrity"]["shards"])


def report_epoch(
    config: dict[str, Any],
    epoch: int,
    plan_path: Path,
    plan: dict[str, Any],
    eval_hosts: list[str],
    train_pool_ready: bool,
    run_ood: Callable[..., None],
) -> None:
    """One queue owns both eval nodes; all jobs read versioned frozen exports."""
    root = Path(config["run_root"])
    reporting = {**config, "eval_dataset_scope": "test" if train_pool_ready else "all"}
    path = root / f"pipeline_configs/report_epoch_{epoch:02d}.json"
    atomic_write_json(path, reporting)
    base.record_status(root, epoch, "reporting_start", f"train_pool_reused={train_pool_ready}")
    base.run_evaluation(reporting, path, epoch, plan_path, plan, eval_hosts)
    for attempt in range(1, config["eval_max_attempts"] + 1):
        try:
            run_ood(reporting, epoch, plan, eval_hosts)
            break
        except (subprocess.CalledProcessError, RuntimeError):
            if attempt == config["eval_max_attempts"]:
                raise
            base.record_status(
                root, epoch, "ood_retry", f"attempt={attempt}; resume frozen-checkpoint outputs"
            )
            time.sleep(10)
    atomic_write_json(
        root / f"evals/epoch_{epoch:02d}/REPORTING_COMPLETE.json",
        {
            "complete": True,
            "epoch": epoch,
            "checkpoint": str(root / f"hf/rollout_{plan['rollout_id']}"),
        },
    )
    base.record_status(
        root, epoch, "reporting_complete", "train/test and requested OOD suites complete"
    )
