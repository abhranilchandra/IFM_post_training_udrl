"""Run baseline iterative wrong-only UDRL with teacher critiques in each SFT prompt.

Reuses the established training, evaluation, verifier, and checkpoint routines.
Only the prepared prompt is changed; target tokens and loss masks are preserved.
"""

from __future__ import annotations

from ifm_miles.paths import (
    PROJECT_ROOT as PORTABLE_PROJECT_ROOT,
    STORAGE_ROOT as PORTABLE_STORAGE_ROOT,
    DATA_ROOT as PORTABLE_DATA_ROOT,
    RUNTIME_PYTHON as PORTABLE_RUNTIME_PYTHON,
)

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from transformers import AutoTokenizer

from ifm_miles import offline_udrl_experiment as base
from ifm_miles.math_passk import atomic_write_json

from .audit_false_negatives import AUDIT_VERSION, audit_source
from .teacher_feedback import (
    MODEL_ID,
    PROMPT_VERSION,
    annotate,
    critique_row,
    gold_budget,
    inject,
    jsonl,
    preflight,
    sha256,
    teacher_messages,
)


OMNI_INITIAL = str(PORTABLE_DATA_ROOT / "offline/omnimath/offline_udrl_wrong_trainable.jsonl")
OMNI_INITIAL_SHA = "e51882a283e2dcbc4ab10fcb4c0a3b954a9c01ee9954b72d9301662f38733523"
OMNI_PROTOCOL = "d7eb703c7409fa24c594b569f6a1e606f1328fc82acd06ea54d8e8eefea0222f"


def defaults(dataset: str) -> None:
    root = os.environ.get("PROJECT_ROOT", base.PROJECT_ROOT_DEFAULT)
    storage = os.environ.get("STORAGE_ROOT", base.STORAGE_ROOT_DEFAULT)
    os.environ.setdefault("RUN_NAME", f"teacher_critique_iterative_udrl_{dataset}_10epoch_v1")
    os.environ.setdefault("RUN_ROOT", f"{storage}/runs/teacher_critique_udrl/{dataset}")
    os.environ.setdefault("TRAIN_NODE_OFFSET", "0")
    separate_eval = os.environ.get("IFM_EVAL_HELD_ALLOCATION_JOB_ID") or os.environ.get(
        "EVAL_ALLOCATION_JSON"
    )
    eval_offset = "0" if separate_eval else os.environ.get("TRAIN_NODES", "4")
    os.environ.setdefault("EVAL_NODE_OFFSET", eval_offset)
    os.environ.setdefault("MAX_SEQ_LENGTH", "8192" if dataset == "omni" else "4096")
    os.environ.setdefault("EVAL_MAX_NEW_TOKENS", "4096" if dataset == "omni" else "2048")
    os.environ.setdefault("EVAL_MAX_MODEL_LEN", "8192" if dataset == "omni" else "4096")
    if dataset == "omni":
        os.environ.setdefault("ROLLOUT_MAX_PROMPT_LEN", "4096")
        os.environ.setdefault("EVAL_MAX_RUNNING_REQUESTS", "32")
        os.environ.setdefault("INITIAL_WRONG_DATA", OMNI_INITIAL)
        os.environ.setdefault(
            "MATH7500_DATA", str(PORTABLE_DATA_ROOT / "benchmarks/omnimath_train_4000.jsonl")
        )
        os.environ.setdefault(
            "MATH500_DATA", str(PORTABLE_DATA_ROOT / "benchmarks/omnimath_test_396.jsonl")
        )
        os.environ.setdefault("TRAIN_DATASET_NAME", "omni_math_train")
        os.environ.setdefault("TEST_DATASET_NAME", "omni_math_test")
        os.environ.setdefault("TRAIN_EVAL_DIR", "omni_math_train")
        os.environ.setdefault("TEST_EVAL_DIR", "omni_math_test")
        os.environ.setdefault("TRAIN_EXPECTED_ROWS", "4000")
        os.environ.setdefault("TEST_EXPECTED_ROWS", "396")


def config_for(dataset: str) -> dict[str, Any]:
    previous_environment = os.environ.copy()
    try:
        defaults(dataset)
        config = base.make_config("iterative_wrong", "wrong")
    finally:
        os.environ.clear()
        os.environ.update(previous_environment)
    config["teacher_model"] = MODEL_ID
    config["teacher_url"] = os.environ.get("TEACHER_URL", "")
    config["gold_dataset"] = config["math7500_data"]
    config["critic_prompt_version"] = PROMPT_VERSION
    config["teacher_failure_policy"] = "retry_then_skip_with_durable_ledger_v1"
    config["false_negative_audit_version"] = AUDIT_VERSION if dataset == "omni" else "none"
    config["dataset_choice"] = dataset
    config["overlap_from_epoch"] = int(os.environ.get("OVERLAP_FROM_EPOCH", "3"))
    return config


def critique_artifacts(
    config: dict[str, Any],
    epoch: int,
    tokenizer: Any,
    source_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source = (
        source_override if source_override is not None else base.iterative_source(config, epoch)
    )
    source_path = Path(source["path"])
    if sha256(source_path) != source["sha256"]:
        raise RuntimeError(f"epoch {epoch}: source SHA-256 mismatch")
    output = Path(config["run_root"]) / f"teacher_feedback/epoch_{epoch:02d}/annotated_wrong.jsonl"
    if not config["teacher_url"]:
        raise RuntimeError("Set TEACHER_URL to the pinned model's OpenAI-compatible /v1 endpoint")
    return annotate(
        source_path,
        output,
        Path(config["gold_dataset"]),
        tokenizer,
        config["teacher_url"],
        config["teacher_model"],
    )


def prepared_with_critique(
    config: dict[str, Any], config_path: Path, host: str, epoch: int, tokenizer: Any
) -> str:
    original_source = base.iterative_source(config, epoch)
    source = audit_source(config, epoch, original_source)
    base.record_status(
        Path(config["run_root"]),
        epoch,
        "critique_start",
        f"source_rows={source['rows']} failure_policy=retry_then_skip",
    )
    annotation = critique_artifacts(config, epoch, tokenizer, source_override=source)
    # Batch only the retained source; fill the final batch using retained rows.
    retained = {
        **source,
        "path": annotation["path"],
        "sha256": annotation["sha256"],
        "rows": annotation["rows"],
        "wrong_rows": annotation["rows"],
    }
    root = Path(config["run_root"])
    epoch_root = root / f"training_inputs/epoch_{epoch:02d}"
    summary = epoch_root / "PREPARATION_SUMMARY.json"
    if (
        summary.exists()
        and json.loads(summary.read_text()).get("input_sha256") != retained["sha256"]
    ):
        if (root / f"epoch_plans/epoch_{epoch:02d}.json").exists():
            raise RuntimeError(f"epoch {epoch}: cannot change data after creating a training plan")
        archive = root / "pre_filter_preparations"
        archive.mkdir(exist_ok=True)
        epoch_root.rename(archive / f"epoch_{epoch:02d}_{time.time_ns()}")
    original = Path(
        base.prepare_iterative(config, config_path, host, epoch, source_override=retained)
    )
    output = original.with_name("wrong_teacher_critique_prepared_miles.jsonl")
    manifest_path = output.with_suffix(".manifest.json")
    if output.is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest.get("complete")
            and manifest.get("source_prepared_sha256") == sha256(original)
            and manifest.get("source_annotated_sha256") == annotation["sha256"]
            and manifest.get("max_seq_length") == config["max_seq_length"]
            and manifest.get("sha256") == sha256(output)
        ):
            return str(output)
        raise RuntimeError(f"epoch {epoch}: existing prepared critique data changed")
    result = inject(original, Path(annotation["path"]), output, tokenizer, config["max_seq_length"])
    atomic_write_json(
        manifest_path,
        {"complete": True, "epoch": epoch, "max_seq_length": config["max_seq_length"], **result},
    )
    return str(output)


def validate_teacher_layout(
    teacher_url: str, teacher_node: str | None, train_hosts: list[str], eval_hosts: list[str]
) -> None:
    occupied = set(train_hosts) | set(eval_hosts)
    teacher_hosts = {
        urlparse(url.strip()).hostname for url in teacher_url.split(",") if url.strip()
    }
    if teacher_hosts & occupied or teacher_node in occupied:
        raise ValueError("Teacher node must be separate from training and evaluation nodes")


def run_training_split(
    config: dict[str, Any],
    config_path: Path,
    epoch: int,
    prepared: str,
    plan_path: Path,
    plan: dict[str, Any],
    train_hosts: list[str],
) -> None:
    """One Ray cluster across two independently held Slurm allocations."""
    groups = config["train_job_groups"]
    if len(groups) != 2 or len(train_hosts) != config["train_nodes"]:
        raise ValueError("Split training requires two complete allocation groups")
    root = Path(config["run_root"])
    rollout_id = int(plan["rollout_id"])
    if base.checkpoint_iteration(root) < rollout_id:
        rendezvous = root / f"rendezvous/epoch_{epoch:02d}_{int(time.time())}_{os.getpid()}"
        rendezvous.mkdir(parents=True)
        processes = []
        try:
            for index, group in enumerate(groups):
                hosts = group["hosts"]
                command = [
                    *base.srun_prefix(config, group["job_id"]),
                    f"--nodes={len(hosts)}",
                    f"--ntasks={len(hosts)}",
                    "--ntasks-per-node=1",
                    "--cpus-per-task=64",
                    f"--gres=gpu:{config['gpus_per_node']}",
                    f"--nodelist={','.join(hosts)}",
                    "--gpu-bind=none",
                    "--label",
                    *base.worker_command(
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
                        str(plan_path),
                    ),
                ]
                command.insert(
                    command.index("env") + 1, f"IFM_TRAIN_RANK_OFFSET={group['rank_offset']}"
                )
                log_path = root / (
                    f"logs/train_epoch_{epoch:02d}.log"
                    if index == 0
                    else f"logs/train_epoch_{epoch:02d}_secondary.log"
                )
                handle = log_path.open("w", encoding="utf-8")
                processes.append(
                    (
                        subprocess.Popen(
                            command, stdout=handle, stderr=subprocess.STDOUT, text=True
                        ),
                        handle,
                    )
                )
            base.record_status(
                root,
                epoch,
                "train_start",
                f"target_rollouts={plan['target_steps']} batch={config['batch_size']} "
                f"nodes={','.join(train_hosts)} jobs={','.join(g['job_id'] for g in groups)}",
            )
            while True:
                states = [process.poll() for process, _ in processes]
                if any(state is not None and state != 0 for state in states):
                    raise RuntimeError(f"Split training step failed: {states}; inspect epoch logs")
                if all(state == 0 for state in states):
                    break
                time.sleep(5)
        except BaseException:
            for process, _ in processes:
                if process.poll() is None:
                    process.terminate()
            for process, _ in processes:
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
            raise
        finally:
            for _, handle in processes:
                handle.close()
        current = base.checkpoint_iteration(root)
        if current != rollout_id:
            raise RuntimeError(
                f"Epoch {epoch} ended at checkpoint {current}, expected {rollout_id}"
            )
        base.record_status(root, epoch, "train_complete", f"checkpoint_rollout_id={current}")
    else:
        base.record_status(root, epoch, "train_reused", f"checkpoint_rollout_id={rollout_id}")
    model = root / f"hf/rollout_{rollout_id}"
    if not base.hf_complete(model):
        raise RuntimeError(f"HF export is missing or incomplete: {model}")
    metrics_path = root / f"training_metrics/epoch_{epoch:02d}.json"
    log_path = root / f"logs/train_epoch_{epoch:02d}.log"
    if log_path.is_file() and not base.json_complete(metrics_path):
        metrics = base.extract_loss_metrics(log_path, metrics_path, epoch)
        base.record_status(
            root,
            epoch,
            "loss_recorded",
            f"first={metrics['loss']['first']:.8g} last={metrics['loss']['last']:.8g} "
            f"mean={metrics['loss']['mean']:.8g}",
        )


def run_ood_evaluations(
    config: dict[str, Any], epoch: int, plan: dict[str, Any], eval_hosts: list[str]
) -> None:
    """Run the established standard and 16k OOD suites on the two eval nodes."""
    if config["dataset_choice"] != "omni":
        return
    root = Path(config["run_root"])
    model = root / f"hf/rollout_{plan['rollout_id']}"
    script = Path(
        os.environ.get("OOD_EVAL_SCRIPT")
        or Path(os.environ.get("PROJECT_ROOT", base.PROJECT_ROOT_DEFAULT))
        / "scripts/eval/run_ood_eval.sh"
    )
    if not script.is_file():
        raise FileNotFoundError(f"OOD evaluator is missing: {script}")
    suites = (
        ("ood_standard", "2048", "4096", "32"),
        ("ood_long_16k", "16384", "20480", "8"),
    )
    for name, max_new, max_len, max_requests in suites:
        output = root / f"evals/epoch_{epoch:02d}/{name}"
        env = {
            **os.environ,
            "MODEL_DIR": str(model),
            "OUTPUT_DIR": str(output),
            "DATASETS": "all",
            "NODES": str(len(eval_hosts)),
            "GPUS_PER_NODE": str(config["gpus_per_node"]),
            "CPUS_PER_GPU": "8",
            "SAMPLES": "16",
            "TEMPERATURE": "1.0",
            "TOP_P": "0.95",
            "TOP_K": "-1",
            "SEED": "42",
            "MAX_NEW_TOKENS": max_new,
            "MAX_MODEL_LEN": max_len,
            "MAX_RUNNING_REQUESTS": max_requests,
            "PROBLEM_CHUNK_SIZE": "1" if name == "ood_long_16k" else "4",
            "HELD_JOB_ID": config["eval_job_id"],
            "HELD_NODELIST": ",".join(eval_hosts),
        }
        base.record_status(root, epoch, "ood_start", f"suite={name} nodes={','.join(eval_hosts)}")
        log = root / f"logs/ood_{name}_epoch_{epoch:02d}.log"
        with log.open("a", encoding="utf-8") as handle:
            subprocess.run(
                ["bash", str(script), "run"],
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=True,
            )
        for benchmark in (
            "aime_2024",
            "aime_2025",
            "aime_2026",
            "hmmt_feb_2025",
            "hmmt_feb_2026",
            "imo_answerbench",
        ):
            summary = output / benchmark / "summary.json"
            if not summary.is_file() or not json.loads(summary.read_text()).get("complete"):
                raise RuntimeError(f"OOD evaluation did not complete: {summary}")
        base.record_status(root, epoch, "ood_complete", f"suite={name} output={output}")


def train_epoch(
    config: dict[str, Any], config_path: Path, epoch: int, tokenizer: Any, train_hosts: list[str]
) -> tuple[Path, dict[str, Any]]:
    root = Path(config["run_root"])
    prepared = prepared_with_critique(config, config_path, train_hosts[0], epoch, tokenizer)
    summary_path = root / f"training_inputs/epoch_{epoch:02d}/PREPARATION_SUMMARY.json"
    preparation = json.loads(summary_path.read_text())
    preparation["base_prepared_sha256"] = preparation.get(
        "base_prepared_sha256", preparation["output_sha256"]
    )
    preparation["output_sha256"] = sha256(Path(prepared))
    preparation["output_jsonl"] = prepared
    preparation["prompt_layout"] = (
        "system math instruction + user problem + assistant wrong-tag and teacher feedback"
    )
    atomic_write_json(summary_path, preparation)
    base.record_status(root, epoch, "critique_ready", f"prepared={prepared}")
    plan_path, plan = base.create_epoch_plan(config, epoch, prepared)
    if config.get("train_job_groups"):
        run_training_split(config, config_path, epoch, prepared, plan_path, plan, train_hosts)
    else:
        base.run_training(config, config_path, epoch, prepared, plan_path, plan, train_hosts)
    return plan_path, plan


def run_schedule(
    config: dict[str, Any],
    config_path: Path,
    tokenizer: Any,
    train_hosts: list[str],
    eval_hosts: list[str],
) -> None:
    from .pipeline import generate_training_rollouts, generation_shards, report_epoch

    root = Path(config["run_root"])
    overlap = config.get("overlap_from_epoch", 0)
    reports = []
    errors = []
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint-reporting") as queue:
        for epoch in range(config["start_epoch"], config["end_epoch"] + 1):
            plan_path, plan = train_epoch(config, config_path, epoch, tokenizer, train_hosts)
            if not overlap or epoch < overlap - 1:
                base.run_evaluation(config, config_path, epoch, plan_path, plan, eval_hosts)
                base.build_iterative_datasets(
                    config,
                    config_path,
                    eval_hosts[0],
                    epoch,
                    config["eval_nodes"] * config["gpus_per_node"],
                )
                run_ood_evaluations(config, epoch, plan, eval_hosts)
            else:
                train_pool_ready = epoch < config["end_epoch"]
                if train_pool_ready:
                    generate_training_rollouts(config, epoch, plan_path, plan, train_hosts)
                    base.build_iterative_datasets(
                        config, config_path, train_hosts[0], epoch, generation_shards(config, epoch)
                    )
                # Queue only immutable checkpoint exports. A single reporting worker
                # owns both eval nodes while the main thread prepares/trains N+1.
                future = queue.submit(
                    report_epoch,
                    config,
                    epoch,
                    plan_path,
                    plan,
                    eval_hosts,
                    train_pool_ready,
                    run_ood_evaluations,
                )
                reports.append((epoch, future))
                base.record_status(
                    root,
                    epoch,
                    "reporting_queued",
                    f"next_training_epoch={epoch + 1 if train_pool_ready else 'none'}",
                )
            base.record_status(root, epoch, "datasets_complete", f"epoch={epoch}")
        base.record_status(
            root,
            config["end_epoch"],
            "training_schedule_complete",
            "waiting for queued train/test and OOD evaluations",
        )
        for epoch, future in reports:
            try:
                future.result()
            except Exception as exc:
                errors.append((epoch, str(exc)))
                base.record_status(root, epoch, "reporting_failed", str(exc))
    if errors:
        raise RuntimeError(
            f"Training completed, but checkpoint reporting remains incomplete: {errors}"
        )
    base.record_status(
        root,
        config["end_epoch"],
        "workflow_complete",
        f"completed requested epochs {config['start_epoch']}-{config['end_epoch']} and all evaluations",
    )


def run(dataset: str) -> None:
    config = config_for(dataset)
    if not config["teacher_url"]:
        raise RuntimeError("Set TEACHER_URL to the pinned teacher endpoint before running")
    missing = [
        path
        for path in [*base.required_paths(config), config["gold_dataset"]]
        if not Path(path).exists()
    ]
    if missing:
        raise FileNotFoundError(f"Required experiment inputs are missing: {missing}")
    job_id, first_hosts = base.resolve_allocation(config)
    config["job_id"] = job_id
    second_job = os.environ.get("IFM_SECOND_TRAIN_JOB_ID", "")
    if second_job:
        if second_job == job_id:
            raise ValueError("Second training allocation must differ from the first")
        second_id, second_hosts = base.resolve_allocation(
            {**config, "job_id": second_job, "allocation_json": ""}
        )
        if config["train_node_offset"] != 0 or config["train_nodes"] != len(first_hosts) + len(
            second_hosts
        ):
            raise ValueError(
                "Split training must use every node in both allocations, with offset zero"
            )
        hosts = first_hosts + second_hosts
        config["train_job_groups"] = [
            {"job_id": job_id, "hosts": first_hosts, "rank_offset": 0},
            {"job_id": second_id, "hosts": second_hosts, "rank_offset": len(first_hosts)},
        ]
    else:
        hosts = first_hosts
    config["hosts"] = hosts
    eval_pool = hosts
    if config["eval_job_id"] or config["eval_allocation_json"]:
        eval_id, eval_pool = base.resolve_allocation(
            {
                **config,
                "job_id": config["eval_job_id"],
                "allocation_json": config["eval_allocation_json"],
            }
        )
        config["eval_job_id"] = eval_id
    else:
        config["eval_job_id"] = job_id
    train_hosts, eval_hosts = base.validate_layout(config, hosts, eval_pool)
    validate_teacher_layout(
        config["teacher_url"], os.environ.get("TEACHER_NODE"), train_hosts, eval_hosts
    )
    config["eval_hosts"] = eval_hosts
    run_root = Path(config["run_root"])
    for folder in (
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
        "teacher_feedback",
        "source_audits",
        "pipeline_configs",
        "regeneration",
    ):
        (run_root / folder).mkdir(parents=True, exist_ok=True)
    config_path = run_root / "WORKFLOW_CONFIG.json"
    if config_path.is_file():
        previous = json.loads(config_path.read_text())
        for field in (
            "dataset_choice",
            "source",
            "gold_dataset",
            "teacher_model",
            "max_seq_length",
            "eval_samples",
            "eval_temperature",
            "eval_top_p",
            "false_negative_audit_version",
        ):
            if previous.get(field) != config.get(field):
                raise RuntimeError(f"resume configuration changed: {field}")
    atomic_write_json(config_path, config)
    tokenizer = AutoTokenizer.from_pretrained(config["base_model"], local_files_only=True)
    lock_path = Path(config["allocation_lock"])
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        base.record_status(run_root, 0, "teacher", f"model={MODEL_ID} dataset={dataset}")
        run_schedule(config, config_path, tokenizer, train_hosts, eval_hosts)


def smoke(dataset: str) -> None:
    """Query three distinct audited wrong rollouts without starting training."""
    config = config_for(dataset)
    if not config["teacher_url"]:
        raise RuntimeError("Set TEACHER_URL before the live teacher smoke test")
    tokenizer = AutoTokenizer.from_pretrained(config["base_model"], local_files_only=True)
    budget = gold_budget(Path(config["gold_dataset"]), tokenizer)
    source = base.iterative_source(config, 1)
    source_path = Path(source["path"])
    if sha256(source_path) != source["sha256"]:
        raise RuntimeError("Initial wrong-source SHA-256 mismatch")
    preflight(config["teacher_url"], config["teacher_model"])
    seen_questions: set[str] = set()
    examples: list[dict[str, Any]] = []
    for line, row in jsonl(source_path):
        question = str(row.get("problem_id") or row["problem"])
        if question in seen_questions:
            continue
        seen_questions.add(question)
        critique, tokens = critique_row(
            config["teacher_url"],
            config["teacher_model"],
            row,
            tokenizer,
            budget["critique_token_limit"],
            timeout=600,
            attempts=3,
        )
        examples.append(
            {
                "source_line": line,
                "source_id": row["id"],
                "verified_outcome": row["outcome"],
                "teacher_messages": teacher_messages(row, budget["critique_token_limit"]),
                "critique": critique,
                "critique_qwen_tokens": tokens,
            }
        )
        if len(examples) == 3:
            break
    if len(examples) != 3:
        raise RuntimeError("Initial source has fewer than three distinct questions")
    output = Path(config["run_root"]) / "teacher_feedback" / f"smoke_{dataset}.json"
    atomic_write_json(
        output,
        {
            "prompt_version": PROMPT_VERSION,
            "teacher_model": config["teacher_model"],
            "teacher_url": config["teacher_url"],
            "source_sha256": source["sha256"],
            "gold_budget": budget,
            "examples": examples,
        },
    )
    print(
        json.dumps(
            {
                "smoke_path": str(output),
                "examples": len(examples),
                "critique_token_limit": budget["critique_token_limit"],
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "smoke", "run"])
    parser.add_argument("dataset", choices=["math7500", "omni"])
    args = parser.parse_args()
    if args.command == "run":
        run(args.dataset)
    elif args.command == "smoke":
        smoke(args.dataset)
    else:
        config = config_for(args.dataset)
        tokenizer = AutoTokenizer.from_pretrained(config["base_model"], local_files_only=True)
        budget = gold_budget(Path(config["gold_dataset"]), tokenizer)
        print(
            json.dumps(
                {
                    "run_root": config["run_root"],
                    "source": config["source"],
                    "teacher_model": MODEL_ID,
                    "teacher_url": config["teacher_url"],
                    "gold_budget": budget,
                    "train_nodes": config["train_nodes"],
                    "train_node_offset": config["train_node_offset"],
                    "eval_nodes": config["eval_nodes"],
                    "eval_node_offset": config["eval_node_offset"],
                    "max_seq_length": config["max_seq_length"],
                    "eval_samples": config["eval_samples"],
                    "eval_max_new_tokens": config["eval_max_new_tokens"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
