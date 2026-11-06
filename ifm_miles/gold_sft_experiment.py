"""Train ordinary gold-solution SFT using the established Miles SFT backend."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path

from ifm_miles import offline_udrl_experiment as base
from ifm_miles.math_passk import atomic_write_json
from ifm_miles.paths import DATA_ROOT, STORAGE_ROOT


def config_for() -> dict:
    config = base.make_config("fixed", "correct")
    source = Path(os.environ.get("GOLD_DATA", DATA_ROOT / "benchmarks/math7500_train.jsonl"))
    if not source.is_file():
        raise FileNotFoundError(source)
    rows = sum(1 for line in source.open() if line.strip())
    batch = int(os.environ.get("TRAIN_BATCH_SIZE", "256"))
    if batch < 1 or rows < 1:
        raise ValueError("Gold input and batch size must be nonempty/positive")
    count = math.ceil(rows / batch) * batch
    epochs = config["total_epochs"]
    name = os.environ.get("RUN_NAME", "gold_sft_qwen3_4b_math7500")
    root = os.environ.get("RUN_ROOT", str(STORAGE_ROOT / "runs" / name))
    config.update(
        {
            "run_name": name,
            "run_root": root,
            "variant": "gold",
            "batch_size": batch,
            "source": {"path": str(source), "sha256": base.sha256(source), "rows": rows},
            "scheduled_rows": count,
            "steps_per_epoch": count // batch,
            "total_steps": epochs * count // batch,
            "lr_warmup_iters": math.ceil(epochs * count // batch * 0.03),
            "rollout_shuffle": True,
            "training_variant": "gold_solution_sft",
            "solution_key": os.environ.get("SOLUTION_KEY", "solution"),
            "gold_overflow": os.environ.get("GOLD_OVERFLOW", "error"),
            "allocation_lock": os.environ.get("ALLOCATION_LOCK", root + "/allocation.lock"),
        }
    )
    for unused in (
        "correct_tag",
        "wrong_tag",
        "source_protocol_hash",
        "source_correct_tag",
        "source_wrong_tag",
        "selection_wrong_reference",
        "correct_subset_rows",
        "wrong_per_batch",
    ):
        config.pop(unused, None)
    return config


def run() -> None:
    config = config_for()
    root = Path(config["run_root"])
    job, hosts = base.resolve_allocation(config)
    config.update(job_id=job, hosts=hosts)
    eval_pool = hosts
    if config["eval_job_id"] or config["eval_allocation_json"]:
        eval_job, eval_pool = base.resolve_allocation(
            {
                **config,
                "job_id": config["eval_job_id"],
                "allocation_json": config["eval_allocation_json"],
            }
        )
        config["eval_job_id"] = eval_job
    else:
        config["eval_job_id"] = job
    evaluate = os.environ.get("EVAL_EVERY_EPOCH", "1") == "1"
    if evaluate:
        train_hosts, eval_hosts = base.validate_layout(config, hosts, eval_pool)
    else:
        offset = config["train_node_offset"]
        train_hosts, eval_hosts = hosts[offset : offset + config["train_nodes"]], []
        if len(train_hosts) != config["train_nodes"]:
            raise ValueError("Requested training nodes exceed allocation")
    config["eval_hosts"] = eval_hosts
    for name in (
        "cache",
        "checkpoints",
        "data",
        "dump",
        "epoch_plans",
        "evals",
        "hf",
        "logs",
        "rendezvous",
        "training_metrics",
    ):
        (root / name).mkdir(parents=True, exist_ok=True)
    config_path = root / "WORKFLOW_CONFIG.json"
    if config_path.exists():
        old = json.loads(config_path.read_text())
        for key in ("source", "max_seq_length", "batch_size", "solution_key", "gold_overflow"):
            if old[key] != config[key]:
                raise RuntimeError(f"Gold SFT resume configuration changed: {key}")
    atomic_write_json(config_path, config)
    prepared, summary_path = (
        root / "data/gold_sft_miles.jsonl",
        root / "data/PREPARATION_SUMMARY.json",
    )
    lock_path = Path(config["allocation_lock"])
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        base.run_one_node(
            config,
            config_path,
            train_hosts[0],
            root / "logs/prepare_gold.log",
            "module-worker",
            "--module",
            "ifm_miles.prepare_gold_sft",
            "--",
            "--input",
            config["source"]["path"],
            "--output",
            str(prepared),
            "--summary",
            str(summary_path),
            "--tokenizer",
            config["base_model"],
            "--max-seq-length",
            str(config["max_seq_length"]),
            "--batch-size",
            str(config["batch_size"]),
            "--solution-key",
            config["solution_key"],
            "--overflow",
            config["gold_overflow"],
        )
        summary = json.loads(summary_path.read_text())
        steps = summary["output_rows"] // config["batch_size"]
        config.update(
            scheduled_rows=summary["output_rows"],
            steps_per_epoch=steps,
            total_steps=steps * config["total_epochs"],
            lr_warmup_iters=math.ceil(steps * config["total_epochs"] * 0.03),
        )
        atomic_write_json(config_path, config)
        for epoch in range(config["start_epoch"], config["end_epoch"] + 1):
            plan_path, plan = base.create_epoch_plan(config, epoch, str(prepared))
            base.run_training(
                config, config_path, epoch, str(prepared), plan_path, plan, train_hosts
            )
            if evaluate:
                base.run_evaluation(config, config_path, epoch, plan_path, plan, eval_hosts)
        base.record_status(
            root, config["end_epoch"], "workflow_complete", "gold-solution SFT complete"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run"), default="plan", nargs="?")
    args = parser.parse_args()
    if args.action == "plan":
        print(json.dumps(config_for(), indent=2))
    else:
        run()


if __name__ == "__main__":
    main()
