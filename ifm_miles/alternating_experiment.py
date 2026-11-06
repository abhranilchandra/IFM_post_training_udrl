"""Alternate one GRPO epoch and one offline wrong-only UDRL epoch per round.

Both orderings are supported. Optimizer state is reset at each objective
boundary, as in the phase experiments; the KL reference remains the base model.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess

from ifm_miles import evaluation
from ifm_miles import offline_udrl_experiment as base
from ifm_miles.math_passk import atomic_write_json
from ifm_miles.paths import DATA_ROOT, PROJECT_ROOT, RUNTIME_PYTHON, STORAGE_ROOT


@contextmanager
def environment(values: dict):
    previous = os.environ.copy()
    os.environ.update({key: str(value) for key, value in values.items()})
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(previous)


def specification(dataset: str, order: str) -> dict:
    omni = dataset == "omni"
    name = os.environ.get("RUN_NAME", f"{dataset}_alternating_{order}")
    train = Path(
        os.environ.get(
            "TRAIN_JSONL",
            DATA_ROOT
            / "benchmarks"
            / ("omnimath_train_4000.jsonl" if omni else "math7500_train.jsonl"),
        )
    )
    rows = sum(1 for line in train.open() if line.strip())
    questions = int(os.environ.get("ROLLOUT_BATCH_SIZE", "64"))
    samples = int(os.environ.get("SAMPLES_PER_PROMPT", "16"))
    batch = int(os.environ.get("GLOBAL_BATCH_SIZE", "1024"))
    steps = int(os.environ.get("STEPS_PER_ROLLOUT", "1"))
    if min(rows, questions, samples, batch, steps, int(os.environ.get("ROUNDS", "10"))) < 1:
        raise ValueError("Dataset, batch, rollout, and round counts must be positive")
    if questions * samples != batch * steps:
        raise ValueError(
            "rollout questions × group size must equal global batch × steps per rollout"
        )
    return {
        "dataset": dataset,
        "order": order,
        "run_name": name,
        "run_root": os.environ.get("RUN_ROOT", str(STORAGE_ROOT / "runs" / name)),
        "train": str(train),
        "rows": rows,
        "rounds": int(os.environ.get("ROUNDS", "10")),
        "questions": questions,
        "samples": samples,
        "global_batch": batch,
        "steps_per_rollout": steps,
        "grpo_steps_per_phase": math.ceil(rows / questions) * steps,
        "rollouts_per_phase": math.ceil(rows / questions),
        "max_response": int(os.environ.get("MAX_RESPONSE_LENGTH", "4096" if omni else "2048")),
        "max_seq": int(os.environ.get("MAX_SEQ_LENGTH", "8192" if omni else "4096")),
        "base_torch": os.environ.get(
            "BASE_TORCH_DIST", str(STORAGE_ROOT / "checkpoints/qwen3_4b_instruct_2507_torch_dist")
        ),
        "base_model": os.environ.get(
            "BASE_MODEL", str(STORAGE_ROOT / "models/Qwen3-4B-Instruct-2507")
        ),
        "udrl_batch": int(os.environ.get("UDRL_BATCH_SIZE", "256")),
        "udrl_scheduler_epochs": int(os.environ.get("UDRL_SCHEDULER_EPOCHS", "10")),
    }


def grpo_overrides(spec: dict, phase: Path, initial: Path) -> list[str]:
    nodes, gpus = int(os.environ.get("NUM_NODES", "4")), int(os.environ.get("GPUS_PER_NODE", "8"))
    actors = int(os.environ.get("ACTOR_NODES", "1"))
    values = {
        "run.name": phase.name,
        "run.root": str(phase),
        "run.seed": int(os.environ.get("RUN_SEED", "42")),
        "runtime.nodes": nodes,
        "runtime.gpus_per_node": gpus,
        "runtime.cpus_per_node": int(os.environ.get("CPUS_PER_NODE", "64")),
        "runtime.host_python": RUNTIME_PYTHON,
        "runtime.container_image": os.environ.get(
            "CONTAINER_IMAGE", str(STORAGE_ROOT / "containers/radixark-miles-cu12-9b8275d6.sqsh")
        ),
        "runtime.container_image_sha256": os.environ.get(
            "CONTAINER_IMAGE_SHA256",
            "51370fdcb969811b15e9f514f97073cdc06d4e76b8794d0e13537c7de541e10a",
        ),
        "topology.actor_nodes": actors,
        "topology.actor_gpus_per_node": gpus,
        "topology.rollout_nodes": nodes - actors,
        "topology.rollout_gpus_per_node": gpus,
        "topology.rollout_gpus": (nodes - actors) * gpus,
        "topology.eval_gpus": 0,
        "model.hf_checkpoint": spec["base_model"],
        "model.initial_load": str(initial),
        "model.ref_load": os.environ.get("REF_LOAD", spec["base_torch"]),
        "model.prompt_mode": "instruct",
        "data.train_jsonl": spec["train"],
        "data.limit": spec["rows"],
        "data.seed": 42,
        "training.num_epochs": 1,
        "training.global_batch_size": spec["global_batch"],
        "training.num_steps_per_rollout": spec["steps_per_rollout"],
        "training.max_seq_length": spec["max_seq"],
        "training.learning_rate": float(os.environ.get("LEARNING_RATE", "1e-6")),
        "training.min_learning_rate": float(os.environ.get("MIN_LEARNING_RATE", "1e-7")),
        "training.lr_warmup_fraction": float(os.environ.get("LR_WARMUP_FRACTION", "0.03")),
        "rollout.batch_size": spec["questions"],
        "rollout.samples_per_prompt": spec["samples"],
        "rollout.max_response_length": spec["max_response"],
        "rollout.temperature": 1.0,
        "rollout.top_p": 0.95,
        "objective.kind": "grpo",
        "objective.kl.enabled": True,
        "objective.kl.coefficient": float(os.environ.get("KL_COEFFICIENT", "0.001")),
        "checkpoint.save_interval": spec["rollouts_per_phase"],
        "logging.wandb": os.environ.get("WANDB_ENABLED", "false").lower() == "true",
        "logging.wandb_mode": os.environ.get("WANDB_MODE", "offline"),
    }
    return [f"{key}={json.dumps(value)}" for key, value in values.items()]


def build_wrong_source(spec: dict, grpo_phase: Path, output: Path) -> Path:
    manifest = output / "MANIFEST.json"
    if base.json_complete(manifest):
        return manifest
    config = evaluation.settings()
    name = "omni_math_train" if spec["dataset"] == "omni" else "math7500_train"
    subprocess.run(
        [
            RUNTIME_PYTHON,
            "-m",
            "ifm_miles.build_offline_udrl_datasets",
            "--input-dir",
            str(grpo_phase / "evals/epoch_01" / name / "shards"),
            "--output-dir",
            str(output),
            "--dataset",
            spec["train"],
            "--dataset-name",
            name,
            "--expected-problems",
            str(spec["rows"]),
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
            base.WRONG_TAG,
            "--min-target-tokens",
            "32",
        ],
        check=True,
    )
    return manifest


def convert_udrl(spec: dict, phase: Path, output: Path) -> Path:
    if (output / "latest_checkpointed_iteration.txt").is_file():
        if (output / "latest_checkpointed_iteration.txt").read_text().strip() == "release" and (
            output / "release/.metadata"
        ).is_file():
            return output
        raise RuntimeError(f"Existing conversion is not a complete model-only release: {output}")
    plan = json.loads((phase / "epoch_plans/epoch_01.json").read_text())
    hf = phase / f"hf/rollout_{plan['rollout_id']}"
    if not base.hf_complete(hf):
        raise RuntimeError(f"Missing UDRL HF export: {hf}")
    allocation = os.environ["ALLOCATION_JSON"]
    job, hosts = base.resolve_allocation({"job_id": "", "allocation_json": allocation})
    offset = int(os.environ.get("TRAIN_NODE_OFFSET", "0"))
    config = evaluation.settings()
    model_args = base.load_model_args(
        os.environ.get(
            "MODEL_ARGS_FILE", str(PROJECT_ROOT / "configs/model_args/qwen3_4b_instruct_2507.sh")
        )
    )
    command = evaluation.container_command(config, job, hosts[offset : offset + 1])
    subprocess.run(
        [
            *command,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node",
            "1",
            "--master_port",
            "29640",
            str(Path(config["miles_root"]) / "tools/convert_hf_to_torch_dist.py"),
            *model_args,
            "--hf-checkpoint",
            str(hf),
            "--save",
            str(output),
            "--megatron-to-hf-mode",
            "raw",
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
            "--bf16",
            "--transformer-impl",
            "transformer_engine",
            "--no-rope-fusion",
            "--no-persist-layer-norm",
            "--no-gradient-accumulation-fusion",
            "--no-masked-softmax-fusion",
            "--attention-dropout",
            "0.0",
            "--hidden-dropout",
            "0.0",
        ],
        check=True,
    )
    if not (output / "release/.metadata").is_file():
        raise RuntimeError(f"Conversion failed: {output}")
    return output


def run(spec: dict, extra: list[str]) -> None:
    root = Path(spec["run_root"])
    root.mkdir(parents=True, exist_ok=True)
    state = root / "SEQUENCE_CONFIG.json"
    if state.exists() and json.loads(state.read_text()) != spec:
        raise RuntimeError("Alternating-run specification changed on resume")
    atomic_write_json(state, spec)
    kind = spec["dataset"]
    omni = kind == "omni"
    source = Path(
        os.environ.get(
            "BOOTSTRAP_MANIFEST",
            str(DATA_ROOT / "offline" / ("omnimath" if omni else "math") / "MANIFEST.json"),
        )
    )
    incoming = Path(spec["base_torch"])
    allocation = os.environ.get("ALLOCATION_JSON")
    if not allocation:
        raise ValueError("Set ALLOCATION_JSON to a current held-allocation record")
    order = ("grpo", "udrl") if spec["order"] == "grpo_first" else ("udrl", "grpo")
    with (root / "sequence.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for round_id in range(1, spec["rounds"] + 1):
            for method in order:
                phase = root / f"phases/{method}_{round_id:02d}"
                if method == "grpo":
                    expected = spec["rollouts_per_phase"] - 1
                    if not (phase / f"checkpoints/iter_{expected:07d}/.metadata").is_file():
                        overrides = grpo_overrides(spec, phase, incoming) + extra
                        command = [
                            RUNTIME_PYTHON,
                            "-m",
                            "ifm_miles.miles_runtime.held_allocation",
                            "--allocation",
                            allocation,
                            "run",
                            str(
                                PROJECT_ROOT
                                / "configs/miles_runtime/qwen3_4b_instruct_grpo_sync_4node.yaml"
                            ),
                            "--node-offset",
                            os.environ.get("TRAIN_NODE_OFFSET", "0"),
                        ]
                        for value in overrides:
                            command.extend(["--set", value])
                        subprocess.run(command, check=True)
                    with environment(
                        {"RUN_ROOT": phase, "TRAIN_KIND": kind, "EVAL_EVERY_CHECKPOINTS": 0}
                    ):
                        evaluation.follow_epochs(evaluation.settings())
                    incoming = phase / "checkpoints"
                    source = build_wrong_source(
                        spec, phase, root / f"sources/from_grpo_{round_id:02d}"
                    )
                else:
                    manifest = json.loads(source.read_text())
                    artifact = manifest["artifacts"]["offline_udrl_wrong_trainable"]
                    updates = {
                        "RUN_NAME": phase.name,
                        "RUN_ROOT": phase,
                        "BASE_TORCH_DIST": incoming,
                        "TRAIN_BATCH_SIZE": spec["udrl_batch"],
                        "TOTAL_EPOCHS": spec["udrl_scheduler_epochs"],
                        "START_EPOCH": 1,
                        "END_EPOCH": 1,
                        "MAX_SEQ_LENGTH": spec["max_seq"],
                        "INITIAL_WRONG_DATA": artifact["path"],
                        "INITIAL_WRONG_SHA256": artifact["sha256"],
                        "INITIAL_WRONG_ROWS": artifact["rows"],
                        "INITIAL_WRONG_PROTOCOL_HASH": manifest["protocol_hash"],
                        "SOURCE_CORRECT_TAG": manifest["prompt_tags"]["correct"],
                        "SOURCE_WRONG_TAG": manifest["prompt_tags"]["wrong"],
                        "MATH7500_DATA": spec["train"],
                        "MATH500_DATA": DATA_ROOT
                        / "benchmarks"
                        / ("omnimath_test_396.jsonl" if omni else "math500_test.jsonl"),
                        "TRAIN_EXPECTED_ROWS": spec["rows"],
                        "TEST_EXPECTED_ROWS": 396 if omni else 500,
                        "TRAIN_DATASET_NAME": "omni_math_train" if omni else "math7500_train",
                        "TEST_DATASET_NAME": "omni_math_test" if omni else "math500_test",
                        "TRAIN_EVAL_DIR": "omni_math_train" if omni else "math7500_train",
                        "TEST_EVAL_DIR": "omni_math_test" if omni else "math500",
                        "EVAL_MAX_NEW_TOKENS": spec["max_response"],
                        "EVAL_MAX_MODEL_LEN": spec["max_seq"],
                        "ROLLOUT_MAX_PROMPT_LEN": 4096 if omni else 2048,
                        "ALLOCATION_LOCK": phase / "allocation.lock",
                    }
                    with environment(updates):
                        subprocess.run(
                            [
                                RUNTIME_PYTHON,
                                "-m",
                                "ifm_miles.offline_udrl_experiment",
                                "run",
                                "iterative_wrong",
                            ],
                            check=True,
                        )
                    if round_id < spec["rounds"] or spec["order"] == "udrl_first":
                        incoming = convert_udrl(
                            spec, phase, root / f"conversions/udrl_{round_id:02d}_release"
                        )
                base.record_status(
                    root, round_id, "phase_complete", f"method={method} root={phase}"
                )
    atomic_write_json(
        root / "SEQUENCE_COMPLETE.json", {"complete": True, "phases": spec["rounds"] * 2}
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run"), default="plan", nargs="?")
    parser.add_argument("--dataset", choices=("math", "omni"), default="omni")
    parser.add_argument("--order", choices=("grpo_first", "udrl_first"), default="grpo_first")
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    args = parser.parse_args()
    spec = specification(args.dataset, args.order)
    if args.action == "plan":
        print(json.dumps(spec, indent=2))
    else:
        run(spec, args.overrides)


if __name__ == "__main__":
    main()
