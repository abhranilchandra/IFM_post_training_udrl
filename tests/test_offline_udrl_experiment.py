from __future__ import annotations

import json
from pathlib import Path

import ifm_miles.offline_udrl_experiment as experiment
from ifm_miles.offline_udrl_experiment import (
    create_epoch_plan,
    extract_loss_metrics,
    iterative_source,
    make_config,
    ray_dashboard_host,
    ray_temp_dir,
    run_one_node,
    validate_layout,
)


def preparation(path: Path, *, source_rows: int, output_rows: int, reused: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "complete": True,
                "source_rows": source_rows,
                "output_rows": output_rows,
                "output_sha256": "prepared-sha",
                "reused_rows": {"wrong": reused},
            }
        ),
        encoding="utf-8",
    )


def test_iterative_config_has_dynamic_full_dataset_epochs(monkeypatch) -> None:
    monkeypatch.delenv("TRAIN_ROWS_PER_EPOCH", raising=False)
    config = make_config("iterative_wrong", "wrong")
    assert config["scheduled_rows"] is None
    assert config["steps_per_epoch"] is None
    assert "wrong_train_source_cap" not in config


def test_omnimath_wrong_bootstrap_and_separate_eval_allocation(monkeypatch) -> None:
    monkeypatch.setenv("INITIAL_WRONG_DATA", "/data/omni_wrong.jsonl")
    monkeypatch.setenv("INITIAL_WRONG_SHA256", "omni-sha")
    monkeypatch.setenv("INITIAL_WRONG_ROWS", "4200")
    monkeypatch.setenv("INITIAL_WRONG_PROTOCOL_HASH", "omni-protocol")
    monkeypatch.setenv("TEST_DATASET_NAME", "omni_math_test")
    monkeypatch.setenv("TRAIN_DATASET_NAME", "omni_math_train")
    monkeypatch.setenv("TEST_EXPECTED_ROWS", "396")
    monkeypatch.setenv("TRAIN_EXPECTED_ROWS", "4000")
    monkeypatch.setenv("EVAL_MAX_NEW_TOKENS", "4096")
    monkeypatch.setenv("EVAL_MAX_MODEL_LEN", "8192")
    monkeypatch.setenv("TRAIN_NODE_OFFSET", "4")
    monkeypatch.setenv("EVAL_NODE_OFFSET", "2")
    monkeypatch.setenv("IFM_EVAL_HELD_ALLOCATION_JOB_ID", "2686746")
    config = make_config("iterative_wrong", "wrong")
    assert config["source"] == {
        "path": "/data/omni_wrong.jsonl",
        "sha256": "omni-sha",
        "rows": 4200,
        "correct_rows": 0,
        "wrong_rows": 4200,
    }
    assert config["source_protocol_hash"] == "omni-protocol"
    assert config["eval_max_new_tokens"] == 4096
    assert config["eval_max_model_len"] == 8192
    assert config["eval_job_id"] == "2686746"
    assert validate_layout(
        config, ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"], ["e0", "e1", "e2", "e3"]
    ) == (
        ["t4", "t5", "t6", "t7"],
        ["e2", "e3"],
    )


def test_one_node_workers_use_the_matching_held_job(monkeypatch, tmp_path: Path) -> None:
    launched: list[list[str]] = []
    monkeypatch.setattr(experiment, "worker_command", lambda *_args: ["worker"])
    monkeypatch.setattr(
        experiment,
        "stream_command",
        lambda command, _log_path: launched.append(command),
    )
    config = {
        "job_id": "training-job",
        "eval_job_id": "evaluation-job",
        "eval_hosts": ["eval-node"],
    }
    run_one_node(config, tmp_path / "config.json", "eval-node", tmp_path / "eval.log", "test")
    run_one_node(config, tmp_path / "config.json", "train-node", tmp_path / "train.log", "test")
    assert "--jobid=evaluation-job" in launched[0]
    assert "--jobid=training-job" in launched[1]


def test_new_iterative_configs_use_disjoint_node_slices_and_dynamic_data(monkeypatch) -> None:
    monkeypatch.delenv("WRONG_PER_BATCH", raising=False)
    correct = make_config("iterative_correct", "correct")
    mixed = make_config("iterative_mixed", "mixed")

    assert correct["source"]["correct_rows"] == 1952
    assert correct["correct_subset_rows"] == 1952
    assert correct["wrong_per_batch"] == 0
    assert (correct["train_node_offset"], correct["eval_node_offset"]) == (0, 4)
    assert correct["scheduled_rows"] is None
    assert correct["ray_port"] != mixed["ray_port"]

    assert mixed["source"]["correct_rows"] == mixed["source"]["wrong_rows"] == 1952
    assert mixed["wrong_per_batch"] == mixed["batch_size"] // 2
    assert (mixed["train_node_offset"], mixed["eval_node_offset"]) == (0, 4)
    assert mixed["scheduled_rows"] is None


def test_ray_dashboard_defaults_to_loopback_and_is_configurable(monkeypatch) -> None:
    monkeypatch.delenv("RAY_DASHBOARD_HOST", raising=False)
    assert make_config("iterative_wrong", "wrong")["ray_dashboard_host"] == "127.0.0.1"

    monkeypatch.setenv("RAY_DASHBOARD_HOST", "10.0.0.7")
    assert make_config("iterative_wrong", "wrong")["ray_dashboard_host"] == "10.0.0.7"

    assert ray_dashboard_host({}) == "127.0.0.1"
    assert ray_dashboard_host({"ray_dashboard_host": "10.0.0.7"}) == "10.0.0.7"


def test_ray_temp_dir_is_isolated_per_training_attempt() -> None:
    first = ray_temp_dir("123", "iterative_wrong", 10, 0, Path("epoch_10_attempt_a"))
    second = ray_temp_dir("123", "iterative_wrong", 10, 0, Path("epoch_10_attempt_b"))
    assert first != second
    assert first.startswith("/tmp/ifm_")
    assert "_iw_10_0_" in first
    assert len(first) < 48
    assert len(second) < 48


def test_extract_loss_metrics_joins_srun_wrapped_records(tmp_path: Path) -> None:
    log = tmp_path / "train.log"
    log.write_text(
        "0: model.py:855 - step 12: {'train/loss': 0.125, 'train/grad_norm':\n"
        "0: 0.75, 'train/lr-pg_0': 1e-07, 'train/step': 12}\n",
        encoding="utf-8",
    )
    payload = extract_loss_metrics(log, tmp_path / "metrics.json", epoch=2)
    assert payload["steps"] == 1
    assert payload["records"][0] == {
        "step": 12,
        "loss": 0.125,
        "grad_norm": 0.75,
        "learning_rate": 1e-7,
    }


def test_full_mixed_batch_schedule_preserves_every_source_row() -> None:
    config = make_config("full_mixed", "wrong")
    assert config["batch_size"] == 256
    assert config["wrong_per_batch"] == 6
    assert config["scheduled_rows"] == 94976
    assert config["scheduled_rows"] - config["source"]["rows"] == 357


def test_iterative_epoch_plan_uses_all_new_rows_and_variable_steps(tmp_path: Path) -> None:
    config = {
        "run_root": str(tmp_path),
        "workflow": "iterative_wrong",
        "batch_size": 256,
        "total_epochs": 10,
    }
    first_prepared = tmp_path / "training_inputs/epoch_01/wrong_prepared_miles.jsonl"
    preparation(
        tmp_path / "training_inputs/epoch_01/PREPARATION_SUMMARY.json",
        source_rows=1952,
        output_rows=2048,
        reused=96,
    )
    first_path, first = create_epoch_plan(config, 1, str(first_prepared))
    assert first["source_rows"] == 1952
    assert first["epoch_steps"] == 8
    assert first["target_steps"] == 8
    assert first["tail_padding_rows"] == 96

    second_prepared = tmp_path / "training_inputs/epoch_02/wrong_prepared_miles.jsonl"
    preparation(
        tmp_path / "training_inputs/epoch_02/PREPARATION_SUMMARY.json",
        source_rows=10001,
        output_rows=10240,
        reused=239,
    )
    _second_path, second = create_epoch_plan(config, 2, str(second_prepared))
    assert first_path.is_file()
    assert second["source_rows"] == 10001
    assert second["epoch_steps"] == 40
    assert second["start_steps"] == 8
    assert second["target_steps"] == 48
    assert second["tail_padding_rows"] == 239


def test_iterative_correct_source_uses_previous_selected_artifact(tmp_path: Path) -> None:
    output_dir = tmp_path / "datasets/after_epoch_01"
    output_dir.mkdir(parents=True)
    (output_dir / "MANIFEST.json").write_text(
        json.dumps(
            {
                "complete": True,
                "protocol_hash": "new-protocol",
                "prompt_tags": {"correct": "new-correct", "wrong": "new-wrong"},
            }
        ),
        encoding="utf-8",
    )
    (output_dir / "EPOCH_DATASETS.json").write_text(
        json.dumps(
            {
                "complete": True,
                "next_training_correct": {
                    "path": "/data/correct.jsonl",
                    "sha256": "correct-sha",
                    "rows": 1952,
                    "correct_rows": 1952,
                    "wrong_rows": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    source = iterative_source({"run_root": str(tmp_path), "workflow": "iterative_correct"}, 2)
    assert source == {
        "path": "/data/correct.jsonl",
        "sha256": "correct-sha",
        "rows": 1952,
        "correct_rows": 1952,
        "wrong_rows": 0,
        "protocol_hash": "new-protocol",
        "correct_tag": "new-correct",
        "wrong_tag": "new-wrong",
    }


def test_iterative_mixed_plan_accumulates_variable_epoch_steps(tmp_path: Path) -> None:
    config = {
        "run_root": str(tmp_path),
        "workflow": "iterative_mixed",
        "batch_size": 256,
        "total_epochs": 10,
    }
    preparation(
        tmp_path / "training_inputs/epoch_01/PREPARATION_SUMMARY.json",
        source_rows=3904,
        output_rows=4096,
        reused=192,
    )
    _, first = create_epoch_plan(config, 1, "mixed-1.jsonl")
    preparation(
        tmp_path / "training_inputs/epoch_02/PREPARATION_SUMMARY.json",
        source_rows=5000,
        output_rows=5120,
        reused=120,
    )
    _, second = create_epoch_plan(config, 2, "mixed-2.jsonl")
    assert first["epoch_steps"] == 16
    assert second["epoch_steps"] == 20
    assert second["start_steps"] == 16
    assert second["target_steps"] == 36
    assert second["projected_total_steps"] == 196
