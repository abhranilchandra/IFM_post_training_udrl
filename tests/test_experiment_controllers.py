import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ifm_miles import alternating_experiment as alternating
from ifm_miles import gold_sft_experiment as gold
from ifm_miles import joint_experiment as joint


def test_alternating_phase_schedule_preserves_batch_and_optimizer_horizon(tmp_path, monkeypatch):
    data = tmp_path / "train.jsonl"
    data.write_text("{}\n" * 4000)
    with alternating.environment(
        {
            "TRAIN_JSONL": data,
            "RUN_ROOT": tmp_path / "run",
            "ROLLOUT_BATCH_SIZE": 64,
            "SAMPLES_PER_PROMPT": 16,
            "GLOBAL_BATCH_SIZE": 1024,
            "STEPS_PER_ROLLOUT": 1,
            "ROUNDS": 10,
            "UDRL_SCHEDULER_EPOCHS": 10,
        }
    ):
        spec = alternating.specification("omni", "grpo_first")
        assert spec["grpo_steps_per_phase"] == 63
        assert spec["rounds"] * 2 == 20
        assert spec["udrl_scheduler_epochs"] == 10
        initial = tmp_path / "model_only_release"
        values = dict(
            item.split("=", 1)
            for item in alternating.grpo_overrides(spec, tmp_path / "phase", initial)
        )
        assert json.loads(values["model.initial_load"]) == str(initial)
        assert json.loads(values["model.ref_load"]) == spec["base_torch"]
        assert json.loads(values["training.num_epochs"]) == 1
        assert json.loads(values["checkpoint.save_interval"]) == 63
    monkeypatch.setenv("TRAIN_JSONL", str(data))
    monkeypatch.setenv("GLOBAL_BATCH_SIZE", "1000")
    with pytest.raises(ValueError, match="group size"):
        alternating.specification("omni", "grpo_first")


def test_gold_controller_has_no_outcome_conditioning_and_counts_real_rows(tmp_path, monkeypatch):
    data = tmp_path / "train.jsonl"
    data.write_text("{}\n" * 513)
    for key, value in {
        "GOLD_DATA": str(data),
        "TRAIN_BATCH_SIZE": "256",
        "TOTAL_EPOCHS": "10",
        "RUN_ROOT": str(tmp_path / "run"),
    }.items():
        monkeypatch.setenv(key, value)
    config = gold.config_for()
    assert config["scheduled_rows"] == 768
    assert config["steps_per_epoch"] == 3
    assert config["total_steps"] == 30
    assert config["variant"] == "gold"
    assert (
        not {"correct_tag", "wrong_tag", "source_wrong_tag", "source_correct_tag"} & config.keys()
    )


@pytest.mark.parametrize(
    "outcome", ["success", "training_failed", "follower_failed", "follower_launch_failed"]
)
def test_joint_controller_drains_success_and_stops_partner_on_failure(tmp_path, outcome):
    config = {
        "objective": {"udrl": {"source": "epoch_frozen"}},
        "runtime": {"nodes": 1},
        "run": {"root": str(tmp_path)},
        "model": {"ref_load": "base"},
        "training": {"num_epochs": 10},
    }
    training = SimpleNamespace(
        pid=90001,
        poll=lambda: 0 if outcome == "success" else 1 if outcome == "training_failed" else None,
        wait=lambda **kwargs: 0,
    )
    follower = SimpleNamespace(
        pid=90002,
        poll=lambda: 0 if outcome == "success" else 1 if outcome == "follower_failed" else None,
        wait=lambda **kwargs: 0,
    )
    launches = (
        [training, OSError("cannot start follower")]
        if outcome == "follower_launch_failed"
        else [training, follower]
    )
    with (
        patch.object(joint, "load_config", return_value=config),
        patch.object(joint, "_status", return_value=(None, None, ["train"])),
        patch.object(joint, "_select_hosts", return_value=["train"]),
        patch.object(joint.evaluation, "resolve_hosts", return_value=("job", ["eval"])),
        patch.object(joint.evaluation, "publish_joint_cache"),
        patch.object(joint.subprocess, "Popen", side_effect=launches),
        patch.object(joint.os, "killpg") as kill,
        patch.dict("os.environ", {}),
    ):
        if outcome == "success":
            joint.run(Path("config.yaml"), Path("allocation.json"), 0, [], "math")
            assert (tmp_path / "JOINT_COMPLETE.json").exists()
            kill.assert_not_called()
        else:
            with pytest.raises((RuntimeError, OSError)):
                joint.run(Path("config.yaml"), Path("allocation.json"), 0, [], "math")
            assert (tmp_path / "CONTROLLER_FAILURE.json").exists()
            assert not (tmp_path / "JOINT_COMPLETE.json").exists()
            kill.assert_called()
