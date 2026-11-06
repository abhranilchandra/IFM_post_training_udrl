from __future__ import annotations

import os
from pathlib import Path

import pytest

from ifm_miles.miles_runtime import artifact_identity as artifact_identity_module
from ifm_miles.miles_runtime.artifact_identity import (
    current_model_artifact_identities,
    freeze_model_artifact_identities,
    path_identity,
    validate_model_artifact_identities,
)


def test_path_identity_detects_small_file_content_change_with_preserved_stat(tmp_path):
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    shard = artifact / "weights.bin"
    shard.write_bytes(b"aaaa")
    original_stat = shard.stat()
    before = path_identity(artifact)

    shard.write_bytes(b"bbbb")
    os.utime(
        shard,
        ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
    )
    after = path_identity(artifact)

    assert before["tree_sha256"] != after["tree_sha256"]
    assert before["total_bytes"] == after["total_bytes"] == 4


def test_path_identity_tracks_symlink_target_content(tmp_path):
    target = tmp_path / "blob"
    target.write_text("first", encoding="utf-8")
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "model.safetensors").symlink_to(target)
    before = path_identity(artifact)

    target.write_text("second", encoding="utf-8")
    after = path_identity(artifact)

    assert before["tree_sha256"] != after["tree_sha256"]
    assert after["symlink_count"] == 1


def test_freeze_and_validate_model_artifact_identities(monkeypatch):
    config = {"runtime": {"model_artifact_identities": None}}
    identity = {"format_version": 1, "artifacts": {"actor": {"tree_sha256": "a"}}}
    monkeypatch.setattr(
        "ifm_miles.miles_runtime.artifact_identity.current_model_artifact_identities",
        lambda _config: identity,
    )

    assert freeze_model_artifact_identities(config) == identity
    assert validate_model_artifact_identities(config) == identity


def test_validate_model_artifact_identities_rejects_drift(monkeypatch):
    config = {
        "runtime": {
            "model_artifact_identities": {
                "format_version": 1,
                "artifacts": {"selected_actor_load": {"tree_sha256": "before"}},
            }
        }
    }
    monkeypatch.setattr(
        "ifm_miles.miles_runtime.artifact_identity.current_model_artifact_identities",
        lambda _config: {
            "format_version": 1,
            "artifacts": {"selected_actor_load": {"tree_sha256": "after"}},
        },
    )

    with pytest.raises(RuntimeError, match="selected_actor_load"):
        validate_model_artifact_identities(config)


def test_current_identity_captures_resume_directory_state(tmp_path):
    hf = tmp_path / "hf"
    initial = tmp_path / "initial"
    checkpoint = tmp_path / "checkpoint"
    for path in (hf, initial, checkpoint):
        path.mkdir()
    config = {
        "model": {
            "hf_checkpoint": str(hf),
            "initial_load": str(initial),
            "ref_load": None,
        },
        "checkpoint": {
            "directory": str(checkpoint),
            "resume": "auto",
        },
        "objective": {"kl": {"enabled": False}},
        "training": {"algorithm": "grpo", "critic": {"save": None}},
    }

    identities = current_model_artifact_identities(config)

    assert set(identities["artifacts"]) == {
        "hf_checkpoint",
        "selected_actor_load",
        "actor_resume_directory",
    }
    assert identities["artifacts"]["selected_actor_load"]["path"] == str(initial)
    assert identities["artifacts"]["actor_resume_directory"]["path"] == str(checkpoint)


def test_resume_directory_created_after_submission_is_rejected(tmp_path):
    hf = tmp_path / "hf"
    initial = tmp_path / "initial"
    checkpoint = tmp_path / "checkpoint"
    for path in (hf, initial, checkpoint):
        path.mkdir()
    config = {
        "runtime": {"model_artifact_identities": None},
        "model": {
            "hf_checkpoint": str(hf),
            "initial_load": str(initial),
            "ref_load": None,
        },
        "checkpoint": {
            "directory": str(checkpoint),
            "resume": "auto",
        },
        "objective": {"kl": {"enabled": False}},
        "training": {"algorithm": "grpo", "critic": {"save": None}},
    }
    freeze_model_artifact_identities(config)
    iteration = checkpoint / "iter_0000001"
    iteration.mkdir()
    (iteration / ".metadata").write_text("complete", encoding="utf-8")
    (checkpoint / "latest_checkpointed_iteration.txt").write_text("1", encoding="utf-8")

    with pytest.raises(RuntimeError, match="actor_resume_directory"):
        validate_model_artifact_identities(config)


def _requeue_config(tmp_path: Path) -> dict:
    hf = tmp_path / "hf"
    initial = tmp_path / "initial"
    checkpoint = tmp_path / "checkpoint"
    for path in (hf, initial, checkpoint):
        path.mkdir()
    (hf / "config.json").write_text("hf", encoding="utf-8")
    (initial / "weights.bin").write_text("initial", encoding="utf-8")
    return {
        "run": {"root": str(tmp_path / "run")},
        "resolved_config_path": str(tmp_path / "resolved.yaml"),
        "runtime": {
            "model_artifact_identities": None,
            "source_snapshot_sha256": "source-sha",
        },
        "model": {
            "hf_checkpoint": str(hf),
            "initial_load": str(initial),
            "ref_load": None,
        },
        "checkpoint": {
            "directory": str(checkpoint),
            "resume": "auto",
        },
        "objective": {"kl": {"enabled": False}},
        "training": {"algorithm": "grpo", "critic": {"save": None}},
    }


def _write_committed_checkpoint(directory: Path, iteration: int) -> None:
    target = directory / f"iter_{iteration:07d}"
    target.mkdir()
    (target / ".metadata").write_text("complete", encoding="utf-8")
    (target / "weights.bin").write_text(f"iteration={iteration}", encoding="utf-8")
    (directory / "latest_checkpointed_iteration.txt").write_text(str(iteration), encoding="utf-8")


def _ppo_requeue_config(tmp_path: Path) -> dict:
    config = _requeue_config(tmp_path)
    critic = tmp_path / "checkpoint_critic"
    critic.mkdir()
    config["training"] = {
        "algorithm": "ppo",
        "critic": {"load": None, "save": str(critic)},
    }
    return config


def test_same_slurm_job_requeue_accepts_committed_runtime_checkpoint(monkeypatch, tmp_path):
    config = _requeue_config(tmp_path)
    freeze_model_artifact_identities(config)
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "0")
    validate_model_artifact_identities(config)

    _write_committed_checkpoint(Path(config["checkpoint"]["directory"]), 7)
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    identified_paths = []
    original_path_identity = artifact_identity_module.path_identity

    def record_path_identity(path):
        identified_paths.append(str(Path(path).resolve()))
        return original_path_identity(path)

    monkeypatch.setattr(artifact_identity_module, "path_identity", record_path_identity)

    assert (
        validate_model_artifact_identities(config) == config["runtime"]["model_artifact_identities"]
    )
    assert str(Path(config["checkpoint"]["directory"]).resolve()) not in identified_paths


def test_same_slurm_job_requeue_accepts_matching_ppo_checkpoints(monkeypatch, tmp_path):
    config = _ppo_requeue_config(tmp_path)
    freeze_model_artifact_identities(config)
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "0")
    validate_model_artifact_identities(config)

    _write_committed_checkpoint(Path(config["checkpoint"]["directory"]), 7)
    _write_committed_checkpoint(Path(config["training"]["critic"]["save"]), 7)
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")

    assert (
        validate_model_artifact_identities(config) == config["runtime"]["model_artifact_identities"]
    )


def test_same_slurm_job_requeue_rejects_mismatched_ppo_checkpoints(monkeypatch, tmp_path):
    config = _ppo_requeue_config(tmp_path)
    freeze_model_artifact_identities(config)
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "0")
    validate_model_artifact_identities(config)

    _write_committed_checkpoint(Path(config["checkpoint"]["directory"]), 7)
    _write_committed_checkpoint(Path(config["training"]["critic"]["save"]), 6)
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")

    with pytest.raises(RuntimeError, match="different iterations"):
        validate_model_artifact_identities(config)


def test_slurm_requeue_still_rejects_external_model_drift(monkeypatch, tmp_path):
    config = _requeue_config(tmp_path)
    freeze_model_artifact_identities(config)
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "0")
    validate_model_artifact_identities(config)

    _write_committed_checkpoint(Path(config["checkpoint"]["directory"]), 7)
    Path(config["model"]["initial_load"], "weights.bin").write_text("changed", encoding="utf-8")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")

    with pytest.raises(RuntimeError, match="selected_actor_load"):
        validate_model_artifact_identities(config)


def test_slurm_requeue_rejects_a_different_job_owner(monkeypatch, tmp_path):
    config = _requeue_config(tmp_path)
    freeze_model_artifact_identities(config)
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "0")
    validate_model_artifact_identities(config)

    monkeypatch.setenv("SLURM_JOB_ID", "67890")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")

    with pytest.raises(RuntimeError, match="owner does not match"):
        validate_model_artifact_identities(config)


def test_slurm_requeue_rejects_uncommitted_checkpoint_output(monkeypatch, tmp_path):
    config = _requeue_config(tmp_path)
    freeze_model_artifact_identities(config)
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "0")
    validate_model_artifact_identities(config)

    checkpoint = Path(config["checkpoint"]["directory"])
    (checkpoint / "iter_0000007").mkdir()
    (checkpoint / "latest_checkpointed_iteration.txt").write_text("7", encoding="utf-8")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")

    with pytest.raises(RuntimeError, match="no committed resumable checkpoint"):
        validate_model_artifact_identities(config)


def test_slurm_restart_without_owner_requires_unchanged_artifacts(monkeypatch, tmp_path):
    config = _requeue_config(tmp_path)
    freeze_model_artifact_identities(config)
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")

    assert (
        validate_model_artifact_identities(config) == config["runtime"]["model_artifact_identities"]
    )


def test_slurm_restart_count_requires_a_job_id(monkeypatch, tmp_path):
    config = _requeue_config(tmp_path)
    freeze_model_artifact_identities(config)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")

    with pytest.raises(RuntimeError, match="without SLURM_JOB_ID"):
        validate_model_artifact_identities(config)


@pytest.mark.parametrize("value", ["-1", "not-an-int"])
def test_invalid_slurm_restart_count_is_rejected(monkeypatch, tmp_path, value):
    config = _requeue_config(tmp_path)
    freeze_model_artifact_identities(config)
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setenv("SLURM_RESTART_COUNT", value)

    with pytest.raises(RuntimeError, match="SLURM_RESTART_COUNT"):
        validate_model_artifact_identities(config)
