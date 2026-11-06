from argparse import Namespace
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed.checkpoint as dcp

from ifm_miles.checkpoint_retention import (
    OPTIMIZER_STRIPPED_MARKER,
    prune_once,
    slurm_job_is_active,
    strip_optimizer_checkpoint,
)


def make_checkpoint(root: Path, iteration: int, *, complete: bool = True) -> Path:
    path = root / f"iter_{iteration:07d}"
    path.mkdir()
    dcp.save(
        {
            "model.weight": torch.arange(4, dtype=torch.float32) + iteration,
            "optimizer.exp_avg": torch.arange(4, dtype=torch.float32) - iteration,
        },
        checkpoint_id=path,
    )
    torch.save(
        {
            "iteration": iteration,
            "optimizer": {"step": iteration},
            "opt_param_scheduler": {"step": iteration},
        },
        path / "common.pt",
    )
    (path / "metadata.json").write_text(json.dumps({"iteration": iteration}))
    if not complete:
        (path / ".metadata").unlink()
    return path


def optimizer_is_stripped(path: Path) -> bool:
    with (path / ".metadata").open("rb") as handle:
        metadata = pickle.load(handle)
    distributed_optimizer_keys = [
        key for key in metadata.state_dict_metadata if key.startswith("optimizer.")
    ]
    common = torch.load(path / "common.pt", map_location="cpu", weights_only=False)
    return (
        not distributed_optimizer_keys
        and "optimizer" not in common
        and "opt_param_scheduler" not in common
        and (path / OPTIMIZER_STRIPPED_MARKER).is_file()
    )


def assert_model_loads(path: Path, iteration: int) -> None:
    state = {"model.weight": torch.empty(4, dtype=torch.float32)}
    dcp.load(state, checkpoint_id=path)
    torch.testing.assert_close(
        state["model.weight"],
        torch.arange(4, dtype=torch.float32) + iteration,
    )


def test_prune_keeps_optimizer_only_for_two_newest_committed_checkpoints(
    tmp_path: Path,
) -> None:
    checkpoint_dir = tmp_path / "miles_ckpt"
    checkpoint_dir.mkdir()
    for iteration in (25, 50, 75, 100):
        make_checkpoint(checkpoint_dir, iteration)
    uncommitted = make_checkpoint(checkpoint_dir, 125)
    incomplete = make_checkpoint(checkpoint_dir, 150, complete=False)
    (checkpoint_dir / "latest_checkpointed_iteration.txt").write_text("100")

    args = Namespace(
        checkpoint_dir=checkpoint_dir,
        keep=2,
        dry_run=False,
    )
    prune_once(args, tmp_path / "retention.jsonl")

    for iteration in (25, 50):
        path = checkpoint_dir / f"iter_{iteration:07d}"
        assert path.is_dir()
        assert optimizer_is_stripped(path)
        assert_model_loads(path, iteration)
    for iteration in (75, 100):
        path = checkpoint_dir / f"iter_{iteration:07d}"
        assert path.is_dir()
        assert not (path / OPTIMIZER_STRIPPED_MARKER).exists()
    assert uncommitted.is_dir()
    assert incomplete.is_dir()


def test_prune_dry_run_does_not_delete(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "miles_ckpt"
    checkpoint_dir.mkdir()
    for iteration in (25, 50, 75):
        make_checkpoint(checkpoint_dir, iteration)
    (checkpoint_dir / "latest_checkpointed_iteration.txt").write_text("75")

    args = Namespace(
        checkpoint_dir=checkpoint_dir,
        keep=2,
        dry_run=True,
    )
    prune_once(args, tmp_path / "retention.jsonl")

    assert len(list(checkpoint_dir.glob("iter_*"))) == 3
    assert not list(checkpoint_dir.glob(f"iter_*/{OPTIMIZER_STRIPPED_MARKER}"))


def test_prune_keeps_two_committed_fallbacks_when_tracker_target_is_incomplete(
    tmp_path: Path,
) -> None:
    checkpoint_dir = tmp_path / "miles_ckpt"
    checkpoint_dir.mkdir()
    for iteration in (25, 50, 75):
        make_checkpoint(checkpoint_dir, iteration)
    tracker_target = make_checkpoint(checkpoint_dir, 100, complete=False)
    release = checkpoint_dir / "release"
    release.mkdir()
    (checkpoint_dir / "latest_checkpointed_iteration.txt").write_text("100")

    args = Namespace(checkpoint_dir=checkpoint_dir, keep=2, dry_run=False)
    prune_once(args, tmp_path / "retention.jsonl")

    assert optimizer_is_stripped(checkpoint_dir / "iter_0000025")
    assert_model_loads(checkpoint_dir / "iter_0000025", 25)
    assert (checkpoint_dir / "iter_0000050").is_dir()
    assert (checkpoint_dir / "iter_0000075").is_dir()
    assert tracker_target.is_dir()
    assert release.is_dir()


def test_strip_recovers_original_after_interrupted_directory_swap(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "miles_ckpt"
    checkpoint_dir.mkdir()
    original = make_checkpoint(checkpoint_dir, 25)
    backup = checkpoint_dir / ".iter_0000025.optimizer-full-backup-test"
    partial = checkpoint_dir / ".iter_0000025.optimizer-strip-test"
    original.rename(backup)
    partial.mkdir()
    (partial / "partial").write_text("incomplete")

    result = strip_optimizer_checkpoint(original)

    assert result is not None
    assert optimizer_is_stripped(original)
    assert_model_loads(original, 25)
    assert not backup.exists()
    assert not partial.exists()


def test_missing_squeue_keeps_container_watcher_alive(monkeypatch) -> None:
    def missing_squeue(*_args, **_kwargs):
        raise FileNotFoundError("squeue")

    monkeypatch.setattr("subprocess.run", missing_squeue)

    assert slurm_job_is_active("123") is True


def test_transient_squeue_error_keeps_watcher_alive(monkeypatch) -> None:
    monkeypatch.setattr(
        "subprocess.run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="controller temporarily unavailable",
        ),
    )

    assert slurm_job_is_active("123") is True


def test_transient_strip_failure_is_deferred_for_a_later_poll(monkeypatch, tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "miles_ckpt"
    checkpoint_dir.mkdir()
    for iteration in (25, 50, 75):
        make_checkpoint(checkpoint_dir, iteration)
    (checkpoint_dir / "latest_checkpointed_iteration.txt").write_text("75")
    log_file = tmp_path / "retention.jsonl"

    def fail_once(_path: Path):
        raise RuntimeError("checkpoint file changed during copy")

    monkeypatch.setattr(
        "ifm_miles.checkpoint_retention.strip_optimizer_checkpoint",
        fail_once,
    )
    args = Namespace(checkpoint_dir=checkpoint_dir, keep=2, dry_run=False)

    prune_once(args, log_file)

    event = json.loads(log_file.read_text().strip())
    assert event["event"] == "optimizer_strip_deferred"
    assert event["iteration"] == 25
    assert event["error"] == ("RuntimeError: checkpoint file changed during copy")
    assert not (checkpoint_dir / "iter_0000025" / OPTIMIZER_STRIPPED_MARKER).exists()
