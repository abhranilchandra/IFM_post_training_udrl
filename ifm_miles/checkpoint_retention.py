"""Retain optimizer state only for the newest complete Megatron checkpoints."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
import fcntl
import json
import os
import pickle
import re
import shutil
import signal
import subprocess
import threading
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ITERATION_DIR_RE = re.compile(r"^iter_(\d+)$")
OPTIMIZER_STRIPPED_MARKER = ".optimizer_stripped.json"
COPY_BUFFER_BYTES = 16 * 1024 * 1024
STOP_EVENT = threading.Event()
RETENTION_LOCK_FILE = ".optimizer_retention.lock"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--keep", type=int, default=2)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--log-file", type=Path)
    parser.add_argument("--slurm-job-id")
    parser.add_argument("--stop-after-iteration", type=int)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.keep < 1:
        parser.error("--keep must be at least 1")
    if args.poll_seconds <= 0:
        parser.error("--poll-seconds must be positive")
    if args.stop_after_iteration is not None and args.stop_after_iteration < 0:
        parser.error("--stop-after-iteration must be nonnegative")
    return args


def log_event(log_file: Path, event: str, **fields: object) -> None:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **fields,
    }
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
    print(json.dumps(record, sort_keys=True), flush=True)


def committed_iteration(checkpoint_dir: Path) -> int | None:
    tracker = checkpoint_dir / "latest_checkpointed_iteration.txt"
    try:
        value = tracker.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    if not value.isdigit():
        return None
    return int(value)


def complete_checkpoints(checkpoint_dir: Path, latest: int) -> list[tuple[int, Path]]:
    checkpoints: list[tuple[int, Path]] = []
    if not checkpoint_dir.is_dir():
        return checkpoints
    for path in checkpoint_dir.iterdir():
        match = ITERATION_DIR_RE.fullmatch(path.name)
        if (
            match is None
            or path.is_symlink()
            or not path.is_dir()
            or not (path / ".metadata").is_file()
        ):
            continue
        iteration = int(match.group(1))
        if iteration <= latest:
            checkpoints.append((iteration, path))
    checkpoints.sort()
    return checkpoints


@contextmanager
def retention_lock(checkpoint_dir: Path):
    """Serialize pruning across launchers sharing the same checkpoint directory."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    lock_path = checkpoint_dir / RETENTION_LOCK_FILE
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _is_optimizer_fqn(value: object) -> bool:
    fqn = getattr(value, "fqn", value)
    return isinstance(fqn, str) and (fqn == "optimizer" or fqn.startswith("optimizer."))


def _copy_range(source, target, *, offset: int, length: int) -> None:
    source.seek(offset)
    remaining = length
    while remaining:
        block = source.read(min(COPY_BUFFER_BYTES, remaining))
        if not block:
            raise RuntimeError(
                f"Unexpected EOF while copying checkpoint range at {offset} ({length} bytes)"
            )
        target.write(block)
        remaining -= len(block)


def _copy_ancillary_files(source: Path, target: Path) -> None:
    skipped = {".metadata", "common.pt", OPTIMIZER_STRIPPED_MARKER}
    for path in source.iterdir():
        if path.name in skipped or path.name.endswith(".distcp"):
            continue
        destination = target / path.name
        if path.is_symlink():
            destination.symlink_to(os.readlink(path))
        elif path.is_dir():
            shutil.copytree(path, destination, symlinks=True)
        else:
            shutil.copy2(path, destination)


def _strip_common_state(source: Path, target: Path) -> None:
    common_path = source / "common.pt"
    if not common_path.is_file():
        return
    try:
        import torch

        common = torch.load(common_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise RuntimeError(f"Unable to load checkpoint common state: {common_path}") from exc
    if not isinstance(common, dict):
        raise RuntimeError(f"Expected a dictionary in {common_path}, got {type(common)!r}")
    common = dict(common)
    common.pop("optimizer", None)
    common.pop("opt_param_scheduler", None)
    torch.save(common, target / "common.pt")


def _filtered_planner_data(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    return {key: item for key, item in value.items() if not _is_optimizer_fqn(key)}


def _build_model_only_checkpoint(source: Path, target: Path) -> dict[str, int]:
    metadata_path = source / ".metadata"
    try:
        with metadata_path.open("rb") as handle:
            metadata = pickle.load(handle)
    except Exception as exc:
        raise RuntimeError(
            f"Unable to load distributed checkpoint metadata: {metadata_path}"
        ) from exc

    state_metadata = {
        key: value
        for key, value in metadata.state_dict_metadata.items()
        if not _is_optimizer_fqn(key)
    }
    kept_storage = [
        (index, info)
        for index, info in metadata.storage_data.items()
        if not _is_optimizer_fqn(index)
    ]
    if not state_metadata or not kept_storage:
        raise RuntimeError(f"No model state remained after filtering {metadata_path}")

    original_storage_bytes = sum(
        path.stat().st_size for path in source.glob("*.distcp") if path.is_file()
    )
    target.mkdir()
    target.chmod(source.stat().st_mode)
    _copy_ancillary_files(source, target)
    _strip_common_state(source, target)

    by_file: dict[str, list[tuple[Any, Any]]] = defaultdict(list)
    for index, info in kept_storage:
        by_file[str(info.relative_path)].append((index, info))

    new_storage = {}
    model_bytes = 0
    for relative_path, items in sorted(by_file.items()):
        source_file = source / relative_path
        target_file = target / relative_path
        target_file.parent.mkdir(parents=True, exist_ok=True)
        items.sort(key=lambda item: int(item[1].offset))
        with source_file.open("rb") as source_handle, target_file.open("wb") as target_handle:
            for index, info in items:
                new_offset = target_handle.tell()
                length = int(info.length)
                _copy_range(
                    source_handle,
                    target_handle,
                    offset=int(info.offset),
                    length=length,
                )
                new_storage[index] = replace(info, offset=new_offset)
                model_bytes += length

    metadata.state_dict_metadata = state_metadata
    metadata.storage_data = {index: new_storage[index] for index, _info in kept_storage}
    metadata.planner_data = _filtered_planner_data(metadata.planner_data)
    with (target / ".metadata").open("wb") as handle:
        pickle.dump(metadata, handle)

    for index, info in metadata.storage_data.items():
        if _is_optimizer_fqn(index):
            raise RuntimeError("Optimizer entry remained in stripped checkpoint metadata")
        storage_path = target / str(info.relative_path)
        if (
            not storage_path.is_file()
            or int(info.offset) + int(info.length) > storage_path.stat().st_size
        ):
            raise RuntimeError(f"Invalid stripped checkpoint storage entry: {index!r}")

    marker = {
        "schema_version": 1,
        "optimizer_state": "removed",
        "original_storage_bytes": original_storage_bytes,
        "model_storage_bytes": model_bytes,
        "model_storage_entries": len(kept_storage),
        "optimizer_storage_bytes_removed": original_storage_bytes - model_bytes,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (target / OPTIMIZER_STRIPPED_MARKER).write_text(
        json.dumps(marker, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "original_storage_bytes": original_storage_bytes,
        "model_storage_bytes": model_bytes,
        "model_storage_entries": len(kept_storage),
        "optimizer_storage_bytes_removed": original_storage_bytes - model_bytes,
    }


def _recover_interrupted_strip(path: Path) -> None:
    backups = sorted(path.parent.glob(f".{path.name}.optimizer-full-backup-*"))
    temporary = sorted(path.parent.glob(f".{path.name}.optimizer-strip-*"))
    if not path.exists() and backups:
        backups[-1].rename(path)
        backups = backups[:-1]
    if path.is_dir() and (path / OPTIMIZER_STRIPPED_MARKER).is_file():
        for backup in backups:
            if backup.is_dir():
                shutil.rmtree(backup)
    if path.exists():
        for partial in temporary:
            if partial.is_dir():
                shutil.rmtree(partial)


def strip_optimizer_checkpoint(path: Path) -> dict[str, int] | None:
    _recover_interrupted_strip(path)
    if (path / OPTIMIZER_STRIPPED_MARKER).is_file():
        return None

    token = uuid.uuid4().hex
    temporary = path.with_name(f".{path.name}.optimizer-strip-{token}")
    backup = path.with_name(f".{path.name}.optimizer-full-backup-{token}")
    try:
        result = _build_model_only_checkpoint(path, temporary)
        path.rename(backup)
        try:
            temporary.rename(path)
        except Exception:
            backup.rename(path)
            raise
        shutil.rmtree(backup)
        return result
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


def prune_once(args: argparse.Namespace, log_file: Path) -> None:
    with retention_lock(args.checkpoint_dir):
        latest = committed_iteration(args.checkpoint_dir)
        if latest is None:
            return
        checkpoints = complete_checkpoints(args.checkpoint_dir, latest)
        for iteration, path in checkpoints[: -args.keep]:
            if (path / OPTIMIZER_STRIPPED_MARKER).is_file():
                continue
            if args.dry_run:
                log_event(
                    log_file,
                    "would_strip_optimizer",
                    iteration=iteration,
                    path=str(path),
                )
                continue
            try:
                result = strip_optimizer_checkpoint(path)
            except Exception as exc:
                log_event(
                    log_file,
                    "optimizer_strip_deferred",
                    iteration=iteration,
                    path=str(path),
                    error=f"{type(exc).__name__}: {exc}",
                )
                continue
            if result is not None:
                log_event(
                    log_file,
                    "optimizer_stripped",
                    iteration=iteration,
                    path=str(path),
                    **result,
                )


def slurm_job_is_active(job_id: str) -> bool:
    try:
        result = subprocess.run(
            ["squeue", "-h", "-j", job_id, "-o", "%T"],
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        # Container jobs are terminated by the parent launcher, so polling can
        # continue safely when Slurm client binaries are not in the image.
        return True
    if result.returncode != 0:
        # A temporary controller or network error is not evidence that the job
        # ended. The parent launcher still terminates the watcher on exit.
        return True
    return bool(result.stdout.strip())


def request_stop(_signum: int, _frame: object) -> None:
    STOP_EVENT.set()


def main() -> int:
    args = parse_args()
    STOP_EVENT.clear()
    log_file = args.log_file or args.checkpoint_dir.parent / "logs" / "checkpoint_retention.jsonl"
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    log_event(
        log_file,
        "started",
        checkpoint_dir=str(args.checkpoint_dir),
        keep=args.keep,
        slurm_job_id=args.slurm_job_id,
        stop_after_iteration=args.stop_after_iteration,
        dry_run=args.dry_run,
    )
    while True:
        prune_once(args, log_file)
        if args.once or STOP_EVENT.is_set():
            break
        current_iteration = committed_iteration(args.checkpoint_dir)
        if (
            args.stop_after_iteration is not None
            and current_iteration is not None
            and current_iteration >= args.stop_after_iteration
        ):
            break
        if args.slurm_job_id and not slurm_job_is_active(args.slurm_job_id):
            break
        if STOP_EVENT.wait(args.poll_seconds):
            break
    prune_once(args, log_file)
    log_event(log_file, "stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
