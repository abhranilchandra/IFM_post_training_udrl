from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any

from ifm_miles.miles_runtime.command import select_critic_load_path, select_load_path


IDENTITY_FORMAT_VERSION = 1
FULL_HASH_LIMIT_BYTES = 16 * 1024 * 1024
SAMPLE_BYTES = 1024 * 1024
REQUEUE_OWNER_FORMAT_VERSION = 1
REQUEUE_OWNER_FILENAME = ".ifm_miles_slurm_requeue_owner.json"


def _content_identity(path: Path, expected: os.stat_result) -> tuple[str, str]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        opened = os.fstat(handle.fileno())
        if (opened.st_size, opened.st_mtime_ns) != (
            expected.st_size,
            expected.st_mtime_ns,
        ):
            raise RuntimeError(f"Model artifact changed while being identified: {path}")
        if opened.st_size <= FULL_HASH_LIMIT_BYTES:
            mode = "full"
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
        else:
            mode = "sampled"
            offsets = sorted(
                {
                    0,
                    max((opened.st_size - SAMPLE_BYTES) // 2, 0),
                    max(opened.st_size - SAMPLE_BYTES, 0),
                }
            )
            for offset in offsets:
                handle.seek(offset)
                chunk = handle.read(min(SAMPLE_BYTES, opened.st_size - offset))
                digest.update(offset.to_bytes(8, "little"))
                digest.update(len(chunk).to_bytes(8, "little"))
                digest.update(chunk)
        closed = os.fstat(handle.fileno())
    if (closed.st_size, closed.st_mtime_ns) != (
        expected.st_size,
        expected.st_mtime_ns,
    ):
        raise RuntimeError(f"Model artifact changed while being identified: {path}")
    return mode, digest.hexdigest()


def _record_file(path: Path, relative: str, *, symlink: bool) -> dict[str, Any]:
    link_target = os.readlink(path) if symlink else None
    try:
        target = path.stat()
    except FileNotFoundError:
        if not symlink:
            raise
        return {
            "path": relative,
            "kind": "dangling_symlink",
            "link_target": link_target,
        }
    if stat.S_ISDIR(target.st_mode):
        return {
            "path": relative,
            "kind": "directory_symlink" if symlink else "directory",
            "link_target": link_target,
            "target_mtime_ns": target.st_mtime_ns,
        }
    if not stat.S_ISREG(target.st_mode):
        raise RuntimeError(f"Unsupported model artifact entry: {path}")
    hash_mode, content_sha256 = _content_identity(path, target)
    return {
        "path": relative,
        "kind": "file_symlink" if symlink else "file",
        "link_target": link_target,
        "size": target.st_size,
        "mtime_ns": target.st_mtime_ns,
        "hash_mode": hash_mode,
        "content_sha256": content_sha256,
    }


def _directory_records(root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    stack: list[tuple[Path, Path]] = [(root, Path("."))]
    while stack:
        directory, relative_directory = stack.pop()
        try:
            with os.scandir(directory) as iterator:
                entries = sorted(iterator, key=lambda entry: entry.name)
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Model artifact changed while being identified: {directory}"
            ) from exc
        pending_directories: list[tuple[Path, Path]] = []
        for entry in entries:
            relative = relative_directory / entry.name
            relative_text = relative.as_posix().removeprefix("./")
            path = Path(entry.path)
            if entry.is_symlink():
                records.append(_record_file(path, relative_text, symlink=True))
            elif entry.is_dir(follow_symlinks=False):
                records.append({"path": relative_text, "kind": "directory"})
                pending_directories.append((path, relative))
            elif entry.is_file(follow_symlinks=False):
                records.append(_record_file(path, relative_text, symlink=False))
            else:
                raise RuntimeError(f"Unsupported model artifact entry: {path}")
        stack.extend(reversed(pending_directories))
    return records


def path_identity(value: str | Path) -> dict[str, Any]:
    path = Path(os.path.abspath(Path(value).expanduser()))
    if not os.path.lexists(path):
        records = [{"path": ".", "kind": "missing"}]
        kind = "missing"
    else:
        root_lstat = path.lstat()
        root_is_symlink = stat.S_ISLNK(root_lstat.st_mode)
        if path.is_dir():
            kind = "directory"
            records = []
            if root_is_symlink:
                records.append(
                    {
                        "path": ".",
                        "kind": "directory_symlink",
                        "link_target": os.readlink(path),
                    }
                )
            records.extend(_directory_records(path))
        else:
            kind = "file"
            records = [_record_file(path, ".", symlink=root_is_symlink)]

    digest = hashlib.sha256()
    for record in records:
        digest.update(json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    file_records = [record for record in records if record["kind"] in {"file", "file_symlink"}]
    return {
        "path": str(path),
        "exists": kind != "missing",
        "kind": kind,
        "tree_sha256": digest.hexdigest(),
        "file_count": len(file_records),
        "directory_count": sum(
            record["kind"] in {"directory", "directory_symlink"} for record in records
        ),
        "symlink_count": sum("symlink" in record["kind"] for record in records),
        "total_bytes": sum(int(record.get("size", 0)) for record in file_records),
    }


def _artifact_paths(config: dict[str, Any]) -> dict[str, str]:
    actor_load = select_load_path(config)
    paths = {
        "hf_checkpoint": str(config["model"]["hf_checkpoint"]),
        "selected_actor_load": actor_load,
        "actor_resume_directory": str(config["checkpoint"]["directory"]),
    }
    if config["objective"]["kl"]["enabled"]:
        paths["reference_load"] = str(config["model"]["ref_load"])
    if config["training"]["algorithm"] == "ppo":
        paths["selected_critic_load"] = select_critic_load_path(config, actor_load)
        paths["critic_resume_directory"] = str(config["training"]["critic"]["save"])
    return paths


def current_model_artifact_identities(config: dict[str, Any]) -> dict[str, Any]:
    cache: dict[str, dict[str, Any]] = {}
    artifacts = {}
    for role, value in _artifact_paths(config).items():
        normalized = str(Path(os.path.abspath(Path(value).expanduser())))
        if normalized not in cache:
            cache[normalized] = path_identity(normalized)
        artifacts[role] = copy.deepcopy(cache[normalized])
    return {
        "format_version": IDENTITY_FORMAT_VERSION,
        "artifacts": artifacts,
    }


def _artifact_identity_sha256(identities: dict[str, Any]) -> str:
    encoded = json.dumps(
        identities,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _slurm_restart_context() -> tuple[str | None, int]:
    job_id = os.environ.get("SLURM_JOB_ID")
    raw_count = os.environ.get("SLURM_RESTART_COUNT", "0")
    try:
        restart_count = int(raw_count)
    except ValueError as exc:
        raise RuntimeError(
            f"SLURM_RESTART_COUNT must be a nonnegative integer, got {raw_count!r}"
        ) from exc
    if restart_count < 0:
        raise RuntimeError(
            f"SLURM_RESTART_COUNT must be a nonnegative integer, got {restart_count}"
        )
    if restart_count and not job_id:
        raise RuntimeError("SLURM_RESTART_COUNT is set without SLURM_JOB_ID")
    return job_id, restart_count


def _requeue_owner_path(config: dict[str, Any]) -> Path:
    return Path(config["run"]["root"]) / REQUEUE_OWNER_FILENAME


def _write_requeue_owner(
    config: dict[str, Any],
    expected: dict[str, Any],
    job_id: str,
) -> None:
    path = _requeue_owner_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "format_version": REQUEUE_OWNER_FORMAT_VERSION,
        "slurm_job_id": job_id,
        "model_artifact_identity_sha256": _artifact_identity_sha256(expected),
        "resolved_config_path": str(config["resolved_config_path"]),
        "source_snapshot_sha256": config["runtime"].get("source_snapshot_sha256"),
    }
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _validate_requeue_owner(
    config: dict[str, Any],
    expected: dict[str, Any],
    job_id: str,
) -> bool:
    path = _requeue_owner_path(config)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False
    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(f"Invalid Slurm requeue owner record: {path}") from exc

    wanted = {
        "format_version": REQUEUE_OWNER_FORMAT_VERSION,
        "slurm_job_id": job_id,
        "model_artifact_identity_sha256": _artifact_identity_sha256(expected),
        "resolved_config_path": str(config["resolved_config_path"]),
        "source_snapshot_sha256": config["runtime"].get("source_snapshot_sha256"),
    }
    if record != wanted:
        raise RuntimeError(
            f"Slurm requeue owner does not match this job and frozen configuration: {path}"
        )
    return True


def _changed_roles(
    expected: dict[str, Any],
    current: dict[str, Any],
) -> list[str]:
    expected_artifacts = expected.get("artifacts", {}) if isinstance(expected, dict) else {}
    current_artifacts = current.get("artifacts", {}) if isinstance(current, dict) else {}
    changed = [
        role
        for role, identity in current_artifacts.items()
        if expected_artifacts.get(role) != identity
    ]
    changed.extend(
        f"removed:{role}" for role in sorted(set(expected_artifacts) - set(current_artifacts))
    )
    return sorted(changed)


def _validate_requeued_artifacts(
    config: dict[str, Any],
    expected: dict[str, Any],
) -> None:
    if expected.get("format_version") != IDENTITY_FORMAT_VERSION:
        raise RuntimeError("Model artifact identity format changed after submission")
    artifacts = expected.get("artifacts")
    if not isinstance(artifacts, dict):
        raise RuntimeError("Frozen model artifact identities are malformed")

    resume_paths: dict[str, Path] = {
        "actor_resume_directory": Path(config["checkpoint"]["directory"]).resolve()
    }
    if config["training"]["algorithm"] == "ppo":
        resume_paths["critic_resume_directory"] = Path(
            config["training"]["critic"]["save"]
        ).resolve()

    expected_resume_paths: set[str] = set()
    for role, configured_path in resume_paths.items():
        identity = artifacts.get(role)
        if not isinstance(identity, dict) or "path" not in identity:
            raise RuntimeError(f"Frozen model artifact identity is missing {role}")
        expected_path = Path(identity["path"]).resolve()
        if configured_path != expected_path:
            raise RuntimeError(
                f"Configured {role} changed after submission: "
                f"expected {expected_path}, found {configured_path}"
            )
        expected_resume_paths.add(str(expected_path))

    changed_immutable = []
    for role, identity in artifacts.items():
        if not isinstance(identity, dict) or "path" not in identity:
            raise RuntimeError(f"Frozen model artifact identity is malformed for {role}")
        if role in resume_paths or identity.get("path") in expected_resume_paths:
            continue
        if path_identity(identity["path"]) != identity:
            changed_immutable.append(role)
    if changed_immutable:
        raise RuntimeError(
            "Immutable model artifacts changed before Slurm requeue: "
            + ", ".join(sorted(changed_immutable))
        )

    actor_resume = resume_paths["actor_resume_directory"]
    actor_load = Path(select_load_path(config)).resolve()
    if (
        actor_load != actor_resume
        and path_identity(actor_resume) != artifacts["actor_resume_directory"]
    ):
        raise RuntimeError(
            "Actor checkpoint output changed after launch but no committed resumable "
            f"checkpoint can be selected from {actor_resume}"
        )

    if "critic_resume_directory" in resume_paths:
        critic_resume = resume_paths["critic_resume_directory"]
        critic_load = Path(select_critic_load_path(config, str(actor_load))).resolve()
        if (
            critic_load != critic_resume
            and path_identity(critic_resume) != artifacts["critic_resume_directory"]
        ):
            raise RuntimeError(
                "Critic checkpoint output changed after launch but no committed resumable "
                f"checkpoint can be selected from {critic_resume}"
            )


def validate_model_artifact_identities(config: dict[str, Any]) -> dict[str, Any]:
    expected = config["runtime"].get("model_artifact_identities")
    if expected is None:
        raise RuntimeError("Model artifact identities were not frozen before launch")
    job_id, restart_count = _slurm_restart_context()

    if restart_count:
        assert job_id is not None
        if not _validate_requeue_owner(config, expected, job_id):
            current = current_model_artifact_identities(config)
            if current != expected:
                detail = ", ".join(_changed_roles(expected, current))
                raise RuntimeError(
                    "Slurm restarted before a matching owner record was established and "
                    "model artifacts changed after submission; refusing to launch: "
                    + (detail or "identity format changed")
                )
            _write_requeue_owner(config, expected, job_id)
            return current
        _validate_requeued_artifacts(config, expected)
        return expected

    current = current_model_artifact_identities(config)
    if current != expected:
        detail = ", ".join(_changed_roles(expected, current))
        raise RuntimeError(
            "Model or checkpoint artifacts changed after submission; refusing to launch: "
            + (detail or "identity format changed")
        )
    if job_id:
        _write_requeue_owner(config, expected, job_id)
    return current


def freeze_model_artifact_identities(config: dict[str, Any]) -> dict[str, Any]:
    if config["runtime"].get("model_artifact_identities") is not None:
        return validate_model_artifact_identities(config)
    identities = current_model_artifact_identities(config)
    config["runtime"]["model_artifact_identities"] = identities
    return identities
