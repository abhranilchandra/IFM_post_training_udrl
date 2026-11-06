from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
from typing import Any


IDENTITY_FORMAT_VERSION = 1
RUNTIME_ROOT_FIELDS = {
    "miles": "miles_root",
    "sglang": "sglang_root",
    "megatron": "megatron_root",
}


def _git(root: Path, *args: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        check=False,
        capture_output=True,
    )
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Could not identify runtime checkout {root}: {detail}")
    return result.stdout


def _untracked_tree_identity(root: Path) -> tuple[str, int]:
    names = [
        value
        for value in _git(
            root,
            "ls-files",
            "--others",
            "--exclude-standard",
            "-z",
        ).split(b"\0")
        if value
    ]
    digest = hashlib.sha256()
    for encoded_name in sorted(names):
        name = Path(os.fsdecode(encoded_name))
        if name.is_absolute() or ".." in name.parts:
            raise RuntimeError(f"Unsafe untracked runtime path under {root}: {name}")
        path = root / name
        digest.update(encoded_name)
        digest.update(b"\0")
        if path.is_symlink():
            digest.update(b"symlink\0")
            digest.update(os.fsencode(os.readlink(path)))
        elif path.is_file():
            digest.update(b"file\0")
            with path.open("rb") as handle:
                while chunk := handle.read(1024 * 1024):
                    digest.update(chunk)
        else:
            raise RuntimeError(f"Untracked runtime path is not a file or symlink: {path}")
        digest.update(b"\0")
    return digest.hexdigest(), len(names)


def checkout_identity(root: str | Path) -> dict[str, Any]:
    checkout = Path(root).expanduser().resolve()
    commit = _git(checkout, "rev-parse", "HEAD").decode("ascii").strip()
    tracked_diff = _git(
        checkout,
        "diff",
        "--binary",
        "--no-ext-diff",
        "HEAD",
        "--",
    )
    status = _git(
        checkout,
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=all",
    )
    submodules = _git(checkout, "submodule", "status", "--recursive")
    untracked_digest, untracked_count = _untracked_tree_identity(checkout)
    return {
        "root": str(checkout),
        "commit": commit,
        "tracked_diff_sha256": hashlib.sha256(tracked_diff).hexdigest(),
        "untracked_tree_sha256": untracked_digest,
        "untracked_file_count": untracked_count,
        "submodule_status_sha256": hashlib.sha256(submodules).hexdigest(),
        "status_sha256": hashlib.sha256(status).hexdigest(),
        "dirty": bool(status),
    }


def current_runtime_identities(config: dict[str, Any]) -> dict[str, Any]:
    runtime = config["runtime"]
    return {
        "format_version": IDENTITY_FORMAT_VERSION,
        "checkouts": {
            name: checkout_identity(runtime[field]) for name, field in RUNTIME_ROOT_FIELDS.items()
        },
    }


def validate_runtime_identities(config: dict[str, Any]) -> dict[str, Any]:
    expected = config["runtime"].get("checkout_identities")
    if expected is None:
        raise RuntimeError("Runtime checkout identities were not frozen before launch")
    current = current_runtime_identities(config)
    if current != expected:
        differences = []
        expected_checkouts = expected.get("checkouts", {}) if isinstance(expected, dict) else {}
        for name, actual_record in current["checkouts"].items():
            expected_record = expected_checkouts.get(name, {})
            changed = [
                key for key, value in actual_record.items() if expected_record.get(key) != value
            ]
            if changed:
                differences.append(f"{name}: {', '.join(changed)}")
        detail = "; ".join(differences) or "identity format changed"
        raise RuntimeError(
            "Pinned runtime checkout changed after submission; refusing to launch: " + detail
        )
    return current


def freeze_runtime_identities(config: dict[str, Any]) -> dict[str, Any]:
    if config["runtime"].get("checkout_identities") is not None:
        return validate_runtime_identities(config)
    identities = current_runtime_identities(config)
    untracked = {
        name: record["untracked_file_count"]
        for name, record in identities["checkouts"].items()
        if record["untracked_file_count"]
    }
    if untracked:
        detail = ", ".join(f"{name}={count}" for name, count in sorted(untracked.items()))
        raise RuntimeError(
            "Runtime checkouts contain untracked files that cannot be reproduced; "
            f"stage, commit, or remove them before submission ({detail})"
        )
    config["runtime"]["checkout_identities"] = identities
    return identities
