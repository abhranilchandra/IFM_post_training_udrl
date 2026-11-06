from __future__ import annotations

import copy
from pathlib import Path
import subprocess

import pytest

from ifm_miles.miles_runtime.runtime_identity import (
    checkout_identity,
    freeze_runtime_identities,
    validate_runtime_identities,
)


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
    )


def test_checkout_identity_detects_tracked_and_untracked_changes(tmp_path):
    checkout = tmp_path / "runtime"
    checkout.mkdir()
    _git(checkout, "init")
    _git(checkout, "config", "user.email", "runtime-test@example.invalid")
    _git(checkout, "config", "user.name", "Runtime Test")
    source = checkout / "runtime.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    _git(checkout, "add", "runtime.py")
    _git(checkout, "commit", "-m", "initial")

    clean = checkout_identity(checkout)
    source.write_text("VALUE = 2\n", encoding="utf-8")
    tracked_change = checkout_identity(checkout)
    untracked = checkout / "local_patch.py"
    untracked.write_text("PATCHED = True\n", encoding="utf-8")
    untracked_change = checkout_identity(checkout)

    assert clean["dirty"] is False
    assert tracked_change["dirty"] is True
    assert tracked_change["tracked_diff_sha256"] != clean["tracked_diff_sha256"]
    assert tracked_change["untracked_tree_sha256"] == clean["untracked_tree_sha256"]
    assert untracked_change["untracked_tree_sha256"] != tracked_change["untracked_tree_sha256"]
    assert clean["untracked_file_count"] == 0
    assert untracked_change["untracked_file_count"] == 1


def test_frozen_runtime_identity_rejects_later_changes(monkeypatch):
    identity = {
        "format_version": 1,
        "checkouts": {
            name: {
                "root": f"/runtime/{name}",
                "commit": "1" * 40,
                "tracked_diff_sha256": "2" * 64,
                "untracked_tree_sha256": "3" * 64,
                "untracked_file_count": 0,
                "submodule_status_sha256": "4" * 64,
                "status_sha256": "5" * 64,
                "dirty": name == "miles",
            }
            for name in ("miles", "sglang", "megatron")
        },
    }
    config = {"runtime": {"checkout_identities": None}}
    monkeypatch.setattr(
        "ifm_miles.miles_runtime.runtime_identity.current_runtime_identities",
        lambda _config: copy.deepcopy(identity),
    )

    assert freeze_runtime_identities(config) == identity
    assert validate_runtime_identities(config) == identity

    changed = copy.deepcopy(identity)
    changed["checkouts"]["miles"]["tracked_diff_sha256"] = "9" * 64
    monkeypatch.setattr(
        "ifm_miles.miles_runtime.runtime_identity.current_runtime_identities",
        lambda _config: copy.deepcopy(changed),
    )

    with pytest.raises(RuntimeError, match="miles: tracked_diff_sha256"):
        validate_runtime_identities(config)


def test_runtime_identity_freeze_rejects_untracked_source(monkeypatch):
    identity = {
        "format_version": 1,
        "checkouts": {
            "miles": {"untracked_file_count": 1},
            "sglang": {"untracked_file_count": 0},
            "megatron": {"untracked_file_count": 0},
        },
    }
    config = {"runtime": {"checkout_identities": None}}
    monkeypatch.setattr(
        "ifm_miles.miles_runtime.runtime_identity.current_runtime_identities",
        lambda _config: identity,
    )

    with pytest.raises(RuntimeError, match="miles=1"):
        freeze_runtime_identities(config)
