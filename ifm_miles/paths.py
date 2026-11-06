"""Portable project paths, shared by launchers and controller defaults.

Set environment variables to place artifacts on shared storage. Repository code
never requires a particular user, filesystem mount, Slurm account, or job ID.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

PROJECT_ROOT = (
    Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve()
)
STORAGE_ROOT = (
    Path(os.environ.get("STORAGE_ROOT", PROJECT_ROOT / "artifacts")).expanduser().resolve()
)
DATA_ROOT = Path(os.environ.get("DATA_ROOT", PROJECT_ROOT / "data")).expanduser().resolve()
RUNTIME_PYTHON = os.environ.get("RUNTIME_PYTHON", sys.executable)


def export_defaults() -> None:
    for name, value in (
        ("PROJECT_ROOT", PROJECT_ROOT),
        ("STORAGE_ROOT", STORAGE_ROOT),
        ("DATA_ROOT", DATA_ROOT),
        ("RUNTIME_PYTHON", RUNTIME_PYTHON),
    ):
        os.environ.setdefault(name, str(value))
