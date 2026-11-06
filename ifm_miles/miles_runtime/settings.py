from __future__ import annotations

from argparse import Namespace
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


@lru_cache(maxsize=8)
def _read(path: str) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    data = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Resolved runtime config must be a mapping: {resolved}")
    return data


def runtime_config(args: Namespace) -> dict[str, Any]:
    path = getattr(args, "ifm_runtime_config", None)
    if not path:
        raise ValueError("--ifm-runtime-config is required by the IFM runtime integration")
    return _read(str(path))
