"""Create an explicit checkpoint-root view for fresh-optimizer GRPO warm starts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re


def create_view(checkpoint: Path, output: Path) -> dict[str, str]:
    checkpoint = checkpoint.expanduser().resolve()
    if (checkpoint / "latest_checkpointed_iteration.txt").is_file():
        label = (checkpoint / "latest_checkpointed_iteration.txt").read_text().strip()
        checkpoint = checkpoint / ("release" if label == "release" else f"iter_{int(label):07d}")
    if not (checkpoint / ".metadata").is_file():
        raise FileNotFoundError(f"Missing committed checkpoint: {checkpoint}")
    if checkpoint.name == "release":
        iteration = "release"
    elif re.fullmatch(r"iter_\d+", checkpoint.name):
        iteration = str(int(checkpoint.name.removeprefix("iter_")))
    else:
        raise ValueError("Expected an iter_XXXXXXX or release checkpoint directory")
    output = output.expanduser().resolve()
    view, empty = output / "reference_view", output / "empty_actor_load"
    view.mkdir(parents=True, exist_ok=True)
    empty.mkdir(parents=True, exist_ok=True)
    if any(empty.iterdir()):
        raise RuntimeError(f"Fresh actor load directory must stay empty: {empty}")
    link = view / checkpoint.name
    if link.exists() or link.is_symlink():
        if not link.is_symlink() or link.resolve() != checkpoint:
            raise RuntimeError(f"Existing checkpoint view points elsewhere: {link}")
    else:
        link.symlink_to(checkpoint, target_is_directory=True)
    tracker = view / "latest_checkpointed_iteration.txt"
    if tracker.exists() and tracker.read_text().strip() != iteration:
        raise RuntimeError("Existing checkpoint view tracker differs")
    tracker.write_text(iteration + "\n")
    return {
        "INITIAL_LOAD": str(empty),
        "REF_LOAD": str(view),
        "checkpoint": str(checkpoint),
        "optimizer": "fresh via reference fallback",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(create_view(args.checkpoint, args.output), indent=2))


if __name__ == "__main__":
    main()
