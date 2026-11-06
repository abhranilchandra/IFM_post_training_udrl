"""Activate the epoch-3 pipeline at the next safe teacher-preparation boundary."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .teacher_feedback import atomic_json


def latest_stage(root: Path) -> tuple[int, str]:
    lines = (root / "STATUS.tsv").read_text().splitlines()
    for line in reversed(lines):
        fields = line.split("\t", 3)
        if len(fields) == 4 and fields[1].isdigit():
            return int(fields[1]), fields[2]
    return 0, "unknown"


def safe_boundary(epoch: int, stage: str) -> bool:
    return epoch >= 2 and stage == "critique_start"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--pid", type=int, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    proc = Path(f"/proc/{args.pid}")
    if not proc.exists():
        raise RuntimeError("Original controller already exited; inspect its stage before handoff")
    environment = dict(
        item.split("=", 1)
        for item in (proc / "environ").read_bytes().decode().split("\0")
        if "=" in item
    )
    command = (proc / "cmdline").read_bytes().decode().replace("\0", " ")
    if (
        "-m teacher_critique_udrl.workflow run omni" not in command
        or Path(environment.get("RUN_ROOT", "")).resolve() != root
    ):
        raise RuntimeError("PID does not identify the expected active OmniMath controller")
    config = json.loads((root / "WORKFLOW_CONFIG.json").read_text())
    state_path = root / "PIPELINE_HANDOFF.json"
    state = {
        "previous_pid": args.pid,
        "overlap_from_epoch": 3,
        "policy": "train generation on training nodes; one serialized reporting queue on eval nodes",
        "state": "waiting_for_epoch_2_teacher_boundary",
    }
    atomic_json(state_path, state)
    print(json.dumps(state), flush=True)
    while proc.exists():
        epoch, stage = latest_stage(root)
        if safe_boundary(epoch, stage):
            # Only the controller is active here; its preceding srun/eval steps
            # have returned. Committed critique/skip ledgers are fsynced per row.
            current = (proc / "cmdline").read_bytes().decode().replace("\0", " ")
            if current != command:
                raise RuntimeError("Controller PID was reused; refusing to signal it")
            os.kill(args.pid, signal.SIGTERM)
            for _ in range(60):
                if not proc.exists():
                    break
                time.sleep(1)
            else:
                raise RuntimeError("Controller did not exit at the safe handoff boundary")
            resume_epoch = epoch
            break
        time.sleep(2)
    else:
        # If an unrelated infrastructure failure occurs first, resume that same
        # epoch through its existing artifact checks rather than skipping evals.
        epoch, stage = latest_stage(root)
        resume_epoch = max(1, epoch)
    environment.update({"START_EPOCH": str(resume_epoch), "OVERLAP_FROM_EPOCH": "3"})
    state.update({"state": "pipeline_controller_running", "resume_epoch": resume_epoch})
    python = environment.get("RUNTIME_PYTHON") or sys.executable
    process = subprocess.Popen(
        [python, "-m", "teacher_critique_udrl.workflow", "run", "omni"],
        cwd=config["project_root"],
        env=environment,
    )
    state["controller_pid"] = process.pid
    atomic_json(state_path, state)
    print(json.dumps(state), flush=True)
    code = process.wait()
    state.update({"state": "controller_exited", "exit_code": code})
    atomic_json(state_path, state)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
