"""Launch joint GRPO/frozen-UDRL training and its required cache/eval follower."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from ifm_miles import evaluation
from ifm_miles.math_passk import atomic_write_json
from ifm_miles.miles_runtime.config import load_config
from ifm_miles.miles_runtime.held_allocation import _status, _select_hosts
from ifm_miles.paths import DATA_ROOT, PROJECT_ROOT, RUNTIME_PYTHON


def run(
    config_path: Path, allocation: Path, node_offset: int, overrides: list[str], kind: str
) -> None:
    online = load_config(config_path, overrides)
    if online["objective"]["udrl"]["source"] != "epoch_frozen":
        raise ValueError("Joint controller requires objective.udrl.source=epoch_frozen")
    root = Path(online["run"]["root"])
    (root / "logs").mkdir(parents=True, exist_ok=True)
    os.environ.update(RUN_ROOT=str(root), TRAIN_KIND=kind)
    _, _, pool = _status(allocation)
    train_hosts = _select_hosts(pool, online["runtime"]["nodes"], node_offset)
    eval_config = evaluation.settings()
    _, eval_hosts = evaluation.resolve_hosts(eval_config)
    if set(train_hosts) & set(eval_hosts):
        raise ValueError("Training and evaluation node selections overlap")
    manifest = Path(
        os.environ.get(
            "BOOTSTRAP_MANIFEST",
            str(
                DATA_ROOT / "offline" / ("omnimath" if kind == "omni" else "math") / "MANIFEST.json"
            ),
        )
    )
    native = [
        RUNTIME_PYTHON,
        "-m",
        "ifm_miles.miles_runtime.held_allocation",
        "--allocation",
        str(allocation),
        "run",
        str(config_path),
        "--node-offset",
        str(node_offset),
    ]
    for override in overrides:
        native.extend(["--set", override])
    with (root / "joint_controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ready = root / "frozen_caches/epoch_01/READY.json"
        if not ready.is_file():
            evaluation.publish_joint_cache(
                online, 1, manifest, Path(online["model"]["ref_load"]), -1
            )
        with (root / "logs/evaluation_controller.log").open("a") as log:
            processes = []
            previous_term = signal.getsignal(signal.SIGTERM)

            def interrupted(_signum, _frame):
                raise SystemExit("Joint controller received SIGTERM")

            signal.signal(signal.SIGTERM, interrupted)
            try:
                training = subprocess.Popen(native, start_new_session=True)
                processes.append(training)
                follower_env = {
                    **os.environ,
                    "TRAINING_PID": str(training.pid),
                    "JOINT_FROZEN": "1",
                }
                follower = subprocess.Popen(
                    [RUNTIME_PYTHON, "-m", "ifm_miles.evaluation", "follow", "run", "--joint"],
                    env=follower_env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                processes.append(follower)
                while True:
                    states = [process.poll() for process in processes]
                    if any(state is not None and state != 0 for state in states):
                        raise RuntimeError(
                            f"Joint training/evaluation failure: exit codes {states}; inspect logs"
                        )
                    if states == [0, 0]:
                        break
                    time.sleep(5)
            except BaseException as exc:
                atomic_write_json(
                    root / "CONTROLLER_FAILURE.json", {"error": str(exc), "time": time.time()}
                )
                for process in processes:
                    if process.poll() is None:
                        try:
                            os.killpg(process.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                for process in processes:
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                raise
            finally:
                signal.signal(signal.SIGTERM, previous_term)
    atomic_write_json(
        root / "JOINT_COMPLETE.json", {"complete": True, "epochs": online["training"]["num_epochs"]}
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--node-offset", type=int, default=0)
    parser.add_argument("--dataset", choices=("omni", "math"), required=True)
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    args = parser.parse_args()
    run(args.config, args.allocation, args.node_offset, args.overrides, args.dataset)


if __name__ == "__main__":
    main()
