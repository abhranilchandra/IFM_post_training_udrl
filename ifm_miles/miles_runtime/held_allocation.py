from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import getpass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

from ifm_miles.miles_runtime.command import build_train_argv, write_manifest
from ifm_miles.miles_runtime.config import ConfigError, load_config
from ifm_miles.miles_runtime.preflight import prepare_submission
from ifm_miles.miles_runtime.source_snapshot import sha256_file


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ALLOCATION = PROJECT_ROOT / "allocations/lowprio-4node-42d/allocation.json"


def _field(record: str, name: str) -> str:
    match = re.search(rf"(?:^|\s){re.escape(name)}=(\S+)", record)
    if not match:
        raise RuntimeError(f"scontrol record is missing {name}")
    return match.group(1)


def _parse_job_record(record: str) -> dict[str, Any]:
    alloc_tres = _field(record, "AllocTRES")
    gpu_match = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", alloc_tres)
    if not gpu_match:
        raise RuntimeError("Held allocation has no allocated GPUs")
    user_id = _field(record, "UserId").split("(", 1)[0]
    return {
        "job_id": _field(record, "JobId"),
        "state": _field(record, "JobState"),
        "user": user_id,
        "account": _field(record, "Account"),
        "qos": _field(record, "QOS"),
        "partition": _field(record, "Partition"),
        "nodelist": _field(record, "NodeList"),
        "nodes": int(_field(record, "NumNodes")),
        "cpus": int(_field(record, "NumCPUs")),
        "gpus": int(gpu_match.group(1)),
        "start_time": _field(record, "StartTime"),
        "end_time": _field(record, "EndTime"),
    }


def _query_job(job_id: str) -> dict[str, Any]:
    result = subprocess.run(
        ["scontrol", "show", "job", "-o", job_id],
        check=True,
        capture_output=True,
        text=True,
    )
    return _parse_job_record(result.stdout.strip())


def _expand_hosts(nodelist: str) -> list[str]:
    result = subprocess.run(
        ["scontrol", "show", "hostnames", nodelist],
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _load_allocation(path: Path) -> dict[str, Any]:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RuntimeError(f"Held-allocation record is missing: {path}") from exc
    if not isinstance(state, dict):
        raise RuntimeError(f"Held-allocation record must contain a JSON object: {path}")
    return state


def _validate_job(expected: dict[str, Any], observed: dict[str, Any], hosts: list[str]) -> None:
    checks = {
        "job_id": str(expected["job_id"]),
        "user": str(expected["user"]),
        "account": str(expected["account"]),
        "qos": str(expected["qos"]),
        "partition": str(expected["partition"]),
        "nodes": int(expected["nodes"]),
        "gpus": int(expected["nodes"]) * int(expected["gpus_per_node"]),
    }
    mismatches = [
        f"{key}={observed.get(key)!r}, expected {value!r}"
        for key, value in checks.items()
        if observed.get(key) != value
    ]
    expected_hosts = sorted(str(host) for host in expected["hosts"])
    if sorted(hosts) != expected_hosts:
        mismatches.append(f"hosts={sorted(hosts)!r}, expected {expected_hosts!r}")
    if observed["state"] != "RUNNING":
        mismatches.append(f"state={observed['state']!r}, expected 'RUNNING'")
    if mismatches:
        raise RuntimeError("Held allocation validation failed: " + "; ".join(mismatches))


def _parse_timestamp(value: str) -> datetime:
    if value in {"Unknown", "N/A", "None"}:
        raise RuntimeError(f"Held allocation has no usable end time: {value}")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _status(path: Path) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    expected = _load_allocation(path)
    observed = _query_job(str(expected["job_id"]))
    hosts = _expand_hosts(observed["nodelist"])
    _validate_job(expected, observed, hosts)
    observed["hosts"] = hosts
    effective_end = _parse_timestamp(observed["end_time"])
    if expected.get("calendar_end_time"):
        calendar_end = _parse_timestamp(str(expected["calendar_end_time"]))
        effective_end = min(effective_end, calendar_end)
        observed["calendar_end_time"] = calendar_end.isoformat()
    observed["remaining_seconds"] = max(
        0, int((effective_end - datetime.now(timezone.utc)).total_seconds())
    )
    return expected, observed, hosts


def _select_hosts(hosts: list[str], nodes: int, offset: int) -> list[str]:
    if nodes < 1 or offset < 0 or offset + nodes > len(hosts):
        raise RuntimeError(
            f"Cannot select {nodes} nodes at offset {offset} from {len(hosts)} allocated nodes"
        )
    return hosts[offset : offset + nodes]


def _run(
    path: Path,
    config_path: Path,
    overrides: list[str],
    dry_run: bool,
    node_offset: int = 0,
) -> int:
    expected, observed, _hosts = _status(path)
    config = load_config(config_path, overrides)
    runtime = config["runtime"]
    if runtime["execution"] != "container":
        raise RuntimeError(
            "Held-allocation launching currently requires runtime.execution=container"
        )
    selected_hosts = _select_hosts(_hosts, int(runtime["nodes"]), node_offset)
    selected_nodelist = ",".join(selected_hosts)
    if any(str(arg).startswith(("--nodelist", "-w")) for arg in runtime["srun_extra"]):
        raise RuntimeError("Use --node-offset, not runtime.srun_extra, to select held nodes")
    runtime["srun_extra"] = [*runtime["srun_extra"], f"--nodelist={selected_nodelist}", "--exact"]
    if int(runtime["gpus_per_node"]) != int(expected["gpus_per_node"]):
        raise RuntimeError(
            "Config GPUs per node do not match the held allocation: "
            f"{runtime['gpus_per_node']} != {expected['gpus_per_node']}"
        )
    allocation_cpus_per_node = int(observed["cpus"]) // int(observed["nodes"])
    if int(runtime["cpus_per_node"]) > allocation_cpus_per_node:
        raise RuntimeError(
            f"Config requests {runtime['cpus_per_node']} CPUs per node; allocation has "
            f"{allocation_cpus_per_node}"
        )

    lock_path = path.parent / "experiment.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        lock = locks.enter_context(lock_path.open("a+", encoding="utf-8"))
        try:
            mode = fcntl.LOCK_EX if len(selected_hosts) == len(_hosts) else fcntl.LOCK_SH
            fcntl.flock(lock.fileno(), mode | fcntl.LOCK_NB)
            for host in selected_hosts:
                node_lock = locks.enter_context(
                    (path.parent / f"online-node-{host}.lock").open("a+", encoding="utf-8")
                )
                fcntl.flock(node_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Another experiment launcher already owns allocation {expected['job_id']}"
            ) from exc

        prepare_submission(config)
        write_manifest(
            config,
            build_train_argv(config),
            filename="held_allocation_manifest.json",
            phase="held_allocation",
        )
        launch_record = {
            "allocation": expected,
            "observed": observed,
            "selected_hosts": selected_hosts,
            "node_offset": node_offset,
            "config": config["resolved_config_path"],
            "launched_by": getpass.getuser(),
            "launcher_host": os.uname().nodename,
            "dry_run": dry_run,
        }
        record_path = Path(config["logging"]["directory"]) / "held_allocation.json"
        record_path.write_text(
            json.dumps(launch_record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if dry_run:
            print(json.dumps(launch_record, indent=2, sort_keys=True))
            return 0

        source_root = Path(config["runtime"]["source_snapshot"])
        resolved = Path(config["resolved_config_path"])
        entry = source_root / "scripts/miles_runtime/slurm_entry.sh"
        env = {**os.environ}
        env.update(
            {
                "SLURM_JOB_ID": str(expected["job_id"]),
                "SLURM_JOB_NODELIST": selected_nodelist,
                "SLURM_NNODES": str(len(selected_hosts)),
                "IFM_HELD_ALLOCATION_JOB_ID": str(expected["job_id"]),
                "IFM_HELD_ALLOCATION_FILE": str(path.resolve()),
                "IFM_HELD_NODELIST": selected_nodelist,
            }
        )
        argv = [
            str(entry),
            str(resolved),
            sha256_file(resolved),
            str(source_root),
            str(PROJECT_ROOT),
            str(runtime["python"]),
            str(runtime["host_python"]),
            str(runtime["execution"]),
        ]
        return subprocess.run(argv, cwd=source_root, env=env, check=False).returncode


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Use the pinned IFM Miles held allocation")
    parser.add_argument("--allocation", type=Path, default=DEFAULT_ALLOCATION)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("status")
    run = subparsers.add_parser("run")
    run.add_argument("config", type=Path)
    run.add_argument("--set", action="append", default=[], dest="overrides")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--node-offset", type=int, default=0)
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        if args.command == "status":
            _expected, observed, _hosts = _status(args.allocation)
            print(json.dumps(observed, indent=2, sort_keys=True))
            return 0
        if args.command == "run":
            return _run(
                args.allocation, args.config, args.overrides, args.dry_run, args.node_offset
            )
        raise AssertionError(args.command)
    except (ConfigError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
