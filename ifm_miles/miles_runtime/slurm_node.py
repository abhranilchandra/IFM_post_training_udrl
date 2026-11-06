from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from typing import Any

from ifm_miles.miles_runtime.command import runtime_environment
from ifm_miles.miles_runtime.config import load_config
from ifm_miles.miles_runtime.launcher import _node_ip, launch_under_parent_lock
from ifm_miles.miles_runtime.preflight import validate_cuda_runtime


STOP_REQUESTED = False


def _request_stop(_signum: int, _frame: object) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _wait_for_json(path: Path, process: subprocess.Popen | None, timeout: int) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not STOP_REQUESTED:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            pass
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"Ray process exited with code {process.returncode} before {path.name}"
            )
        time.sleep(1)
    raise TimeoutError(f"Timed out waiting for {path}")


def _wait_for_tcp(host: str, port: int, process: subprocess.Popen, timeout: int) -> None:
    deadline = time.monotonic() + timeout
    last_error: OSError | None = None
    while time.monotonic() < deadline and not STOP_REQUESTED:
        if process.poll() is not None:
            raise RuntimeError(f"Ray head exited early with code {process.returncode}")
        try:
            with socket.create_connection((host, port), timeout=2):
                return
        except OSError as exc:
            last_error = exc
            time.sleep(1)
    raise TimeoutError(f"Ray head did not listen on {host}:{port}: {last_error}")


def _terminate_process(process: subprocess.Popen | None, timeout: int) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=10)


def _start_telemetry(config: dict[str, Any], env: dict[str, str]) -> subprocess.Popen:
    return subprocess.Popen(
        [
            config["runtime"]["python"],
            "-m",
            "ifm_miles.miles_runtime.gpu_telemetry",
            "--output-dir",
            str(Path(config["logging"]["directory"]) / "gpu_telemetry"),
            "--interval",
            str(config["logging"]["gpu_telemetry_interval_seconds"]),
        ],
        env=env,
        start_new_session=True,
    )


def _ray_argv(
    config: dict[str, Any],
    *,
    rank: int,
    head_ip: str,
    port: int,
    client_server_port: int | None,
    dashboard_port: int,
    temp_dir: Path,
) -> list[str]:
    runtime = config["runtime"]
    argv = [runtime["python"], "-m", "ray.scripts.scripts", "start"]
    if rank == 0:
        argv.extend(
            [
                "--head",
                "--node-ip-address",
                head_ip,
                "--port",
                str(port),
                "--dashboard-host",
                "0.0.0.0",
                "--dashboard-port",
                str(dashboard_port),
            ]
        )
        if client_server_port is not None:
            argv.extend(["--ray-client-server-port", str(client_server_port)])
    else:
        argv.extend(["--address", f"{head_ip}:{port}", "--node-ip-address", _node_ip()])
    argv.extend(
        [
            "--num-gpus",
            str(runtime["gpus_per_node"]),
            "--num-cpus",
            str(runtime["cpus_per_node"]),
            "--disable-usage-stats",
            "--temp-dir",
            str(temp_dir),
            "--block",
        ]
    )
    return argv


def run_node(config_path: Path, rendezvous: Path) -> int:
    config = load_config(config_path)
    runtime = config["runtime"]
    rank = int(os.environ.get("SLURM_PROCID", "0"))
    world_size = int(os.environ.get("SLURM_NTASKS", "1"))
    if world_size != int(runtime["nodes"]):
        raise RuntimeError(
            f"Slurm launched {world_size} node tasks but runtime.nodes={runtime['nodes']}"
        )

    rendezvous.mkdir(parents=True, exist_ok=True)
    hostname = socket.gethostname().split(".")[0]
    validate_cuda_runtime(config)
    os.environ["IFM_GPU_PREFLIGHT_DONE"] = "1"
    env = {**os.environ, **runtime_environment(config)}
    port = int(env["IFM_RAY_PORT"])
    raw_client_server_port = env.get("IFM_RAY_CLIENT_SERVER_PORT")
    client_server_port = int(raw_client_server_port) if raw_client_server_port is not None else None
    dashboard_port = int(env["IFM_RAY_DASHBOARD_PORT"])
    timeout = int(runtime["ray_start_timeout_seconds"])
    shutdown_timeout = int(runtime["ray_shutdown_timeout_seconds"])
    head_file = rendezvous / "head.json"
    done_file = rendezvous / "done.json"
    status_file = rendezvous / f"node-{rank}-{hostname}.json"
    ray_log_path = Path(config["logging"]["directory"]) / f"ray_node_{rank}_{hostname}.log"
    temp_dir = Path(f"/tmp/ifm_ray_{os.environ.get('SLURM_JOB_ID', os.getpid())}_{rank}")
    temp_dir.mkdir(parents=True, exist_ok=True)

    ray_process: subprocess.Popen | None = None
    telemetry_process: subprocess.Popen | None = None
    return_code = 2
    try:
        if rank == 0:
            head_ip = _node_ip()
            with ray_log_path.open("w", encoding="utf-8") as ray_log:
                ray_process = subprocess.Popen(
                    _ray_argv(
                        config,
                        rank=rank,
                        head_ip=head_ip,
                        port=port,
                        client_server_port=client_server_port,
                        dashboard_port=dashboard_port,
                        temp_dir=temp_dir,
                    ),
                    stdout=ray_log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
                _wait_for_tcp(head_ip, port, ray_process, timeout)
                head_record = {
                    "head_ip": head_ip,
                    "address": f"{head_ip}:{port}",
                    "api_address": f"http://{head_ip}:{dashboard_port}",
                    "hostname": hostname,
                }
                _atomic_json(head_file, head_record)
                _atomic_json(status_file, {"state": "ray_head_started", **head_record})
                telemetry_process = _start_telemetry(config, env)
                return_code = launch_under_parent_lock(
                    config,
                    ray_address=head_record["address"],
                    ray_api_address=head_record["api_address"],
                )
        else:
            head_record = _wait_for_json(head_file, None, timeout)
            with ray_log_path.open("w", encoding="utf-8") as ray_log:
                ray_process = subprocess.Popen(
                    _ray_argv(
                        config,
                        rank=rank,
                        head_ip=head_record["head_ip"],
                        port=port,
                        client_server_port=client_server_port,
                        dashboard_port=dashboard_port,
                        temp_dir=temp_dir,
                    ),
                    stdout=ray_log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
                telemetry_process = _start_telemetry(config, env)
                _atomic_json(status_file, {"state": "ray_worker_started", "hostname": hostname})
                done = _wait_for_json(done_file, ray_process, 7 * 24 * 60 * 60)
                return_code = 0 if int(done.get("return_code", 1)) == 0 else 2
        return return_code
    finally:
        if rank == 0:
            _atomic_json(done_file, {"return_code": return_code, "timestamp": time.time()})
        _terminate_process(telemetry_process, 10)
        _terminate_process(ray_process, shutdown_timeout)
        _atomic_json(
            status_file,
            {"state": "stopped", "hostname": hostname, "return_code": return_code},
        )


def main() -> int:
    if len(sys.argv) != 3:
        print(
            "usage: python -m ifm_miles.miles_runtime.slurm_node CONFIG RENDEZVOUS", file=sys.stderr
        )
        return 2
    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    try:
        return run_node(Path(sys.argv[1]), Path(sys.argv[2]))
    except Exception as exc:
        print(f"node-agent error: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
