from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from typing import Any

from ifm_miles.miles_runtime.command import (
    build_train_argv,
    command_string,
    runtime_environment,
    write_manifest,
)
from ifm_miles.miles_runtime.config import (
    RAY_DEFAULT_WORKER_PORT_MAX,
    RAY_DEFAULT_WORKER_PORT_MIN,
)
from ifm_miles.miles_runtime.container import pyxis_args
from ifm_miles.miles_runtime.preflight import prepare_submission, validate_runtime
from ifm_miles.miles_runtime.source_snapshot import sha256_file


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAY_JOB_TRANSIENT_SUBMIT_ERRORS = ("No available agent to submit job",)


def _acquire_run_lock(config: dict[str, Any]):
    path = Path(config["run"]["root"]) / ".ifm_miles_run.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.seek(0)
        owner = handle.read().strip() or "owner metadata unavailable"
        handle.close()
        raise RuntimeError(
            f"Run root is already owned by another live launcher: {path}; {owner}"
        ) from exc
    owner = {
        "hostname": socket.gethostname().split(".", 1)[0],
        "pid": os.getpid(),
        "run_name": config["run"]["name"],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "acquired_unix_seconds": time.time(),
    }
    handle.seek(0)
    handle.truncate()
    handle.write(json.dumps(owner, sort_keys=True) + "\n")
    handle.flush()
    os.fsync(handle.fileno())
    return handle


def _release_run_lock(handle) -> None:
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def _assert_parent_run_lock(config: dict[str, Any]) -> dict[str, Any]:
    """Prove the outer Slurm launcher owns this run for the current job."""

    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        raise RuntimeError("Parent run-lock handoff requires SLURM_JOB_ID")
    path = Path(config["run"]["root"]) / ".ifm_miles_run.lock"
    raw_owner = ""
    handle = path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.seek(0)
            raw_owner = handle.read().strip()
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            raise RuntimeError(f"Outer Slurm launcher does not hold the run lock: {path}")
    finally:
        handle.close()

    try:
        owner = json.loads(raw_owner)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Run-lock owner metadata is invalid: {path}") from exc
    if not isinstance(owner, dict):
        raise RuntimeError(f"Run-lock owner metadata is invalid: {path}")
    if str(owner.get("slurm_job_id")) != job_id:
        raise RuntimeError(
            "Run lock belongs to a different Slurm job: "
            f"expected {job_id}, found {owner.get('slurm_job_id')}"
        )
    if owner.get("run_name") != config["run"]["name"]:
        raise RuntimeError(
            "Run lock belongs to a different run: "
            f"expected {config['run']['name']}, found {owner.get('run_name')}"
        )
    return owner


def _node_ip() -> str:
    result = subprocess.run(["hostname", "-I"], check=True, capture_output=True, text=True)
    addresses = [value for value in result.stdout.split() if not value.startswith("127.")]
    for address in addresses:
        if address.startswith("10."):
            return address
    if addresses:
        return addresses[0]
    return socket.gethostbyname(socket.gethostname())


def _port_is_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("0.0.0.0", port))
        except OSError:
            return False
    return True


def _available_port_in_range(base: int, slot: int) -> int:
    for offset in range(10_000):
        candidate = base + ((slot + offset) % 10_000)
        if _port_is_available(candidate):
            return candidate
    raise RuntimeError(f"No available Ray service port in {base}-{base + 9_999}")


def _ray_ports(config: dict[str, Any]) -> tuple[int, int | None, int]:
    runtime = config["runtime"]
    identity = os.environ.get("SLURM_JOB_ID") or str(os.getpid())
    digits = "".join(value for value in identity if value.isdigit())
    slot = int(digits or os.getpid()) % 10_000
    # Keep all fixed Ray component ports outside the pinned Ray worker range
    # (10002-19999). Ray rejects a head process before startup if they overlap.
    configured_ports = {
        label: int(runtime[key])
        for label, key in (
            ("GCS", "ray_port"),
            ("client server", "ray_client_server_port"),
            ("dashboard", "ray_dashboard_port"),
        )
        if runtime[key] not in {"auto", None}
    }
    if len(set(configured_ports.values())) != len(configured_ports):
        raise RuntimeError("Ray GCS, client-server, and dashboard ports must differ")
    for label, value in configured_ports.items():
        if RAY_DEFAULT_WORKER_PORT_MIN <= value <= RAY_DEFAULT_WORKER_PORT_MAX:
            raise RuntimeError(
                f"Ray {label} port {value} overlaps the default worker-port range "
                f"{RAY_DEFAULT_WORKER_PORT_MIN}-{RAY_DEFAULT_WORKER_PORT_MAX}"
            )

    port = (
        _available_port_in_range(20_000, slot)
        if runtime["ray_port"] == "auto"
        else int(runtime["ray_port"])
    )
    client_server_port = None
    if runtime["ray_client_server_port"] == "auto":
        client_server_port = _available_port_in_range(30_000, slot)
    elif runtime["ray_client_server_port"] is not None:
        client_server_port = int(runtime["ray_client_server_port"])
    dashboard_port = (
        _available_port_in_range(40_000, slot)
        if runtime["ray_dashboard_port"] == "auto"
        else int(runtime["ray_dashboard_port"])
    )
    component_ports = {
        "GCS": port,
        "client server": client_server_port,
        "dashboard": dashboard_port,
    }
    active_component_ports = {
        label: value for label, value in component_ports.items() if value is not None
    }
    if len(set(active_component_ports.values())) != len(active_component_ports):
        raise RuntimeError("Ray GCS, client-server, and dashboard ports must differ")
    for label, value in active_component_ports.items():
        if RAY_DEFAULT_WORKER_PORT_MIN <= value <= RAY_DEFAULT_WORKER_PORT_MAX:
            raise RuntimeError(
                f"Ray {label} port {value} overlaps the default worker-port range "
                f"{RAY_DEFAULT_WORKER_PORT_MIN}-{RAY_DEFAULT_WORKER_PORT_MAX}"
            )
    return port, client_server_port, dashboard_port


def _ray_resources_ready(
    status: dict[str, Any],
    *,
    expected_nodes: int,
    expected_gpus: int,
    expected_cpus: int,
) -> bool:
    actual = {
        "nodes": int(status.get("nodes", 0)),
        "gpus": int(status.get("gpus", 0)),
        "cpus": int(status.get("cpus", 0)),
    }
    expected = {
        "nodes": expected_nodes,
        "gpus": expected_gpus,
        "cpus": expected_cpus,
    }
    excess = {key: (actual[key], expected[key]) for key in expected if actual[key] > expected[key]}
    if excess:
        detail = ", ".join(
            f"{key}={found} (expected {wanted})" for key, (found, wanted) in excess.items()
        )
        raise RuntimeError(
            "Ray cluster contains resources outside this Slurm allocation: " + detail
        )
    return actual == expected


def _slurm_hosts(expected_nodes: int) -> list[str]:
    local = socket.gethostname().split(".")[0]
    if expected_nodes == 1:
        return [local]

    nodelist = os.environ.get("IFM_HELD_NODELIST") or os.environ.get("SLURM_JOB_NODELIST")
    if not nodelist:
        raise RuntimeError("Multi-node launch requires a Slurm allocation")
    result = subprocess.run(
        ["scontrol", "show", "hostnames", nodelist],
        check=True,
        capture_output=True,
        text=True,
    )
    hosts = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(hosts) < expected_nodes:
        raise RuntimeError(
            f"Slurm allocation has {len(hosts)} nodes; config requires {expected_nodes}"
        )
    selected = hosts[:expected_nodes]
    if local in selected:
        selected.remove(local)
        selected.insert(0, local)
    return selected


def _shell_exports(env: dict[str, str]) -> str:
    return "; ".join(f"export {key}={shlex.quote(value)}" for key, value in sorted(env.items()))


def _gpu_preflight_argv(config: dict[str, Any]) -> list[str]:
    return [
        config["runtime"]["python"],
        "-m",
        "ifm_miles.miles_runtime.cli",
        "validate-gpu",
        config["resolved_config_path"],
    ]


def _host_worker_script(
    config: dict[str, Any],
    env: dict[str, str],
    *,
    worker_tmp: str,
    telemetry_dir: Path,
    ray_address: str,
) -> str:
    runtime_python = shlex.quote(config["runtime"]["python"])
    return (
        f"set -euo pipefail; {_shell_exports(env)}; "
        f"mkdir -p {shlex.quote(worker_tmp)}; "
        f"{shlex.join(_gpu_preflight_argv(config))}; "
        f"{runtime_python} -m ifm_miles.miles_runtime.gpu_telemetry "
        f"--output-dir {shlex.quote(str(telemetry_dir))} "
        f"--interval {shlex.quote(str(config['logging']['gpu_telemetry_interval_seconds']))} & "
        "telemetry_pid=$!; trap 'kill $telemetry_pid >/dev/null 2>&1 || true' EXIT INT TERM; "
        f"{runtime_python} -m ray.scripts.scripts start "
        f"--address={shlex.quote(ray_address)} --num-gpus={config['runtime']['gpus_per_node']} "
        f"--num-cpus={config['runtime']['cpus_per_node']} "
        f"--disable-usage-stats --temp-dir={shlex.quote(worker_tmp)} --block"
    )


class RayCluster:
    def __init__(self, config: dict[str, Any], env: dict[str, str]):
        self.config = config
        self.env = env
        self.hosts = _slurm_hosts(config["runtime"]["nodes"])
        self.head_ip = _node_ip()
        configured_port, configured_client_port, configured_dashboard_port = _ray_ports(config)
        self.port = int(os.environ.get("IFM_RAY_PORT", configured_port))
        self.client_server_port = int(
            os.environ.get("IFM_RAY_CLIENT_SERVER_PORT", configured_client_port)
        )
        self.dashboard_port = int(
            os.environ.get("IFM_RAY_DASHBOARD_PORT", configured_dashboard_port)
        )
        self.worker_processes: list[subprocess.Popen] = []
        self.worker_logs: list[Any] = []
        self.head_process: subprocess.Popen | None = None
        self.head_log: Any | None = None
        self.telemetry_process: subprocess.Popen | None = None

    @property
    def address(self) -> str:
        return f"{self.head_ip}:{self.port}"

    @property
    def api_address(self) -> str:
        return f"http://{self.head_ip}:{self.dashboard_port}"

    def _ray_command(self, *args: str) -> list[str]:
        return [self.config["runtime"]["python"], "-m", "ray.scripts.scripts", *args]

    def start(self) -> None:
        job_id = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
        head_tmp = f"/tmp/ifm_ray_{job_id}_{self.hosts[0]}"
        Path(head_tmp).mkdir(parents=True, exist_ok=True)
        head_cmd = self._ray_command(
            "start",
            "--head",
            "--node-ip-address",
            self.head_ip,
            "--port",
            str(self.port),
            "--ray-client-server-port",
            str(self.client_server_port),
            "--num-gpus",
            str(self.config["runtime"]["gpus_per_node"]),
            "--num-cpus",
            str(self.config["runtime"]["cpus_per_node"]),
            "--disable-usage-stats",
            "--dashboard-host",
            "0.0.0.0",
            "--dashboard-port",
            str(self.dashboard_port),
            "--temp-dir",
            head_tmp,
            "--block",
        )
        head_log_path = Path(self.config["logging"]["directory"]) / "ray_head.log"
        self.head_log = head_log_path.open("w", encoding="utf-8")
        self.head_process = subprocess.Popen(
            head_cmd,
            stdout=self.head_log,
            stderr=subprocess.STDOUT,
            env=self.env,
            start_new_session=True,
        )

        telemetry_dir = Path(self.config["logging"]["directory"]) / "gpu_telemetry"
        self.telemetry_process = subprocess.Popen(
            [
                self.config["runtime"]["python"],
                "-m",
                "ifm_miles.miles_runtime.gpu_telemetry",
                "--output-dir",
                str(telemetry_dir),
                "--interval",
                str(self.config["logging"]["gpu_telemetry_interval_seconds"]),
            ],
            env=self.env,
        )

        for host in self.hosts[1:]:
            worker_tmp = f"/tmp/ifm_ray_{job_id}_{host}"
            worker_script = _host_worker_script(
                self.config,
                runtime_environment(self.config),
                worker_tmp=worker_tmp,
                telemetry_dir=telemetry_dir,
                ray_address=self.address,
            )
            log_path = Path(self.config["logging"]["directory"]) / f"ray_worker_{host}.log"
            log_handle = log_path.open("w", encoding="utf-8")
            process = subprocess.Popen(
                [
                    "srun",
                    "--exclusive",
                    "--nodes=1",
                    "--ntasks=1",
                    f"--nodelist={host}",
                    f"--gres=gpu:{self.config['runtime']['gpus_per_node']}",
                    f"--cpus-per-task={self.config['runtime']['cpus_per_node']}",
                    *pyxis_args(self.config, forward_env=True),
                    "bash",
                    "-lc",
                    worker_script,
                ],
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                env=self.env,
            )
            self.worker_logs.append(log_handle)
            self.worker_processes.append(process)
        self.wait_ready()
        self.wait_job_api()

    def wait_ready(self, timeout: int | None = None) -> None:
        timeout = timeout or int(self.config["runtime"]["ray_start_timeout_seconds"])
        expected_nodes = int(self.config["runtime"]["nodes"])
        expected_gpus = int(self.config["topology"]["total_gpus"])
        expected_cpus = expected_nodes * int(self.config["runtime"]["cpus_per_node"])
        code = (
            "import json,ray,sys; "
            "ray.init(address=sys.argv[1],logging_level='ERROR'); "
            "print(json.dumps({'nodes':sum(1 for n in ray.nodes() if n.get('Alive')),"
            "'gpus':int(ray.cluster_resources().get('GPU',0)),"
            "'cpus':int(ray.cluster_resources().get('CPU',0))})); ray.shutdown()"
        )
        deadline = time.monotonic() + timeout
        last = ""
        while time.monotonic() < deadline:
            result = subprocess.run(
                [self.config["runtime"]["python"], "-c", code, self.address],
                check=False,
                capture_output=True,
                text=True,
                env=self.env,
                timeout=60,
            )
            last = result.stdout + result.stderr
            if result.returncode == 0:
                try:
                    status = json.loads(result.stdout.strip().splitlines()[-1])
                except (json.JSONDecodeError, IndexError):
                    status = {}
                if _ray_resources_ready(
                    status,
                    expected_nodes=expected_nodes,
                    expected_gpus=expected_gpus,
                    expected_cpus=expected_cpus,
                ):
                    return
            for process in self.worker_processes:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"A Ray worker launcher exited early; see logs. Last status:\n{last[-2000:]}"
                    )
            if self.head_process is not None and self.head_process.poll() is not None:
                raise RuntimeError(
                    f"The Ray head exited early; see ray_head.log. Last status:\n{last[-2000:]}"
                )
            time.sleep(5)
        raise TimeoutError(
            f"Ray cluster did not reach exactly {expected_nodes} nodes/{expected_gpus} GPUs/"
            f"{expected_cpus} CPUs:\n{last[-3000:]}"
        )

    def wait_job_api(self, timeout: int | None = None) -> None:
        timeout = timeout or int(self.config["runtime"]["ray_start_timeout_seconds"])
        deadline = time.monotonic() + timeout
        last = ""
        while time.monotonic() < deadline:
            result = subprocess.run(
                self._ray_command(
                    "job",
                    "list",
                    "--address",
                    self.api_address,
                    "--log-style",
                    "record",
                ),
                check=False,
                capture_output=True,
                text=True,
                env=self.env,
                timeout=30,
            )
            last = result.stdout + result.stderr
            if result.returncode == 0:
                return
            time.sleep(2)
        raise TimeoutError(
            f"Ray Job API did not become ready at {self.api_address}:\n{last[-3000:]}"
        )

    def stop(self) -> None:
        if self.telemetry_process is not None and self.telemetry_process.poll() is None:
            self.telemetry_process.terminate()
            try:
                self.telemetry_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.telemetry_process.kill()
        for process in self.worker_processes:
            if process.poll() is None:
                process.terminate()
        for process in self.worker_processes:
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
        if self.head_process is not None and self.head_process.poll() is None:
            try:
                os.killpg(self.head_process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.head_process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.head_process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.head_process.wait(timeout=10)
        for handle in self.worker_logs:
            handle.close()
        if self.head_log is not None:
            self.head_log.close()


class ExistingRayCluster(RayCluster):
    def __init__(
        self,
        config: dict[str, Any],
        env: dict[str, str],
        address: str,
        api_address: str,
    ):
        self.config = config
        self.env = env
        self.hosts = []
        self.head_ip = address.rsplit(":", 1)[0]
        self.port = int(address.rsplit(":", 1)[1])
        self.dashboard_port = int(api_address.rsplit(":", 1)[1])
        self.worker_processes = []
        self.worker_logs = []
        self.head_process = None
        self.head_log = None
        self.telemetry_process = None

    def start(self) -> None:
        self.wait_ready()
        self.wait_job_api()

    def stop(self) -> None:
        return None


def _wandb_environment(config: dict[str, Any], env: dict[str, str]) -> None:
    logging = config["logging"]
    if not logging["wandb"] or logging["wandb_mode"] == "offline":
        return
    key_file = Path(logging["wandb_key_file"])
    try:
        key = key_file.read_text(encoding="utf-8").strip()
    except FileNotFoundError as exc:
        raise RuntimeError(f"W&B key file is missing: {key_file}") from exc
    if not key:
        raise RuntimeError(f"W&B key file is empty: {key_file}")
    env["WANDB_API_KEY"] = key


def _start_retentions(config: dict[str, Any], env: dict[str, str]) -> list[subprocess.Popen]:
    keep = int(config["checkpoint"]["retain_resumable"])
    if keep <= 0:
        return []
    directories = [("actor", config["checkpoint"]["directory"])]
    critic_save = config["training"]["critic"]["save"]
    if config["training"]["algorithm"] == "ppo" and critic_save:
        directories.append(("critic", critic_save))
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    source_root = Path(config["runtime"].get("source_snapshot") or PROJECT_ROOT)
    processes = []
    for role, directory in directories:
        log_name = (
            "checkpoint_retention.jsonl"
            if role == "actor"
            else f"checkpoint_retention_{role}.jsonl"
        )
        argv = [
            config["runtime"]["python"],
            str(source_root / "scripts/watch_checkpoint_retention.py"),
            "--checkpoint-dir",
            str(directory),
            "--keep",
            str(keep),
            "--poll-seconds",
            str(config["checkpoint"]["retention_poll_seconds"]),
            "--log-file",
            str(Path(config["logging"]["directory"]) / log_name),
        ]
        if slurm_job_id:
            argv.extend(["--slurm-job-id", slurm_job_id])
        processes.append(subprocess.Popen(argv, env=env))
    return processes


def _submission_id(config: dict[str, Any]) -> str:
    suffix = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    name = re.sub(r"[^A-Za-z0-9_-]+", "-", str(config["run"]["name"]).strip()).strip("-")
    return f"ifm-{name[:80]}-{suffix}"


def _ray_job_argv(
    config: dict[str, Any],
    cluster: RayCluster,
    train_argv: list[str],
    submission_id: str,
) -> list[str]:
    runtime_env = {"env_vars": runtime_environment(config)}
    return [
        config["runtime"]["python"],
        "-m",
        "ray.scripts.scripts",
        "job",
        "submit",
        "--address",
        cluster.api_address,
        "--submission-id",
        submission_id,
        "--runtime-env-json",
        json.dumps(runtime_env, separators=(",", ":")),
        "--log-style",
        "record",
        "--",
        *train_argv,
    ]


def _transient_ray_job_submit_error(output: str) -> bool:
    return any(marker in output for marker in RAY_JOB_TRANSIENT_SUBMIT_ERRORS)


def _stop_ray_job(cluster: RayCluster, submission_id: str) -> None:
    subprocess.run(
        cluster._ray_command("job", "stop", "--address", cluster.api_address, submission_id),
        check=False,
        env=cluster.env,
        capture_output=True,
        timeout=30,
    )


def launch(
    config: dict[str, Any],
    *,
    validate_miles: bool = True,
    scan_prompts: bool = True,
    prepared: bool = False,
    ray_address: str | None = None,
    ray_api_address: str | None = None,
) -> int:
    if not prepared:
        prepare_submission(config, scan_prompts=scan_prompts)
    run_lock = _acquire_run_lock(config)
    try:
        return _launch_prepared(
            config,
            validate_miles=validate_miles,
            ray_address=ray_address,
            ray_api_address=ray_api_address,
        )
    finally:
        _release_run_lock(run_lock)


def launch_under_parent_lock(
    config: dict[str, Any],
    *,
    ray_address: str,
    ray_api_address: str,
    validate_miles: bool = True,
) -> int:
    """Launch from the Slurm head agent while the outer process owns the lock."""

    _assert_parent_run_lock(config)
    return _launch_prepared(
        config,
        validate_miles=validate_miles,
        ray_address=ray_address,
        ray_api_address=ray_api_address,
    )


def _launch_prepared(
    config: dict[str, Any],
    *,
    validate_miles: bool,
    ray_address: str | None,
    ray_api_address: str | None,
) -> int:
    validate_runtime(config, validate_miles=validate_miles)
    argv = build_train_argv(config)
    write_manifest(config, argv)
    env = {**os.environ, **runtime_environment(config)}
    _wandb_environment(config, env)
    if (ray_address is None) != (ray_api_address is None):
        raise RuntimeError("ray_address and ray_api_address must be provided together")
    cluster = (
        ExistingRayCluster(config, env, ray_address, ray_api_address)
        if ray_address is not None and ray_api_address is not None
        else RayCluster(config, env)
    )
    retentions: list[subprocess.Popen] = []
    train_process: subprocess.Popen | None = None
    interrupted = False
    submission_id = _submission_id(config)

    def handle_signal(_signum, _frame):
        nonlocal interrupted
        interrupted = True
        if train_process is not None and train_process.poll() is None:
            train_process.terminate()

    previous_int = signal.signal(signal.SIGINT, handle_signal)
    previous_term = signal.signal(signal.SIGTERM, handle_signal)
    try:
        cluster.start()
        retentions = _start_retentions(config, env)
        log_path = Path(config["logging"]["directory"]) / "train.log"
        print(f"Launching: {command_string(argv)}", flush=True)
        job_argv = _ray_job_argv(config, cluster, argv, submission_id)
        with log_path.open("a", encoding="utf-8") as log_handle:
            submit_deadline = time.monotonic() + min(
                120, int(config["runtime"]["ray_start_timeout_seconds"])
            )
            submit_attempt = 0
            return_code = 130
            while True:
                if interrupted:
                    break
                submit_attempt += 1
                output_tail: list[str] = []
                train_process = subprocess.Popen(
                    job_argv,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,
                    cwd=PROJECT_ROOT,
                )
                assert train_process.stdout is not None
                for line in train_process.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log_handle.write(line)
                    log_handle.flush()
                    output_tail.append(line)
                    if len(output_tail) > 200:
                        output_tail.pop(0)
                return_code = train_process.wait()
                transient = _transient_ray_job_submit_error("".join(output_tail))
                if (
                    return_code == 0
                    or interrupted
                    or not transient
                    or time.monotonic() >= submit_deadline
                ):
                    break
                retry_delay = min(5.0, max(0.0, submit_deadline - time.monotonic()))
                message = (
                    "Ray Job API has no registered submission agent yet; "
                    f"retrying fixed submission id {submission_id} "
                    f"after {retry_delay:.1f}s (attempt {submit_attempt}).\n"
                )
                sys.stdout.write(message)
                sys.stdout.flush()
                log_handle.write(message)
                log_handle.flush()
                time.sleep(retry_delay)
        if interrupted and return_code == 0:
            return_code = 130
        return return_code
    finally:
        if interrupted and train_process is not None:
            _stop_ray_job(cluster, submission_id)
        for retention in retentions:
            if retention.poll() is None:
                retention.terminate()
                try:
                    retention.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    retention.kill()
        cluster.stop()
        signal.signal(signal.SIGINT, previous_int)
        signal.signal(signal.SIGTERM, previous_term)


def launch_slurm_container_cluster(config: dict[str, Any], *, prepared: bool = False) -> int:
    if config["runtime"]["execution"] != "container":
        raise RuntimeError(
            "The Slurm container cluster launcher requires runtime.execution=container"
        )
    if not prepared:
        prepare_submission(config)
    run_lock = _acquire_run_lock(config)
    try:
        return _launch_slurm_container_cluster_prepared(config)
    finally:
        _release_run_lock(run_lock)


def _launch_slurm_container_cluster_prepared(config: dict[str, Any]) -> int:
    runtime = config["runtime"]
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        raise RuntimeError("The Slurm container cluster launcher requires a Slurm allocation")
    held_allocation_job_id = os.environ.get("IFM_HELD_ALLOCATION_JOB_ID")
    if held_allocation_job_id and held_allocation_job_id != job_id:
        raise RuntimeError(
            "Held-allocation job ID does not match SLURM_JOB_ID: "
            f"{held_allocation_job_id} != {job_id}"
        )
    hosts = _slurm_hosts(int(runtime["nodes"]))
    rendezvous = Path(config["logging"]["directory"]) / "cluster" / job_id
    if rendezvous.exists():
        shutil.rmtree(rendezvous)
    rendezvous.mkdir(parents=True)

    env = {**os.environ, **runtime_environment(config)}
    _wandb_environment(config, env)
    ray_port, client_server_port, dashboard_port = _ray_ports(config)
    env["IFM_RAY_PORT"] = str(ray_port)
    if client_server_port is not None:
        env["IFM_RAY_CLIENT_SERVER_PORT"] = str(client_server_port)
    else:
        env.pop("IFM_RAY_CLIENT_SERVER_PORT", None)
    env["IFM_RAY_DASHBOARD_PORT"] = str(dashboard_port)

    command = ["srun"]
    if held_allocation_job_id:
        command.append(f"--jobid={held_allocation_job_id}")
    command.extend(
        [
            "--nodes",
            str(runtime["nodes"]),
            "--ntasks",
            str(runtime["nodes"]),
            "--ntasks-per-node",
            "1",
            "--cpus-per-task",
            str(runtime["cpus_per_node"]),
            "--gres",
            f"gpu:{runtime['gpus_per_node']}",
            "--exclusive",
            "--kill-on-bad-exit=1",
            "--wait=60",
            "--unbuffered",
            "--label",
            *pyxis_args(config, forward_env=True),
            *[str(value) for value in runtime.get("srun_extra", [])],
            runtime["python"],
            "-m",
            "ifm_miles.miles_runtime.slurm_node",
            config["resolved_config_path"],
            str(rendezvous),
        ]
    )
    launch_record = {
        "job_id": job_id,
        "hosts": hosts,
        "ray_address": f"{hosts[0]}:{ray_port}",
        "ray_client_server_port": client_server_port,
        "ray_dashboard_port": dashboard_port,
        "command": command,
    }
    (rendezvous / "launch.json").write_text(
        json.dumps(launch_record, indent=2) + "\n", encoding="utf-8"
    )
    return subprocess.run(command, env=env, check=False).returncode


def submit(config: dict[str, Any]) -> str:
    prepare_submission(config)
    write_manifest(
        config,
        build_train_argv(config),
        filename="submission_manifest.json",
        phase="submission",
    )
    runtime = config["runtime"]
    output = Path(config["logging"]["directory"]) / "slurm-%j.out"
    source_root = Path(runtime.get("source_snapshot") or PROJECT_ROOT)
    entry = source_root / "scripts/miles_runtime/slurm_entry.sh"
    resolved_config_sha256 = sha256_file(Path(config["resolved_config_path"]))
    command = [
        "sbatch",
        "--parsable",
        "--job-name",
        str(config["run"]["name"])[:120],
        "--nodes",
        str(runtime["nodes"]),
        "--ntasks-per-node",
        "1",
        "--cpus-per-task",
        str(runtime["cpus_per_node"]),
        "--gres",
        f"gpu:{runtime['gpus_per_node']}",
        "--time",
        str(runtime["time_limit"]),
        "--output",
        str(output),
    ]
    if runtime["exclusive"]:
        command.append("--exclusive")
    command.append("--requeue" if runtime["requeue"] else "--no-requeue")
    if runtime.get("memory"):
        command.extend(["--mem", str(runtime["memory"])])
    for option in ("partition", "qos", "account"):
        if runtime.get(option):
            command.extend([f"--{option}", str(runtime[option])])
    if runtime["execution"] != "container":
        command.extend(pyxis_args(config))
    command.extend(str(value) for value in runtime.get("sbatch_extra", []))
    command.extend(
        [
            str(entry),
            config["resolved_config_path"],
            resolved_config_sha256,
            str(source_root),
            str(PROJECT_ROOT),
            runtime["python"],
            runtime["host_python"],
            runtime["execution"],
        ]
    )
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return result.stdout.strip()
