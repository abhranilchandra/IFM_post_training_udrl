from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
from typing import Any

from ifm_miles.miles_runtime.artifact_identity import (
    freeze_model_artifact_identities,
    validate_model_artifact_identities,
)
from ifm_miles.miles_runtime.command import build_train_argv, runtime_environment
from ifm_miles.miles_runtime.config import ConfigError
from ifm_miles.miles_runtime.prompts import actor_prompt, prompt_token_ids, udrl_prompt
from ifm_miles.miles_runtime.resource_plan import build_resource_plan, write_resource_plan
from ifm_miles.miles_runtime.runtime_identity import (
    freeze_runtime_identities,
    validate_runtime_identities,
)
from ifm_miles.miles_runtime.source_snapshot import (
    create_source_snapshot,
    freeze_resolved_config,
    sha256_file,
    validate_resolved_config_snapshot,
    validate_source_snapshot,
)


MINIMUM_RUNTIME_PACKAGES = {
    "math-verify": "0.9.0",
    "latex2sympy2-extended": "1.11.0",
    "antlr4-python3-runtime": "4.9.3",
    "ray": "2.55.1",
    "sglang-kernel": "0.4.5",
    "sglang-router": "0.2.3",
}


def _function_string_literals(path: Path, function_name: str) -> set[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (FileNotFoundError, OSError, SyntaxError) as exc:
        raise ConfigError(f"Cannot inspect Miles integration file {path}: {exc}") from exc
    function = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == function_name
        ),
        None,
    )
    if function is None:
        raise ConfigError(f"Miles integration function {function_name} is missing from {path}")
    return {
        node.value
        for node in ast.walk(function)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }


def _function_attribute_names(path: Path, function_name: str) -> set[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (FileNotFoundError, OSError, SyntaxError) as exc:
        raise ConfigError(f"Cannot inspect Miles integration file {path}: {exc}") from exc
    function = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == function_name
        ),
        None,
    )
    if function is None:
        raise ConfigError(f"Miles integration function {function_name} is missing from {path}")
    return {node.attr for node in ast.walk(function) if isinstance(node, ast.Attribute)}


def validate_udrl_miles_integration(config: dict[str, Any]) -> dict[str, Any]:
    if config["objective"]["kind"] == "grpo":
        return {"skipped": True}

    miles_root = Path(config["runtime"]["miles_root"])
    contracts = (
        (
            miles_root / "miles/backends/training_utils/data.py",
            "get_rollout_data",
            "advantage_loss_masks",
        ),
        (
            miles_root / "miles/backends/megatron_utils/model.py",
            "train_one_step",
            "metadata",
        ),
    )
    missing = []
    for path, function_name, literal in contracts:
        if literal not in _function_string_literals(path, function_name):
            missing.append(f"{path}:{function_name} must forward {literal!r}")
    if (
        config["objective"]["kind"] in {"udrl_wrong", "udrl_correct_wrong", "udrl_correct"}
        and config["objective"]["kl"]["enabled"]
    ):
        actor_path = miles_root / "miles/backends/megatron_utils/actor.py"
        if "use_kl_loss" not in _function_attribute_names(actor_path, "train_actor"):
            missing.append(
                f"{actor_path}:train_actor must run the reference forward for "
                "KL-anchored custom losses with advantages disabled"
            )
    if missing:
        raise ConfigError(
            "The selected Miles checkout cannot carry UDRL fields into the actor loss: "
            + "; ".join(missing)
        )
    return {
        "miles_root": str(miles_root),
        "contracts": len(contracts)
        + int(
            config["objective"]["kind"] in {"udrl_wrong", "udrl_correct_wrong", "udrl_correct"}
            and config["objective"]["kl"]["enabled"]
        ),
    }


def validate_container_identity(config: dict[str, Any]) -> dict[str, Any]:
    runtime = config["runtime"]
    if runtime["execution"] != "container":
        return {"skipped": True}
    image = Path(runtime["container_image"])
    expected = str(runtime.get("container_image_sha256") or "").strip().lower()
    if len(expected) != 64 or any(character not in "0123456789abcdef" for character in expected):
        raise ConfigError("runtime.container_image_sha256 must be a 64-character SHA-256 digest")
    sidecar = Path(str(image) + ".sha256")
    try:
        recorded = sidecar.read_text(encoding="utf-8").split()[0].lower()
    except (FileNotFoundError, IndexError) as exc:
        raise ConfigError(
            f"Container checksum sidecar is missing or empty: {sidecar}; "
            f"create it with: sha256sum {image} > {sidecar}"
        ) from exc
    if recorded != expected:
        raise ConfigError(f"Container checksum sidecar reports {recorded}, expected {expected}")
    if sidecar.stat().st_mtime_ns < image.stat().st_mtime_ns:
        raise ConfigError(
            f"Container image {image} is newer than checksum sidecar {sidecar}; recompute the checksum"
        )
    return {
        "image": str(image),
        "sha256": recorded,
        "sidecar": str(sidecar),
        "full_hash_reused": True,
    }


def create_run_directories(config: dict[str, Any]) -> None:
    paths = [
        config["run"]["root"],
        Path(config["run"]["root"]) / "data",
        config["logging"]["directory"],
        config["logging"]["wandb_directory"],
        Path(config["logging"]["wandb_directory"]) / "data",
        Path(config["logging"]["wandb_directory"]) / "cache",
        config["logging"]["dump_directory"],
        config["logging"]["rollout_jsonl_directory"],
        config["checkpoint"]["directory"],
    ]
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def validate_runtime_dependencies(config: dict[str, Any]) -> dict[str, Any]:
    code = """
import json
import sys
from importlib.util import find_spec
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path
from packaging.version import Version

required = json.loads(sys.argv[1])
required_module_roots = json.loads(sys.argv[2])
installed = {}
errors = []
for package, minimum in required.items():
    try:
        found = version(package)
    except PackageNotFoundError:
        errors.append(f"{package}>={minimum} is not installed")
        continue
    installed[package] = found
    if Version(found) < Version(minimum):
        errors.append(f"{package}>={minimum} is required, found {found}")
kernel_version = installed.get("sglang-kernel", "")
if kernel_version and "+cu129" not in kernel_version:
    errors.append(
        "sglang-kernel must be the CUDA 12.9 wheel for H200, "
        f"found {kernel_version}; install from https://docs.sglang.ai/whl/cu129/"
    )
if kernel_version:
    kernel_root = Path(distribution("sglang-kernel").locate_file("sgl_kernel"))
    if not list(kernel_root.glob("sm90/common_ops*.so")):
        errors.append(f"sglang-kernel has no sm90 common_ops binary under {kernel_root}")
module_origins = {}
for module, expected_root in required_module_roots.items():
    spec = find_spec(module)
    origin = spec.origin if spec is not None else None
    module_origins[module] = origin
    if origin is None:
        errors.append(f"{module} has no importable module origin")
        continue
    try:
        Path(origin).resolve().relative_to(Path(expected_root).resolve())
    except ValueError:
        errors.append(
            f"{module} resolved outside its pinned checkout: {origin} "
            f"(expected under {expected_root})"
        )
try:
    from math_verify import parse, verify
    gold = parse(r"\\boxed{\\frac{1}{2}}")
    generated = parse(r"\\boxed{0.5}")
    if not gold or not generated or not verify(gold, generated):
        errors.append("math_verify functional equivalence check failed")
except Exception as exc:
    errors.append(f"math_verify functional import/check failed: {exc}")
print(json.dumps({"installed": installed, "module_origins": module_origins, "errors": errors}, sort_keys=True))
raise SystemExit(1 if errors else 0)
"""
    runtime = config["runtime"]
    required_module_roots = {
        "miles": runtime["miles_root"],
        "sglang": str(Path(runtime["sglang_root"]) / "python"),
        "megatron.core": runtime["megatron_root"],
    }
    result = subprocess.run(
        [
            runtime["python"],
            "-c",
            code,
            json.dumps(MINIMUM_RUNTIME_PACKAGES),
            json.dumps(required_module_roots),
        ],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, **runtime_environment(config)},
        timeout=60,
    )
    log_path = Path(config["logging"]["directory"]) / "runtime_dependency_validation.log"
    log_path.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        detail = (result.stdout + result.stderr).strip()
        raise ConfigError(f"Pinned runtime dependency check failed (see {log_path}): {detail}")
    report = json.loads(result.stdout.strip().splitlines()[-1])
    return {**report["installed"], "module_origins": report["module_origins"]}


def required_free_gpu_memory_gib(config: dict[str, Any]) -> float:
    plan = build_resource_plan(config)
    memory = plan["memory"]
    if config["runtime"]["train_only_replay"]:
        return max(
            float(config["runtime"]["minimum_free_gpu_memory_gib"]),
            float(memory["estimated_actor_peak_gib"]),
        )
    rollout_reservation = float(config["runtime"]["gpu_memory_gib"]) * float(
        config["rollout"]["mem_fraction_static"]
    )
    return max(
        float(config["runtime"]["minimum_free_gpu_memory_gib"]),
        float(memory["estimated_actor_peak_gib"]),
        float(memory["estimated_rollout_peak_gib"]),
        rollout_reservation,
    )


def validate_cuda_runtime(config: dict[str, Any]) -> dict[str, Any]:
    if not config["runtime"]["require_cuda"]:
        return {"skipped": True}
    code = """
import json
import sys
import torch

settings = json.loads(sys.argv[1])
errors = []
devices = []
count = torch.cuda.device_count()
if not torch.cuda.is_available():
    errors.append("torch.cuda.is_available() is false")
if count != settings["expected_devices"]:
    errors.append(f"expected {settings['expected_devices']} visible GPUs, found {count}")
for index in range(count):
    props = torch.cuda.get_device_properties(index)
    with torch.cuda.device(index):
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        value = torch.ones((128, 128), device=f"cuda:{index}", dtype=torch.bfloat16)
        output = value @ value
        torch.cuda.synchronize(index)
        finite = bool(torch.isfinite(output).all().item())
    capability = props.major + props.minor / 10
    total_gib = total_bytes / 1024**3
    free_gib = free_bytes / 1024**3
    if capability < settings["minimum_capability"]:
        errors.append(f"GPU {index} compute capability {capability} is below {settings['minimum_capability']}")
    if total_gib < settings["minimum_memory_gib"]:
        errors.append(f"GPU {index} total memory {total_gib:.1f} GiB is below {settings['minimum_memory_gib']}")
    if free_gib < settings["minimum_free_memory_gib"]:
        errors.append(f"GPU {index} free memory {free_gib:.1f} GiB is below {settings['minimum_free_memory_gib']}")
    if not finite:
        errors.append(f"GPU {index} BF16 matmul produced non-finite values")
    devices.append({
        "index": index,
        "name": props.name,
        "compute_capability": capability,
        "total_memory_gib": total_gib,
        "free_memory_gib": free_gib,
        "bf16_matmul_finite": finite,
    })
try:
    import sgl_kernel
    sgl_kernel_available = True
except Exception as exc:
    sgl_kernel_available = False
    errors.append(f"sgl_kernel import failed: {exc}")
print(json.dumps({"devices": devices, "sgl_kernel": sgl_kernel_available, "errors": errors}, sort_keys=True))
raise SystemExit(1 if errors else 0)
"""
    runtime = config["runtime"]
    settings = {
        "expected_devices": int(runtime["gpus_per_node"]),
        "minimum_capability": float(runtime["minimum_compute_capability"]),
        "minimum_memory_gib": float(runtime["minimum_gpu_memory_gib"]),
        "minimum_free_memory_gib": required_free_gpu_memory_gib(config),
    }
    result = subprocess.run(
        [runtime["python"], "-c", code, json.dumps(settings)],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, **runtime_environment(config)},
        timeout=120,
    )
    hostname = socket.gethostname().split(".")[0]
    log_path = Path(config["logging"]["directory"]) / f"runtime_gpu_validation_{hostname}.log"
    log_path.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        detail = (result.stdout + result.stderr).strip()
        raise ConfigError(f"GPU runtime validation failed (see {log_path}): {detail}")
    return json.loads(result.stdout.strip().splitlines()[-1])


def prepare_prompt_data(config: dict[str, Any]) -> dict[str, Any]:
    python = (
        config["runtime"]["host_python"]
        if config["runtime"]["execution"] == "container"
        else config["runtime"]["python"]
    )
    snapshot_directory = Path(config["run"]["root"]) / "data" / "prompt_snapshots"
    snapshot_directory.mkdir(parents=True, exist_ok=True)
    staging = snapshot_directory / f".prompts.tmp-{os.getpid()}.jsonl"
    staging.unlink(missing_ok=True)
    argv = [
        python,
        "-m",
        "ifm_miles.prepare_online_prompts",
        "--input-jsonl",
        config["data"]["train_jsonl"],
        "--output-jsonl",
        str(staging),
        "--sample-mode",
        config["data"]["sample_mode"],
        "--seed",
        str(config["data"]["seed"]),
        "--input-key",
        config["data"]["input_key"],
        "--metadata-key",
        config["data"]["metadata_key"],
    ]
    if config["data"]["limit"] is not None:
        argv.extend(["--limit", str(config["data"]["limit"])])
    try:
        subprocess.run(argv, check=True, env={**os.environ, **runtime_environment(config)})
        digest = sha256_file(staging)
        destination = snapshot_directory / f"{digest}.jsonl"
        if destination.exists():
            if destination.read_bytes() != staging.read_bytes():
                raise RuntimeError(f"Prompt snapshot digest collision: {destination}")
            staging.unlink()
        else:
            staging.replace(destination)
    finally:
        staging.unlink(missing_ok=True)
    config["data"]["prompt_jsonl"] = str(destination)
    actual_rows = sum(
        1 for line in destination.read_text(encoding="utf-8").splitlines() if line.strip()
    )
    if actual_rows != int(config["data"]["rows"]):
        raise RuntimeError(
            f"Prepared prompt row count {actual_rows} does not match selected data.rows={config['data']['rows']}"
        )
    return {"path": str(destination), "sha256": digest, "rows": actual_rows}


def validate_prompt_data_snapshot(config: dict[str, Any]) -> dict[str, Any]:
    path = Path(config["data"]["prompt_jsonl"])
    expected = path.stem.lower()
    if (
        path.parent.name != "prompt_snapshots"
        or len(expected) != 64
        or any(character not in "0123456789abcdef" for character in expected)
    ):
        raise RuntimeError(f"Prompt data is not a content-addressed snapshot: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(f"Prompt snapshot changed: {path} has {actual}, expected {expected}")
    rows = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    if rows != int(config["data"]["rows"]):
        raise RuntimeError(
            f"Prompt snapshot row count {rows} does not match frozen data.rows={config['data']['rows']}"
        )
    return {"path": str(path), "sha256": actual, "rows": rows}


def _percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[min(round((len(ordered) - 1) * fraction), len(ordered) - 1)]


def scan_prompt_lengths(config: dict[str, Any]) -> dict[str, Any]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["hf_checkpoint"], trust_remote_code=True
    )
    actor_lengths: list[int] = []
    aux_lengths: list[int] = []
    max_prompt = int(config["training"]["max_seq_length"]) - int(
        config["rollout"]["max_response_length"]
    )
    too_long = 0
    with Path(config["data"]["prompt_jsonl"]).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            problem = str(row[config["data"]["input_key"]])
            prompt = actor_prompt(problem, config["model"]["prompt_mode"])
            actor_ids = prompt_token_ids(prompt, tokenizer)
            actor_lengths.append(len(actor_ids))
            if len(actor_ids) > max_prompt:
                too_long += 1

            if config["objective"]["kind"] != "grpo":
                udrl = config["objective"]["udrl"]
                outcome_tags = []
                if udrl["examples"] in {"wrong_only", "correct_and_wrong"}:
                    outcome_tags.append(udrl["wrong_tag"])
                if udrl["examples"] in {"correct_only", "correct_and_wrong"}:
                    outcome_tags.append(udrl["correct_tag"])
                for outcome_tag in dict.fromkeys(outcome_tags):
                    aux_prompt = udrl_prompt(
                        prompt,
                        outcome_tag,
                        model_prompt_mode=config["model"]["prompt_mode"],
                        tokenizer=tokenizer,
                        prompt_layout=udrl["prompt_layout"],
                    )
                    aux_ids = prompt_token_ids(aux_prompt, tokenizer)
                    aux_lengths.append(len(aux_ids))

    report = {
        "rows": len(actor_lengths),
        "actor_prompt_tokens": {
            "mean": statistics.fmean(actor_lengths),
            "p50": _percentile(actor_lengths, 0.50),
            "p95": _percentile(actor_lengths, 0.95),
            "p99": _percentile(actor_lengths, 0.99),
            "max": max(actor_lengths),
        },
        "rollout_max_prompt_len": max_prompt,
        "actor_prompts_over_limit": too_long,
    }
    if aux_lengths:
        report["udrl_prompt_tokens"] = {
            "mean": statistics.fmean(aux_lengths),
            "p50": _percentile(aux_lengths, 0.50),
            "p95": _percentile(aux_lengths, 0.95),
            "p99": _percentile(aux_lengths, 0.99),
            "max": max(aux_lengths),
        }
        available = int(config["training"]["max_seq_length"]) - max(aux_lengths)
        report["minimum_udrl_target_capacity_at_longest_prompt"] = available
        if available < int(config["objective"]["udrl"]["min_target_tokens"]):
            raise ConfigError(
                "The longest UDRL prompt leaves fewer than objective.udrl.min_target_tokens target positions"
            )
    if too_long:
        raise ConfigError(
            f"{too_long} actor prompts exceed rollout max prompt length {max_prompt}; increase max_seq_length "
            "or reduce max_response_length instead of silently filtering training data"
        )
    output = Path(config["run"]["root"]) / "prompt_length_report.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def validate_miles_arguments(config: dict[str, Any]) -> str:
    argv = build_train_argv(config)
    train_args = argv[2:]
    code = (
        "import json,sys; "
        "sys.argv=['train.py']+json.loads(sys.argv[1]); "
        "from miles.utils.arguments import parse_args; "
        "a=parse_args(); "
        "from miles.backends.megatron_utils.actor import MegatronTrainRayActor; "
        "from miles.utils.misc import load_function; "
        "custom_attrs=['custom_generate_function_path','custom_rollout_log_function_path',"
        "'custom_convert_samples_to_train_data_path','custom_loss_function_path',"
        "'custom_megatron_before_train_step_hook_path']; "
        "loaded_custom=[getattr(a,n) for n in custom_attrs if getattr(a,n,None) and load_function(getattr(a,n))]; "
        "exec('import mooncake.engine') if a.update_weight_transfer_mode=='p2p' else None; "
        "print(json.dumps({'mode':'fully_async' if a.fully_async else 'standard',"
        "'actor_world_size':a.actor_num_nodes*a.actor_num_gpus_per_node,"
        "'rollout_gpus':a.rollout_num_gpus,'num_rollout':a.num_rollout,"
        "'loss_type':a.loss_type,'rollout_function_path':a.rollout_function_path,"
        "'loaded_custom_functions':loaded_custom},sort_keys=True))"
    )
    result = subprocess.run(
        [config["runtime"]["python"], "-c", code, json.dumps(train_args)],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, **runtime_environment(config)},
        timeout=180,
    )
    log_path = Path(config["logging"]["directory"]) / "miles_argument_validation.log"
    log_path.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        tail = (result.stdout + result.stderr)[-4000:]
        raise ConfigError(f"Miles rejected the generated arguments (see {log_path}):\n{tail}")
    return result.stdout.strip().splitlines()[-1]


def validate_miles_argument_matrix(
    configs: dict[str, dict[str, Any]], log_path: str | Path
) -> dict[str, Any]:
    """Parse multiple commands after importing the pinned Miles stack once."""

    if not configs:
        raise ConfigError("Miles argument matrix cannot be empty")
    first = next(iter(configs.values()))
    python = first["runtime"]["python"]
    environment = runtime_environment(first)
    per_run_environment = {
        "TRITON_CACHE_DIR",
        "WANDB_DIR",
        "WANDB_DATA_DIR",
        "WANDB_CACHE_DIR",
    }
    for name, config in configs.items():
        if config["runtime"]["python"] != python:
            raise ConfigError(f"Matrix case {name} uses a different runtime.python")
        candidate_environment = runtime_environment(config)
        if any(
            candidate_environment.get(key) != value
            for key, value in environment.items()
            if key not in per_run_environment
        ):
            raise ConfigError(
                f"Matrix case {name} uses a different non-run-local runtime environment"
            )

    cases = {name: build_train_argv(config)[2:] for name, config in configs.items()}
    code = """
import json
import sys
import traceback

cases = json.loads(sys.argv[1])
from miles.utils.arguments import parse_args
from miles.backends.megatron_utils.actor import MegatronTrainRayActor
from miles.utils.misc import load_function

reports = {}
failed = False
for name, train_args in cases.items():
    try:
        sys.argv = ["train.py", *train_args]
        args = parse_args()
        custom_attrs = [
            "custom_generate_function_path",
            "custom_rollout_log_function_path",
            "custom_convert_samples_to_train_data_path",
            "custom_loss_function_path",
            "custom_megatron_before_train_step_hook_path",
        ]
        loaded_custom = [
            getattr(args, attr)
            for attr in custom_attrs
            if getattr(args, attr, None) and load_function(getattr(args, attr))
        ]
        if args.update_weight_transfer_mode == "p2p":
            import mooncake.engine  # noqa: F401
        reports[name] = {
            "mode": "fully_async" if args.fully_async else "standard",
            "actor_world_size": args.actor_num_nodes * args.actor_num_gpus_per_node,
            "rollout_gpus": args.rollout_num_gpus,
            "num_rollout": args.num_rollout,
            "loss_type": args.loss_type,
            "rollout_function_path": args.rollout_function_path,
            "rollout_dtype": args.sglang_dtype,
            "behavior_policy_correction": (
                "tis"
                if args.use_tis
                else "rollout_logprobs"
                if args.use_rollout_logprobs
                else "old_actor"
                if args.keep_old_actor
                else "none"
            ),
            "loaded_custom_functions": loaded_custom,
        }
    except BaseException:
        failed = True
        reports[name] = {"error": traceback.format_exc()}

print("IFM_MILES_MATRIX=" + json.dumps(reports, sort_keys=True))
if failed:
    raise SystemExit(2)
"""
    result = subprocess.run(
        [python, "-c", code, json.dumps(cases)],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, **environment},
        timeout=300,
    )
    destination = Path(log_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(result.stdout + result.stderr, encoding="utf-8")
    marker = "IFM_MILES_MATRIX="
    report_line = next(
        (line for line in reversed(result.stdout.splitlines()) if line.startswith(marker)),
        None,
    )
    if result.returncode or report_line is None:
        detail = report_line[len(marker) :] if report_line else "no matrix report"
        tail = (result.stdout + result.stderr)[-4000:]
        raise ConfigError(
            f"Miles rejected one or more generated matrix commands (see {destination}): "
            f"{detail}\n{tail}"
        )
    return json.loads(report_line[len(marker) :])


def prepare_submission(config: dict[str, Any], *, scan_prompts: bool = True) -> None:
    validate_container_identity(config)
    validate_udrl_miles_integration(config)
    create_run_directories(config)
    create_source_snapshot(config)
    freeze_runtime_identities(config)
    freeze_model_artifact_identities(config)
    prepare_prompt_data(config)
    write_resource_plan(config)
    if scan_prompts:
        scan_prompt_lengths(config)
    freeze_resolved_config(config)
    build_train_argv(config)


def validate_runtime(config: dict[str, Any], *, validate_miles: bool = True) -> None:
    # Repeat the static guard inside the allocation. A queued job may start
    # after its launcher code or inherited defaults have changed.
    validate_resolved_config_snapshot(config)
    if config["runtime"].get("source_snapshot"):
        validate_source_snapshot(config)
    validate_prompt_data_snapshot(config)
    validate_container_identity(config)
    validate_udrl_miles_integration(config)
    validate_runtime_identities(config)
    validate_model_artifact_identities(config)
    build_resource_plan(config)
    validate_runtime_dependencies(config)
    if os.environ.get("IFM_GPU_PREFLIGHT_DONE") != "1":
        validate_cuda_runtime(config)
    if validate_miles:
        validate_miles_arguments(config)


def prepare_run(
    config: dict[str, Any], *, validate_miles: bool = True, scan_prompts: bool = True
) -> None:
    prepare_submission(config, scan_prompts=scan_prompts)
    validate_runtime(config, validate_miles=validate_miles)
