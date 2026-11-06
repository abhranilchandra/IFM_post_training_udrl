from __future__ import annotations

from typing import Any


FORWARDED_ENV = (
    "PYTHONPATH",
    "PYTHONUNBUFFERED",
    "PYTHONNOUSERSITE",
    "PYTHONSAFEPATH",
    "PYTHONDONTWRITEBYTECODE",
    "MILES_EXPERIMENTAL_ROLLOUT_REFACTOR",
    "IFM_MATH_VERIFY_WORKERS",
    "IFM_MATH_VERIFY_TASKS_PER_CHILD",
    "IFM_MATH_VERIFY_OVERALL_TIMEOUT_SECONDS",
    "TOKENIZERS_PARALLELISM",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "CUDA_DEVICE_MAX_CONNECTIONS",
    "NCCL_NVLS_ENABLE",
    "NCCL_CUMEM_ENABLE",
    "RAY_DEDUP_LOGS",
    "IFM_RAY_PORT",
    "IFM_RAY_CLIENT_SERVER_PORT",
    "IFM_RAY_DASHBOARD_PORT",
    "SLURM_JOB_ID",
    "SLURM_RESTART_COUNT",
    "SLURM_PROCID",
    "SLURM_NTASKS",
    "SLURM_JOB_NODELIST",
    "IFM_HELD_NODELIST",
    "WANDB_API_KEY",
    "WANDB_MODE",
    "WANDB_DIR",
    "WANDB_DATA_DIR",
    "WANDB_CACHE_DIR",
)


def container_enabled(config: dict[str, Any]) -> bool:
    return config["runtime"]["execution"] == "container"


def pyxis_args(config: dict[str, Any], *, forward_env: bool = False) -> list[str]:
    if not container_enabled(config):
        return []

    runtime = config["runtime"]
    args = [f"--container-image={runtime['container_image']}"]
    mounts = [str(value) for value in runtime["container_mounts"]]
    if mounts:
        args.append(f"--container-mounts={','.join(mounts)}")
    if runtime["container_workdir"]:
        args.append(f"--container-workdir={runtime['container_workdir']}")
    args.append("--container-readonly" if runtime["container_readonly"] else "--container-writable")
    args.append(
        "--container-mount-home" if runtime["container_mount_home"] else "--no-container-mount-home"
    )
    args.append(
        "--container-entrypoint" if runtime["container_entrypoint"] else "--no-container-entrypoint"
    )
    if forward_env:
        names = sorted({*FORWARDED_ENV, *(str(value) for value in runtime["container_env"])})
        args.append(f"--container-env={','.join(names)}")
    return args
