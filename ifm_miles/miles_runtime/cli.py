from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from ifm_miles.miles_runtime.command import build_train_argv, command_string, write_manifest
from ifm_miles.miles_runtime.config import ConfigError, load_config
from ifm_miles.miles_runtime.launcher import launch, launch_slurm_container_cluster, submit
from ifm_miles.miles_runtime.preflight import (
    prepare_submission,
    validate_cuda_runtime,
    validate_runtime,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validated launcher for pinned Miles IFM experiments"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in (
        "validate",
        "render",
        "prepare",
        "launch",
        "submit",
        "launch-slurm-container",
        "validate-gpu",
    ):
        sub = subparsers.add_parser(name)
        sub.add_argument("config", type=Path)
        sub.add_argument("--set", action="append", default=[], dest="overrides")
        if name in {"validate", "render", "prepare", "launch"}:
            sub.add_argument("--skip-miles-validation", action="store_true")
            sub.add_argument("--skip-prompt-scan", action="store_true")
        if name in {"launch", "launch-slurm-container"}:
            sub.add_argument("--prepared", action="store_true", help=argparse.SUPPRESS)
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        config = load_config(args.config, args.overrides)
        if args.command == "validate":
            prepare_submission(config, scan_prompts=not args.skip_prompt_scan)
            runtime_validation = "deferred_to_container"
            if config["runtime"]["execution"] == "host":
                validate_runtime(config, validate_miles=not args.skip_miles_validation)
                runtime_validation = "complete"
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "run": config["run"]["name"],
                        "topology": config["topology"],
                        "runtime_validation": runtime_validation,
                    },
                    indent=2,
                )
            )
            return 0
        if args.command == "render":
            prepare_submission(config, scan_prompts=not args.skip_prompt_scan)
            argv = build_train_argv(config)
            write_manifest(config, argv, filename="render_manifest.json", phase="render")
            print(command_string(argv))
            return 0
        if args.command == "prepare":
            prepare_submission(config, scan_prompts=not args.skip_prompt_scan)
            if config["runtime"]["execution"] == "host":
                validate_runtime(config, validate_miles=not args.skip_miles_validation)
            print(config["resolved_config_path"])
            return 0
        if args.command == "launch":
            return launch(
                config,
                validate_miles=not args.skip_miles_validation,
                scan_prompts=not args.skip_prompt_scan,
                prepared=args.prepared,
            )
        if args.command == "submit":
            print(submit(config))
            return 0
        if args.command == "launch-slurm-container":
            return launch_slurm_container_cluster(config, prepared=args.prepared)
        if args.command == "validate-gpu":
            print(json.dumps(validate_cuda_runtime(config), indent=2, sort_keys=True))
            return 0
        raise AssertionError(args.command)
    except (ConfigError, FileNotFoundError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
