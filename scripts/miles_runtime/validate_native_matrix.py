#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ifm_miles.miles_runtime.config import dump_config, load_config
from ifm_miles.miles_runtime.preflight import (
    create_run_directories,
    validate_miles_argument_matrix,
)


CASES = {
    "grpo_sync_kl": [],
    "grpo_sync_no_kl": ["objective.kl.enabled=false"],
    "gspo_sync": ["training.algorithm=gspo"],
    "reinforce_plus_plus_sync": ["training.algorithm=reinforce_plus_plus"],
    "reinforce_plus_plus_baseline_sync": [
        "training.algorithm=reinforce_plus_plus_baseline"
    ],
    "ppo_sync": ["training.algorithm=ppo"],
    "grpo_async_pipeline": ["runtime.mode=async_pipeline"],
    "grpo_fully_async": ["runtime.mode=fully_async"],
    "grpo_instruct_prompt": ["model.prompt_mode=instruct"],
    "grpo_udrl_sync": ["objective.kind=grpo_udrl"],
    "grpo_udrl_fully_async": [
        "objective.kind=grpo_udrl",
        "runtime.mode=fully_async",
    ],
    "udrl_wrong_sync": ["objective.kind=udrl_wrong"],
    "udrl_correct_wrong_sync": [
        "objective.kind=udrl_correct_wrong",
        "objective.udrl.examples=correct_and_wrong",
    ],
    "udrl_correct_sync": [
        "objective.kind=udrl_correct",
        "objective.udrl.examples=correct_only",
    ],
}

BASE_OVERRIDES = ("objective.kind=grpo",)
DERIVED_CASE_OVERRIDES = (
    "resolved_config_path=null",
    "checkpoint.directory=null",
    "training.critic.save=null",
    "runtime.model_artifact_identities=null",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse a representative Miles runtime algorithm/mode matrix."
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("/tmp/ifm_miles_native_matrix"))
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        dest="overrides",
        help="Apply a config key=value override to every matrix case.",
    )
    return parser.parse_args()


def build_case_configs(
    config_path: Path,
    output_root: Path,
    overrides: list[str] | tuple[str, ...] = (),
) -> dict[str, dict]:
    parent_config = config_path.resolve()
    output_root = output_root.resolve()
    configs = {}
    for name, case_overrides in CASES.items():
        run_root = (output_root / name).resolve()
        combined_overrides = [
            f"run.root={run_root}",
            f"run.name=native_matrix_{name}",
            "logging.wandb_mode=offline",
            *overrides,
            *DERIVED_CASE_OVERRIDES,
            *BASE_OVERRIDES,
            *case_overrides,
        ]
        config = load_config(parent_config, combined_overrides)
        destination = Path(config["resolved_config_path"]).resolve()
        if destination == parent_config or not destination.is_relative_to(run_root):
            raise RuntimeError(
                f"Matrix case {name} resolved outside its case root: {destination}"
            )
        checkpoint = Path(config["checkpoint"]["directory"]).resolve()
        if not checkpoint.is_relative_to(run_root):
            raise RuntimeError(
                f"Matrix case {name} checkpoint resolved outside its case root: "
                f"{checkpoint}"
            )
        create_run_directories(config)
        dump_config(config, destination)
        configs[name] = config
    return configs


def main() -> int:
    args = parse_args()
    configs = build_case_configs(args.config, args.output_root, args.overrides)
    reports = validate_miles_argument_matrix(
        configs, args.output_root / "miles_argument_matrix_validation.log"
    )
    print(json.dumps(reports, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
