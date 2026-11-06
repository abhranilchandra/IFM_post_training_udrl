"""Print a copyable standalone-launcher command, or execute a selected profile."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import string
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def command_for(profile: dict, action: str, extra: list[str]) -> tuple[list[str], dict[str, str]]:
    env = {
        "PROJECT_ROOT": str(ROOT),
        "STORAGE_ROOT": str(ROOT / "artifacts"),
        "DATA_ROOT": str(ROOT / "data"),
        **{k: str(v) for k, v in profile["environment"].items()},
        **os.environ,
    }
    keys = {"PROJECT_ROOT", "STORAGE_ROOT", "DATA_ROOT", *profile["environment"]}
    for _ in range(8):
        expanded = {k: string.Template(env[k]).safe_substitute(env) for k in keys}
        if all(env[k] == value for k, value in expanded.items()):
            break
        env.update(expanded)
    launcher = ROOT / profile["launcher"]
    if not launcher.is_file():
        raise FileNotFoundError(launcher)
    args = [action if item == "{action}" else item for item in profile["arguments"]]
    return ["bash", str(launcher), *args, *extra], env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?")
    parser.add_argument("--action")
    parser.add_argument("--list", action="store_true")
    parser.add_argument(
        "--execute", action="store_true", help="Execute instead of only printing the command"
    )
    args, extra = parser.parse_known_args()
    folder = ROOT / "configs/experiments"
    if args.list:
        print("\n".join(path.stem for path in sorted(folder.glob("*.json"))))
        return
    if not args.profile or Path(args.profile).name != args.profile:
        parser.error("Provide a profile name, or --list")
    profile = json.loads((folder / (args.profile + ".json")).read_text())
    command, env = command_for(profile, args.action or profile["default_action"], extra)
    if args.execute:
        raise SystemExit(subprocess.run(command, env=env).returncode)
    keys = ["PROJECT_ROOT", "STORAGE_ROOT", "DATA_ROOT", *profile["environment"]]
    print("env \\")
    for key in dict.fromkeys(keys):
        print("  " + shlex.quote(key + "=" + env[key]) + " \\")
    print("  " + shlex.join(command))


if __name__ == "__main__":
    main()
