"""Fetch the locked runtime revisions and apply the experiment patches.

Run from a network-enabled login node. Existing mismatched checkouts are never
reset or overwritten. The default reconstructs the finalized online/offline
runtime; --legacy additionally reconstructs the older Miles checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def run(*args: str, cwd: Path | None = None, capture: bool = False) -> str:
    result = subprocess.run(
        args, cwd=cwd, check=True, text=True, stdout=subprocess.PIPE if capture else None
    )
    return result.stdout.strip() if capture else ""


def bootstrap(record: dict, destination: Path, *, source_mirror: Path | None = None) -> None:
    patch = ROOT / record["patch"]
    if hashlib.sha256(patch.read_bytes()).hexdigest() != record["patch_sha256"]:
        raise RuntimeError(f"Runtime patch checksum changed: {patch}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        remote = str(source_mirror / record["name"]) if source_mirror else record["repository"]
        run("git", "clone", "--no-checkout", remote, str(destination))
        run("git", "checkout", "--detach", record["commit"], cwd=destination)
    commit = run("git", "rev-parse", "HEAD", cwd=destination, capture=True)
    if commit != record["commit"]:
        raise RuntimeError(f"Existing {destination} is at {commit}; expected {record['commit']}")
    actual_diff = subprocess.check_output(
        ["git", "-C", str(destination), "diff", "--binary", "--no-ext-diff", "HEAD", "--"]
    )
    if actual_diff:
        if hashlib.sha256(actual_diff).hexdigest() != record["patch_sha256"]:
            raise RuntimeError(
                f"Existing local changes differ from the locked patch: {destination}"
            )
    elif patch.stat().st_size:
        run("git", "apply", "--check", str(patch), cwd=destination)
        run("git", "apply", str(patch), cwd=destination)
    for relative in record["additions"]:
        source = ROOT / "vendor/additions" / record["name"] / relative
        output = destination / relative
        if output.exists() and output.read_bytes() != source.read_bytes():
            raise RuntimeError(f"Existing runtime addition differs: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, output)
    print(f"Ready: {record['name']} @ {commit}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--destination", type=Path, default=ROOT / "third_party")
    parser.add_argument(
        "--source-mirror", type=Path, help="Optional local mirror for offline reconstruction"
    )
    args = parser.parse_args()
    wanted = {"miles_runtime_udrl_kl", "Megatron-LM", "Megatron_runtime", "sglang_runtime"}
    if args.legacy:
        wanted.update(("miles", "miles_runtime", "miles_legacy"))
    records = json.loads((ROOT / "provenance/RUNTIME_LOCK.json").read_text())
    for record in records:
        if record["name"] in wanted:
            bootstrap(record, args.destination / record["name"], source_mirror=args.source_mirror)


if __name__ == "__main__":
    main()
