"""Audit handoff completeness, algorithm identity, paths, and artifact locks.

This is a CPU-only repository check. It never submits or starts an experiment.
--write-manifest records final source hashes after all checks succeed.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit() -> dict:
    required = [
        "README.md",
        "pyproject.toml",
        ".gitignore",
        "env/control.yml",
        "env/container-lock.json",
        "docs/ARGUMENTS.md",
        "docs/PROMPTS.md",
        "docs/REPRODUCIBILITY.md",
        "docs/EXPERIMENTS.md",
        "tools/bootstrap_runtime.py",
        "tools/record_allocation.py",
        "tools/checkpoint_view.py",
        "scripts/setup/bootstrap.sh",
        "scripts/setup/import_container.sh",
        "scripts/setup/download_model.sh",
        "scripts/setup/convert_checkpoint.sh",
        "scripts/data/run_generate_verified_rollouts.sh",
        "scripts/data/build_offline_udrl_subsets.sh",
        "scripts/data/prepare_ood_benchmarks.sh",
        "scripts/eval/run_dataset_eval.sh",
        "scripts/eval/run_online_checkpoint_evals.sh",
        "scripts/eval/run_ood_eval.sh",
        "scripts/eval/run_llm_judge.sh",
        "ifm_miles/eval_llm_judge.py",
        "docs/EVALUATION_GRADING.md",
        ".env.example",
    ]
    required += [
        "scripts/train/" + name + ".sh"
        for name in (
            "run_grpo",
            "run_grpo_annealed_udrl",
            "run_udrl_only",
            "run_offline_udrl_wrong_only",
            "run_offline_udrl_correct_only",
            "run_offline_udrl_balanced_mixed",
            "run_offline_udrl_full_mixed",
            "run_offline_udrl_iterative_wrong",
            "run_offline_udrl_iterative_correct",
            "run_offline_udrl_iterative_mixed",
            "run_joint_grpo_offline_udrl",
            "run_alternating_grpo_udrl",
            "run_teacher_critique_udrl",
            "run_gold_sft",
        )
    ]
    for relative in required:
        if not (ROOT / relative).is_file():
            raise RuntimeError(f"Missing required handoff artifact: {relative}")
    for item in json.loads((ROOT / "provenance/DATASET_LOCK.json").read_text()):
        path = ROOT / "data/benchmarks" / item["file"]
        if (
            sha(path) != item["sha256"]
            or sum(1 for line in path.open() if line.strip()) != item["rows"]
        ):
            raise RuntimeError(f"Gold dataset differs: {path}")
    algorithms = json.loads((ROOT / "provenance/ALGORITHM_AST_LOCK.json").read_text())
    for item in algorithms:
        path = ROOT / item["path"]
        actual = hashlib.sha256(
            ast.dump(ast.parse(path.read_text()), include_attributes=False).encode()
        ).hexdigest()
        if actual != item["original_ast_sha256"]:
            raise RuntimeError(f"Original algorithm changed: {path}")
    runtimes = json.loads((ROOT / "provenance/RUNTIME_LOCK.json").read_text())
    for item in runtimes:
        if sha(ROOT / item["patch"]) != item["patch_sha256"]:
            raise RuntimeError(f"Runtime patch changed: {item['name']}")
        for relative in item["additions"]:
            if not (ROOT / "vendor/additions" / item["name"] / relative).is_file():
                raise RuntimeError(f"Missing runtime addition: {relative}")
    profiles = list((ROOT / "configs/experiments").glob("*.json"))
    if len(profiles) < 28:
        raise RuntimeError("Experiment profile coverage is incomplete")
    for path in profiles:
        profile = json.loads(path.read_text())
        if not (ROOT / profile["launcher"]).is_file() or not profile.get("environment"):
            raise RuntimeError(f"Unusable experiment profile: {path}")
    source_folders = (
        "ifm_miles",
        "teacher_critique_udrl",
        "ood_eval",
        "data_tools",
        "udrl_math",
        "tools",
        "tests",
    )
    internal = {"ifm_miles", "teacher_critique_udrl", "ood_eval", "data_tools", "udrl_math"}
    python_files = []
    for folder in source_folders:
        for path in (ROOT / folder).rglob("*.py"):
            tree = ast.parse(path.read_text())
            python_files.append(path)
            for node in ast.walk(tree):
                modules = (
                    [node.module]
                    if isinstance(node, ast.ImportFrom) and not node.level
                    else [name.name for name in node.names]
                    if isinstance(node, ast.Import)
                    else []
                )
                for module in filter(None, modules):
                    if module.split(".")[0] not in internal:
                        continue
                    stem = ROOT.joinpath(*module.split("."))
                    if (
                        not stem.with_suffix(".py").is_file()
                        and not (stem / "__init__.py").is_file()
                    ):
                        raise RuntimeError(f"Missing internal import {module} from {path}")
    scripts = list((ROOT / "scripts").rglob("*.sh"))
    for path in scripts:
        subprocess.run(["bash", "-n", str(path)], check=True)
    private_prefix = "/mnt/" + "weka/"
    for folder in (
        "ifm_miles",
        "teacher_critique_udrl",
        "ood_eval",
        "scripts",
        "configs",
        "data_tools",
    ):
        for path in (ROOT / folder).rglob("*"):
            if (
                path.suffix in {".py", ".sh", ".json", ".yaml"}
                and private_prefix in path.read_text()
            ):
                raise RuntimeError(f"Original server path remains: {path}")
    for path in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if "://" in link or link.startswith(("#", "mailto:")):
                continue
            target = link.split("#", 1)[0]
            if target and not (path.parent / target).exists():
                raise RuntimeError(f"Broken local documentation link: {path}: {link}")
    return {
        "complete": True,
        "required_artifacts": len(required),
        "python_files": len(python_files),
        "standalone_bash_files": len(scripts),
        "profiles": len(profiles),
        "unchanged_algorithm_asts": len(algorithms),
        "runtime_locks": len(runtimes),
        "gold_splits": 4,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args()
    result = audit()
    if args.write_manifest:
        records = []
        for path in sorted(ROOT.rglob("*")):
            relative = path.relative_to(ROOT)
            if any(
                part
                in {
                    ".git",
                    "__pycache__",
                    ".pytest_cache",
                    ".ruff_cache",
                    "third_party",
                    "artifacts",
                }
                for part in relative.parts
            ):
                continue
            if not path.is_file() or str(relative) == "provenance/REPOSITORY_MANIFEST.json":
                continue
            if relative.parts[:2] in {("data", "raw"), ("data", "offline"), ("data", "ood")}:
                continue
            if relative.parts[:2] == ("data", "benchmarks") and path.suffix == ".jsonl":
                continue  # Dataset bytes are distributed separately, never in the Git source manifest.
            records.append(
                {"path": str(relative), "sha256": sha(path), "bytes": path.stat().st_size}
            )
        (ROOT / "provenance/REPOSITORY_MANIFEST.json").write_text(
            json.dumps({**result, "files": records}, indent=2) + "\n"
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
