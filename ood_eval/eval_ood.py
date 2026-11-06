"""Validate OOD data and run the existing, tested math pass@k evaluator.

This is the OOD-specific entry point. It deliberately shares the in-domain
generation prompt and verifier so results can be compared under one protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from ifm_miles.eval_llm_judge import add_arguments, apply_arguments, report


HERE = Path(__file__).resolve().parent
NAMES = (
    "aime_2024",
    "aime_2025",
    "aime_2026",
    "hmmt_feb_2025",
    "hmmt_feb_2026",
    "imo_answerbench",
)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_data(name: str, data_root: Path) -> tuple[Path, int]:
    manifest_path = data_root / "manifests" / f"{name}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset = data_root / "jsonl" / f"{name}.jsonl"
    if manifest["name"] != name or _hash_file(dataset) != manifest["jsonl_sha256"]:
        raise ValueError(f"Dataset manifest/hash mismatch: {name}")
    count = 0
    ids: set[str] = set()
    with dataset.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not row["problem"] or not row["gold_answer"] or row["id"] in ids:
                raise ValueError(f"Invalid or duplicate row in {dataset}")
            ids.add(row["id"])
            count += 1
    if count != manifest["rows"]:
        raise ValueError(f"Row count mismatch: {dataset}")
    return dataset, count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "generate", "score", "summarize"))
    parser.add_argument("--name", choices=NAMES, required=True)
    parser.add_argument("--data-root", type=Path, default=HERE / "datasets")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--problem-chunk-size", type=int, default=4)
    parser.add_argument("--mem-fraction-static", type=float, default=0.85)
    parser.add_argument("--max-total-tokens", type=int, default=262144)
    parser.add_argument("--max-running-requests", type=int, default=64)
    parser.add_argument("--dist-init-port", type=int)
    add_arguments(parser)
    args = parser.parse_args()
    apply_arguments(args)

    dataset, count = checked_data(args.name, args.data_root)
    if args.action == "validate":
        print(json.dumps({"name": args.name, "rows": count, "jsonl": str(dataset)}))
        return
    if args.output_dir is None:
        parser.error("--output-dir is required for evaluation")
    if args.samples < 1 or args.shards < 1 or not 0 <= args.shard_index < args.shards:
        parser.error("Invalid samples, shards, or shard index")

    if args.action == "summarize":
        command = [
            sys.executable,
            "-m",
            "ifm_miles.summarize_math_passk_shards",
            "--input-dir",
            str(args.output_dir / "shards"),
            "--output-json",
            str(args.output_dir / "summary.json"),
            "--problem-metrics-jsonl",
            str(args.output_dir / "problem_metrics.jsonl"),
            "--dataset-name",
            args.name,
            "--expected-problems",
            str(count),
            "--expected-shards",
            str(args.shards),
            "--samples-per-prompt",
            str(args.samples),
        ]
    else:
        if args.model is None or not (args.model / "config.json").is_file():
            parser.error("--model must point to an exported Hugging Face checkpoint")
        command = [
            sys.executable,
            "-m",
            "ifm_miles.eval_math_passk_sglang",
            "--model",
            str(args.model),
            "--dataset",
            str(dataset),
            "--dataset-name",
            args.name,
            "--output-dir",
            str(args.output_dir / "shards"),
            "--samples-per-prompt",
            str(args.samples),
            "--num-shards",
            str(args.shards),
            "--shard-index",
            str(args.shard_index),
            "--temperature",
            str(args.temperature),
            "--top-p",
            str(args.top_p),
            "--top-k",
            str(args.top_k),
            "--seed",
            str(args.seed),
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--max-model-len",
            str(args.max_model_len),
            "--problem-chunk-size",
            str(args.problem_chunk_size),
            "--mem-fraction-static",
            str(args.mem_fraction_static),
            "--max-total-tokens",
            str(args.max_total_tokens),
            "--max-running-requests",
            str(args.max_running_requests),
            "--prompt-mode",
            "instruct",
            "--dtype",
            "bfloat16",
            "--skip-evaluation" if args.action == "generate" else "--skip-generation",
        ]
        if args.dist_init_port is not None:
            command.extend(("--dist-init-port", str(args.dist_init_port)))
    subprocess.run(command, check=True)
    if args.action == "summarize":
        print(report(args.output_dir))


if __name__ == "__main__":
    main()
