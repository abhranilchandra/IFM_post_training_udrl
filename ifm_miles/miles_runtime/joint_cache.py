"""Validate and atomically publish a verified, epoch-frozen wrong-target cache."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

from ifm_miles.math_passk import atomic_write_json
from ifm_miles.prepare_offline_udrl_sft import rendered_udrl_prompt


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def publish(args: argparse.Namespace) -> dict:
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("complete") is not True:
        raise ValueError(f"Incomplete source manifest: {manifest_path}")
    protocol = manifest["protocol"]
    expected = {
        "dataset": str(Path(args.dataset).resolve()),
        "samples_per_prompt": args.samples_per_prompt,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "prompt_mode": "instruct",
    }
    for field, value in expected.items():
        if protocol.get(field) != value:
            raise ValueError(f"Source protocol {field}={protocol.get(field)!r}, expected {value!r}")
    artifact = manifest["artifacts"]["offline_udrl_wrong_trainable"]
    source = Path(artifact["path"]).resolve()
    if sha256(source) != artifact["sha256"]:
        raise ValueError(f"Source SHA-256 mismatch: {source}")
    if args.epoch > 1:
        checkpoint = Path(args.checkpoint).resolve()
        if not (checkpoint / ".metadata").is_file():
            raise ValueError(f"No committed source checkpoint: {checkpoint}")
    else:
        checkpoint = Path(args.checkpoint).resolve()

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=True, local_files_only=True
    )
    if not isinstance(tokenizer.eos_token_id, int):
        raise ValueError("Tokenizer has no integer EOS token")
    count = 0
    question_ids: set[str] = set()
    row_ids: set[str] = set()
    target_tokens = 0
    for line in source.open(encoding="utf-8"):
        row = json.loads(line)
        if (
            row.get("outcome") != "wrong"
            or row.get("udrl_trainable_recommended") is not True
            or row.get("udrl_recommended_exclusion_reasons") != []
            or row.get("mask_terminal_eos") is not True
        ):
            raise ValueError(f"Source row {count + 1} is not verified trainable wrong")
        row_id = str(row["id"])
        if row_id in row_ids:
            raise ValueError(f"Duplicate source row ID {row_id}")
        row_ids.add(row_id)
        question_ids.add(str(row["problem_id"]))
        prompt = rendered_udrl_prompt(tokenizer, row["problem"], args.wrong_tag)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        completion_ids = tokenizer.encode(row["completion"], add_special_tokens=False)
        if len(completion_ids) < args.min_target_tokens:
            raise ValueError(f"Source row {row_id} below minimum target tokens")
        if len(prompt_ids) + len(completion_ids) + 1 > args.max_seq_length:
            raise ValueError(
                f"Source row {row_id} does not fit max_seq_length={args.max_seq_length}"
            )
        count += 1
        target_tokens += len(completion_ids)
    if count != int(artifact["rows"]) or count < 1:
        raise ValueError(f"Source count {count} differs from manifest {artifact['rows']}")

    ready = {
        "epoch": args.epoch,
        "manifest_path": str(manifest_path),
        "source_checkpoint": str(checkpoint),
        "source_checkpoint_iteration": args.source_checkpoint_iteration,
        "train_eval_summary": str(Path(args.train_eval_summary).resolve())
        if args.train_eval_summary
        else None,
        "rows": count,
        "unique_questions": len(question_ids),
        "target_tokens": target_tokens,
        "sha256": artifact["sha256"],
        "protocol_hash": manifest["protocol_hash"],
        "wrong_tag": args.wrong_tag,
        "max_seq_length": args.max_seq_length,
    }
    output = (
        Path(args.run_root).resolve() / "frozen_caches" / f"epoch_{args.epoch:02d}" / "READY.json"
    )
    if output.exists():
        previous = json.loads(output.read_text(encoding="utf-8"))
        if previous != ready:
            raise ValueError(f"Refusing to replace an existing different cache: {output}")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(output, ready)
    print(json.dumps({"ready": str(output), **ready}, sort_keys=True))
    return ready


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source-checkpoint-iteration", type=int, required=True)
    parser.add_argument("--train-eval-summary")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--wrong-tag", required=True)
    parser.add_argument("--max-seq-length", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--min-target-tokens", type=int, default=32)
    parser.add_argument("--samples-per-prompt", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    args = parser.parse_args()
    if args.epoch < 1 or args.source_checkpoint_iteration < -1:
        parser.error("Invalid epoch or source iteration")
    publish(args)


if __name__ == "__main__":
    main()
