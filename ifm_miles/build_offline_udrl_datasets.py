"""Build audited offline UDRL datasets from verified rollout shards."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from ifm_miles.collect_math_passk import load_summaries, merged_rows
from ifm_miles.eval_math_passk_sglang import problem_id, read_dataset, sha256_file
from ifm_miles.math_passk import atomic_write_json, finish_reason_type
from ifm_miles.miles_runtime.prompts import INSTRUCT_SYSTEM_PROMPT, actor_prompt, udrl_prompt


DEFAULT_CORRECT_TAG = "This is a correct way to solve it. The solution has correct steps:"
DEFAULT_WRONG_TAG = (
    "This is an incorrect way to solve it. The solution may have one or more incorrect steps:"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", required=True, help="Directory containing evaluated shard files"
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset-name", default="math7500_train")
    parser.add_argument("--expected-problems", type=int, required=True)
    parser.add_argument("--expected-shards", type=int, required=True)
    parser.add_argument("--samples-per-prompt", type=int, default=16)
    parser.add_argument("--expected-temperature", type=float, default=1.0)
    parser.add_argument("--expected-top-p", type=float, default=0.95)
    parser.add_argument("--prompt-mode", choices=["base", "instruct", "raw"], default="instruct")
    parser.add_argument("--correct-tag", default=DEFAULT_CORRECT_TAG)
    parser.add_argument("--wrong-tag", default=DEFAULT_WRONG_TAG)
    parser.add_argument("--min-target-tokens", type=int, default=32)
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AtomicJsonlWriter:
    """Stream JSONL to a sibling temporary file and publish it atomically."""

    def __init__(self, destination: Path):
        self.destination = destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
        )
        self.temporary = temporary
        self.handle = os.fdopen(fd, "w", encoding="utf-8")
        self.digest = hashlib.sha256()
        self.rows = 0
        self.published = False

    def write(self, row: dict[str, Any]) -> None:
        encoded = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        self.handle.write(encoded.decode("utf-8"))
        self.digest.update(encoded)
        self.rows += 1

    def publish(self) -> dict[str, Any]:
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.handle.close()
        os.replace(self.temporary, self.destination)
        self.published = True
        return {
            "path": str(self.destination.resolve()),
            "rows": self.rows,
            "bytes": self.destination.stat().st_size,
            "sha256": self.digest.hexdigest(),
        }

    def abort(self) -> None:
        if not self.handle.closed:
            self.handle.close()
        if not self.published:
            try:
                os.unlink(self.temporary)
            except FileNotFoundError:
                pass


def verification_error(row: dict[str, Any]) -> str | None:
    check = row.get("final_answer_check")
    if not isinstance(check, dict):
        return "missing final_answer_check"
    error = check.get("verification_error")
    if error:
        return str(error)
    if not bool(row.get("math_verify_available", check.get("math_verify_available"))):
        return "math_verify unavailable"
    return None


def recommended_exclusions(row: dict[str, Any], min_target_tokens: int) -> list[str]:
    reasons: list[str] = []
    response = str(row.get("generated_solution") or "")
    if not response.strip():
        reasons.append("empty_response")
    if int(row.get("generated_token_count") or 0) < min_target_tokens:
        reasons.append("short_target")
    if finish_reason_type(row).lower() in {"length", "truncated"} or str(
        row.get("status") or ""
    ).lower() in {"length", "truncated"}:
        reasons.append("truncated")
    return reasons


def tagged_row(
    row: dict[str, Any],
    *,
    outcome: str,
    prompt_mode: str,
    correct_tag: str,
    wrong_tag: str,
    exclusion_reasons: list[str],
) -> dict[str, Any]:
    problem = str(row["problem"]).strip()
    response = str(row.get("generated_solution") or "")
    tag = correct_tag if outcome == "correct" else wrong_tag
    original_prompt = actor_prompt(problem, prompt_mode)
    relabeled_prompt = udrl_prompt(
        original_prompt,
        tag,
        model_prompt_mode=prompt_mode,
        tokenizer=None,
    )
    if isinstance(relabeled_prompt, str):
        prompt_messages = [{"role": "user", "content": relabeled_prompt}]
        prompt_text = relabeled_prompt
    else:
        prompt_messages = relabeled_prompt
        prompt_text = "\n\n".join(str(item["content"]) for item in relabeled_prompt)
    dataset_index = int(row["dataset_index"])
    sample_index = int(row["sample_index"])
    return {
        "id": f"{row['dataset_name']}:{dataset_index}:{sample_index}:{outcome}",
        "dataset_name": str(row["dataset_name"]),
        "dataset_index": dataset_index,
        "problem_id": str(row["problem_id"]),
        "sample_index": sample_index,
        "sampling_seed": int(row["sampling_seed"]),
        "problem": problem,
        "gold_solution": row.get("solution")
        or row.get("human_solution")
        or row.get("gold_solution"),
        "gold_answer": row.get("gold_answer") or row.get("answer"),
        "outcome": outcome,
        "outcome_tag": tag,
        "prompt": prompt_text,
        "completion": response,
        "prompt_messages": prompt_messages,
        "completion_message": {"role": "assistant", "content": response},
        "messages": [*prompt_messages, {"role": "assistant", "content": response}],
        "generated_token_count": int(row.get("generated_token_count") or 0),
        "finish_reason": row.get("finish_reason"),
        "predicted_answer": row.get("predicted_answer"),
        "verification_method": row.get("verification_method"),
        "protocol_hash": row.get("protocol_hash"),
        "udrl_trainable_recommended": not exclusion_reasons,
        "udrl_recommended_exclusion_reasons": exclusion_reasons,
        "mask_terminal_eos": outcome == "wrong",
        "source_shard_index": int(row["shard_index"]),
    }


def validate_protocol(args: argparse.Namespace, summaries: list[dict[str, Any]]) -> dict[str, Any]:
    protocol = summaries[0]["protocol"]
    checks = {
        "samples_per_prompt": (int(protocol["samples_per_prompt"]), args.samples_per_prompt),
        "temperature": (float(protocol["temperature"]), args.expected_temperature),
        "top_p": (float(protocol["top_p"]), args.expected_top_p),
        "prompt_mode": (str(protocol["prompt_mode"]), args.prompt_mode),
    }
    for name, (actual, expected) in checks.items():
        if isinstance(expected, float):
            matches = abs(float(actual) - expected) <= 1e-12
        else:
            matches = actual == expected
        if not matches:
            raise ValueError(f"Protocol {name}={actual!r}, expected {expected!r}")
    if args.prompt_mode == "instruct" and protocol.get("system_prompt") != INSTRUCT_SYSTEM_PROMPT:
        raise ValueError(
            "Generation protocol system_prompt does not match the current instruct prompt"
        )
    dataset_hash = sha256_file(args.dataset)
    if protocol.get("dataset_sha256") != dataset_hash:
        raise ValueError("Generation protocol dataset hash does not match --dataset")
    return protocol


def build(args: argparse.Namespace) -> dict[str, Any]:
    if args.expected_problems < 1 or args.expected_shards < 1 or args.samples_per_prompt < 1:
        raise ValueError("Expected problem, shard, and sample counts must be positive")
    if args.min_target_tokens < 1:
        raise ValueError("--min-target-tokens must be positive")

    summaries = load_summaries(args)
    protocol = validate_protocol(args, summaries)
    source_rows = read_dataset(args.dataset)
    if len(source_rows) != args.expected_problems:
        raise ValueError(
            f"Source dataset has {len(source_rows)} rows, expected {args.expected_problems}"
        )

    output_dir = Path(args.output_dir)
    destinations = {
        "correct_rollouts": output_dir / "correct_rollouts.jsonl",
        "wrong_rollouts": output_dir / "wrong_rollouts.jsonl",
        "correct_and_wrong_rollouts": output_dir / "correct_and_wrong_rollouts.jsonl",
        "verification_error_rollouts": output_dir / "verification_error_rollouts.jsonl",
        "offline_udrl_correct": output_dir / "offline_udrl_correct.jsonl",
        "offline_udrl_wrong": output_dir / "offline_udrl_wrong.jsonl",
        "offline_udrl_correct_and_wrong": output_dir / "offline_udrl_correct_and_wrong.jsonl",
        "offline_udrl_correct_trainable": output_dir / "offline_udrl_correct_trainable.jsonl",
        "offline_udrl_wrong_trainable": output_dir / "offline_udrl_wrong_trainable.jsonl",
        "offline_udrl_correct_and_wrong_trainable": output_dir
        / "offline_udrl_correct_and_wrong_trainable.jsonl",
    }
    writers = {name: AtomicJsonlWriter(path) for name, path in destinations.items()}
    counts: Counter[str] = Counter()
    exclusion_counts: Counter[str] = Counter()
    expected_responses = args.expected_problems * args.samples_per_prompt

    try:
        evaluated_paths = [str(summary["evaluated_file"]) for summary in summaries]
        seen = 0
        for seen, row in enumerate(merged_rows(evaluated_paths), start=1):
            flat_index = seen - 1
            expected_dataset_index = flat_index // args.samples_per_prompt
            expected_sample_index = flat_index % args.samples_per_prompt
            key = (int(row["dataset_index"]), int(row["sample_index"]))
            expected_key = (expected_dataset_index, expected_sample_index)
            if key != expected_key:
                raise ValueError(
                    f"Rollout coverage mismatch at row {seen}: {key} != {expected_key}"
                )
            source = source_rows[expected_dataset_index]
            if str(row.get("problem") or "").strip() != str(source.get("problem") or "").strip():
                raise ValueError(f"Problem text mismatch at dataset index {expected_dataset_index}")
            expected_problem_id = problem_id(source, expected_dataset_index)
            if str(row.get("problem_id")) != expected_problem_id:
                raise ValueError(f"Problem ID mismatch at dataset index {expected_dataset_index}")

            error = verification_error(row)
            if error is not None:
                error_row = dict(row)
                error_row["offline_udrl_exclusion_reason"] = error
                writers["verification_error_rollouts"].write(error_row)
                counts["verification_error"] += 1
                continue

            outcome = "correct" if bool(row.get("correct")) else "wrong"
            writers[f"{outcome}_rollouts"].write(row)
            writers["correct_and_wrong_rollouts"].write(row)
            counts[outcome] += 1

            reasons = recommended_exclusions(row, args.min_target_tokens)
            for reason in reasons:
                exclusion_counts[f"{outcome}:{reason}"] += 1
            tagged = tagged_row(
                row,
                outcome=outcome,
                prompt_mode=args.prompt_mode,
                correct_tag=args.correct_tag,
                wrong_tag=args.wrong_tag,
                exclusion_reasons=reasons,
            )
            writers[f"offline_udrl_{outcome}"].write(tagged)
            writers["offline_udrl_correct_and_wrong"].write(tagged)
            if not reasons:
                writers[f"offline_udrl_{outcome}_trainable"].write(tagged)
                writers["offline_udrl_correct_and_wrong_trainable"].write(tagged)
                counts[f"{outcome}_trainable"] += 1

        if seen != expected_responses:
            raise ValueError(f"Expected {expected_responses} evaluated rollouts, found {seen}")
        if counts["correct"] + counts["wrong"] + counts["verification_error"] != expected_responses:
            raise AssertionError("Outcome accounting does not cover all evaluated rollouts")

        artifacts = {name: writer.publish() for name, writer in writers.items()}
    except BaseException:
        for writer in writers.values():
            writer.abort()
        raise

    manifest = {
        "created_at_utc": utc_now(),
        "complete": True,
        "dataset": str(Path(args.dataset).resolve()),
        "dataset_sha256": sha256_file(args.dataset),
        "dataset_name": args.dataset_name,
        "expected_problems": args.expected_problems,
        "expected_shards": args.expected_shards,
        "samples_per_prompt": args.samples_per_prompt,
        "expected_responses": expected_responses,
        "protocol": protocol,
        "protocol_hash": summaries[0]["protocol_hash"],
        "outcomes": {
            "correct": counts["correct"],
            "wrong": counts["wrong"],
            "verification_error": counts["verification_error"],
        },
        "recommended_trainable": {
            "correct": counts["correct_trainable"],
            "wrong": counts["wrong_trainable"],
            "correct_and_wrong": counts["correct_trainable"] + counts["wrong_trainable"],
        },
        "recommended_exclusion_counts": dict(sorted(exclusion_counts.items())),
        "prompt_tags": {"correct": args.correct_tag, "wrong": args.wrong_tag},
        "min_target_tokens_for_recommended_subset": args.min_target_tokens,
        "notes": [
            "The non-trainable-suffixed UDRL files contain every rollout with a valid verifier decision.",
            "The trainable-suffixed files additionally exclude empty, short, and truncated targets.",
            "Wrong examples carry mask_terminal_eos=true for the later offline trainer.",
            "No training was performed while creating these artifacts.",
        ],
        "source_shard_summaries": [
            {
                "path": str(Path(args.input_dir).resolve()),
                "shard_index": int(summary["shard_index"]),
                "evaluated_file": summary["evaluated_file"],
                "evaluated_sha256": sha256_file(summary["evaluated_file"]),
            }
            for summary in summaries
        ],
        "artifacts": artifacts,
    }
    atomic_write_json(output_dir / "MANIFEST.json", manifest)
    return manifest


def main() -> None:
    args = parse_args()
    manifest = build(args)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
