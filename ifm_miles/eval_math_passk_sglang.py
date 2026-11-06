"""Grouped stochastic math evaluation with one local SGLang engine per GPU."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import socket
import time
from typing import Any

from transformers import AutoTokenizer

from ifm_miles.math_passk import (
    DEFAULT_PASS_K,
    atomic_write_json,
    atomic_write_jsonl,
    build_problem_metrics,
    read_jsonl_tolerant,
    retain_complete_groups,
    summarize_numbers,
    summarize_problem_metrics,
)
from ifm_miles.miles_runtime.math_verifier import (
    TRAINING_REWARD_VERIFICATION_METHOD,
    final_answer_check_is_correct,
    verify_final_answer,
)
from ifm_miles.miles_runtime.prompts import INSTRUCT_SYSTEM_PROMPT, actor_prompt


def _verification_worker(connection: Any) -> None:
    """Keep symbolic verification outside the evaluator's main process."""
    try:
        while True:
            row = connection.recv()
            if row is None:
                return
            try:
                connection.send((True, verify_final_answer(row)))
            except Exception as exc:
                connection.send((False, f"{type(exc).__name__}: {exc}"))
    except EOFError:
        return
    finally:
        connection.close()


class BoundedVerifier:
    """Restart a verifier that exceeds a wall-clock limit on one answer."""

    def __init__(self, timeout_seconds: int):
        if timeout_seconds < 1:
            raise ValueError("Verifier timeout must be positive")
        self.timeout_seconds = timeout_seconds
        self.context = multiprocessing.get_context("fork")
        self.parent: Any = None
        self.process: Any = None
        self.timeouts = 0

    def _start(self) -> None:
        self.parent, child = self.context.Pipe()
        self.process = self.context.Process(target=_verification_worker, args=(child,))
        self.process.start()
        child.close()

    def close(self) -> None:
        if self.process is None:
            return
        if self.process.is_alive():
            try:
                self.parent.send(None)
                self.process.join(2)
            except (BrokenPipeError, EOFError, OSError):
                pass
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(2)
            if self.process.is_alive():
                self.process.kill()
                self.process.join()
        self.parent.close()
        self.parent = None
        self.process = None

    @staticmethod
    def _fallback(row: dict[str, Any], error: str) -> dict[str, Any]:
        previous = os.environ.get("IFM_ENABLE_STUDENT_MATH_VERIFY")
        os.environ["IFM_ENABLE_STUDENT_MATH_VERIFY"] = "0"
        try:
            check = verify_final_answer(row)
        finally:
            if previous is None:
                os.environ.pop("IFM_ENABLE_STUDENT_MATH_VERIFY", None)
            else:
                os.environ["IFM_ENABLE_STUDENT_MATH_VERIFY"] = previous
        check["verification_method"] = TRAINING_REWARD_VERIFICATION_METHOD
        check["math_verify_available"] = True
        check["verification_error"] = error
        return check

    def check(self, row: dict[str, Any]) -> dict[str, Any]:
        if self.process is None:
            self._start()
        try:
            self.parent.send(row)
            if self.parent.poll(self.timeout_seconds):
                ok, value = self.parent.recv()
                if ok:
                    return value
                raise RuntimeError(value)
        except (BrokenPipeError, EOFError, OSError, RuntimeError) as exc:
            error = f"verifier worker failed: {exc}"
        else:
            self.timeouts += 1
            error = f"verifier hard timeout after {self.timeout_seconds}s"
        self.close()
        return self._fallback(row, error)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--samples-per-prompt", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--prompt-mode", choices=["base", "instruct", "raw"], default="instruct")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seed-index-field",
        help=(
            "Optional dataset-row field used instead of the local dataset index when deriving "
            "per-response seeds. This permits exact seeded comparisons on filtered subsets."
        ),
    )
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--problem-chunk-size", type=int, default=8)
    parser.add_argument("--mem-fraction-static", type=float, default=0.85)
    parser.add_argument("--max-total-tokens", type=int, default=262144)
    parser.add_argument("--max-running-requests", type=int, default=64)
    parser.add_argument(
        "--dist-init-port",
        type=int,
        help=(
            "Explicit loopback TCP port for this engine's torch.distributed rendezvous. "
            "Set a unique value for each engine running on the same host."
        ),
    )
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--disable-cuda-graph", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def read_dataset(path: str | Path) -> list[dict[str, Any]]:
    rows, malformed = read_jsonl_tolerant(path)
    if malformed:
        raise ValueError(f"Dataset contains {malformed} malformed JSONL rows: {path}")
    return [flatten_training_metadata(row) for row in rows]


def flatten_training_metadata(row: dict[str, Any]) -> dict[str, Any]:
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        return dict(row)
    flattened = dict(metadata)
    flattened.update({key: value for key, value in row.items() if key != "metadata"})
    return flattened


def problem_id(row: dict[str, Any], dataset_index: int) -> str:
    for key in ("unique_id", "id", "problem_id"):
        if row.get(key) is not None:
            return str(row[key])
    return str(dataset_index)


def sampling_seed_index(
    source: dict[str, Any], dataset_index: int, seed_index_field: str | None
) -> int:
    if not seed_index_field:
        return dataset_index
    if seed_index_field not in source:
        raise ValueError(
            f"Dataset row {dataset_index} is missing seed-index field {seed_index_field!r}"
        )
    try:
        seed_index = int(source[seed_index_field])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Dataset row {dataset_index} has a non-integer seed index in "
            f"{seed_index_field!r}: {source[seed_index_field]!r}"
        ) from exc
    if seed_index < 0:
        raise ValueError(f"Dataset row {dataset_index} has negative seed index {seed_index}")
    return seed_index


def render_prompt(problem: str, tokenizer: Any, mode: str) -> str:
    prompt = actor_prompt(problem, mode)
    if isinstance(prompt, str):
        return prompt
    return str(
        tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
        )
    )


def token_ids(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, (list, tuple, set)):
        return [int(item) for item in value if item is not None]
    raise TypeError(f"Unsupported token-id value: {value!r}")


def resolve_eos_token_ids(model_path: str | Path, tokenizer: Any) -> list[int]:
    values = token_ids(getattr(tokenizer, "eos_token_id", None))
    for filename in ("config.json", "generation_config.json"):
        path = Path(model_path) / filename
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as handle:
            values.extend(token_ids(json.load(handle).get("eos_token_id")))
    result = sorted(set(values))
    if not result:
        raise ValueError("No EOS token IDs found in tokenizer or model configuration")
    return result


def paths_for_shard(args: argparse.Namespace) -> dict[str, Path]:
    root = Path(args.output_dir)
    suffix = f"shard_{args.shard_index:03d}_of_{args.num_shards:03d}"
    return {
        "args": root / f"args_{suffix}.json",
        "generated": root / f"generated_{suffix}.jsonl",
        "evaluated": root / f"evaluated_{suffix}.jsonl",
        "problems": root / f"problems_{suffix}.jsonl",
        "summary": root / f"summary_{suffix}.json",
        "progress": root / f"progress_{suffix}.json",
    }


def protocol(args: argparse.Namespace, eos_ids: list[int], dataset_sha256: str) -> dict[str, Any]:
    return {
        "model": str(Path(args.model).resolve()),
        "dataset": str(Path(args.dataset).resolve()),
        "dataset_sha256": dataset_sha256,
        "samples_per_prompt": args.samples_per_prompt,
        "max_new_tokens": args.max_new_tokens,
        "max_model_len": args.max_model_len,
        "dtype": args.dtype,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "prompt_mode": args.prompt_mode,
        "system_prompt": INSTRUCT_SYSTEM_PROMPT if args.prompt_mode == "instruct" else None,
        "seed": args.seed,
        "seed_index_field": args.seed_index_field,
        "eos_token_ids": eos_ids,
        "engine": {
            "backend": "sglang.Engine",
            "tensor_parallel_size": 1,
            "mem_fraction_static": args.mem_fraction_static,
            "max_total_tokens": args.max_total_tokens,
            "max_running_requests": args.max_running_requests,
            "cuda_graph": not args.disable_cuda_graph,
            "cuda_graph_max_batch_size": args.max_running_requests,
        },
        "skip_special_tokens": True,
        "no_stop_trim": True,
        "spaces_between_special_tokens": False,
        "verification_method": TRAINING_REWARD_VERIFICATION_METHOD,
        "verifier_fallback_exact": True,
        "verifier_fallback_normalized": True,
    }


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def normalize_engine_outputs(outputs: Any, expected_rids: list[str]) -> list[dict[str, Any]]:
    candidates = outputs if isinstance(outputs, list) else [outputs]
    by_rid: dict[str, dict[str, Any]] = {}
    for output in candidates:
        if not isinstance(output, dict):
            raise TypeError(f"SGLang returned a non-dictionary output: {type(output)!r}")
        meta = output.get("meta_info") or {}
        rid = str(meta.get("id") or "")
        if not rid:
            raise ValueError("SGLang output is missing meta_info.id")
        if rid in by_rid:
            raise ValueError(f"SGLang returned duplicate request id {rid!r}")
        by_rid[rid] = output
    missing = [rid for rid in expected_rids if rid not in by_rid]
    unexpected = sorted(set(by_rid) - set(expected_rids))
    if missing or unexpected:
        raise ValueError(
            f"SGLang request mismatch: missing={missing[:3]} unexpected={unexpected[:3]}"
        )
    return [by_rid[rid] for rid in expected_rids]


def generation_row(
    source: dict[str, Any],
    dataset_index: int,
    sample_index: int,
    prompt: str,
    prompt_tokens: int,
    sampling_seed: int,
    seed_index: int,
    output: dict[str, Any],
    args: argparse.Namespace,
    eos_ids: list[int],
    protocol_hash: str,
) -> dict[str, Any]:
    meta = output.get("meta_info") or {}
    output_ids = output.get("output_ids") or []
    finish_reason = meta.get("finish_reason")
    finish_type = (
        str(finish_reason.get("type") or "unknown")
        if isinstance(finish_reason, dict)
        else str(finish_reason or "unknown")
    )
    solution = str(output.get("text") or "").strip()
    row = dict(source)
    row.update(
        {
            "dataset_name": args.dataset_name,
            "dataset_index": dataset_index,
            "problem_id": problem_id(source, dataset_index),
            "sample_index": sample_index,
            "global_sample_index": dataset_index * args.samples_per_prompt + sample_index,
            "sampling_seed": sampling_seed,
            "sampling_seed_index": seed_index,
            "prompt": prompt,
            "prompt_token_count": int(meta.get("prompt_tokens") or prompt_tokens),
            "generated_solution": solution,
            "student_solution": solution,
            "generated_token_count": int(meta.get("completion_tokens") or len(output_ids)),
            "generated_solution_chars": len(solution),
            "generated_solution_words": len(solution.split()),
            "terminal_token_id": int(output_ids[-1]) if output_ids else None,
            "finish_reason": finish_reason,
            "status": finish_type,
            "cached_prompt_tokens": int(meta.get("cached_tokens") or 0),
            "generation_eos_token_ids": eos_ids,
            "protocol_hash": protocol_hash,
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "host": socket.gethostname(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
    )
    return row


def generate(
    args: argparse.Namespace,
    shard_rows: list[tuple[int, dict[str, Any]]],
    tokenizer: Any,
    eos_ids: list[int],
    protocol_hash: str,
    output_paths: dict[str, Path],
) -> dict[str, Any]:
    generated_path = output_paths["generated"]
    allowed_indices = {index for index, _ in shard_rows}
    if args.force:
        atomic_write_jsonl(generated_path, [])
    existing, malformed = read_jsonl_tolerant(generated_path)
    retained, recovery = retain_complete_groups(
        existing,
        args.samples_per_prompt,
        allowed_dataset_indices=allowed_indices,
    )
    recovery["malformed_lines_dropped"] = malformed
    expected_hash = protocol_hash
    mismatched = [row for row in retained if row.get("protocol_hash") != expected_hash]
    if mismatched:
        raise ValueError(
            f"Existing generation file contains {len(mismatched)} rows from a different protocol; "
            "use --force to replace it"
        )
    if malformed or len(retained) != len(existing):
        atomic_write_jsonl(generated_path, retained)
    complete_indices = {int(row["dataset_index"]) for row in retained}
    pending = [(index, row) for index, row in shard_rows if index not in complete_indices]
    if not pending:
        print(
            f"Shard {args.shard_index}: all {len(shard_rows)} groups already generated", flush=True
        )
        return recovery

    from sglang.srt.entrypoints.engine import Engine

    engine_start = time.monotonic()
    engine = Engine(
        model_path=args.model,
        trust_remote_code=args.trust_remote_code,
        dtype=args.dtype,
        context_length=args.max_model_len,
        mem_fraction_static=args.mem_fraction_static,
        max_total_tokens=args.max_total_tokens,
        max_running_requests=args.max_running_requests,
        random_seed=args.seed + args.shard_index,
        tp_size=1,
        disable_cuda_graph=args.disable_cuda_graph,
        dist_init_addr=(
            f"127.0.0.1:{args.dist_init_port}" if args.dist_init_port is not None else None
        ),
    )
    startup_seconds = time.monotonic() - engine_start
    generation_start = time.monotonic()
    generated_groups = len(complete_indices)
    generated_tokens = sum(int(row.get("generated_token_count") or 0) for row in retained)
    try:
        for chunk_start in range(0, len(pending), args.problem_chunk_size):
            problem_chunk = pending[chunk_start : chunk_start + args.problem_chunk_size]
            requests: list[tuple[int, dict[str, Any], int, str, int, int, int, str]] = []
            prompts: list[str] = []
            params: list[dict[str, Any]] = []
            rids: list[str] = []
            for dataset_index, source in problem_chunk:
                seed_index = sampling_seed_index(source, dataset_index, args.seed_index_field)
                prompt = render_prompt(str(source["problem"]), tokenizer, args.prompt_mode)
                prompt_token_count = len(tokenizer.encode(prompt, add_special_tokens=False))
                max_prompt_tokens = args.max_model_len - args.max_new_tokens
                if prompt_token_count > max_prompt_tokens:
                    raise ValueError(
                        f"Prompt at dataset index {dataset_index} has {prompt_token_count} tokens, "
                        f"which exceeds the matched rollout prompt limit {max_prompt_tokens}"
                    )
                for sample_index in range(args.samples_per_prompt):
                    sample_seed = args.seed + seed_index * args.samples_per_prompt + sample_index
                    rid = (
                        f"ifm-passk-{args.dataset_name}-d{dataset_index:05d}-"
                        f"s{sample_index:02d}-h{protocol_hash[:8]}"
                    )
                    requests.append(
                        (
                            dataset_index,
                            source,
                            sample_index,
                            prompt,
                            prompt_token_count,
                            sample_seed,
                            seed_index,
                            rid,
                        )
                    )
                    prompts.append(prompt)
                    rids.append(rid)
                    params.append(
                        {
                            "max_new_tokens": args.max_new_tokens,
                            "temperature": args.temperature,
                            "top_p": args.top_p,
                            "top_k": args.top_k,
                            "stop_token_ids": eos_ids,
                            "skip_special_tokens": True,
                            "no_stop_trim": True,
                            "spaces_between_special_tokens": False,
                            "sampling_seed": sample_seed,
                        }
                    )

            raw_outputs = engine.generate(prompt=prompts, sampling_params=params, rid=rids)
            outputs = normalize_engine_outputs(raw_outputs, rids)
            new_rows = [
                generation_row(
                    source,
                    dataset_index,
                    sample_index,
                    prompt,
                    prompt_tokens,
                    sample_seed,
                    seed_index,
                    output,
                    args,
                    eos_ids,
                    protocol_hash,
                )
                for (
                    dataset_index,
                    source,
                    sample_index,
                    prompt,
                    prompt_tokens,
                    sample_seed,
                    seed_index,
                    _rid,
                ), output in zip(requests, outputs, strict=True)
            ]
            append_jsonl(generated_path, new_rows)
            generated_groups += len(problem_chunk)
            generated_tokens += sum(int(row["generated_token_count"]) for row in new_rows)
            elapsed = time.monotonic() - generation_start
            groups_remaining = len(shard_rows) - generated_groups
            groups_per_second = max(generated_groups - len(complete_indices), 1) / max(
                elapsed, 1e-9
            )
            progress = {
                "updated_at_utc": utc_now(),
                "dataset_name": args.dataset_name,
                "shard_index": args.shard_index,
                "num_shards": args.num_shards,
                "state": "generating",
                "groups_complete": generated_groups,
                "groups_total": len(shard_rows),
                "responses_complete": generated_groups * args.samples_per_prompt,
                "responses_total": len(shard_rows) * args.samples_per_prompt,
                "generated_tokens": generated_tokens,
                "startup_seconds": startup_seconds,
                "generation_seconds": elapsed,
                "groups_per_second_since_start": groups_per_second,
                "tokens_per_second_since_start": generated_tokens / max(elapsed, 1e-9),
                "eta_seconds": groups_remaining / groups_per_second,
                "protocol_hash": protocol_hash,
            }
            atomic_write_json(output_paths["progress"], progress)
            print(
                f"Shard {args.shard_index}/{args.num_shards}: "
                f"{generated_groups}/{len(shard_rows)} groups, "
                f"{progress['responses_complete']} responses, "
                f"ETA {progress['eta_seconds'] / 60:.1f} min",
                flush=True,
            )
    finally:
        engine.shutdown()

    return recovery


def evaluate(
    args: argparse.Namespace,
    shard_rows: list[tuple[int, dict[str, Any]]],
    eos_ids: list[int],
    protocol_payload: dict[str, Any],
    protocol_hash: str,
    output_paths: dict[str, Path],
    recovery: dict[str, Any],
) -> dict[str, Any]:
    generated, malformed = read_jsonl_tolerant(output_paths["generated"])
    allowed_indices = {index for index, _ in shard_rows}
    retained, final_recovery = retain_complete_groups(
        generated,
        args.samples_per_prompt,
        allowed_dataset_indices=allowed_indices,
    )
    if malformed or len(retained) != len(generated):
        raise ValueError(
            f"Generation file is incomplete after generation: malformed={malformed}, "
            f"retained={len(retained)}, rows={len(generated)}"
        )
    expected_rows = len(shard_rows) * args.samples_per_prompt
    if len(retained) != expected_rows:
        raise ValueError(f"Expected {expected_rows} generated rows, found {len(retained)}")
    if any(row.get("protocol_hash") != protocol_hash for row in retained):
        raise ValueError("Generated rows do not all match the current evaluation protocol")

    os.environ.setdefault("IFM_MATH_VERIFY_INTERNAL_TIMEOUTS", "1")
    try:
        import math_verify  # noqa: F401

        math_verify_available = True
    except Exception:
        math_verify_available = False
    if not math_verify_available:
        raise RuntimeError("math_verify is required for reward-aligned evaluation")

    evaluation_start = time.monotonic()
    evaluated: list[dict[str, Any]] = []
    hard_timeout = int(os.environ.get("IFM_EVAL_HARD_VERIFY_TIMEOUT_SECONDS", "0"))
    verifier = BoundedVerifier(hard_timeout) if hard_timeout > 0 else None
    try:
        for row in retained:
            source = {**row, "student_solution": row.get("generated_solution") or ""}
            check = verifier.check(source) if verifier is not None else verify_final_answer(source)
            output = dict(row)
            output.update(
                {
                    "predicted_answer": str(check.get("student_final_answer") or ""),
                    "gold_answer": str(check.get("gold_answer") or ""),
                    "correct": final_answer_check_is_correct(check),
                    "reward": 1.0 if final_answer_check_is_correct(check) else 0.0,
                    "final_answer_check": check,
                    "verification_method": TRAINING_REWARD_VERIFICATION_METHOD,
                    "math_verify_available": True,
                }
            )
            evaluated.append(output)
    finally:
        if verifier is not None:
            verifier.close()
    atomic_write_jsonl(output_paths["evaluated"], evaluated)

    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in evaluated:
        grouped[int(row["dataset_index"])].append(row)
    problem_rows = [
        build_problem_metrics(grouped[index], args.samples_per_prompt, DEFAULT_PASS_K)
        for index, _source in shard_rows
    ]
    atomic_write_jsonl(output_paths["problems"], problem_rows)
    metrics = summarize_problem_metrics(problem_rows, DEFAULT_PASS_K)
    evaluation_seconds = time.monotonic() - evaluation_start
    response_tokens = [int(row.get("generated_token_count") or 0) for row in evaluated]
    response_chars = [len(str(row.get("generated_solution") or "")) for row in evaluated]
    summary = {
        "completed_at_utc": utc_now(),
        "complete": True,
        "dataset_name": args.dataset_name,
        "model": str(Path(args.model).resolve()),
        "dataset": str(Path(args.dataset).resolve()),
        "dataset_rows_total": len(read_dataset(args.dataset)),
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "problem_indices": [index for index, _ in shard_rows],
        "expected_problems": len(shard_rows),
        "expected_responses": expected_rows,
        "protocol": protocol_payload,
        "protocol_hash": protocol_hash,
        "metrics": metrics,
        "response_tokens": summarize_numbers(response_tokens),
        "response_chars": summarize_numbers(response_chars),
        "evaluation_seconds": evaluation_seconds,
        "generation_file": str(output_paths["generated"].resolve()),
        "evaluated_file": str(output_paths["evaluated"].resolve()),
        "problem_metrics_file": str(output_paths["problems"].resolve()),
        "recovery": {**recovery, "final": final_recovery},
        "host": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
        "verification_method": TRAINING_REWARD_VERIFICATION_METHOD,
        "math_verify_available": True,
        "hard_verification_timeout_seconds": hard_timeout or None,
        "hard_verification_timeouts": verifier.timeouts if verifier is not None else 0,
        "generation_eos_token_ids": eos_ids,
    }
    atomic_write_json(output_paths["summary"], summary)
    atomic_write_json(
        output_paths["progress"],
        {
            "updated_at_utc": utc_now(),
            "dataset_name": args.dataset_name,
            "shard_index": args.shard_index,
            "num_shards": args.num_shards,
            "state": "complete",
            "groups_complete": len(shard_rows),
            "groups_total": len(shard_rows),
            "responses_complete": expected_rows,
            "responses_total": expected_rows,
            "protocol_hash": protocol_hash,
            "metrics": metrics,
        },
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary


def validate_args(args: argparse.Namespace) -> None:
    if args.samples_per_prompt < 1:
        raise ValueError("--samples-per-prompt must be positive")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard index/count")
    if args.problem_chunk_size < 1:
        raise ValueError("--problem-chunk-size must be positive")
    if args.temperature <= 0:
        raise ValueError("This pass@k evaluator requires stochastic temperature > 0")
    if args.max_new_tokens >= args.max_model_len:
        raise ValueError("--max-new-tokens must be smaller than --max-model-len")
    if args.dist_init_port is not None and not 1024 <= args.dist_init_port <= 65535:
        raise ValueError("--dist-init-port must be between 1024 and 65535")


def main() -> None:
    args = parse_args()
    validate_args(args)
    output_paths = paths_for_shard(args)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    dataset_rows = read_dataset(args.dataset)
    shard_rows = [
        (index, row)
        for index, row in enumerate(dataset_rows)
        if index % args.num_shards == args.shard_index
    ]
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
        local_files_only=True,
    )
    eos_ids = resolve_eos_token_ids(args.model, tokenizer)
    dataset_hash = sha256_file(args.dataset)
    protocol_payload = protocol(args, eos_ids, dataset_hash)
    protocol_hash = sha256_json(protocol_payload)
    atomic_write_json(
        output_paths["args"],
        {
            **vars(args),
            "started_at_utc": utc_now(),
            "host": socket.gethostname(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
            "protocol": protocol_payload,
            "protocol_hash": protocol_hash,
            "shard_problem_count": len(shard_rows),
            "shard_problem_indices": [index for index, _ in shard_rows],
        },
    )
    print(
        f"Starting {args.dataset_name} shard {args.shard_index}/{args.num_shards}: "
        f"{len(shard_rows)} problems x {args.samples_per_prompt} samples, "
        f"protocol={protocol_hash[:12]}",
        flush=True,
    )

    recovery: dict[str, Any] = {}
    if not args.skip_generation:
        recovery = generate(
            args,
            shard_rows,
            tokenizer,
            eos_ids,
            protocol_hash,
            output_paths,
        )
    if not args.skip_evaluation:
        evaluate(
            args,
            shard_rows,
            eos_ids,
            protocol_payload,
            protocol_hash,
            output_paths,
            recovery,
        )


if __name__ == "__main__":
    main()
