"""Auditable teacher feedback and SFT-prompt injection for iterative UDRL.

Verifier judgments remain archived; suspected false negatives and unassessable
rollouts are excluded with a reason before preparing wrong-only training batches.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ALL_COMPLETED, FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MODEL_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
WRONG_TAG = (
    "Here is an incorrect way to solve it. The solution may have one or more incorrect steps:"
)
CRITIQUE_TAG = "Here is an incorrect way to solve it. The solution may have one or more incorrect steps. Feedback of why it was incorrect:"
CORRECT_TAG = "Here is a correct way to solve it. The solution has correct steps:"
PROMPT_VERSION = "teacher_critique_v9_skip_unassessable"


class TeacherSkip(RuntimeError):
    """A teacher judgment that must be excluded from wrong-only SFT."""

    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason = reason


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                yield number, json.loads(line)


def token_ids(tokenizer: Any, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def gold_budget(gold_dataset: Path, tokenizer: Any) -> dict[str, Any]:
    """Mean gold-solution token length over unique questions, rounded down."""
    seen: set[str] = set()
    lengths: list[int] = []
    for number, row in jsonl(gold_dataset):
        problem = str(row.get("problem") or row.get("question") or "").strip()
        solution = str(
            row.get("solution") or row.get("gold_solution") or row.get("human_solution") or ""
        ).strip()
        if not problem or not solution:
            raise ValueError(f"gold dataset row {number}: missing problem or solution")
        if problem in seen:
            continue
        seen.add(problem)
        lengths.append(len(token_ids(tokenizer, solution)))
    if not lengths:
        raise ValueError("gold dataset contains no solutions")
    mean = sum(lengths) / len(lengths)
    return {
        "questions": len(lengths),
        "mean_gold_tokens": mean,
        "critique_token_limit": max(1, int(mean)),
        "gold_dataset_sha256": sha256(gold_dataset),
    }


def teacher_messages(row: dict[str, Any], limit: int) -> list[dict[str, str]]:
    outcome = row.get("outcome")
    if outcome not in {"wrong", "correct"}:
        raise ValueError(f"unknown verified outcome: {outcome!r}")
    instruction = (
        "You are an expert mathematics critic. The external verifier has already labeled "
        "the candidate solution. Check that label rather than inventing an error. Give a concise overall "
        "assessment of why the candidate is wrong or correct. For a wrong solution, "
        "summarize the main mathematical mistakes or unsupported inferences and how "
        "they affect the argument; acknowledge valid reasoning when useful. For a "
        "correct solution, summarize the key valid steps and why they establish the "
        "result. Verify each claim against the candidate and problem before writing. "
        "Prioritize the issues that explain the verified outcome; do not write a replacement "
        "solution. Never calculate or state the corrected value of the quantity the "
        "problem asks for, even when explaining a local error; do not give a corrected "
        "final value, quote the gold solution, or mention verifier metadata. Return only JSON with "
        "string keys status, critique, and reason. Use status=ok with a substantive critique "
        "when you can justify the label. If the candidate is actually correct despite a wrong "
        "label, use status=false_negative, an empty critique, and a brief reason. If you cannot "
        "reliably explain the outcome, use status=unassessable, an empty critique, and a brief reason. "
        f"Aim for at most {max(32, int(limit * 0.85))} tokens; "
        f"the strict critique limit is {limit} tokens."
    )
    user = (
        f"Problem:\n{row['problem']}\n\n"
        f"Candidate solution:\n{row['completion']}\n\n"
        f"Verified label: {outcome}\n\n"
        f"Gold solution for checking only (do not copy):\n{row.get('gold_solution') or ''}"
    )
    return [{"role": "system", "content": instruction}, {"role": "user", "content": user}]


def request_json(url: str, payload: dict[str, Any] | None, timeout: int) -> dict[str, Any]:
    endpoint = url.rstrip("/")
    if payload is None:
        endpoint += "/models"
        request = Request(endpoint, headers={"Accept": "application/json"})
    else:
        endpoint += "/chat/completions"
        request = Request(
            endpoint,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def preflight(url: str, model: str = MODEL_ID) -> None:
    endpoints = [item.strip() for item in url.split(",") if item.strip()]
    if not endpoints:
        raise ValueError("At least one teacher endpoint is required")
    for endpoint in endpoints:
        models = request_json(endpoint, None, 20).get("data", [])
        names = {item.get("id") for item in models if isinstance(item, dict)}
        if model not in names:
            raise RuntimeError(
                f"Teacher endpoint {endpoint} does not advertise pinned model {model}; found {names}"
            )


def parse_critique(response: dict[str, Any], tokenizer: Any, limit: int) -> tuple[str, int]:
    choices = response.get("choices") or []
    if not choices:
        raise ValueError("teacher returned no choices")
    if choices[0].get("finish_reason", "stop") != "stop":
        raise ValueError("teacher completion did not finish normally")
    content = choices[0].get("message", {}).get("content")
    if not isinstance(content, str):
        raise ValueError("teacher returned no message content")
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content).strip()
    try:
        result = json.loads(content)
        status = result.get("status", "ok")
        if status in {"false_negative", "unassessable"}:
            raise TeacherSkip("teacher_" + status, str(result.get("reason") or status))
        if status != "ok":
            raise ValueError(f"unknown teacher status: {status!r}")
        critique = result["critique"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError("teacher response is not the required critique JSON") from exc
    if not isinstance(critique, str):
        raise ValueError("critique is not a string")
    critique = " ".join(critique.split())
    if not critique or "<|" in critique or "|>" in critique:
        raise ValueError("empty or unsafe critique")
    tokens = len(token_ids(tokenizer, critique))
    if tokens > limit:
        raise ValueError(f"critique has {tokens} tokens; limit is {limit}")
    return critique, tokens


def critique_row(
    url: str,
    model: str,
    row: dict[str, Any],
    tokenizer: Any,
    limit: int,
    timeout: int,
    attempts: int,
) -> tuple[str, int]:
    endpoints = [item.strip() for item in url.split(",") if item.strip()]
    if not endpoints:
        raise ValueError("At least one teacher endpoint is required")
    key = str(row.get("id") or row["problem"])
    endpoint_index = int(hashlib.sha256(key.encode()).hexdigest(), 16) % len(endpoints)
    payload = {
        "model": model,
        "messages": teacher_messages(row, limit),
        "temperature": 0.2,
        "top_p": 1.0,
        "max_tokens": 2048,
        "stream": False,
        "reasoning_effort": "low",
        "chat_template_kwargs": {"thinking": True},
    }
    last_error: Exception | None = None
    for attempt in range(attempts):
        # Hard problems can spend all 2,048 completion tokens in hidden reasoning.
        # Retry with more room, without relaxing the visible critique-token cap.
        payload["max_tokens"] = min(8192, 2048 * (2**attempt))
        try:
            endpoint = endpoints[(endpoint_index + attempt) % len(endpoints)]
            return parse_critique(request_json(endpoint, payload, timeout), tokenizer, limit)
        except (ValueError, HTTPError, URLError, TimeoutError) as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(min(8, 2**attempt))
    raise RuntimeError(f"teacher row {key} failed after {attempts} attempts: {last_error}")


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            json.dump(value, output, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def annotate(
    input_path: Path,
    output_path: Path,
    gold_dataset: Path,
    tokenizer: Any,
    url: str,
    model: str = MODEL_ID,
    attempts: int = 3,
    timeout: int = 600,
) -> dict[str, Any]:
    """Durably retain valid critiques, log per-row skips, and publish retained rows."""
    if input_path.resolve() == output_path.resolve():
        raise ValueError("input and output must differ")
    budget = gold_budget(gold_dataset, tokenizer)
    fingerprint = {
        "source_sha256": sha256(input_path),
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "budget": budget,
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    if output_path.is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("complete") and manifest.get("fingerprint") == fingerprint:
            if sha256(output_path) != manifest.get("sha256"):
                raise RuntimeError("completed critique artifact hash mismatch")
            return manifest
        raise RuntimeError("existing critique artifact has a different source/configuration")
    preflight(url, model)
    ledger = output_path.with_suffix(".ledger.jsonl")
    skips_path = output_path.with_suffix(".skipped.jsonl")
    state = output_path.with_suffix(".ledger_state.json")
    migration_path = output_path.with_suffix(".ledger_migration.json")
    legacy_prompt_version = PROMPT_VERSION
    if ledger.exists():
        previous = json.loads(state.read_text()) if state.exists() else {}
        if previous != fingerprint and previous == {
            **fingerprint,
            "prompt_version": "teacher_critique_v8",
        }:
            # Explicitly preserve already validated v8 critiques on this untrained run.
            atomic_json(
                migration_path,
                {
                    "from_fingerprint": previous,
                    "to_fingerprint": fingerprint,
                    "reason": "user-approved skip policy",
                    "legacy_rows": sum(1 for _ in jsonl(ledger)),
                },
            )
            atomic_json(state, fingerprint)
        elif previous != fingerprint:
            raise RuntimeError(
                "existing partial teacher ledger has a different source/configuration"
            )
    else:
        atomic_json(state, fingerprint)
    if migration_path.exists():
        migration = json.loads(migration_path.read_text())
        if migration["to_fingerprint"] != fingerprint:
            raise RuntimeError("teacher ledger migration configuration mismatch")
        legacy_prompt_version = migration["from_fingerprint"]["prompt_version"]
    cached: dict[str, dict[str, Any]] = {}
    for _, item in jsonl(ledger) if ledger.exists() else []:
        cached[item["id"]] = item
    skipped = {item["id"]: item for _, item in jsonl(skips_path)} if skips_path.exists() else {}
    if set(cached) & set(skipped):
        raise RuntimeError("teacher ledger marks the same row both retained and skipped")
    workers = int(os.environ.get("TEACHER_WORKERS", "8"))
    if not 1 <= workers <= 64:
        raise ValueError("TEACHER_WORKERS must be between 1 and 64")
    rows = 0
    seen_ids: set[str] = set()
    progress_path = output_path.with_suffix(".progress.json")
    with (
        ledger.open("a", encoding="utf-8") as log,
        skips_path.open("a", encoding="utf-8") as skip_log,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        pending: dict[Any, str] = {}

        def flush(wait_all: bool = False) -> None:
            completed, _ = wait(pending, return_when=ALL_COMPLETED if wait_all else FIRST_COMPLETED)
            for future in completed:
                key = pending.pop(future)
                try:
                    critique, tokens = future.result()
                except Exception as exc:
                    # Row-level teacher failures are exclusions, never fabricated feedback.
                    item = {
                        "id": key,
                        "reason": getattr(exc, "reason", "teacher_analysis_failed"),
                        "detail": str(exc),
                        "error_type": type(exc).__name__,
                        "prompt_version": PROMPT_VERSION,
                        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    skip_log.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
                    skip_log.flush()
                    os.fsync(skip_log.fileno())
                    skipped[key] = item
                    print(f"teacher_skip id={key} reason={item['reason']}", flush=True)
                else:
                    item = {
                        "id": key,
                        "critique": critique,
                        "tokens": tokens,
                        "prompt_version": PROMPT_VERSION,
                    }
                    log.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
                    log.flush()
                    os.fsync(log.fileno())
                    cached[key] = item
                if (len(cached) + len(skipped)) % 32 == 0:
                    atomic_json(
                        progress_path,
                        {
                            "retained": len(cached),
                            "skipped": len(skipped),
                            "processed": len(cached) + len(skipped),
                            "complete": False,
                            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                        },
                    )
            if wait_all or (len(cached) + len(skipped)) % 128 == 0:
                print(f"teacher_progress retained={len(cached)} skipped={len(skipped)}", flush=True)

        for line, row in jsonl(input_path):
            if row.get("outcome") != "wrong" or row.get("udrl_trainable_recommended") is not True:
                raise ValueError(f"source row {line}: expected verified trainable wrong target")
            key = str(row.get("id") or "")
            if not key or key in seen_ids:
                raise ValueError(f"source row {line}: missing or duplicate stable id")
            seen_ids.add(key)
            rows += 1
            if key in cached or key in skipped:
                continue
            pending[
                pool.submit(
                    critique_row,
                    url,
                    model,
                    row,
                    tokenizer,
                    budget["critique_token_limit"],
                    timeout,
                    attempts,
                )
            ] = key
            if len(pending) >= workers * 4:
                flush()
        if pending:
            flush(wait_all=True)
    if set(cached) | set(skipped) != seen_ids:
        raise RuntimeError("teacher retained/skipped ledgers do not partition the source IDs")
    if not cached:
        raise RuntimeError("No valid teacher critiques remain; refusing to train on empty data")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{output_path.name}.", dir=output_path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            for _, row in jsonl(input_path):
                if row["id"] in skipped:
                    continue
                record = cached[row["id"]]
                row["teacher_critique"] = record["critique"]
                row["teacher_critique_tokens"] = record["tokens"]
                row["teacher_model"] = model
                row["teacher_prompt_version"] = record.get("prompt_version", legacy_prompt_version)
                output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, output_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    manifest = {
        "complete": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "fingerprint": fingerprint,
        "rows": len(cached),
        "source_rows": rows,
        "skipped_rows": len(skipped),
        "skips_path": str(skips_path),
        "skips_sha256": sha256(skips_path),
        "path": str(output_path),
        "sha256": sha256(output_path),
        "teacher_url": url,
        "max_critique_tokens": budget["critique_token_limit"],
    }
    atomic_json(manifest_path, manifest)
    atomic_json(
        progress_path,
        {
            "retained": len(cached),
            "skipped": len(skipped),
            "processed": rows,
            "complete": True,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    return manifest


def inject(
    prepared_path: Path,
    annotated_path: Path,
    output_path: Path,
    tokenizer: Any,
    max_seq_length: int,
) -> dict[str, Any]:
    """Replace only UDRL prompt tokens; response tokens and loss masks stay identical."""
    critique_by_id = {row["id"]: row["teacher_critique"] for _, row in jsonl(annotated_path)}
    if not critique_by_id:
        raise ValueError("annotated source is empty")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{output_path.name}.", dir=output_path.parent)
    count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            for line, record in jsonl(prepared_path):
                meta = record["metadata"]
                key = meta["source_id"]
                if key not in critique_by_id or meta["outcome"] != "wrong":
                    raise ValueError(f"prepared row {line}: missing wrong-target critique")
                critique = critique_by_id[key]
                old_prompt_ids = int(meta["prompt_token_count"])
                old_tokens = meta["tokens"]
                response = old_tokens[old_prompt_ids:]
                base_prompt = record["prompt"].rstrip("\n")
                if not base_prompt.endswith(WRONG_TAG):
                    raise ValueError(f"prepared row {line}: expected baseline wrong tag")
                prompt = base_prompt[: -len(WRONG_TAG)] + CRITIQUE_TAG + " " + critique + "\n"
                prompt_ids = token_ids(tokenizer, prompt)
                tokens = prompt_ids + response
                if len(tokens) > max_seq_length:
                    raise ValueError(
                        f"prepared row {line}: {len(tokens)} tokens exceeds max {max_seq_length}; no target truncated"
                    )
                if len(response) != int(meta["response_length"]):
                    raise ValueError(f"prepared row {line}: response length mismatch")
                record["prompt"] = prompt
                meta["tokens"] = tokens
                meta["prompt_token_count"] = len(prompt_ids)
                meta["total_length"] = len(tokens)
                meta["outcome_tag"] = CRITIQUE_TAG + " " + critique
                meta["teacher_critique"] = critique
                output.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                count += 1
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, output_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return {
        "rows": count,
        "path": str(output_path),
        "sha256": sha256(output_path),
        "source_prepared_sha256": sha256(prepared_path),
        "source_annotated_sha256": sha256(annotated_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["budget", "annotate", "preflight"])
    parser.add_argument("--gold-dataset")
    parser.add_argument("--tokenizer")
    parser.add_argument("--input")
    parser.add_argument("--output")
    parser.add_argument("--url")
    parser.add_argument("--model", default=MODEL_ID)
    args = parser.parse_args()
    if args.command == "preflight":
        preflight(args.url, args.model)
        print(f"teacher endpoint ready: {args.model}")
        return
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    if args.command == "budget":
        print(json.dumps(gold_budget(Path(args.gold_dataset), tokenizer), indent=2))
    else:
        print(
            json.dumps(
                annotate(
                    Path(args.input),
                    Path(args.output),
                    Path(args.gold_dataset),
                    tokenizer,
                    args.url,
                    args.model,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
