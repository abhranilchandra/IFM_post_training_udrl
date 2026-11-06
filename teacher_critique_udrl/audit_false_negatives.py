"""Conservative, row-level audit of angle-unit false negatives before teacher SFT.

The original verifier label and source file remain unchanged. Only individually
reviewed rows with equivalent final angles and two valid-derivation assessments
are classified as audited false negatives. Failed/disputed audits are also
excluded under the user's skip policy, with a separate reason.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from .teacher_feedback import MODEL_ID, atomic_json, jsonl, request_json, sha256

AUDIT_VERSION = "angle_equivalence_independent_teacher_v1"
DEGREE = re.compile(r"(\d+)\s*\^\s*\{?\s*\\circ\s*\}?")
PI_FRACTION = re.compile(r"\\(?:dfrac|tfrac|frac)\s*\{\s*\\pi\s*\}\s*\{\s*(\d+)\s*\}")
PI_SLASH = re.compile(r"\\pi\s*/\s*(\d+)")
AUDIT_SYSTEM = (
    "Independently audit whether the candidate solution is mathematically valid. "
    "Do not assume that a machine-assigned label is correct. Check the final "
    "answer for equivalent angle units and inspect the derivation for genuine "
    "errors. If you cannot find a real error, say valid=true; do not invent one. "
    "Return ONLY JSON with boolean valid and brief string reason (at most 100 words)."
)


def equivalent_angle_candidate(row: dict[str, Any]) -> str | None:
    """Narrow candidate screen; no row is excluded on this screen alone."""
    predicted = str(row.get("predicted_answer") or "").strip()
    gold = str(row.get("gold_answer") or "")
    match = DEGREE.fullmatch(predicted)
    if not match:
        return None
    degree = Fraction(int(match.group(1)), 1)
    if any(degree == Fraction(int(m.group(1)), 1) for m in DEGREE.finditer(gold)):
        return "same_degree_value"
    denominators = [int(m.group(1)) for m in PI_FRACTION.finditer(gold)]
    denominators += [int(m.group(1)) for m in PI_SLASH.finditer(gold)]
    if any(n and degree == Fraction(180, n) for n in denominators):
        return "degree_radian_equivalence"
    return None


def independent_review(row: dict[str, Any], endpoint: str) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": AUDIT_SYSTEM},
        {
            "role": "user",
            "content": "Problem:\n"
            + row["problem"]
            + "\n\nCandidate solution:\n"
            + row["completion"]
            + "\n\nGold solution for checking:\n"
            + str(row.get("gold_solution") or ""),
        },
    ]
    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 4096,
        "stream": False,
        "reasoning_effort": "low",
        "chat_template_kwargs": {"thinking": True},
    }
    for max_tokens in (4096, 8192):
        payload["max_tokens"] = max_tokens
        response = request_json(endpoint, payload, 600)
        choice = (response.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content") or ""
        if choice.get("finish_reason") == "length" and not content:
            continue
        try:
            verdict = json.loads(content)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"independent audit returned invalid JSON for {row['id']}") from exc
        if not isinstance(verdict.get("valid"), bool) or not isinstance(verdict.get("reason"), str):
            raise RuntimeError(f"independent audit returned invalid verdict for {row['id']}")
        if not verdict["reason"].strip() or choice.get("finish_reason") != "stop":
            raise RuntimeError(f"independent audit did not finish for {row['id']}")
        return {
            "endpoint": endpoint,
            "valid": verdict["valid"],
            "reason": verdict["reason"].strip(),
            "usage": response.get("usage"),
        }
    raise RuntimeError(f"independent audit exhausted reasoning allowance for {row['id']}")


def audit_source(config: dict[str, Any], epoch: int, source: dict[str, Any]) -> dict[str, Any]:
    """Return an immutable filtered-source descriptor; fail closed on ambiguity."""
    if config.get("dataset_choice") != "omni":
        return source
    source_path = Path(source["path"])
    source_hash = sha256(source_path)
    if source_hash != source["sha256"]:
        raise RuntimeError(f"epoch {epoch}: source hash mismatch before audit")
    root = Path(config["run_root"]) / f"source_audits/epoch_{epoch:02d}"
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "MANIFEST.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        filtered = Path(manifest["filtered_path"])
        if (
            manifest.get("complete")
            and manifest.get("source_sha256") == source_hash
            and sha256(filtered) == manifest.get("filtered_sha256")
        ):
            return {
                **source,
                "path": str(filtered),
                "sha256": manifest["filtered_sha256"],
                "rows": manifest["kept_rows"],
                "wrong_rows": manifest["kept_rows"],
            }
        raise RuntimeError(f"epoch {epoch}: existing audit manifest conflicts with source")

    state_path = root / "STATE.json"
    state = {
        "source_sha256": source_hash,
        "audit_version": AUDIT_VERSION,
        "teacher_model": MODEL_ID,
    }
    if state_path.exists():
        if json.loads(state_path.read_text()) != state:
            raise RuntimeError(f"epoch {epoch}: existing audit ledger has different source/config")
    else:
        atomic_json(state_path, state)
    ledger_path = root / "individual_reviews.jsonl"
    cached = (
        {record["id"]: record for _, record in jsonl(ledger_path)} if ledger_path.exists() else {}
    )
    rows = [row for _, row in jsonl(source_path)]
    if len(rows) != source["rows"]:
        raise RuntimeError(f"epoch {epoch}: source row count mismatch")
    candidates = [
        (row, relation) for row in rows if (relation := equivalent_angle_candidate(row)) is not None
    ]
    urls = [u.strip() for u in str(config["teacher_url"]).split(",") if u.strip()]
    if candidates and len(urls) < 2:
        raise RuntimeError("independent false-negative audit requires two teacher replicas")

    def review(row: dict[str, Any], relation: str) -> dict[str, Any]:
        reviews = []
        for endpoint in urls[:2]:
            try:
                reviews.append(independent_review(row, endpoint))
            except Exception as exc:
                reviews.append(
                    {
                        "endpoint": endpoint,
                        "valid": None,
                        "reason": str(exc),
                        "error_type": type(exc).__name__,
                    }
                )
        verdicts = [item["valid"] for item in reviews]
        excluded = verdicts != [False, False]
        reason = (
            "audited_false_negative"
            if verdicts == [True, True]
            else "audit_failed_or_disagreed"
            if excluded
            else "verified_wrong"
        )
        return {
            "id": row["id"],
            "problem_id": row.get("problem_id"),
            "completion_sha256": hashlib.sha256(row["completion"].encode()).hexdigest(),
            "predicted_answer": row.get("predicted_answer"),
            "gold_answer": row.get("gold_answer"),
            "relation": relation,
            "excluded": excluded,
            "exclusion_reason": reason,
            "reviews": reviews,
        }

    pending = [(row, relation) for row, relation in candidates if row["id"] not in cached]
    with (
        ledger_path.open("a", encoding="utf-8") as handle,
        ThreadPoolExecutor(max_workers=8) as pool,
    ):
        futures = {pool.submit(review, row, relation): row["id"] for row, relation in pending}
        for future in as_completed(futures):
            record = future.result()
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            cached[record["id"]] = record
    if set(cached) != {row["id"] for row, _ in candidates}:
        raise RuntimeError(f"epoch {epoch}: audit ledger does not match candidate IDs")
    for row, relation in candidates:
        record = cached[row["id"]]
        if (
            record["completion_sha256"] != hashlib.sha256(row["completion"].encode()).hexdigest()
            or record["relation"] != relation
        ):
            raise RuntimeError(f"epoch {epoch}: audited row changed: {row['id']}")
    excluded = {key for key, record in cached.items() if record["excluded"]}
    if excluded:
        filtered = root / "filtered_wrong_trainable.jsonl"
        fd, temporary = tempfile.mkstemp(prefix=".filtered.", dir=root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as output:
                for row in rows:
                    if row["id"] not in excluded:
                        output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, filtered)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    else:
        filtered = source_path
    filtered_hash = sha256(filtered)
    manifest = {
        "complete": True,
        "audit_version": AUDIT_VERSION,
        "source_path": str(source_path),
        "source_sha256": source_hash,
        "source_rows": len(rows),
        "candidate_rows": len(candidates),
        "excluded_rows": len(excluded),
        "excluded_ids": sorted(excluded),
        "kept_rows": len(rows) - len(excluded),
        "filtered_path": str(filtered),
        "filtered_sha256": filtered_hash,
        "individual_reviews": str(ledger_path),
        "individual_reviews_sha256": sha256(ledger_path),
    }
    atomic_json(manifest_path, manifest)
    return {
        **source,
        "path": str(filtered),
        "sha256": filtered_hash,
        "rows": manifest["kept_rows"],
        "wrong_rows": manifest["kept_rows"],
    }
