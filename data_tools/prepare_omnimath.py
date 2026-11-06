#!/usr/bin/env python3
"""Prepare a reproducible, leakage-free 4,000/remaining Omni-MATH split."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re

from ifm_miles.paths import DATA_ROOT


ROOT = Path(__file__).resolve().parent
RAW = DATA_ROOT / "raw/omnimath/test.jsonl"
OUT = DATA_ROOT / "benchmarks"
SOURCE_REPO = "KbsdJames/Omni-MATH"
SOURCE_REVISION = "40ba231d8f16e29ecd40e6407e2c8640145a8f62"
SOURCE_SHA256 = "7c87be8ee41ac7c7a597ef5a5500e84bd2b639a85a06db3da7f69bf9a32ef168"
TRAIN_SIZE = 4000
SEED = 20260902


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def problem_key(problem: str) -> str:
    return re.sub(r"\s+", " ", problem).strip()


def primary_domain(domains: list[str]) -> str:
    if not domains:
        return "Unlabeled"
    pieces = [part.strip() for part in domains[0].split("->")]
    return pieces[1] if len(pieces) > 1 else pieces[0]


def write_jsonl_or_verify(path: Path, rows: list[dict]) -> None:
    content = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"Existing artifact differs; will not overwrite: {path}")
        return
    path.write_text(content, encoding="utf-8")


def write_json_or_verify(path: Path, value: dict) -> None:
    content = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"Existing artifact differs; will not overwrite: {path}")
        return
    path.write_text(content, encoding="utf-8")


def load_and_clean() -> tuple[list[dict], list[dict], int]:
    if sha256(RAW) != SOURCE_SHA256:
        raise ValueError("Pinned source checksum mismatch")
    raw_rows = [json.loads(line) for line in RAW.read_text(encoding="utf-8").splitlines()]
    if len(raw_rows) != 4428:
        raise ValueError(f"Expected 4,428 source rows, got {len(raw_rows)}")
    groups: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for index, row in enumerate(raw_rows):
        if not isinstance(row.get("problem"), str) or not row["problem"].strip():
            raise ValueError(f"Empty problem at source row {index}")
        if not isinstance(row.get("solution"), str) or not row["solution"].strip():
            raise ValueError(f"Empty solution at source row {index}")
        groups[problem_key(row["problem"])].append((index, row))

    kept: list[dict] = []
    excluded: list[dict] = []
    for group in groups.values():
        valid = [
            (index, row)
            for index, row in group
            if isinstance(row.get("answer"), str) and row["answer"].strip()
        ]
        for index, row in group:
            if (index, row) not in valid:
                excluded.append({"source_row_index": index, "reason": "missing_answer", **row})
        if not valid:
            continue
        answers = {re.sub(r"\s+", "", row["answer"]) for _, row in valid}
        if len(answers) > 1:
            for index, row in valid:
                excluded.append(
                    {"source_row_index": index, "reason": "conflicting_duplicate_answers", **row}
                )
            continue
        index, row = valid[0]
        kept.append(
            {
                "unique_id": f"omni_math_{index:05d}",
                "problem": row["problem"].strip(),
                "solution": row["solution"].strip(),
                "answer": row["answer"].strip(),
                "gold_answer": row["answer"].strip(),
                "type": primary_domain(row["domain"]),
                "subject": primary_domain(row["domain"]),
                "level": row["difficulty"],
                "difficulty": row["difficulty"],
                "domain": row["domain"],
                "source": row["source"],
                "source_dataset": SOURCE_REPO,
                "source_revision": SOURCE_REVISION,
                "source_split": "test",
                "source_row_index": index,
            }
        )
        for extra_index, extra_row in valid[1:]:
            excluded.append(
                {"source_row_index": extra_index, "reason": "duplicate_problem", **extra_row}
            )
    kept.sort(key=lambda row: row["source_row_index"])
    excluded.sort(key=lambda row: row["source_row_index"])
    return kept, excluded, len(raw_rows)


def stratum(row: dict) -> tuple[str, int]:
    return (row["type"], math.floor(row["difficulty"]))


def split(rows: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    test_size = len(rows) - TRAIN_SIZE
    if test_size <= 0:
        raise ValueError("Not enough clean rows for training and test")
    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        groups[stratum(row)].append(row)
    quotas = {key: len(group) * test_size / len(rows) for key, group in groups.items()}
    counts = {key: math.floor(quota) for key, quota in quotas.items()}
    remainders = sorted(groups, key=lambda key: (-(quotas[key] - counts[key]), key))
    for key in remainders[: test_size - sum(counts.values())]:
        counts[key] += 1

    rng = random.Random(seed)
    selected: set[str] = set()
    for key in sorted(groups):
        selected.update(row["unique_id"] for row in rng.sample(groups[key], counts[key]))
    train = [row for row in rows if row["unique_id"] not in selected]
    test = [row for row in rows if row["unique_id"] in selected]
    assert len(train) == TRAIN_SIZE and len(test) == test_size
    assert not (
        {problem_key(row["problem"]) for row in train}
        & {problem_key(row["problem"]) for row in test}
    )
    return train, test


def marginal(rows: list[dict], field: str) -> dict[str, int]:
    return dict(sorted(Counter(str(row[field]) for row in rows).items()))


def main() -> None:
    global RAW, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED, help=f"Split seed (default: {SEED})")
    parser.add_argument("--source", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument(
        "--download", action="store_true", help="Fetch the locked source revision if missing"
    )
    args = parser.parse_args()
    RAW, OUT = args.source, args.output
    if args.download and not RAW.is_file():
        from huggingface_hub import hf_hub_download

        downloaded = Path(
            hf_hub_download(
                repo_id=SOURCE_REPO,
                repo_type="dataset",
                revision=SOURCE_REVISION,
                filename="test.jsonl",
            )
        )
        RAW = downloaded
    rows, excluded, raw_count = load_and_clean()
    train, test = split(rows, args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    train_path = OUT / "omnimath_train_4000.jsonl"
    test_path = OUT / "omnimath_test_396.jsonl"
    excluded_path = OUT / "excluded_rows.jsonl"
    write_jsonl_or_verify(train_path, train)
    write_jsonl_or_verify(test_path, test)
    write_jsonl_or_verify(excluded_path, excluded)
    manifest = {
        "source_repo": SOURCE_REPO,
        "source_revision": SOURCE_REVISION,
        "source_split": "test",
        "source_sha256": SOURCE_SHA256,
        "source_rows": raw_count,
        "clean_unique_answered_rows": len(rows),
        "train_rows": len(train),
        "test_rows": len(test),
        "excluded_rows": len(excluded),
        "excluded_reasons": dict(sorted(Counter(row["reason"] for row in excluded).items())),
        "seed": args.seed,
        "stratification": "primary broad domain × floor(difficulty); proportional largest-remainder quotas; seeded sampling within each stratum",
        "train_primary_domains": marginal(train, "type"),
        "test_primary_domains": marginal(test, "type"),
        "train_difficulty_bins": dict(
            sorted(Counter(str(math.floor(row["difficulty"])) for row in train).items())
        ),
        "test_difficulty_bins": dict(
            sorted(Counter(str(math.floor(row["difficulty"])) for row in test).items())
        ),
        "train_sha256": sha256(train_path),
        "test_sha256": sha256(test_path),
        "excluded_sha256": sha256(excluded_path),
    }
    write_json_or_verify(OUT / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
