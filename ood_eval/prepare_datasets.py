"""Download pinned OOD math benchmarks and save raw HF, processed HF, and JSONL forms."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from datasets import Dataset, load_dataset
from huggingface_hub import hf_hub_download


SOURCES = {
    "aime_2024": {
        "repo": "Maxwell-Jia/AIME_2024",
        "revision": "8d88b2876a82a080e2f172cc9b25d0d9d2cb4792",
        "file": "aime_2024_problems.parquet",
        "rows": 30,
        "license": "mit",
    },
    "aime_2025": {
        "repo": "MathArena/aime_2025",
        "revision": "c94da77eb22bbd6439e62a323bec18493a421302",
        "file": "data/train-00000-of-00001.parquet",
        "rows": 30,
        "license": "cc-by-nc-sa-4.0",
    },
    "aime_2026": {
        "repo": "MathArena/aime_2026",
        "revision": "d2de22f3c656b4f56cf8981212186377d1e23bc3",
        "file": "data/train-00000-of-00001.parquet",
        "rows": 30,
        "license": "cc-by-nc-sa-4.0",
    },
    "hmmt_feb_2025": {
        "repo": "MathArena/hmmt_feb_2025",
        "revision": "6fdc4277120810ff75aa22d2d5489b91f7a262a1",
        "file": "data/train-00000-of-00001.parquet",
        "rows": 30,
        "license": "cc-by-nc-sa-4.0",
    },
    "hmmt_feb_2026": {
        "repo": "MathArena/hmmt_feb_2026",
        "revision": "02fba4f74d8e68e73e66a02d540fd979c05c274c",
        "file": "data/train-00000-of-00001.parquet",
        "rows": 33,
        "license": "cc-by-nc-sa-4.0",
    },
    "imo_answerbench": {
        "repo": "OpenEvals/IMO-AnswerBench",
        "revision": "c5ca5519eff2921c18f365385f858715f92d0ff0",
        "file": "data/train-00000-of-00001.parquet",
        "rows": 400,
        "license": "cc-by-4.0",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_problem(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def load_training_problems(path: Path | None) -> set[str]:
    if path is None:
        return set()
    result = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            problem = row.get("problem") or row.get("question")
            if not isinstance(problem, str) or not problem.strip():
                raise ValueError(f"Training row lacks a problem in {path}")
            result.add(normalized_problem(problem))
    return result


def source_fields(name: str, row: dict, source_index: int) -> dict:
    if name == "aime_2024":
        source_id = str(row["ID"])
        problem = row["Problem"]
        answer = row["Answer"]
        kinds: list[str] = []
        category = ""
        subcategory = ""
        contest_source = "AIME 2024"
    elif name == "imo_answerbench":
        source_id = str(row["Problem ID"])
        problem = row["Problem"]
        answer = row["Short Answer"]
        category = str(row.get("Category") or "")
        subcategory = str(row.get("Subcategory") or "")
        contest_source = str(row.get("Source") or "")
        kinds = [category] if category else []
    else:
        source_id = str(row["problem_idx"])
        problem = row["problem"]
        answer = row["answer"]
        kinds = [str(item) for item in (row.get("problem_type") or [])]
        category = ", ".join(kinds)
        subcategory = ""
        contest_source = name
    problem = str(problem).strip()
    answer = str(answer).strip()
    if not problem or not answer:
        raise ValueError(f"Empty problem or answer in {name} row {source_index}")
    record_id = source_id if name == "imo_answerbench" else f"{name}_{source_id}"
    source = SOURCES[name]
    return {
        "id": record_id,
        "problem": problem,
        "answer": answer,
        "gold_answer": answer,
        "subject": category,
        "problem_type": kinds,
        "source_dataset": source["repo"],
        "source_revision": source["revision"],
        "source_split": "train",
        "source_row_index": source_index,
        "source_problem_id": source_id,
        "source_subcategory": subcategory,
        "source_contest_source": contest_source,
        "source_license": source["license"],
        "answer_format": "integer" if re.fullmatch(r"[+-]?\d+", answer) else "symbolic_or_text",
    }


def normalize(name: str, source: Dataset) -> list[dict]:
    rows = [source_fields(name, dict(row), index) for index, row in enumerate(source)]
    if name == "aime_2024":

        def aime_key(row: dict) -> tuple[int, int]:
            match = re.fullmatch(r"2024-(I|II)-(\d+)", row["source_problem_id"])
            if not match:
                raise ValueError(f"Unexpected AIME 2024 ID: {row['source_problem_id']}")
            return (0 if match.group(1) == "I" else 1, int(match.group(2)))

        rows.sort(key=aime_key)
    if len(rows) != SOURCES[name]["rows"]:
        raise ValueError(f"{name}: expected {SOURCES[name]['rows']} rows, got {len(rows)}")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"{name}: duplicate IDs")
    return rows


def prepare_one(name: str, output: Path, training_problems: set[str]) -> dict:
    spec = SOURCES[name]
    raw_dir = output / "raw_hf_files" / name
    raw_dir.mkdir(parents=True, exist_ok=True)
    parquet = Path(
        hf_hub_download(
            repo_id=spec["repo"],
            filename=spec["file"],
            repo_type="dataset",
            revision=spec["revision"],
            local_dir=raw_dir,
        )
    )
    hf_hub_download(
        repo_id=spec["repo"],
        filename="README.md",
        repo_type="dataset",
        revision=spec["revision"],
        local_dir=raw_dir,
    )
    source = load_dataset("parquet", data_files={"train": str(parquet)}, split="train")
    rows = normalize(name, source)
    source_saved = output / "hf_raw" / name
    processed_saved = output / "hf_processed" / name
    jsonl = output / "jsonl" / f"{name}.jsonl"
    for path in (source_saved, processed_saved, jsonl):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    source_saved.parent.mkdir(parents=True, exist_ok=True)
    processed_saved.parent.mkdir(parents=True, exist_ok=True)
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    source.save_to_disk(str(source_saved))
    Dataset.from_list(rows).save_to_disk(str(processed_saved))
    with jsonl.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    report = {
        "name": name,
        "source_repo": spec["repo"],
        "source_url": f"https://huggingface.co/datasets/{spec['repo']}",
        "source_revision": spec["revision"],
        "source_split": "train",
        "source_license": spec["license"],
        "source_parquet": str(parquet),
        "source_parquet_sha256": sha256(parquet),
        "hf_raw": str(source_saved),
        "hf_processed": str(processed_saved),
        "jsonl": str(jsonl),
        "jsonl_sha256": sha256(jsonl),
        "rows": len(rows),
        "answer_formats": dict(Counter(row["answer_format"] for row in rows)),
        "exact_training_question_overlaps": sum(
            normalized_problem(row["problem"]) in training_problems for row in rows
        )
        if training_problems
        else None,
        "first_record": rows[0],
    }
    manifest_path = output / "manifests" / f"{name}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "datasets")
    parser.add_argument("--train-jsonl", type=Path)
    parser.add_argument("--dataset", choices=[*SOURCES, "all"], default="all")
    args = parser.parse_args()
    training_problems = load_training_problems(args.train_jsonl)
    names = SOURCES if args.dataset == "all" else [args.dataset]
    for name in names:
        report = prepare_one(name, args.output, training_problems)
        print(
            json.dumps(
                {
                    key: report[key]
                    for key in (
                        "name",
                        "rows",
                        "answer_formats",
                        "exact_training_question_overlaps",
                        "jsonl",
                    )
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
