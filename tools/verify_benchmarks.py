"""Verify exact bytes and row counts of the bundled historical gold splits."""

from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def main():
    for record in json.loads((ROOT / "provenance/DATASET_LOCK.json").read_text()):
        path = ROOT / "data/benchmarks" / record["file"]
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = sum(1 for line in path.open() if line.strip())
        if actual != record["sha256"] or rows != record["rows"]:
            raise RuntimeError(f"Benchmark differs from historical input: {path}")
        print(f"OK {record['name']}: {rows} rows, sha256={actual}")


if __name__ == "__main__":
    main()
