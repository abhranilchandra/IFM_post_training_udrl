from __future__ import annotations

import json
import sys

from ifm_miles.prepare_online_prompts import main


def test_custom_keys_and_original_line_numbers_survive_random_sampling(tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    output = tmp_path / "prompts.jsonl"
    rows = [{"question": f"question {index}", "answer": index} for index in range(5)]
    source.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_online_prompts",
            "--input-jsonl",
            str(source),
            "--output-jsonl",
            str(output),
            "--limit",
            "3",
            "--sample-mode",
            "random",
            "--seed",
            "7",
            "--input-key",
            "question",
            "--metadata-key",
            "payload",
        ],
    )

    main()

    prepared = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(prepared) == 3
    assert all(set(row) == {"question", "payload"} for row in prepared)
    for row in prepared:
        original_index = int(row["question"].split()[-1])
        assert row["payload"]["source_line_index"] == original_index + 1
