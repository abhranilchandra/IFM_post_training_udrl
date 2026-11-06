import json
from pathlib import Path

import pytest

from ifm_miles.prepare_gold_sft import build_record, prepare


class Tokenizer:
    eos_token_id = 999

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"


def test_gold_prompt_has_no_outcome_tag_and_supervises_eos():
    record = build_record({"problem": "1+1?", "solution": "1+1=2."}, Tokenizer(), 0, 4096)
    assert "Here is a correct way" not in record["prompt"]
    assert "Here is an incorrect way" not in record["prompt"]
    meta = record["metadata"]
    assert meta["tokens"][meta["prompt_token_count"] :] == list(b"1+1=2.") + [999]
    assert meta["loss_mask"] == [1] * meta["response_length"]
    assert meta["terminal_eos_masked"] is False


def test_gold_preparation_cycles_only_short_batch_tail_and_is_resumable(tmp_path: Path):
    source, output, summary = [
        tmp_path / name for name in ("gold.jsonl", "prepared.jsonl", "summary.json")
    ]
    source.write_text(
        "".join(
            json.dumps({"id": str(i), "problem": "p", "solution": f"solution {i}"}) + "\n"
            for i in range(3)
        )
    )
    result = prepare(source, output, summary, Tokenizer(), "test", 4096, 4)
    assert (result["source_rows"], result["output_rows"], result["reused_rows"]["gold"]) == (
        3,
        4,
        1,
    )
    assert prepare(source, output, summary, Tokenizer(), "test", 4096, 4) == result
    with pytest.raises(RuntimeError):
        prepare(source, output, summary, Tokenizer(), "test", 4096, 8)
