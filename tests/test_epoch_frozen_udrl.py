from __future__ import annotations

from ifm_miles.paths import (
    PROJECT_ROOT as PORTABLE_PROJECT_ROOT,
    STORAGE_ROOT as PORTABLE_STORAGE_ROOT,
    DATA_ROOT as PORTABLE_DATA_ROOT,
    RUNTIME_PYTHON as PORTABLE_RUNTIME_PYTHON,
)

from argparse import Namespace
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from transformers import AutoTokenizer

from miles.utils.types import Sample

from ifm_miles.miles_runtime.epoch_frozen_udrl import (
    _read_cache,
    build_aux_samples,
    epoch_slot,
)
from ifm_miles.miles_runtime.prompts import INSTRUCT_SYSTEM_PROMPT


MODEL = os.environ.get(
    "UDRL_TEST_MODEL", str(PORTABLE_STORAGE_ROOT / "models/Qwen3-4B-Instruct-2507")
)
WRONG_TAG = (
    "Here is an incorrect way to solve it. The solution may have one or more incorrect steps:"
)


def _fixture(tmp_path: Path, *, count: int = 13):
    dataset = tmp_path / "train.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    source = tmp_path / "wrong.jsonl"
    rows = [
        {
            "id": f"train:{i}:0:wrong",
            "outcome": "wrong",
            "udrl_trainable_recommended": True,
            "udrl_recommended_exclusion_reasons": [],
            "mask_terminal_eos": True,
            "problem": f"What is {i}+1?",
            "completion": f"The answer is {i + 2}.",
        }
        for i in range(count)
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest = tmp_path / "MANIFEST.json"
    manifest.write_text(
        json.dumps(
            {
                "complete": True,
                "protocol": {
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "samples_per_prompt": 2,
                    "max_new_tokens": 64,
                    "dataset": str(dataset),
                },
                "artifacts": {
                    "offline_udrl_wrong_trainable": {
                        "path": str(source),
                        "rows": count,
                        "sha256": digest,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    ready = tmp_path / "READY.json"
    ready.write_text(
        json.dumps(
            {
                "epoch": 1,
                "source_checkpoint_iteration": -1,
                "manifest_path": str(manifest),
                "rows": count,
                "sha256": digest,
            }
        ),
        encoding="utf-8",
    )
    return dataset, ready


def test_cache_assigns_every_eligible_row_once_and_rejects_wrong_provenance(tmp_path):
    dataset, ready = _fixture(tmp_path)
    cache = _read_cache(str(ready), 1, 32, 42, 1.0, 0.95, 2, 64, str(dataset), -1)
    assigned = [index for indices in cache.slots.values() for index in indices]
    assert sorted(assigned) == list(range(13))
    assert max(cache.slots) < 32
    with pytest.raises(ValueError, match="provenance"):
        _read_cache(str(ready), 1, 32, 42, 1.0, 0.95, 2, 64, str(dataset), 0)


@pytest.mark.skipif(
    not Path(MODEL).is_dir(), reason="Requires a local Qwen tokenizer; set UDRL_TEST_MODEL"
)
def test_epoch_slot_boundary_and_offline_assistant_prefill(tmp_path, monkeypatch):
    dataset, ready = _fixture(tmp_path, count=1)
    cache = _read_cache(str(ready), 1, 32, 42, 1.0, 0.95, 2, 64, str(dataset), -1)
    config = {
        "run": {"seed": 42},
        "rollout": {"batch_size": 4, "samples_per_prompt": 2},
        "training": {"rollouts_per_epoch": 4, "num_epochs": 2, "max_seq_length": 512},
        "model": {"prompt_mode": "instruct"},
        "objective": {
            "kind": "grpo_udrl",
            "udrl": {
                "wrong_tag": WRONG_TAG,
                "min_target_tokens": 1,
            },
        },
    }
    assert epoch_slot(config, 31) == (1, 31, 32)
    assert epoch_slot(config, 32) == (2, 0, 32)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    monkeypatch.setattr("ifm_miles.miles_runtime.settings.runtime_config", lambda args: config)
    monkeypatch.setattr(
        "ifm_miles.miles_runtime.epoch_frozen_udrl.compute_prompt_ids_from_sample",
        lambda state, sample: tokenizer.encode(sample.prompt, add_special_tokens=False),
    )
    input = SimpleNamespace(args=Namespace(), state=SimpleNamespace(tokenizer=tokenizer))
    source = Sample(index=0, group_index=0, rollout_id=0, weight_versions=[])
    aux = build_aux_samples(input, source, cache, 0)
    assert len(aux) == 1
    assert aux[0].prompt.startswith("<|im_start|>system\n" + INSTRUCT_SYSTEM_PROMPT)
    assert aux[0].prompt.endswith(WRONG_TAG + "\n")
    assert aux[0].tokens[-1] == tokenizer.eos_token_id
    assert aux[0].loss_mask[-1] == 0
    assert aux[0].train_metadata["ifm_sample_role"] == "mentor_sft_aux"
    assert aux[0].train_metadata["ifm_udrl_source_id"] == "train:0:0:wrong"
