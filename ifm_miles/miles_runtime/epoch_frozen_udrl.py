"""Deterministic, one-pass offline UDRL auxiliaries for joint GRPO updates.

An epoch's READY.json is published only after its verified train evaluation has
completed.  Missing or invalid caches stop generation; there is no online-UDRL
fallback.  Source sample indices assign every eligible cached target once.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any

from miles.rollout.generate_utils.generate_endpoint_utils import compute_prompt_ids_from_sample
from miles.utils.types import Sample

from ifm_miles.miles_runtime.prompts import actor_prompt, udrl_prompt


@dataclass(frozen=True)
class FrozenCache:
    epoch: int
    rows: tuple[dict[str, Any], ...]
    slots: dict[int, tuple[int, ...]]
    sha256: str
    source_checkpoint_iteration: int


def epoch_slot(config: dict[str, Any], sample_index: int) -> tuple[int, int, int]:
    rollout = config["rollout"]
    per_rollout = int(rollout["batch_size"]) * int(rollout["samples_per_prompt"])
    per_epoch = int(config["training"]["rollouts_per_epoch"]) * per_rollout
    if sample_index < 0 or per_epoch < 1:
        raise ValueError("Invalid source sample index or epoch size")
    epoch, slot = divmod(sample_index, per_epoch)
    epoch += 1
    if epoch > int(config["training"]["num_epochs"]):
        raise ValueError(f"Source sample {sample_index} exceeds configured epochs")
    return epoch, slot, per_epoch


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ready_path(config: dict[str, Any], epoch: int) -> Path:
    return Path(config["objective"]["udrl"]["cache_root"]) / f"epoch_{epoch:02d}" / "READY.json"


@lru_cache(maxsize=12)
def _read_cache(
    ready_name: str,
    epoch: int,
    per_epoch: int,
    seed: int,
    expected_temperature: float,
    expected_top_p: float,
    expected_samples: int,
    expected_response_cap: int,
    expected_dataset: str,
    expected_prev_iteration: int,
) -> FrozenCache:
    ready = json.loads(Path(ready_name).read_text(encoding="utf-8"))
    if (
        ready.get("epoch") != epoch
        or ready.get("source_checkpoint_iteration") != expected_prev_iteration
    ):
        raise ValueError(f"Epoch {epoch} cache has wrong checkpoint provenance: {ready_name}")
    manifest_path = Path(ready["manifest_path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("complete") is not True:
        raise ValueError(f"Incomplete epoch {epoch} UDRL manifest: {manifest_path}")
    protocol = manifest["protocol"]
    checks = {
        "temperature": (float(protocol["temperature"]), expected_temperature),
        "top_p": (float(protocol["top_p"]), expected_top_p),
        "samples_per_prompt": (int(protocol["samples_per_prompt"]), expected_samples),
        "max_new_tokens": (int(protocol["max_new_tokens"]), expected_response_cap),
        "dataset": (str(protocol["dataset"]), expected_dataset),
    }
    if any(actual != expected for actual, expected in checks.values()):
        raise ValueError(f"Epoch {epoch} cache protocol mismatch: {checks}")
    artifact = manifest["artifacts"]["offline_udrl_wrong_trainable"]
    source_path = Path(artifact["path"])
    if (
        int(artifact["rows"]) != int(ready["rows"])
        or artifact["sha256"] != ready["sha256"]
        or _sha256(source_path) != ready["sha256"]
    ):
        raise ValueError(f"Epoch {epoch} cache count or SHA-256 mismatch")
    rows: list[dict[str, Any]] = []
    ids: set[str] = set()
    with source_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if (
                row.get("outcome") != "wrong"
                or row.get("udrl_trainable_recommended") is not True
                or row.get("udrl_recommended_exclusion_reasons") != []
                or row.get("mask_terminal_eos") is not True
                or not str(row.get("completion") or "").strip()
            ):
                raise ValueError(f"Invalid trainable wrong row in {source_path}")
            row_id = str(row["id"])
            if row_id in ids:
                raise ValueError(f"Duplicate cache row ID {row_id}")
            ids.add(row_id)
            rows.append(row)
    if len(rows) != int(ready["rows"]) or not rows:
        raise ValueError(f"Epoch {epoch} cache is empty or has wrong row count")

    order = list(range(len(rows)))
    random.Random(seed + epoch).shuffle(order)
    slots: dict[int, list[int]] = {}
    for position, row_index in enumerate(order):
        slot = position * per_epoch // len(rows)
        slots.setdefault(slot, []).append(row_index)
    if sum(map(len, slots.values())) != len(rows):
        raise AssertionError("Frozen cache assignment lost rows")
    return FrozenCache(
        epoch,
        tuple(rows),
        {k: tuple(v) for k, v in slots.items()},
        ready["sha256"],
        expected_prev_iteration,
    )


async def cache_for_sample(config: dict[str, Any], sample_index: int) -> tuple[FrozenCache, int]:
    epoch, slot, per_epoch = epoch_slot(config, sample_index)
    ready_path = _ready_path(config, epoch)
    failure_path = ready_path.with_name("FAILED.json")
    timeout = int(config["objective"]["udrl"]["cache_wait_seconds"])
    deadline = time.monotonic() + timeout
    while not ready_path.is_file():
        if failure_path.is_file():
            raise RuntimeError(
                f"Epoch {epoch} cache builder failed: {failure_path.read_text()[:1000]}"
            )
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"No verified epoch {epoch} UDRL cache after {timeout}s: {ready_path}"
            )
        await asyncio.sleep(20)
    previous_iteration = (epoch - 1) * int(config["training"]["rollouts_per_epoch"]) - 1
    cache = _read_cache(
        str(ready_path),
        epoch,
        per_epoch,
        int(config["run"]["seed"]),
        float(config["rollout"]["temperature"]),
        float(config["rollout"]["top_p"]),
        int(config["rollout"]["samples_per_prompt"]),
        int(config["rollout"]["max_response_length"]),
        str(config["data"]["train_jsonl"]),
        previous_iteration,
    )
    return cache, slot


def build_aux_samples(input: Any, source: Sample, cache: FrozenCache, slot: int) -> list[Sample]:
    from ifm_miles.miles_runtime.settings import runtime_config

    config = runtime_config(input.args)
    tokenizer = input.state.tokenizer
    wrong_tag = config["objective"]["udrl"]["wrong_tag"]
    eos_id = tokenizer.eos_token_id
    if not isinstance(eos_id, int):
        raise ValueError("Offline UDRL requires an integer tokenizer EOS ID")
    result: list[Sample] = []
    for position, row_index in enumerate(cache.slots.get(slot, ())):
        row = cache.rows[row_index]
        prompt = udrl_prompt(
            actor_prompt(str(row["problem"]), config["model"]["prompt_mode"]),
            wrong_tag,
            model_prompt_mode=config["model"]["prompt_mode"],
            tokenizer=tokenizer,
            prompt_layout="offline_assistant_prefill",
        )
        prompt_ids = list(compute_prompt_ids_from_sample(input.state, Sample(prompt=prompt)))
        completion_ids = list(tokenizer.encode(row["completion"], add_special_tokens=False))
        tokens = [*prompt_ids, *completion_ids, eos_id]
        if len(tokens) > int(config["training"]["max_seq_length"]):
            raise ValueError(
                f"Offline UDRL target {row['id']} exceeds max_seq_length; refusing truncation"
            )
        if len(completion_ids) < int(config["objective"]["udrl"]["min_target_tokens"]):
            raise ValueError(f"Offline UDRL target {row['id']} became too short after tokenization")
        response_length = len(completion_ids) + 1
        source_index = int(source.index)
        aux = Sample(
            group_index=source.group_index,
            index=-((source_index + 1) * 1000 + position),
            rollout_id=source.rollout_id if source.rollout_id is not None else source_index,
            prompt=prompt,
            tokens=tokens,
            response=row["completion"],
            response_length=response_length,
            reward=0.0,
            loss_mask=[1] * len(completion_ids) + [0],
            rollout_log_probs=[0.0] * response_length,
            weight_versions=list(source.weight_versions),
            status=Sample.Status.COMPLETED,
        )
        aux.train_metadata = {
            "domain": "sft_synthetic",
            "ifm_training_variant": "grpo_udrl_epoch_frozen",
            "ifm_sample_role": "mentor_sft_aux",
            "ifm_grpo_group_index": source.group_index,
            "ifm_udrl_outcome": "wrong",
            "ifm_udrl_terminal_eos_masked": True,
            "ifm_udrl_active_target_tokens": len(completion_ids),
            "ifm_udrl_cache_epoch": cache.epoch,
            "ifm_udrl_cache_sha256": cache.sha256,
            "ifm_udrl_cache_rows": len(cache.rows),
            "ifm_udrl_source_id": row["id"],
        }
        aux.metadata = {
            "domain": "sft_synthetic",
            "ifm_sample_role": "mentor_sft_aux",
            "ifm_udrl_outcome": "wrong",
            "ifm_udrl_cache_epoch": cache.epoch,
            "ifm_udrl_source_id": row["id"],
            "ifm_source_sample_index": source_index,
        }
        result.append(aux)
    return result
