from __future__ import annotations

import pytest
import time

from argparse import Namespace

import ifm_miles.eval_math_passk_sglang as evaluator
from ifm_miles.eval_math_passk_sglang import BoundedVerifier, protocol, sampling_seed_index
from ifm_miles.miles_runtime.prompts import INSTRUCT_SYSTEM_PROMPT


def test_protocol_records_exact_instruct_system_prompt() -> None:
    args = Namespace(
        model="/model",
        dataset="/dataset.jsonl",
        samples_per_prompt=16,
        max_new_tokens=2048,
        max_model_len=4096,
        dtype="bfloat16",
        temperature=1.0,
        top_p=0.95,
        top_k=-1,
        prompt_mode="instruct",
        seed=42,
        seed_index_field=None,
        mem_fraction_static=0.85,
        max_total_tokens=262144,
        max_running_requests=64,
        disable_cuda_graph=False,
    )

    payload = protocol(args, [151643, 151645], "dataset-sha")

    assert payload["system_prompt"] == INSTRUCT_SYSTEM_PROMPT
    assert payload["max_new_tokens"] == 2048
    assert payload["temperature"] == 1.0
    assert payload["top_p"] == 0.95


def test_sampling_seed_index_defaults_to_local_dataset_index() -> None:
    assert sampling_seed_index({}, 7, None) == 7


def test_sampling_seed_index_supports_filtered_dataset_provenance() -> None:
    assert sampling_seed_index({"source_dataset_index": "225"}, 0, "source_dataset_index") == 225


@pytest.mark.parametrize(
    "row",
    [{}, {"source_dataset_index": "not-an-index"}, {"source_dataset_index": -1}],
)
def test_sampling_seed_index_rejects_invalid_provenance(row: dict) -> None:
    with pytest.raises(ValueError):
        sampling_seed_index(row, 0, "source_dataset_index")


def _hanging_verification_worker(connection) -> None:
    connection.recv()
    time.sleep(60)


def test_bounded_verifier_preserves_normal_check() -> None:
    verifier = BoundedVerifier(10)
    try:
        check = verifier.check(
            {"gold_answer": "2", "student_solution": r"Final Answer: $\boxed{2}$"}
        )
        assert check["final_answer_correct"] or check["fallback_normalized_answer_match"]
        assert verifier.timeouts == 0
    finally:
        verifier.close()


def test_bounded_verifier_times_out_and_keeps_exact_fallback(monkeypatch) -> None:
    monkeypatch.setattr(evaluator, "_verification_worker", _hanging_verification_worker)
    verifier = BoundedVerifier(1)
    try:
        check = verifier.check(
            {"gold_answer": "2", "student_solution": r"Final Answer: $\boxed{2}$"}
        )
        assert verifier.timeouts == 1
        assert check["fallback_exact_answer_match"]
        assert "hard timeout" in check["verification_error"]
    finally:
        verifier.close()
