import io
import json
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import pytest

from ifm_miles import eval_llm_judge as judge
from ifm_miles.math_passk import (
    atomic_write_json,
    atomic_write_jsonl,
    build_problem_metrics,
    summarize_problem_metrics,
)


def baseline(root: Path) -> Path:
    rows = []
    # Two complete groups: one symbolic success, then three symbolic failures.
    for i, (problem, correct, answer, finish) in enumerate(
        [
            (0, True, "2", "stop"),
            (0, False, "2.0", "length"),
            (1, False, "3", "stop"),
            (1, False, "3", "stop"),
        ]
    ):
        rows.append(
            {
                "dataset_index": problem,
                "sample_index": i % 2,
                "problem_id": str(problem),
                "problem": "1+1?" if problem == 0 else "2+2?",
                "gold_answer": "2" if problem == 0 else "4",
                "predicted_answer": answer,
                "generated_solution": "Some reasoning. Final answer: " + answer,
                "generated_token_count": 12,
                "sampling_seed": i,
                "finish_reason": {"type": finish},
                "correct": correct,
                "reward": float(correct),
                "final_answer_check": {"parsing_failure": False, "verification_error": None},
            }
        )
    problems = [build_problem_metrics(rows[i : i + 2], 2) for i in (0, 2)]
    evaluated = root / "shards/evaluated_shard_000_of_001.jsonl"
    metrics_path = root / "shards/problems_shard_000_of_001.jsonl"
    summary_path = root / "shards/summary_shard_000_of_001.json"
    atomic_write_jsonl(evaluated, rows)
    atomic_write_jsonl(metrics_path, problems)
    summary = {
        "complete": True,
        "dataset_name": "test",
        "model": "model",
        "dataset": "data",
        "shard_index": 0,
        "num_shards": 1,
        "expected_responses": 4,
        "expected_problems": 2,
        "samples_per_prompt": 2,
        "metrics": summarize_problem_metrics(problems),
        "evaluated_file": str(evaluated),
        "problem_metrics_file": str(metrics_path),
        "protocol": {"seed": 42},
        "protocol_hash": "original",
    }
    atomic_write_json(summary_path, summary)
    atomic_write_json(
        root / "summary.json",
        {**summary, "expected_shards": 1, "shard_summary_files": [str(summary_path)]},
    )
    return root


def options(**kwargs):
    return judge.JudgeOptions(
        provider="huggingface",
        model="openai/gpt-oss-120b",
        api_key_env="LOCAL_JUDGE_TEST_KEY",
        **kwargs,
    )


def test_defaults_and_math_only_need_no_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("EVAL_GRADING_MODE", raising=False)
    monkeypatch.delenv("LLM_JUDGE_PROVIDER", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert judge.JudgeOptions.from_env().mode == "math_verify_llm_judge"
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        judge.JudgeOptions().validate()
    root = baseline(tmp_path)
    with patch.object(judge, "judge_answer") as call:
        assert judge.report(root, judge.JudgeOptions(mode="math_verify")) == root / "summary.json"
        call.assert_not_called()
    assert not (root / "llm_judge").exists()


def test_only_rejected_samples_are_judged_without_changing_sources_or_denominator(tmp_path):
    root = baseline(tmp_path)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with patch.object(
        judge,
        "judge_answer",
        side_effect=lambda data, _: {
            "status": "ok",
            "correct": data["candidate_final_answer"] == "2.0",
            "reason": "equivalence check",
        },
    ) as call:
        output = judge.report(root, options())
    # Repeated identical rejected answers share a cached decision.
    assert call.call_count == 2
    assert all(c.args[0]["candidate_final_answer"] != "2" for c in call.call_args_list)
    result = json.loads(output.read_text())
    assert result["metrics"]["samples"] == result["math_verify_metrics"]["samples"] == 4
    assert result["math_verify_metrics"]["pass@1"] == 0.25
    assert result["metrics"]["pass@1"] == 0.5
    assert (
        result["metrics"]["max_length_responses"]
        == result["math_verify_metrics"]["max_length_responses"]
        == 1
    )
    assert result["llm_judge_statistics"] == {
        "reviewed_responses": 3,
        "upgraded_responses": 1,
        "error_responses": 0,
    }
    for path, content in before.items():
        assert path.read_bytes() == content
    reviewed = [
        json.loads(line) for line in Path(result["evaluated_files"][0]).read_text().splitlines()
    ]
    assert reviewed[0]["correct"] and reviewed[0]["llm_judge"]["status"] == "not_needed"
    assert reviewed[1]["correct"] and not reviewed[1]["math_verify_correct"]
    assert (
        reviewed[1]["final_answer_check"]
        == json.loads(before[root / "shards/evaluated_shard_000_of_001.jsonl"].splitlines()[1])[
            "final_answer_check"
        ]
    )
    with patch.object(judge, "judge_answer") as call:
        assert judge.report(root, options()) == output
        call.assert_not_called()
    with pytest.raises(RuntimeError, match="configuration changed"):
        judge.report(root, judge.JudgeOptions(provider="huggingface", model="another-judge"))


def test_default_failure_is_resumable_and_never_marked_complete(tmp_path):
    root = baseline(tmp_path)
    with patch.object(judge, "judge_answer", side_effect=RuntimeError("server offline")):
        with pytest.raises(RuntimeError, match="resumable"):
            judge.report(root, options(workers=1))
    assert not (root / "llm_judge/summary.json").exists()
    with patch.object(
        judge,
        "judge_answer",
        return_value={"status": "ok", "correct": False, "reason": "different values"},
    ):
        output = judge.report(root, options(workers=1))
    assert json.loads(output.read_text())["judge_complete"]


def test_explicit_keep_wrong_records_errors_without_dropping_rollouts(tmp_path):
    root = baseline(tmp_path)
    with patch.object(judge, "judge_answer", side_effect=RuntimeError("server offline")):
        output = judge.report(root, options(error_policy="keep_wrong"))
    result = json.loads(output.read_text())
    assert result["complete"] and not result["judge_complete"]
    assert result["metrics"]["samples"] == 4
    assert result["llm_judge_statistics"]["error_responses"] == 3
    assert result["metrics"]["pass@1"] == 0.25


@pytest.mark.parametrize(
    "provider,token_field", [("openai", "max_completion_tokens"), ("huggingface", "max_tokens")]
)
def test_api_contract_and_credential_redaction(provider, token_field, monkeypatch):
    key = "local-test-credential-not-a-real-key"
    monkeypatch.setenv("TEST_JUDGE_KEY", key)
    config = judge.JudgeOptions(provider=provider, api_key_env="TEST_JUDGE_KEY")
    response = {
        "id": "reply",
        "model": "judge-snapshot",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": '{"correct":true,"reason":"same value"}'},
            }
        ],
        "usage": {"total_tokens": 20},
    }

    def send(request, **kwargs):
        payload = json.loads(request.data)
        assert token_field in payload
        assert payload["response_format"] == {"type": "json_object"}
        assert request.headers["Authorization"] == "Bearer " + key
        assert key not in json.dumps(payload)
        return io.BytesIO(json.dumps(response).encode())

    with patch.object(judge, "urlopen", side_effect=send):
        verdict = judge.judge_answer(
            {"candidate_final_answer": "2", "gold_final_answer": "2"}, config
        )
    assert verdict["correct"] is True and verdict["response_model"] == "judge-snapshot"
    assert key not in json.dumps(config.public())
    assert key not in json.dumps(verdict)


@pytest.mark.parametrize(
    "choice",
    [
        {"finish_reason": "length", "message": {"content": '{"correct":true,"reason":"x"}'}},
        {"finish_reason": "stop", "message": {"content": '{"correct":"true","reason":"x"}'}},
        {"finish_reason": "stop", "message": {"content": "not JSON"}},
    ],
)
def test_invalid_or_truncated_judge_verdicts_are_errors(choice):
    with patch.object(
        judge,
        "urlopen",
        side_effect=lambda *a, **k: io.BytesIO(json.dumps({"choices": [choice]}).encode()),
    ):
        with pytest.raises(RuntimeError, match="invalid JSON"):
            judge.judge_answer({}, options(attempts=1))


def test_bad_credentials_fail_without_retry_or_echoing_http_body():
    error = HTTPError("http://judge", 401, "unauthorized", {}, io.BytesIO(b"private response"))
    with patch.object(judge, "urlopen", side_effect=error) as call:
        with pytest.raises(RuntimeError, match="HTTP 401") as caught:
            judge.judge_answer({}, options())
    assert call.call_count == 1
    assert "private response" not in str(caught.value)


def test_missing_extracted_answer_uses_tail_without_inventing_answer():
    data = judge.answer_data(
        {
            "gold_answer": "2",
            "problem": "1+1?",
            "generated_solution": "x" * 10000 + "Final answer is two.",
        }
    )
    assert len(data["candidate_response_tail"]) == 8192
    assert data["candidate_final_answer"] == ""
    data = judge.answer_data(
        {"gold_answer": "2", "predicted_answer": "2", "generated_solution": "irrelevant derivation"}
    )
    assert "candidate_response_tail" not in data


def test_a_second_judge_can_rescore_saved_outputs_to_a_separate_folder(tmp_path):
    root = baseline(tmp_path / "baseline")
    with patch.object(
        judge,
        "judge_answer",
        return_value={"status": "ok", "correct": False, "reason": "not equivalent"},
    ):
        result = judge.report(root, options(), tmp_path / "another_judge")
    assert result == tmp_path / "another_judge/summary.json"
    assert (root / "summary.json").exists()
    with pytest.raises(ValueError, match="separate"):
        judge.report(root, options(), root)


def test_offline_epoch_results_use_selected_report_but_keep_source_summaries(tmp_path):
    from ifm_miles import offline_udrl_experiment as offline

    metrics = {"sample_accuracy": 0.25, "pass@1": 0.25, "pass@16": 0.5}
    config = {
        "run_root": str(tmp_path),
        "test_eval_dir": "test",
        "train_eval_dir": "train",
        "test_dataset_name": "test",
        "train_dataset_name": "train",
        "test_expected_rows": 1,
        "train_expected_rows": 1,
        "eval_nodes": 1,
        "gpus_per_node": 1,
        "eval_samples": 16,
        "eval_temperature": 1.0,
        "eval_top_p": 0.95,
        "eval_top_k": -1,
        "eval_seed": 42,
        "evaluation_grading": options().public(),
    }
    for name in ("test", "train"):
        root = tmp_path / "evals/epoch_01" / name
        atomic_write_json(root / "summary.json", {"metrics": metrics})
        atomic_write_json(root / "llm_judge/summary.json", {"metrics": {**metrics, "pass@1": 0.5}})
    with (
        patch.object(offline, "summary_complete", return_value=True),
        patch.object(
            judge, "report", side_effect=lambda path, _opts: path / "llm_judge/summary.json"
        ),
    ):
        offline.run_evaluation(
            config, tmp_path / "config.json", 1, tmp_path / "plan.json", {"rollout_id": 0}, ["eval"]
        )
    result = json.loads((tmp_path / "evals/epoch_01/RESULTS.json").read_text())
    assert result["grading_mode"] == "math_verify_llm_judge"
    assert result["train"]["pass@1"] == 0.5
    assert (
        json.loads((tmp_path / "evals/epoch_01/train/summary.json").read_text())["metrics"][
            "pass@1"
        ]
        == 0.25
    )
