import json
from pathlib import Path
from unittest.mock import patch

import pytest

from ifm_miles import evaluation as evaluate
from ifm_miles.eval_llm_judge import JudgeOptions


def test_worker_keeps_generation_and_grading_in_separate_processes(tmp_path):
    config = {
        **evaluate.settings(),
        "nodes": 2,
        "gpus_per_node": 8,
        "model": "/models/policy",
        "dataset": "/data/test.jsonl",
        "dataset_name": "math",
        "output": str(tmp_path),
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with (
        patch.dict("os.environ", {"SLURM_PROCID": "9", "SLURM_JOB_ID": "123"}),
        patch.object(evaluate.subprocess, "run") as run,
    ):
        evaluate.worker(path)
    assert run.call_count == 2
    calls = [call.args[0] for call in run.call_args_list]
    assert "--skip-evaluation" in calls[0] and "--skip-generation" in calls[1]
    assert calls[0][calls[0].index("--num-shards") + 1] == "16"
    assert calls[0][calls[0].index("--shard-index") + 1] == "9"
    assert calls[0][calls[0].index("--prompt-mode") + 1] == "instruct"


def test_evaluation_uses_selected_nodes_and_rejects_reused_output_with_new_protocol(tmp_path):
    config = {
        **evaluate.settings(),
        "nodes": 2,
        "gpus_per_node": 8,
        "evaluation_grading": JudgeOptions(mode="math_verify").public(),
    }
    model, data, output = tmp_path / "model", tmp_path / "test.jsonl", tmp_path / "eval"
    model.mkdir()
    data.write_text('{"problem":"p","solution":"s"}\n')
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if "ifm_miles.summarize_math_passk_shards" in command:
            summary = Path(command[command.index("--output-json") + 1])
            summary.write_text(
                json.dumps(
                    {
                        "complete": True,
                        "model": str(model.resolve()),
                        "metrics": {"problems": 1},
                        "integrity": {"shard_summaries_complete": True},
                    }
                )
            )
        return type("Finished", (), {"returncode": 0})()

    with (
        patch.object(evaluate, "resolve_hosts", return_value=("held", ["eval-a", "eval-b"])),
        patch.object(evaluate.subprocess, "run", side_effect=run),
    ):
        result = evaluate.evaluate_dataset(config, model, data, "test", 1, output)
        assert result.is_file()
        assert "--ntasks=16" in commands[0]
        assert "--nodelist=eval-a,eval-b" in commands[0]
        assert "--gpus-per-task=1" in commands[0]
        assert any(value.startswith("--container-image=") for value in commands[0])
        commands_before = len(commands)
        hybrid = JudgeOptions(provider="huggingface", model="openai/gpt-oss-120b").public()
        with patch.object(evaluate, "report", return_value=result) as selected_report:
            evaluate.evaluate_dataset(
                {**config, "evaluation_grading": hybrid}, model, data, "test", 1, output
            )
        assert len(commands) == commands_before
        assert selected_report.call_args.args[1].mode == "math_verify_llm_judge"
        with pytest.raises(RuntimeError, match="different model/protocol"):
            evaluate.evaluate_dataset(
                {**config, "max_new_tokens": 1000}, model, data, "test", 1, output
            )


def test_joint_follower_publishes_next_cache_before_test_evaluation(tmp_path):
    train, test = tmp_path / "train.jsonl", tmp_path / "test.jsonl"
    train.write_text('{"problem":"p1"}\n{"problem":"p2"}\n')
    test.write_text('{"problem":"p3"}\n')
    for iteration in (1, 3):
        checkpoint = tmp_path / f"checkpoints/iter_{iteration:07d}"
        checkpoint.mkdir(parents=True)
        (checkpoint / ".metadata").touch()
    online = {
        "run": {"root": str(tmp_path)},
        "model": {"hf_checkpoint": "base", "ref_load": "ref"},
        "data": {"rows": 2, "train_jsonl": str(train)},
        "training": {
            "rollouts_per_epoch": 2,
            "num_epochs": 2,
            "num_rollouts": 4,
            "max_seq_length": 4096,
        },
        "rollout": {"max_response_length": 2048},
        "checkpoint": {"save_interval": 2},
        "objective": {"udrl": {"wrong_tag": "wrong", "min_target_tokens": 32}},
    }
    events = []

    def evaluation(_config, _model, _data, name, _rows, output):
        events.append(name)
        return output / "llm_judge/summary.json"

    def publish(_online, epoch, *_args):
        events.append(f"cache{epoch}")
        if epoch > 1:
            summary = _args[-1]
            assert summary.name == "summary.json"
            assert "llm_judge" not in summary.parts

    with (
        patch.dict(
            "os.environ",
            {
                "RUN_ROOT": str(tmp_path),
                "TEST_JSONL": str(test),
                "TRAIN_KIND": "math",
                "EVAL_OOD": "0",
            },
        ),
        patch.object(evaluate, "read_online_config", return_value=online),
        patch.object(evaluate.base, "checkpoint_iteration", return_value=3),
        patch.object(evaluate, "export_checkpoint", side_effect=lambda _c, _p, out: out),
        patch.object(evaluate, "evaluate_dataset", side_effect=evaluation),
        patch.object(
            evaluate,
            "publish_joint_cache",
            side_effect=publish,
        ),
        patch.object(evaluate.subprocess, "run"),
    ):
        evaluate.follow_epochs(evaluate.settings(), joint=True)
    assert events == [
        "cache1",
        "math7500_train",
        "cache2",
        "math500_test",
        "math7500_train",
        "math500_test",
    ]
