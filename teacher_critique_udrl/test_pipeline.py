"""Tests of checkpoint isolation, shard ownership, and real scheduler overlap."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from ifm_miles import offline_udrl_experiment as base
from . import pipeline, workflow
from .pipeline_handoff import safe_boundary


class PipelineTests(unittest.TestCase):
    def test_worker_scope_and_global_shard_offset_preserve_sampling(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            plan = root / "plan.json"
            plan.write_text('{"rollout_id":37}')
            config = {
                "run_root": str(root),
                "job_id": "123",
                "gpus_per_node": 8,
                "eval_dataset_scope": "train",
                "eval_output_root": str(root / "generation"),
                "math500_data": "test.jsonl",
                "math7500_data": "train.jsonl",
                "test_dataset_name": "test",
                "train_dataset_name": "train",
                "test_eval_dir": "test",
                "train_eval_dir": "train",
                "eval_samples": 16,
                "eval_max_new_tokens": 4096,
                "eval_max_model_len": 8192,
                "eval_temperature": 1.0,
                "eval_top_p": 0.95,
                "eval_top_k": -1,
                "eval_seed": 42,
                "eval_problem_chunk_size": 4,
                "eval_mem_fraction": 0.85,
                "eval_max_total_tokens": 262144,
                "eval_max_running_requests": 32,
                "verifier_python": "verifier",
            }
            with (
                patch.dict(
                    "os.environ",
                    {"SLURM_PROCID": "3", "SLURM_LOCALID": "3", "IFM_EVAL_RANK_OFFSET": "32"},
                ),
                patch.object(base, "task_environment", return_value={}),
                patch.object(base.subprocess, "check_call") as call,
            ):
                base.eval_worker(config, 2, 64, 1, str(plan))
            self.assertEqual(call.call_count, 2)
            for invocation in call.call_args_list:
                command = invocation.args[0]
                for flag, value in (
                    ("--shard-index", "35"),
                    ("--num-shards", "64"),
                    ("--dataset-name", "train"),
                    ("--seed", "42"),
                    ("--samples-per-prompt", "16"),
                    ("--temperature", "1.0"),
                    ("--top-p", "0.95"),
                    ("--max-new-tokens", "4096"),
                ):
                    self.assertEqual(command[command.index(flag) + 1], value)
                self.assertEqual(command[command.index("--model") + 1], str(root / "hf/rollout_37"))

    def test_test_only_summary_does_not_overwrite_64_shard_train_summary(self):
        config = {
            "run_root": "/run",
            "eval_dataset_scope": "test",
            "eval_samples": 16,
            "test_eval_dir": "test",
            "test_dataset_name": "test",
            "test_expected_rows": 396,
            "train_eval_dir": "train",
            "train_dataset_name": "train",
            "train_expected_rows": 4000,
        }
        with (
            patch.object(base, "task_environment", return_value={}),
            patch.object(base.subprocess, "check_call") as call,
        ):
            base.summarize_worker(config, 2, 16)
        self.assertEqual(call.call_count, 1)
        self.assertIn("/run/evals/epoch_02/test/summary.json", call.call_args.args[0])

    def test_handoff_waits_for_teacher_boundary_not_active_evaluation(self):
        self.assertFalse(safe_boundary(1, "critique_start"))
        self.assertFalse(safe_boundary(1, "eval_start"))
        self.assertFalse(safe_boundary(2, "train_start"))
        self.assertTrue(safe_boundary(2, "critique_start"))

    def test_next_epoch_training_overlaps_reporting_and_all_reports_are_drained(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            started, trained = Event(), Event()
            events = []
            config = {
                "run_root": str(root),
                "start_epoch": 2,
                "end_epoch": 3,
                "overlap_from_epoch": 3,
                "eval_nodes": 2,
                "gpus_per_node": 8,
            }

            def train(_config, _path, epoch, _tokenizer, _hosts):
                if epoch == 3:
                    self.assertTrue(started.wait(2), "reporting did not start independently")
                    events.append("train3")
                    trained.set()
                else:
                    events.append("train2")
                return root / f"plan{epoch}.json", {"rollout_id": epoch * 10}

            def report(_config, epoch, _path, plan, _hosts, ready, _ood):
                if epoch == 2:
                    self.assertTrue(ready)
                    self.assertEqual(plan["rollout_id"], 20)
                    events.append("report2_start")
                    started.set()
                    self.assertTrue(trained.wait(2), "reporting blocked subsequent training")
                    events.append("report2_end")
                else:
                    self.assertFalse(ready)
                    events.append("report3_end")

            with (
                patch.object(workflow, "train_epoch", side_effect=train),
                patch.object(
                    pipeline,
                    "generate_training_rollouts",
                    side_effect=lambda *a: events.append("generate2"),
                ),
                patch.object(pipeline, "generation_shards", return_value=64),
                patch.object(pipeline, "report_epoch", side_effect=report),
                patch.object(
                    base, "build_iterative_datasets", side_effect=lambda *a: events.append("build2")
                ),
                patch.object(base, "record_status") as status,
            ):
                workflow.run_schedule(config, root / "config.json", None, ["train"], ["eval"])
            self.assertLess(events.index("generate2"), events.index("build2"))
            self.assertLess(events.index("build2"), events.index("train3"))
            self.assertLess(events.index("train3"), events.index("report2_end"))
            self.assertEqual(events[-1], "report3_end")
            self.assertEqual(status.call_args.args[2], "workflow_complete")

    def test_serial_epoch_one_keeps_prior_order(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            events = []
            config = {
                "run_root": str(root),
                "start_epoch": 1,
                "end_epoch": 1,
                "overlap_from_epoch": 3,
                "eval_nodes": 2,
                "gpus_per_node": 8,
            }
            with (
                patch.object(workflow, "train_epoch", return_value=(root / "plan", {})),
                patch.object(base, "run_evaluation", side_effect=lambda *a: events.append("eval")),
                patch.object(
                    base, "build_iterative_datasets", side_effect=lambda *a: events.append("build")
                ),
                patch.object(
                    workflow, "run_ood_evaluations", side_effect=lambda *a: events.append("ood")
                ),
                patch.object(base, "record_status"),
            ):
                workflow.run_schedule(config, root / "config", None, ["train"], ["eval"])
            self.assertEqual(events, ["eval", "build", "ood"])

    def test_generation_offsets_cover_all_gpus_and_publish_one_frozen_pool(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "logs").mkdir()
            config = {
                "run_root": str(root),
                "job_id": "a",
                "gpus_per_node": 8,
                "eval_cpus_per_task": 8,
                "eval_max_attempts": 1,
                "train_eval_dir": "train",
                "train_expected_rows": 4000,
                "train_job_groups": [
                    {"job_id": "a", "hosts": ["a0", "a1", "a2", "a3"], "rank_offset": 0},
                    {"job_id": "b", "hosts": ["b0", "b1", "b2", "b3"], "rank_offset": 4},
                ],
            }
            model = root / "hf/rollout_37"

            def complete(path, _rows, expected_model):
                self.assertEqual(expected_model, model)
                return path.exists()

            def summarize(*args):
                summary = root / "regeneration/after_epoch_02/train/summary.json"
                summary.parent.mkdir(parents=True)
                summary.write_text('{"integrity":{"shards":64}}')

            class Finished:
                def poll(self):
                    return 0

            with (
                patch.object(base, "hf_complete", return_value=True),
                patch.object(base, "summary_complete", side_effect=complete),
                patch.object(
                    base, "srun_prefix", side_effect=lambda c, j: ["srun", f"--jobid={j}"]
                ),
                patch.object(base, "worker_command", return_value=["env", "python"]),
                patch.object(base, "run_one_node", side_effect=summarize),
                patch.object(base, "record_status"),
                patch.object(pipeline.subprocess, "Popen", return_value=Finished()) as launch,
            ):
                pipeline.generate_training_rollouts(
                    config,
                    2,
                    root / "plan.json",
                    {"rollout_id": 37},
                    [f"node{i}" for i in range(8)],
                )
            commands = [call.args[0] for call in launch.call_args_list]
            self.assertEqual(len(commands), 2)
            self.assertIn("IFM_EVAL_RANK_OFFSET=0", commands[0])
            self.assertIn("IFM_EVAL_RANK_OFFSET=32", commands[1])
            self.assertTrue((root / "evals/epoch_02/train").is_symlink())
            manifest = json.loads(
                (root / "regeneration/after_epoch_02/GENERATION_MANIFEST.json").read_text()
            )
            self.assertEqual(manifest["checkpoint"], str(model))
            self.assertEqual(manifest["shards"], 64)
            self.assertEqual(pipeline.generation_shards(config, 2), 64)


if __name__ == "__main__":
    unittest.main()
