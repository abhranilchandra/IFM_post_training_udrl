"""Integration check against one audited MATH7500 source row and the real Qwen tokenizer."""

from ifm_miles.paths import (
    PROJECT_ROOT as PORTABLE_PROJECT_ROOT,
    STORAGE_ROOT as PORTABLE_STORAGE_ROOT,
    DATA_ROOT as PORTABLE_DATA_ROOT,
    RUNTIME_PYTHON as PORTABLE_RUNTIME_PYTHON,
)

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from transformers import AutoTokenizer

from ifm_miles.prepare_offline_udrl_outcomes_sft import build_record
from .teacher_feedback import WRONG_TAG, inject, token_ids


SOURCE = PORTABLE_DATA_ROOT / "offline/math/offline_udrl_wrong_trainable.jsonl"
MODEL = str(PORTABLE_STORAGE_ROOT / "models/Qwen3-4B-Instruct-2507")


class RealPipelineTests(unittest.TestCase):
    def test_preparation_batches_only_retained_teacher_rows(self):
        from . import workflow
        from ifm_miles import offline_udrl_experiment as base

        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "logs").mkdir()
            epoch_root = root / "training_inputs/epoch_01"
            epoch_root.mkdir(parents=True)
            (epoch_root / "PREPARATION_SUMMARY.json").write_text('{"input_sha256":"unfiltered"}')
            annotations = root / "accepted.jsonl"
            annotations.write_text('{"id":"accepted","teacher_critique":"Invalid step."}\n')
            annotation = {
                "path": str(annotations),
                "sha256": workflow.sha256(annotations),
                "rows": 1,
            }
            source = {
                "path": "original",
                "sha256": "original",
                "rows": 3,
                "wrong_rows": 3,
                "correct_rows": 0,
            }
            config = {"run_root": str(root), "max_seq_length": 8192}

            def prepare(_config, _path, _host, _epoch, *, source_override):
                self.assertEqual(source_override["rows"], 1)
                self.assertEqual(source_override["wrong_rows"], 1)
                self.assertEqual(source_override["path"], str(annotations))
                epoch_root.mkdir(parents=True)
                result = epoch_root / "wrong_prepared_miles.jsonl"
                result.write_text("prepared")
                return str(result)

            def inject(_original, _annotations, output, _tokenizer, _limit):
                output.write_text("injected")
                return {"rows": 256, "path": str(output), "sha256": workflow.sha256(output)}

            with (
                patch.object(base, "iterative_source", return_value=source),
                patch.object(workflow, "audit_source", return_value=source),
                patch.object(workflow, "critique_artifacts", return_value=annotation),
                patch.object(base, "prepare_iterative", side_effect=prepare),
                patch.object(workflow, "inject", side_effect=inject),
            ):
                result = workflow.prepared_with_critique(
                    config, root / "config.json", "host", 1, None
                )
            self.assertTrue(Path(result).exists())
            self.assertEqual(len(list((root / "pre_filter_preparations").iterdir())), 1)

    def test_teacher_layout_is_disjoint(self):
        from .workflow import validate_teacher_layout

        train_hosts = ["fs-mbz-gpu-003", "fs-mbz-gpu-472"]
        eval_hosts = ["fs-mbz-gpu-664"]
        validate_teacher_layout(
            "http://fs-mbz-gpu-832:8000/v1", "fs-mbz-gpu-832", train_hosts, eval_hosts
        )
        with self.assertRaises(ValueError):
            validate_teacher_layout("http://fs-mbz-gpu-003:8000/v1", None, train_hosts, eval_hosts)
        with self.assertRaises(ValueError):
            validate_teacher_layout(
                "http://other:8000/v1", "fs-mbz-gpu-664", train_hosts, eval_hosts
            )
        with self.assertRaises(ValueError):
            validate_teacher_layout(
                "http://fs-mbz-gpu-832:8000/v1,http://fs-mbz-gpu-003:8001/v1",
                None,
                train_hosts,
                eval_hosts,
            )

    def test_split_launcher_assigns_nonoverlapping_global_ranks(self):
        from . import workflow
        from ifm_miles import offline_udrl_experiment as base

        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "logs").mkdir()
            config = {
                "run_root": str(root),
                "train_nodes": 2,
                "gpus_per_node": 8,
                "batch_size": 256,
                "job_id": "job-a",
                "train_job_groups": [
                    {"job_id": "job-a", "hosts": ["node-a"], "rank_offset": 0},
                    {"job_id": "job-b", "hosts": ["node-b"], "rank_offset": 1},
                ],
            }

            class Finished:
                def poll(self):
                    return 0

                def wait(self, timeout=None):
                    return 0

            with (
                patch.object(base, "checkpoint_iteration", side_effect=[-1, 0]),
                patch.object(base, "hf_complete", return_value=True),
                patch.object(base, "json_complete", return_value=True),
                patch.object(base, "record_status"),
                patch.object(
                    base, "srun_prefix", side_effect=lambda c, job: ["srun", f"--jobid={job}"]
                ),
                patch.object(base, "worker_command", return_value=["env", "/usr/bin/python3"]),
                patch.object(
                    workflow.subprocess, "Popen", side_effect=lambda *a, **kw: Finished()
                ) as launch,
            ):
                workflow.run_training_split(
                    config,
                    root / "config.json",
                    1,
                    "prepared.jsonl",
                    root / "plan.json",
                    {"rollout_id": 0, "target_steps": 1},
                    ["node-a", "node-b"],
                )
            commands = [call.args[0] for call in launch.call_args_list]
            self.assertEqual(len(commands), 2)
            self.assertIn("--jobid=job-a", commands[0])
            self.assertIn("--jobid=job-b", commands[1])
            self.assertIn("IFM_TRAIN_RANK_OFFSET=0", commands[0])
            self.assertIn("IFM_TRAIN_RANK_OFFSET=1", commands[1])

    def test_omni_ood_suites_use_both_eval_nodes_and_prior_limits(self):
        from . import workflow
        from ifm_miles import offline_udrl_experiment as base

        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "logs").mkdir()
            config = {
                "run_root": str(root),
                "dataset_choice": "omni",
                "gpus_per_node": 8,
                "eval_job_id": "held-eval",
            }
            calls = []

            def launch(_command, *, env, stdout, stderr, check):
                calls.append(dict(env))
                output = Path(env["OUTPUT_DIR"])
                for name in (
                    "aime_2024",
                    "aime_2025",
                    "aime_2026",
                    "hmmt_feb_2025",
                    "hmmt_feb_2026",
                    "imo_answerbench",
                ):
                    target = output / name / "summary.json"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text('{"complete": true}')

            with (
                patch.object(base, "record_status"),
                patch.object(workflow.subprocess, "run", side_effect=launch),
            ):
                workflow.run_ood_evaluations(config, 1, {"rollout_id": 23}, ["eval-a", "eval-b"])
            self.assertEqual(len(calls), 2)
            self.assertEqual([call["MAX_NEW_TOKENS"] for call in calls], ["2048", "16384"])
            self.assertEqual([call["MAX_MODEL_LEN"] for call in calls], ["4096", "20480"])
            self.assertEqual([call["MAX_RUNNING_REQUESTS"] for call in calls], ["32", "8"])
            self.assertEqual([call["PROBLEM_CHUNK_SIZE"] for call in calls], ["4", "1"])
            for call in calls:
                self.assertEqual(call["HELD_JOB_ID"], "held-eval")
                self.assertEqual(call["HELD_NODELIST"], "eval-a,eval-b")
                self.assertEqual(call["NODES"], "2")
                self.assertEqual(call["GPUS_PER_NODE"], "8")
                self.assertEqual(call["DATASETS"], "all")
                self.assertEqual(call["SAMPLES"], "16")

    @unittest.skipUnless(SOURCE.exists() and Path(MODEL).exists(), "cluster source/model absent")
    def test_canonical_prompt_and_response_tokens(self):
        tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        with SOURCE.open(encoding="utf-8") as handle:
            row = json.loads(handle.readline())
        prepared = build_record(
            row,
            tokenizer,
            line_number=1,
            max_seq_length=8192,
            allowed_outcomes={"wrong"},
            output_tags={"wrong": WRONG_TAG, "correct": ""},
            source_tags={"wrong": row["outcome_tag"], "correct": ""},
            expected_protocol_hash=row["protocol_hash"],
        )
        with TemporaryDirectory() as folder:
            root = Path(folder)
            original = root / "prepared.jsonl"
            annotations = root / "annotated.jsonl"
            output = root / "critic_prepared.jsonl"
            original.write_text(json.dumps(prepared) + "\n")
            annotations.write_text(
                json.dumps(
                    {
                        "id": row["id"],
                        "teacher_critique": "The substitution changes the original equation.",
                    }
                )
                + "\n"
            )
            inject(original, annotations, output, tokenizer, 8192)
            result = json.loads(output.read_text())
        self.assertIn("<|im_start|>system", result["prompt"])
        self.assertIn(row["problem"], result["prompt"])
        self.assertTrue(
            result["prompt"].endswith(
                "Here is an incorrect way to solve it. The solution may have one or more incorrect steps. "
                "Feedback of why it was incorrect: The substitution changes the original equation.\n"
            )
        )
        self.assertNotIn("\nFeedback:", result["prompt"])
        self.assertEqual(result["metadata"]["loss_mask"], prepared["metadata"]["loss_mask"])
        old_response = prepared["metadata"]["tokens"][prepared["metadata"]["prompt_token_count"] :]
        new_response = result["metadata"]["tokens"][result["metadata"]["prompt_token_count"] :]
        self.assertEqual(old_response, new_response)
        self.assertEqual(
            result["metadata"]["tokens"][: result["metadata"]["prompt_token_count"]],
            token_ids(tokenizer, result["prompt"]),
        )


if __name__ == "__main__":
    unittest.main()
