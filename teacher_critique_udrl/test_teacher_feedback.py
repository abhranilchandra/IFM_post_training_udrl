"""CPU-only contract tests; no teacher weights or training allocation required."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import teacher_feedback as feedback


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(character) for character in text]


class TeacherFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharacterTokenizer()

    def test_correct_rollout_teacher_prompt_is_distinct(self):
        messages = feedback.teacher_messages(
            {
                "problem": "1+1?",
                "completion": "1+1=2",
                "gold_solution": "1+1=2",
                "outcome": "correct",
            },
            20,
        )
        self.assertIn("Verified label: correct", messages[1]["content"])
        self.assertIn("key valid steps", messages[0]["content"])

    def test_wrong_rollout_prompt_requests_overall_analysis(self):
        messages = feedback.teacher_messages(
            {
                "problem": "1+1?",
                "completion": "1+1=3",
                "gold_solution": "1+1=2",
                "outcome": "wrong",
            },
            20,
        )
        self.assertIn("summarize the main mathematical mistakes", messages[0]["content"])
        self.assertNotIn("Identify the earliest concrete", messages[0]["content"])

    def test_teacher_requests_route_deterministically_across_endpoints(self):
        endpoints = "http://teacher-a:8000/v1,http://teacher-b:8001/v1"
        response = {"choices": [{"message": {"content": '{"critique":"Bad step."}'}}]}
        row = {
            "id": "stable-row",
            "problem": "1+1?",
            "completion": "1+1=3",
            "gold_solution": "1+1=2",
            "outcome": "wrong",
        }
        with patch.object(feedback, "request_json", return_value=response) as request:
            feedback.critique_row(endpoints, feedback.MODEL_ID, row, self.tokenizer, 100, 5, 1)
            feedback.critique_row(endpoints, feedback.MODEL_ID, row, self.tokenizer, 100, 5, 1)
        self.assertEqual(request.call_args_list[0].args[0], request.call_args_list[1].args[0])
        self.assertIn(request.call_args_list[0].args[0], endpoints.split(","))

    def test_reasoning_length_retries_raise_completion_allowance(self):
        row = {
            "id": "length-row",
            "problem": "1+1?",
            "completion": "1+1=3",
            "gold_solution": "1+1=2",
            "outcome": "wrong",
        }
        allowances = []

        def request(_url, payload, _timeout):
            allowances.append(payload["max_tokens"])
            content = "" if len(allowances) < 3 else '{"critique":"Bad step."}'
            return {"choices": [{"message": {"content": content}}]}

        with patch.object(feedback, "request_json", side_effect=request):
            result = feedback.critique_row(
                "http://teacher:8000/v1", feedback.MODEL_ID, row, self.tokenizer, 100, 5, 3
            )
        self.assertEqual(result, ("Bad step.", 9))
        self.assertEqual(allowances, [2048, 4096, 8192])

    def test_budget_is_mean_gold_solution_length(self):
        with TemporaryDirectory() as folder:
            dataset = Path(folder) / "gold.jsonl"
            dataset.write_text(
                "\n".join(
                    [
                        json.dumps({"problem": "p1", "solution": "abcd"}),
                        json.dumps({"problem": "p1", "solution": "abcd"}),
                        json.dumps({"problem": "p2", "solution": "abcdef"}),
                    ]
                )
                + "\n"
            )
            result = feedback.gold_budget(dataset, self.tokenizer)
            self.assertEqual(result["questions"], 2)
            self.assertEqual(result["mean_gold_tokens"], 5)
            self.assertEqual(result["critique_token_limit"], 5)

    def test_critique_rejects_oversize_and_special_tokens(self):
        response = {"choices": [{"message": {"content": '{"critique":"bad step"}'}}]}
        self.assertEqual(feedback.parse_critique(response, self.tokenizer, 8), ("bad step", 8))
        with self.assertRaises(ValueError):
            feedback.parse_critique(response, self.tokenizer, 7)
        response["choices"][0]["message"]["content"] = '{"critique":"<|im_end|>"}'
        with self.assertRaises(ValueError):
            feedback.parse_critique(response, self.tokenizer, 100)

    def test_annotate_is_idempotent_and_keeps_verifier_label(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            gold = root / "gold.jsonl"
            source = root / "wrong.jsonl"
            output = root / "annotated.jsonl"
            gold.write_text(json.dumps({"problem": "1+1?", "solution": "2." * 20}) + "\n")
            source.write_text(
                json.dumps(
                    {
                        "id": "row:0",
                        "problem": "1+1?",
                        "completion": "1+1=3",
                        "gold_solution": "1+1=2",
                        "outcome": "wrong",
                        "udrl_trainable_recommended": True,
                    }
                )
                + "\n"
            )
            with (
                patch.object(feedback, "preflight"),
                patch.object(
                    feedback, "critique_row", return_value=("Arithmetic error.", 17)
                ) as teacher,
            ):
                first = feedback.annotate(source, output, gold, self.tokenizer, "http://mock/v1")
                second = feedback.annotate(source, output, gold, self.tokenizer, "http://mock/v1")
            self.assertEqual(first["sha256"], second["sha256"])
            self.assertEqual(teacher.call_count, 1)
            row = json.loads(output.read_text())
            self.assertEqual(row["outcome"], "wrong")
            self.assertEqual(row["completion"], "1+1=3")
            self.assertEqual(row["teacher_critique"], "Arithmetic error.")

    def test_injection_changes_prompt_only(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            prepared = root / "prepared.jsonl"
            annotated = root / "annotated.jsonl"
            output = root / "critic.jsonl"
            prompt = "system/question/assistant " + feedback.WRONG_TAG + "\n"
            response = "wrong answer"
            record = {
                "prompt": prompt,
                "metadata": {
                    "source_id": "row:0",
                    "outcome": "wrong",
                    "tokens": self.tokenizer.encode(prompt + response) + [0],
                    "prompt_token_count": len(prompt),
                    "response_length": len(response) + 1,
                    "loss_mask": [1] * len(response) + [0],
                    "train_metadata": {},
                },
            }
            prepared.write_text(json.dumps(record) + "\n")
            annotated.write_text(
                json.dumps({"id": "row:0", "teacher_critique": "Bad arithmetic."}) + "\n"
            )
            feedback.inject(prepared, annotated, output, self.tokenizer, 2048)
            result = json.loads(output.read_text())
            self.assertTrue(
                result["prompt"].endswith(
                    "Here is an incorrect way to solve it. The solution may have one or more incorrect steps. "
                    "Feedback of why it was incorrect: Bad arithmetic.\n"
                )
            )
            self.assertNotIn("\nFeedback:", result["prompt"])
            self.assertEqual(
                result["metadata"]["tokens"][result["metadata"]["prompt_token_count"] :],
                self.tokenizer.encode(response) + [0],
            )
            self.assertEqual(result["metadata"]["loss_mask"], record["metadata"]["loss_mask"])

    def test_failures_and_false_negatives_are_skipped_and_resume_is_durable(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            gold, source, output = [
                root / name for name in ("gold.jsonl", "source.jsonl", "annotated.jsonl")
            ]
            gold.write_text(json.dumps({"problem": "p", "solution": "gold" * 30}) + "\n")
            rows = [
                {
                    "id": key,
                    "problem": "p",
                    "completion": key,
                    "gold_solution": "gold",
                    "outcome": "wrong",
                    "udrl_trainable_recommended": True,
                }
                for key in ("good", "failed", "false_negative")
            ]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows))

            def teacher(_url, _model, row, *_args):
                if row["id"] == "failed":
                    raise RuntimeError("failed after retries")
                if row["id"] == "false_negative":
                    raise feedback.TeacherSkip("teacher_false_negative", "Equivalent answer")
                return "Invalid inference.", 18

            with (
                patch.object(feedback, "preflight"),
                patch.object(feedback, "critique_row", side_effect=teacher),
            ):
                manifest = feedback.annotate(source, output, gold, self.tokenizer, "http://mock/v1")
            self.assertEqual(
                (manifest["source_rows"], manifest["rows"], manifest["skipped_rows"]), (3, 1, 2)
            )
            self.assertEqual([row["id"] for _, row in feedback.jsonl(output)], ["good"])
            reasons = {
                row["id"]: row["reason"]
                for _, row in feedback.jsonl(output.with_suffix(".skipped.jsonl"))
            }
            self.assertEqual(
                reasons,
                {"failed": "teacher_analysis_failed", "false_negative": "teacher_false_negative"},
            )
            # Rebuild after an interruption between ledger completion and artifact publication.
            output.unlink()
            output.with_suffix(".manifest.json").unlink()
            with (
                patch.object(feedback, "preflight"),
                patch.object(feedback, "critique_row") as call,
            ):
                resumed = feedback.annotate(source, output, gold, self.tokenizer, "http://mock/v1")
            call.assert_not_called()
            self.assertEqual(resumed["sha256"], manifest["sha256"])

    def test_teacher_can_decline_without_inventing_a_critique(self):
        response = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": '{"status":"false_negative","critique":"","reason":"Equivalent answer."}'
                    },
                }
            ]
        }
        with self.assertRaises(feedback.TeacherSkip) as raised:
            feedback.parse_critique(response, self.tokenizer, 100)
        self.assertEqual(raised.exception.reason, "teacher_false_negative")


if __name__ == "__main__":
    unittest.main()
