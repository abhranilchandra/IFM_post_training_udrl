"""Unit checks for conservative teacher-critique source exclusions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import audit_false_negatives as audit


class AuditTests(unittest.TestCase):
    def test_degree_radian_screen_is_narrow(self):
        self.assertEqual(
            audit.equivalent_angle_candidate(
                {"predicted_answer": "45^\\circ", "gold_answer": "\\frac{\\pi}{4}"}
            ),
            "degree_radian_equivalence",
        )
        self.assertEqual(
            audit.equivalent_angle_candidate(
                {"predicted_answer": "30^\\circ", "gold_answer": "30^{\\circ} or \\pi/6"}
            ),
            "same_degree_value",
        )
        self.assertIsNone(
            audit.equivalent_angle_candidate(
                {"predicted_answer": "90^\\circ", "gold_answer": "\\frac{\\pi}{4}"}
            )
        )

    def test_only_unanimously_reviewed_valid_row_is_excluded(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.jsonl"
            rows = [
                {
                    "id": "valid",
                    "problem_id": "p1",
                    "problem": "p1",
                    "completion": "proof",
                    "gold_solution": "gold",
                    "predicted_answer": "45^\\circ",
                    "gold_answer": "\\frac{\\pi}{4}",
                },
                {
                    "id": "unrelated",
                    "problem_id": "p2",
                    "problem": "p2",
                    "completion": "wrong",
                    "gold_solution": "gold",
                    "predicted_answer": "90^\\circ",
                    "gold_answer": "\\frac{\\pi}{4}",
                },
            ]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows))
            descriptor = {
                "path": str(source),
                "sha256": audit.sha256(source),
                "rows": 2,
                "wrong_rows": 2,
                "correct_rows": 0,
                "protocol_hash": "test",
                "correct_tag": "right",
                "wrong_tag": "wrong",
            }
            config = {
                "run_root": str(root / "run"),
                "dataset_choice": "omni",
                "teacher_url": "http://one/v1,http://two/v1",
            }
            with patch.object(
                audit,
                "independent_review",
                return_value={"valid": True, "reason": "Valid proof.", "usage": {}},
            ) as review:
                filtered = audit.audit_source(config, 1, descriptor)
                repeated = audit.audit_source(config, 1, descriptor)
            self.assertEqual(review.call_count, 2)
            self.assertEqual(filtered, repeated)
            self.assertEqual(filtered["rows"], 1)
            self.assertEqual(
                [row["id"] for _, row in audit.jsonl(Path(filtered["path"]))], ["unrelated"]
            )
            manifest = json.loads((root / "run/source_audits/epoch_01/MANIFEST.json").read_text())
            self.assertEqual(manifest["excluded_ids"], ["valid"])
            self.assertEqual(manifest["source_rows"], 2)
            self.assertEqual(manifest["kept_rows"], 1)

    def test_failed_audit_is_recorded_and_excluded_without_stopping(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.jsonl"
            source.write_text(
                json.dumps(
                    {
                        "id": "uncertain",
                        "problem": "p",
                        "completion": "proof",
                        "predicted_answer": "45^\\circ",
                        "gold_answer": "\\pi/4",
                    }
                )
                + "\n"
            )
            descriptor = {
                "path": str(source),
                "sha256": audit.sha256(source),
                "rows": 1,
                "wrong_rows": 1,
                "correct_rows": 0,
            }
            config = {
                "run_root": str(root / "run"),
                "dataset_choice": "omni",
                "teacher_url": "http://one/v1,http://two/v1",
            }
            with patch.object(
                audit, "independent_review", side_effect=RuntimeError("Cannot analyze")
            ):
                filtered = audit.audit_source(config, 1, descriptor)
            self.assertEqual(filtered["rows"], 0)
            record = json.loads(
                (root / "run/source_audits/epoch_01/individual_reviews.jsonl").read_text()
            )
            self.assertTrue(record["excluded"])
            self.assertEqual(record["exclusion_reason"], "audit_failed_or_disagreed")


if __name__ == "__main__":
    unittest.main()
