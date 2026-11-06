from __future__ import annotations

from ifm_miles.paths import (
    PROJECT_ROOT as PORTABLE_PROJECT_ROOT,
    STORAGE_ROOT as PORTABLE_STORAGE_ROOT,
    DATA_ROOT as PORTABLE_DATA_ROOT,
    RUNTIME_PYTHON as PORTABLE_RUNTIME_PYTHON,
)

import unittest

from ifm_miles.substep_masking import IGNORE_INDEX, build_feature, to_miles_record

from udrl_math.reference_substep_masking import build_feature as old_build_feature


class ToyTokenizer:
    eos_token_id = 99
    pad_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = False):
        assert add_special_tokens is False
        return {"input_ids": [(ord(ch) % 89) + 10 for ch in text]}


def assert_matches_old(row, max_seq_length=2048):
    tokenizer = ToyTokenizer()
    old = old_build_feature(row, tokenizer, max_seq_length)
    new = build_feature(row, tokenizer, max_seq_length)

    assert new.input_ids == old["input_ids"]
    assert new.attention_mask == old["attention_mask"]
    assert new.labels == old["labels"]
    assert new.loss_token_count == old["loss_token_count"]
    assert sum(new.loss_mask) == old["loss_token_count"]
    assert len(new.loss_mask) == new.response_length
    if old["loss_token_count"] > 0:
        assert new.first_loss_index == next(
            i for i, label in enumerate(old["labels"]) if label != IGNORE_INDEX
        )
        expected_mask = [
            0 if label == IGNORE_INDEX else 1 for label in old["labels"][new.first_loss_index :]
        ]
        assert new.loss_mask == expected_mask
    else:
        assert new.first_loss_index == len(new.input_ids)
        assert new.response_length == 0
        assert new.loss_mask == []


class SubstepMaskingParityTest(unittest.TestCase):
    def test_mixed_correct_and_incorrect_substeps_match_old_builder(self):
        row = {
            "problem": "Compute 2+2.",
            "substeps": [
                {
                    "student_substep": "We need addition.",
                    "is_correct": True,
                    "corrected_substep": "We need addition.",
                },
                {"student_substep": "2+2=5.", "is_correct": False, "corrected_substep": "2+2=4."},
                {
                    "student_substep": "Final Answer: The final answer is $\\boxed{4}$. I hope it is correct.",
                    "is_correct": True,
                },
            ],
        }
        assert_matches_old(row)

    def test_all_correct_row_has_no_miles_response_loss(self):
        row = {
            "prompt": "Problem:\nAlready solved.\n\nSolution:",
            "substeps": [
                {
                    "student_substep": "Everything is fine.",
                    "is_correct": True,
                    "corrected_substep": "Everything is fine.",
                },
            ],
        }
        assert_matches_old(row)

    def test_empty_corrected_substep_and_truncation_match_old_builder(self):
        row = {
            "prompt": "P:",
            "substeps": [
                {"student_substep": "keep", "is_correct": True, "corrected_substep": ""},
                {
                    "student_substep": "wrong long segment",
                    "is_correct": False,
                    "corrected_substep": "correct long segment",
                },
            ],
        }
        assert_matches_old(row, max_seq_length=12)

    def test_miles_record_carries_full_target_length_denominator(self):
        row = {
            "prompt": "P:",
            "gold_answer": "4",
            "substeps": [
                {"student_substep": "A", "is_correct": True},
                {"student_substep": "B bad", "corrected_substep": "B good", "is_correct": False},
            ],
        }
        tokenizer = ToyTokenizer()
        feature = build_feature(row, tokenizer, max_seq_length=2048)
        record = to_miles_record(row, feature)
        train_metadata = record["metadata"]["train_metadata"]

        self.assertGreater(feature.full_target_token_count, feature.loss_token_count)
        self.assertEqual(train_metadata["ifm_loss_denominator"], feature.full_target_token_count)
        self.assertEqual(train_metadata["ifm_training_variant"], "substep_masked_sft")


if __name__ == "__main__":
    unittest.main()
