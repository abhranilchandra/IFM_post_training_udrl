from __future__ import annotations

import unittest

from ifm_miles.teacher import extract_json, has_teacher_schema


class TeacherJsonTest(unittest.TestCase):
    def test_invalid_teacher_text_is_not_valid_schema(self):
        obj = extract_json("This is not JSON and should not be used as a target.")

        self.assertFalse(obj["_parse_ok"])
        self.assertFalse(has_teacher_schema(obj))

    def test_first_error_json_is_valid_schema(self):
        obj = extract_json(
            '{"has_error": true, "correct_prefix_substeps": [], '
            '"first_incorrect_substep": "bad", "corrected_substep": "good", '
            '"why_wrong": "bad math", "final_answer": "4"}'
        )

        self.assertTrue(obj["_parse_ok"])
        self.assertTrue(has_teacher_schema(obj))


if __name__ == "__main__":
    unittest.main()
