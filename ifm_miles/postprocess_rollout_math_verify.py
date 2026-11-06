from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
from typing import Any


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield line_no, json.loads(line)
            except json.JSONDecodeError as exc:
                yield line_no, {"_json_error": str(exc)}


def is_pathological_text(text: str) -> str | None:
    if len(text) > 20000:
        return f"text_too_long:{len(text)}"
    if text.count("\\boxed") > 25 or text.count("boxed") > 50:
        return "too_many_boxed_fragments"
    if text.count("\\end{{}}") > 10 or text.count("\\\\end{{}}") > 10:
        return "repeated_malformed_latex_end"
    return None


def parsed_metadata(parsed: Any) -> dict[str, Any] | None:
    if parsed is None:
        return None
    if isinstance(parsed, (list, tuple)):
        return {
            "count": len(parsed),
            "types": [type(item).__name__ for item in parsed[:8]],
            "truncated_types": len(parsed) > 8,
        }
    return {"count": 1, "types": [type(parsed).__name__], "truncated_types": False}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recompute rollout student final-answer checks with real math_verify."
    )
    parser.add_argument("--input", required=True, type=Path, help="Rollout debug JSONL.")
    parser.add_argument("--output", required=True, type=Path, help="Output verification JSONL.")
    parser.add_argument("--summary", required=True, type=Path, help="Output summary JSON.")
    parser.add_argument("--progress-every", type=int, default=1000)
    parser.add_argument("--max-records", type=int, default=0, help="Optional smoke-test limit.")
    args = parser.parse_args()

    from ifm_miles.full_corrected_solution import best_gold_answer, extract_final_answer

    try:
        from math_verify import parse, verify

        math_verify_available = True
        import_error = None
    except Exception as exc:  # pragma: no cover - exercised in env-specific runs
        parse = None
        verify = None
        math_verify_available = False
        import_error = f"math_verify import failed: {exc}"

    devnull = open(os.devnull, "w", encoding="utf-8")

    def safe_parse(text: str | None) -> tuple[Any | None, str | None]:
        if not math_verify_available or parse is None:
            return None, import_error
        text = text or ""
        reason = is_pathological_text(text)
        if reason:
            return None, f"skipped_pathological_input:{reason}"
        try:
            with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                parsed = parse(text)
        except Exception as exc:
            return None, f"parse_error:{exc}"
        if not parsed:
            return None, "parse_empty"
        filtered = []
        for item in parsed:
            if isinstance(item, str) and len(item) > 5000:
                continue
            filtered.append(item)
        return (filtered or None), None if filtered else "parse_filtered_empty"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    correct = 0
    parse_failures = 0
    fallback_exact = 0
    import_failures = 0
    json_errors = 0

    with args.output.open("w", encoding="utf-8") as out:
        for line_no, record in iter_jsonl(args.input):
            if args.max_records and total >= args.max_records:
                break
            total += 1
            if "_json_error" in record:
                json_errors += 1
                out.write(
                    json.dumps(
                        {
                            "line_no": line_no,
                            "json_error": record["_json_error"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                continue

            check_input: dict[str, Any] = {
                "solution": record.get("human_solution") or "",
                "answer": record.get("gold_answer") or "",
                "student_solution": record.get("student_solution") or "",
            }
            gold_solution = str(check_input["solution"])
            student_solution = str(check_input["student_solution"])
            gold_answer = best_gold_answer(check_input)
            student_answer = extract_final_answer(student_solution)
            gold_parsed, gold_error = safe_parse(gold_solution)
            student_parsed, student_error = safe_parse(student_solution)
            final_answer_correct = False
            verification_error = None
            if gold_parsed is not None and student_parsed is not None and verify is not None:
                try:
                    with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                        final_answer_correct = bool(verify(gold_parsed, student_parsed))
                except Exception as exc:
                    verification_error = f"verify_error:{exc}"
            check = {
                "verification_method": "math_verify.parse(full_solution)+verify",
                "math_verify_enabled": True,
                "math_verify_available": math_verify_available,
                "gold_answer": gold_answer,
                "student_final_answer": student_answer,
                "final_answer_correct": final_answer_correct,
                "parsing_failure": gold_parsed is None or student_parsed is None,
                "verification_error": verification_error or student_error or gold_error,
                "gold_parse_error": gold_error,
                "student_parse_error": student_error,
                "parsed_solution": parsed_metadata(gold_parsed),
                "parsed_generated_solution": parsed_metadata(student_parsed),
                "fallback_exact_answer_match": bool(
                    gold_answer and student_answer and gold_answer.strip() == student_answer.strip()
                ),
            }
            if check.get("final_answer_correct"):
                correct += 1
            if check.get("parsing_failure"):
                parse_failures += 1
            if check.get("fallback_exact_answer_match"):
                fallback_exact += 1
            if not check.get("math_verify_available"):
                import_failures += 1

            out_record = {
                "line_no": line_no,
                "unique_id": record.get("unique_id"),
                "source_line_index": record.get("source_line_index"),
                "problem": record.get("problem"),
                "gold_answer": record.get("gold_answer"),
                "student_solution": record.get("student_solution"),
                "student_final_answer_check_math_verify": check,
                "original_student_final_answer_check": record.get("student_final_answer_check"),
            }
            out.write(json.dumps(out_record, ensure_ascii=False) + "\n")
            if args.progress_every and total % args.progress_every == 0:
                print(f"processed {total} records", flush=True)

    summary = {
        "input": str(args.input),
        "output": str(args.output),
        "total_records": total,
        "json_errors": json_errors,
        "math_verify_available_records": total - import_failures - json_errors,
        "math_verify_import_failure_records": import_failures,
        "correct": correct,
        "incorrect": total - json_errors - correct,
        "accuracy": (100.0 * correct / (total - json_errors)) if total != json_errors else 0.0,
        "parse_failures": parse_failures,
        "fallback_exact_answer_match": fallback_exact,
    }
    args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    devnull.close()


if __name__ == "__main__":
    main()
