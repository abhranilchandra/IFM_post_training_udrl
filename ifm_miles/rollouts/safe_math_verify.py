from __future__ import annotations

import asyncio
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any

_EXECUTOR: ProcessPoolExecutor | None = None
_WARMUP_TASK: asyncio.Task[None] | None = None
_WARMED = False


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return float(value)


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return int(value)


def _verification_row(row: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "gold_answer",
        "answer",
        "label",
        "gold_solution",
        "solution",
        "student_solution",
    )
    return {key: row.get(key) for key in keys if key in row}


def _verify_in_worker(row: dict[str, Any]) -> dict[str, Any]:
    # Process-pool workers execute this function on their main thread, where
    # math-verify's signal-based parse and comparison timeouts are valid.
    os.environ["IFM_MATH_VERIFY_INTERNAL_TIMEOUTS"] = "1"
    from ifm_miles.miles_runtime.math_verifier import verify_final_answer

    return verify_final_answer(row)


def _warm_worker() -> bool:
    os.environ["IFM_MATH_VERIFY_INTERNAL_TIMEOUTS"] = "1"
    from ifm_miles.miles_runtime.math_verifier import verify_final_answer

    result = verify_final_answer(
        {
            "gold_answer": r"\frac{1}{2}",
            "student_solution": r"Final Answer: \boxed{0.5}",
        }
    )
    return bool(result.get("final_answer_correct"))


def _get_executor() -> ProcessPoolExecutor:
    global _EXECUTOR
    if _EXECUTOR is None:
        requested_method = os.environ.get("IFM_MATH_VERIFY_START_METHOD", "forkserver")
        available_methods = multiprocessing.get_all_start_methods()
        start_method = requested_method if requested_method in available_methods else "spawn"
        if start_method == "forkserver":
            multiprocessing.set_forkserver_preload(
                ["math_verify", "ifm_miles.miles_runtime.math_verifier"]
            )
        max_tasks_per_child = (
            None
            if start_method == "fork"
            else max(1, _env_int("IFM_MATH_VERIFY_TASKS_PER_CHILD", 256))
        )
        _EXECUTOR = ProcessPoolExecutor(
            max_workers=max(1, _env_int("IFM_MATH_VERIFY_WORKERS", 8)),
            mp_context=multiprocessing.get_context(start_method),
            max_tasks_per_child=max_tasks_per_child,
        )
    return _EXECUTOR


async def _warm_executor() -> None:
    global _WARMED
    loop = asyncio.get_running_loop()
    executor = _get_executor()
    worker_count = max(1, _env_int("IFM_MATH_VERIFY_WORKERS", 8))
    futures = [loop.run_in_executor(executor, _warm_worker) for _ in range(worker_count)]
    timeout = max(60.0, 2 * _env_float("IFM_MATH_VERIFY_OVERALL_TIMEOUT_SECONDS", 20.0))
    results = await asyncio.wait_for(asyncio.gather(*futures), timeout=timeout)
    if not all(results):
        raise RuntimeError("math_verify worker warmup equivalence check failed")
    _WARMED = True


async def ensure_verifier_ready() -> None:
    global _WARMUP_TASK
    if _WARMED:
        return
    current_loop = asyncio.get_running_loop()
    if (
        _WARMUP_TASK is None
        or _WARMUP_TASK.cancelled()
        or (_WARMUP_TASK.done() and _WARMUP_TASK.exception() is not None)
        or _WARMUP_TASK.get_loop() is not current_loop
    ):
        _WARMUP_TASK = current_loop.create_task(_warm_executor())
    await _WARMUP_TASK


def _timeout_result(row: dict[str, Any], error: str) -> dict[str, Any]:
    from ifm_miles.math_answers import (
        best_gold_answer,
        extract_final_answer,
        normalized_answers_match,
    )

    gold_answer = best_gold_answer(row)
    student_answer = extract_final_answer(str(row.get("student_solution") or ""))
    return {
        "verification_method": "math_verify_process_timeout",
        "math_verify_enabled": True,
        "math_verify_available": True,
        "gold_answer": gold_answer,
        "student_final_answer": student_answer,
        "final_answer_correct": False,
        "parsing_failure": True,
        "verification_error": error,
        "parsed_solution": None,
        "parsed_generated_solution": None,
        "fallback_exact_answer_match": bool(
            gold_answer and student_answer and gold_answer.strip() == student_answer.strip()
        ),
        "fallback_normalized_answer_match": normalized_answers_match(student_answer, gold_answer),
    }


async def verify_student_final_answer(row: dict[str, Any]) -> dict[str, Any]:
    compact_row = _verification_row(row)
    await ensure_verifier_ready()
    loop = asyncio.get_running_loop()
    future = loop.run_in_executor(_get_executor(), _verify_in_worker, compact_row)
    timeout = max(1.0, _env_float("IFM_MATH_VERIFY_OVERALL_TIMEOUT_SECONDS", 20.0))
    try:
        return await asyncio.wait_for(future, timeout=timeout)
    except asyncio.TimeoutError:
        return _timeout_result(compact_row, f"math_verify exceeded {timeout:g}s process timeout")
    except Exception as exc:
        return _timeout_result(compact_row, f"math_verify worker error: {exc}")
