"""Math500 evaluation using Hugging Face Transformers.

This runner is intentionally vLLM-free so it can run in the Miles fork-base
environment used for training/export. It reuses the original IFM prompt and
answer matching helpers when IFM_Work is on PYTHONPATH.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ifm_miles.miles_runtime.math_verifier import (
    TRAINING_REWARD_VERIFICATION_METHOD,
    final_answer_check_is_correct,
    verify_final_answer,
)
from ifm_miles.miles_runtime.prompts import actor_prompt
from udrl_math.common import (
    get_problem_id,
    read_jsonl,
    save_args,
    write_jsonl,
)
from udrl_math.prompts import exact_math_prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Math500 eval with Transformers generation.")
    parser.add_argument("--model", required=True, help="HF checkpoint directory or model id.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--output_suffix", default="math500_transformers")
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_model_len", type=int, default=8192)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument(
        "--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="bfloat16"
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument(
        "--prompt_mode",
        "--prompt-mode",
        choices=["legacy", "base", "instruct", "raw"],
        default="legacy",
        help="Use 'instruct' to reproduce Miles chat-templated actor prompts.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_shards", "--num-shards", type=int, default=1)
    parser.add_argument("--shard_index", "--shard-index", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip_generation", action="store_true")
    parser.add_argument("--skip_evaluation", action="store_true")
    parser.add_argument(
        "--eos-token-mode",
        choices=["tokenizer", "model", "union"],
        default="tokenizer",
        help=(
            "Terminal token IDs passed to generate(). 'tokenizer' preserves the "
            "historical evaluator; 'union' also honors every model generation-config EOS."
        ),
    )
    parser.add_argument("--trust_remote_code", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def torch_dtype(name: str) -> torch.dtype | str:
    if name == "auto":
        return "auto"
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    return torch.float32


def _token_id_list(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, int):
        return [value]
    if isinstance(value, (list, tuple, set)):
        return [int(item) for item in value if item is not None]
    raise TypeError(f"Unsupported EOS token value: {value!r}")


def resolve_eos_token_ids(tokenizer: Any, model: Any, mode: str) -> list[int]:
    """Resolve a stable list of terminal IDs without changing legacy defaults."""
    tokenizer_ids = _token_id_list(getattr(tokenizer, "eos_token_id", None))
    generation_config = getattr(model, "generation_config", None)
    model_ids = _token_id_list(getattr(generation_config, "eos_token_id", None))
    if mode == "tokenizer":
        selected = tokenizer_ids
    elif mode == "model":
        selected = model_ids
    elif mode == "union":
        selected = tokenizer_ids + model_ids
    else:
        raise ValueError(f"Unsupported EOS token mode: {mode!r}")
    # Preserve declared priority while removing duplicates.
    return list(dict.fromkeys(selected))


def trim_generation(text: str) -> str:
    text = text.strip()
    # The old vLLM eval used "Problem:" as a stop string. Reproduce that
    # behavior post-decode for the Transformers path.
    match = re.search(r"\n\s*Problem\s*:", text)
    if match:
        text = text[: match.start()].strip()
    return text


def render_prompt(problem: str, tokenizer: Any, prompt_mode: str) -> str:
    if prompt_mode == "legacy":
        return exact_math_prompt(problem)

    prompt = actor_prompt(problem, prompt_mode)
    if isinstance(prompt, str):
        return prompt
    return str(
        tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
        )
    )


def batched(items: list[Any], batch_size: int) -> list[list[Any]]:
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def flatten_training_metadata(row: dict[str, Any]) -> dict[str, Any]:
    """Expose original training-row fields when evaluating prepared Miles prompts."""
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        return row
    flat = dict(metadata)
    flat.update({key: value for key, value in row.items() if key != "metadata"})
    return flat


def summarize_numbers(values: list[int | float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "p10": None,
            "median": None,
            "mean": None,
            "p90": None,
            "max": None,
        }
    sorted_values = sorted(values)

    def percentile(frac: float) -> float:
        if len(sorted_values) == 1:
            return float(sorted_values[0])
        pos = frac * (len(sorted_values) - 1)
        lower = int(pos)
        upper = min(lower + 1, len(sorted_values) - 1)
        weight = pos - lower
        return float(sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight)

    return {
        "count": len(sorted_values),
        "min": sorted_values[0],
        "p10": percentile(0.10),
        "median": percentile(0.50),
        "mean": float(sum(sorted_values) / len(sorted_values)),
        "p90": percentile(0.90),
        "max": sorted_values[-1],
    }


def generate_solutions(
    args: argparse.Namespace, rows: list[dict[str, Any]], generation_file: str
) -> None:
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch_dtype(args.dtype),
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    )
    if torch.cuda.is_available():
        model.to("cuda")
    model.eval()
    eos_token_ids = resolve_eos_token_ids(tokenizer, model, args.eos_token_mode)
    generate_eos: int | list[int] | None
    if len(eos_token_ids) == 1:
        generate_eos = eos_token_ids[0]
    else:
        generate_eos = eos_token_ids or None

    prompts = [render_prompt(str(row["problem"]), tokenizer, args.prompt_mode) for row in rows]
    generation_rows: list[dict[str, Any]] = []
    start = time.time()
    do_sample = args.temperature > 0.0

    for batch_start, prompt_batch in enumerate(batched(prompts, args.batch_size)):
        row_batch = rows[
            batch_start * args.batch_size : batch_start * args.batch_size + len(prompt_batch)
        ]
        inputs = tokenizer(
            prompt_batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_model_len,
            add_special_tokens=args.prompt_mode == "legacy",
        )
        if torch.cuda.is_available():
            inputs = {key: value.to("cuda") for key, value in inputs.items()}

        with torch.inference_mode():
            generate_kwargs = {
                "max_new_tokens": args.max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": generate_eos,
            }
            if do_sample:
                generate_kwargs["temperature"] = args.temperature
                generate_kwargs["top_p"] = args.top_p
            outputs = model.generate(
                **inputs,
                **generate_kwargs,
            )

        generated_ids = outputs[:, inputs["input_ids"].shape[1] :]
        generated_texts = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        for local_idx, (row, prompt, text, token_ids) in enumerate(
            zip(row_batch, prompt_batch, generated_texts, generated_ids, strict=True)
        ):
            global_idx = batch_start * args.batch_size + local_idx
            trimmed = trim_generation(text)
            token_mask = token_ids != tokenizer.pad_token_id
            for eos_token_id in eos_token_ids:
                token_mask = token_mask & (token_ids != eos_token_id)
            generated_token_count = int(token_mask.sum().item())
            out = dict(row)
            out["problem_id"] = get_problem_id(row, global_idx)
            out["prompt"] = prompt
            out["generated_solution"] = trimmed
            out["generated_token_count"] = generated_token_count
            out["generated_solution_chars"] = len(trimmed)
            out["generated_solution_words"] = len(trimmed.split())
            out["generation_eos_token_ids"] = eos_token_ids
            out["generation_eos_token_mode"] = args.eos_token_mode
            generation_rows.append(out)

        write_jsonl(generation_file, generation_rows)
        print(
            f"generated {len(generation_rows)}/{len(rows)} examples in {time.time() - start:.1f}s",
            flush=True,
        )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def evaluate(
    args: argparse.Namespace,
    generation_file: str,
    combined_file: str,
    summary_file: str,
    log_file: str,
) -> None:
    results = read_jsonl(generation_file)
    correct = 0
    combined_rows: list[dict[str, Any]] = []
    error_indices: list[int] = []
    math_verify_available = False
    try:
        import math_verify  # noqa: F401

        math_verify_available = True
    except Exception:
        math_verify_available = False

    start = time.time()
    with open(log_file, "w", encoding="utf-8") as logf:
        logf.write(f"Evaluation log for {args.output_suffix}\n")
        logf.write(f"Model: {args.model}\n")
        logf.write(f"Dataset: {args.dataset}\n")
        logf.write(f"math_verify_available: {math_verify_available}\n\n")

        os.environ.setdefault("IFM_MATH_VERIFY_INTERNAL_TIMEOUTS", "1")
        for idx, row in enumerate(results):
            check = verify_final_answer(
                {
                    **row,
                    "student_solution": row.get("generated_solution", ""),
                }
            )
            pred_answer = str(check.get("student_final_answer") or "")
            gold_answer = str(check.get("gold_answer") or "")
            is_correct = final_answer_check_is_correct(check)
            if is_correct:
                correct += 1
            else:
                error_indices.append(idx)
                logf.write(
                    f"Wrong index {idx}: pred={pred_answer!r} gold={gold_answer!r} "
                    f"id={row.get('problem_id')}\n"
                )
            out = dict(row)
            out["predicted_answer"] = pred_answer
            out["gold_answer"] = gold_answer
            out["correct"] = is_correct
            out["final_answer_check"] = check
            out["verification_method"] = TRAINING_REWARD_VERIFICATION_METHOD
            out["math_verify_available"] = math_verify_available
            combined_rows.append(out)

        total = len(results)
        accuracy = (correct / total) * 100 if total else 0.0
        generated_token_counts = [int(row.get("generated_token_count") or 0) for row in results]
        generated_solution_chars = [
            len(str(row.get("generated_solution") or "")) for row in results
        ]
        generated_solution_words = [
            len(str(row.get("generated_solution") or "").split()) for row in results
        ]
        logf.write("\n=== Final Evaluation Summary ===\n")
        logf.write(f"Total examples: {total}\n")
        logf.write(f"Correct: {correct}\n")
        logf.write(f"Incorrect: {total - correct}\n")
        logf.write(f"Accuracy: {accuracy:.2f}%\n")
        logf.write(f"Generated token count: {summarize_numbers(generated_token_counts)}\n")
        logf.write(f"Generated solution chars: {summarize_numbers(generated_solution_chars)}\n")
        logf.write(f"Generated solution words: {summarize_numbers(generated_solution_words)}\n")

    write_jsonl(combined_file, combined_rows)
    summary = {
        "model": args.model,
        "dataset_path": args.dataset,
        "output_suffix": args.output_suffix,
        "prompt_mode": args.prompt_mode,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "generation_file": generation_file,
        "output_file": combined_file,
        "log_file": log_file,
        "total_examples": len(results),
        "correct": correct,
        "incorrect": len(results) - correct,
        "accuracy": accuracy,
        "generated_token_count": summarize_numbers(generated_token_counts),
        "generated_solution_chars": summarize_numbers(generated_solution_chars),
        "generated_solution_words": summarize_numbers(generated_solution_words),
        "evaluation_time": time.time() - start,
        "verification_method": TRAINING_REWARD_VERIFICATION_METHOD,
        "math_verify_available": math_verify_available,
        "generation_eos_token_ids": (
            results[0].get("generation_eos_token_ids", []) if results else []
        ),
        "generation_eos_token_mode": (
            results[0].get("generation_eos_token_mode", "unknown") if results else "unknown"
        ),
        "error_indices": error_indices,
    }
    with open(summary_file, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    save_args(os.path.join(args.output_dir, f"{args.output_suffix}_args.json"), args)

    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard-index must be in [0, num_shards)")

    rows = [flatten_training_metadata(row) for row in read_jsonl(args.dataset)]
    if args.max_examples is not None:
        rows = rows[: args.max_examples]
    original_count = len(rows)
    if args.num_shards > 1:
        rows = [row for idx, row in enumerate(rows) if idx % args.num_shards == args.shard_index]
        print(
            f"Shard {args.shard_index}/{args.num_shards}: "
            f"{len(rows)} examples from {original_count}",
            flush=True,
        )

    generation_file = os.path.join(args.output_dir, f"math500_generated_{args.output_suffix}.jsonl")
    combined_file = os.path.join(args.output_dir, f"math500_combined_{args.output_suffix}.jsonl")
    summary_file = os.path.join(args.output_dir, f"summary_{args.output_suffix}.json")
    log_file = os.path.join(args.output_dir, f"errorindices_{args.output_suffix}.log")

    if not args.skip_generation:
        if os.path.exists(generation_file) and not args.force:
            print(
                f"Generated solutions already exist at {generation_file}; use --force to regenerate."
            )
        else:
            generate_solutions(args, rows, generation_file)

    if not args.skip_evaluation:
        evaluate(args, generation_file, combined_file, summary_file, log_file)


if __name__ == "__main__":
    main()
