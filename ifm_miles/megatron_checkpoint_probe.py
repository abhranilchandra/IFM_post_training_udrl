from __future__ import annotations

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from ifm_miles.full_corrected_solution import best_gold_answer
from ifm_miles.prompts import exact_math_prompt
from miles.backends.megatron_utils.initialize import init as megatron_init
from miles.backends.megatron_utils.model import forward_only, initialize_model_and_optimizer
from miles.backends.training_utils.data import DataIterator
from miles.backends.training_utils.loss import get_log_probs_and_entropy
from miles.utils.arguments import parse_args


def add_probe_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--probe-dataset", required=True)
    parser.add_argument("--probe-output", required=True)
    parser.add_argument("--probe-max-examples", type=int, default=8)
    parser.add_argument("--probe-max-seq-length", type=int, default=2048)
    return parser


def read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def best_answer(row: dict[str, Any]) -> str:
    for key in ("gold_answer", "answer", "parsed_solution", "solution_answer"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return best_gold_answer(row)


def make_probe_rollout(
    args: argparse.Namespace, rows: list[dict[str, Any]]
) -> tuple[dict[str, list[Any]], list[dict[str, Any]]]:
    tokenizer = AutoTokenizer.from_pretrained(args.hf_checkpoint, trust_remote_code=True)
    rollout_data: dict[str, list[Any]] = {
        "tokens": [],
        "loss_masks": [],
        "total_lengths": [],
        "response_lengths": [],
    }
    metadata: list[dict[str, Any]] = []

    for idx, row in enumerate(rows[: args.probe_max_examples]):
        problem = str(row.get("problem") or row.get("question") or "").strip()
        answer = best_answer(row)
        if not problem or not answer:
            continue
        prompt = exact_math_prompt(problem)
        target = f" Final Answer: The final answer is $\\boxed{{{answer}}}$. I hope it is correct."
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        target_ids = tokenizer.encode(target, add_special_tokens=False)
        if not target_ids:
            continue
        budget = max(1, args.probe_max_seq_length - len(target_ids))
        prompt_ids = prompt_ids[-budget:]
        token_ids = prompt_ids + target_ids
        if len(token_ids) < 2:
            continue

        tokens = torch.tensor(token_ids, dtype=torch.long, device=torch.cuda.current_device())
        rollout_data["tokens"].append(tokens)
        rollout_data["loss_masks"].append(
            torch.ones(len(target_ids), dtype=torch.int, device=torch.cuda.current_device())
        )
        rollout_data["total_lengths"].append(len(token_ids))
        rollout_data["response_lengths"].append(len(target_ids))
        metadata.append(
            {
                "index": idx,
                "problem_id": row.get("problem_id") or row.get("unique_id") or row.get("id") or idx,
                "answer": answer,
                "prompt_tokens": len(prompt_ids),
                "target_tokens": len(target_ids),
            }
        )

    if not rollout_data["tokens"]:
        raise RuntimeError("No valid probe rows were built.")
    return rollout_data, metadata


def summarize_log_probs(
    logits: torch.Tensor,
    *,
    args: argparse.Namespace,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    with_entropy: bool = False,
    max_seq_lens: list[int] | None = None,
    non_loss_data: bool = False,
) -> dict[str, list[torch.Tensor]]:
    return get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=unconcat_tokens,
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        with_entropy=with_entropy,
        max_seq_lens=max_seq_lens,
    )


def main() -> None:
    args = parse_args(add_custom_arguments=add_probe_args)
    args.no_load_optim = True
    args.no_load_rng = True
    args.exit_on_missing_checkpoint = True
    args.num_rollout = max(1, getattr(args, "num_rollout", 1))
    args.rollout_batch_size = max(1, getattr(args, "rollout_batch_size", 1))
    args.n_samples_per_prompt = max(1, getattr(args, "n_samples_per_prompt", 1))

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(
            backend=args.distributed_backend,
            timeout=timedelta(minutes=args.distributed_timeout_minutes),
        )

    megatron_init(args)
    rows = read_jsonl(args.probe_dataset)

    model, optimizer, opt_param_scheduler, iteration = initialize_model_and_optimizer(args)
    del optimizer, opt_param_scheduler

    rollout_data, metadata = make_probe_rollout(args, rows)
    data_iterators = [DataIterator(rollout_data, micro_batch_size=1)]
    num_microbatches = [1 for _ in rollout_data["tokens"]]

    result = forward_only(
        summarize_log_probs,
        args,
        model,
        data_iterators,
        num_microbatches,
        store_prefix="probe_",
    )

    if (not dist.is_initialized()) or dist.get_rank() == 0:
        log_probs = result.get("probe_log_probs") or []
        per_example: list[dict[str, Any]] = []
        for item, lps in zip(metadata, log_probs, strict=False):
            lps_cpu = lps.detach().float().cpu()
            mean_logprob = float(lps_cpu.mean().item()) if lps_cpu.numel() else 0.0
            per_example.append(
                {
                    **item,
                    "mean_logprob": mean_logprob,
                    "mean_nll": -mean_logprob,
                    "num_scored_tokens": int(lps_cpu.numel()),
                }
            )
        mean_nll = (
            sum(row["mean_nll"] for row in per_example) / len(per_example) if per_example else None
        )
        output = {
            "checkpoint_load": args.load,
            "checkpoint_iteration": iteration,
            "hf_checkpoint_for_config_tokenizer": args.hf_checkpoint,
            "dataset": args.probe_dataset,
            "num_examples": len(per_example),
            "mean_nll": mean_nll,
            "examples": per_example,
        }
        Path(args.probe_output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.probe_output, "w", encoding="utf-8") as handle:
            json.dump(output, handle, indent=2, sort_keys=True)
        print(json.dumps(output, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
