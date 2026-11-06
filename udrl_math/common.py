import json
import os
import random
import re
from dataclasses import asdict, is_dataclass
from datetime import datetime
from typing import Any, Iterable


BOXED_RE = re.compile(r"\\boxed\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
FINAL_RE = re.compile(
    r"(?:final\s*answer|answer|####)\s*(?:is|=|:)?\s*(.+?)(?:\.|\n|$)",
    flags=re.IGNORECASE,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_no}") from exc
    return rows


def write_jsonl(path: str, rows: Iterable[dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_args(path: str, args: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if is_dataclass(args):
        payload = asdict(args)
    elif hasattr(args, "__dict__"):
        payload = vars(args)
    else:
        payload = dict(args)
    payload["timestamp_utc"] = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def get_problem_id(example: dict[str, Any], index: int) -> str:
    for key in ("unique_id", "id", "problem_id"):
        if example.get(key) is not None:
            return str(example[key])
    return str(index)


def normalize_answer(text: str | None) -> str:
    if text is None:
        return ""
    text = str(text).strip()
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("$", "")
    text = re.sub(r"\s+", "", text)
    text = text.rstrip(".")
    return text


def extract_final_answer(text: str | None) -> str:
    if not text:
        return ""
    boxed = BOXED_RE.findall(text)
    if boxed:
        return boxed[-1].strip()
    finals = FINAL_RE.findall(text)
    if finals:
        candidate = finals[-1].strip()
        candidate = re.split(r"\s*(?:I hope|Therefore|Thus)\b", candidate)[0].strip()
        return candidate
    return ""


def best_gold_answer(example: dict[str, Any]) -> str:
    if example.get("answer") is not None:
        return str(example["answer"])
    return extract_final_answer(example.get("solution", ""))


def answers_match(prediction: str, target: str) -> bool:
    if not prediction or not target:
        return False
    try:
        from math_verify import parse, verify

        parsed_pred = parse(prediction)
        parsed_target = parse(target)
        if parsed_pred and parsed_target and verify(parsed_pred, parsed_target):
            return True
    except Exception:
        pass
    return normalize_answer(prediction) == normalize_answer(target)


def heuristic_reward(completion: str, prediction: str, target: str) -> tuple[float, str]:
    if answers_match(prediction, target):
        return 1.0, "correct"
    if prediction:
        return 0.5, "partial_final_answer"
    if completion and len(completion.strip()) >= 80:
        return 0.25, "partial_reasoning"
    return 0.0, "wrong_or_empty"


def math_prompt(problem: str, system_prompt: str | None = None) -> list[dict[str, str]]:
    user = (
        "Solve the math problem. Think step by step, and finish with a line of the form "
        "'Final Answer: The final answer is #### answer.'\n\n"
        f"Problem:\n{problem}"
    )
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user})
    return messages


def render_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return (
        "\n\n".join(f"{m['role'].title()}:\n{m['content']}" for m in messages) + "\n\nAssistant:\n"
    )


def sft_messages(
    problem: str, response: str, system_prompt: str | None = None
) -> list[dict[str, str]]:
    return math_prompt(problem, system_prompt=system_prompt) + [
        {"role": "assistant", "content": response.strip()}
    ]
