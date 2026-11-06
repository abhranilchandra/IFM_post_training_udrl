from __future__ import annotations

from typing import Any

from ifm_miles.prompts import exact_math_prompt


INSTRUCT_SYSTEM_PROMPT = (
    "You are a math expert. Solve the problem step by step. Finally when you answer, "
    "end the answer in the format: Final Answer: The final answer is "
    "$\\boxed{answer}$."
)

UDRL_PROMPT_TEMPLATE = (
    "This was the original question with instruction: {original_prompt}\n\n{outcome_tag}"
)


def actor_prompt(problem: str, mode: str) -> str | list[dict[str, str]]:
    problem = str(problem).strip()
    if mode == "base":
        return exact_math_prompt(problem)
    if mode == "instruct":
        return [
            {"role": "system", "content": INSTRUCT_SYSTEM_PROMPT},
            {"role": "user", "content": problem},
        ]
    if mode == "raw":
        return problem
    raise ValueError(f"Unsupported model.prompt_mode={mode!r}")


def prompt_as_text(prompt: str | list[dict[str, str]], tokenizer: Any) -> str:
    del tokenizer
    if isinstance(prompt, str):
        return prompt
    user_messages = [
        str(message.get("content") or "").strip()
        for message in prompt
        if message.get("role") == "user" and str(message.get("content") or "").strip()
    ]
    if user_messages:
        return user_messages[-1]
    return "\n\n".join(
        str(message.get("content") or "").strip()
        for message in prompt
        if str(message.get("content") or "").strip()
    )


def prompt_token_ids(prompt: str | list[dict[str, str]], tokenizer: Any) -> list[int]:
    if isinstance(prompt, str):
        return list(tokenizer.encode(prompt, add_special_tokens=False))
    rendered = tokenizer.apply_chat_template(
        prompt,
        tokenize=False,
        add_generation_prompt=True,
    )
    return list(tokenizer.encode(rendered, add_special_tokens=False))


def udrl_prompt(
    original_prompt: str | list[dict[str, str]],
    outcome_tag: str,
    *,
    model_prompt_mode: str,
    tokenizer: Any,
    prompt_layout: str = "legacy_user_relabel",
) -> str | list[dict[str, str]]:
    if prompt_layout == "offline_assistant_prefill":
        if model_prompt_mode != "instruct" or not isinstance(original_prompt, list):
            raise ValueError(
                "offline_assistant_prefill requires an instruct-mode structured prompt"
            )
        rendered = tokenizer.apply_chat_template(
            original_prompt,
            tokenize=False,
            add_generation_prompt=True,
        )
        return str(rendered) + str(outcome_tag).rstrip() + "\n"
    if prompt_layout != "legacy_user_relabel":
        raise ValueError(f"Unsupported UDRL prompt layout: {prompt_layout!r}")

    text = UDRL_PROMPT_TEMPLATE.format(
        original_prompt=prompt_as_text(original_prompt, tokenizer).strip(),
        outcome_tag=str(outcome_tag).strip(),
    )
    if model_prompt_mode == "instruct":
        return [{"role": "user", "content": text}]
    return text
