from __future__ import annotations

from ifm_miles.miles_runtime.prompts import (
    INSTRUCT_SYSTEM_PROMPT,
    actor_prompt,
    prompt_token_ids,
    udrl_prompt,
)


class _TokenizerMustNotRenderNestedChat:
    def apply_chat_template(self, *_args, **_kwargs):
        raise AssertionError("UDRL prompt construction must not render nested chat markup")


def test_instruct_system_prompt_matches_mentor_requested_wording():
    assert INSTRUCT_SYSTEM_PROMPT == (
        "You are a math expert. Solve the problem step by step. Finally when you answer, "
        "end the answer in the format: Final Answer: The final answer is $\\boxed{answer}$."
    )
    assert "I hope it is correct" not in INSTRUCT_SYSTEM_PROMPT


def test_instruct_udrl_prompt_keeps_one_structured_chat_layer():
    original = actor_prompt("What is 1 + 1?", "instruct")

    prompt = udrl_prompt(
        original,
        "This is an incorrect way to solve the problem:",
        model_prompt_mode="instruct",
        tokenizer=_TokenizerMustNotRenderNestedChat(),
    )

    assert prompt == [
        {
            "role": "user",
            "content": (
                "This was the original question with instruction: What is 1 + 1?\n\n"
                "This is an incorrect way to solve the problem:"
            ),
        }
    ]


def test_offline_assistant_prefill_layout_matches_final_udrl_dataset_prompt():
    class Tokenizer:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert messages == actor_prompt("What is 1 + 1?", "instruct")
            assert tokenize is False
            assert add_generation_prompt is True
            return "<|im_start|>system\nSYSTEM<|im_end|>\n<|im_start|>user\nQUESTION<|im_end|>\n<|im_start|>assistant\n"

    prompt = udrl_prompt(
        actor_prompt("What is 1 + 1?", "instruct"),
        "Here is an incorrect way to solve it. The solution may have one or more incorrect steps:",
        model_prompt_mode="instruct",
        tokenizer=Tokenizer(),
        prompt_layout="offline_assistant_prefill",
    )

    assert prompt == (
        "<|im_start|>system\nSYSTEM<|im_end|>\n"
        "<|im_start|>user\nQUESTION<|im_end|>\n"
        "<|im_start|>assistant\n"
        "Here is an incorrect way to solve it. The solution may have one or more incorrect steps:\n"
    )


def test_base_udrl_prompt_preserves_the_full_base_instruction():
    original = actor_prompt("What is 1 + 1?", "base")

    prompt = udrl_prompt(
        original,
        "This is an incorrect way to solve the problem:",
        model_prompt_mode="base",
        tokenizer=object(),
    )

    assert isinstance(prompt, str)
    assert str(original).strip() in prompt
    assert prompt.endswith("This is an incorrect way to solve the problem:")


def test_instruct_token_count_uses_rendered_ids_not_batch_encoding_keys():
    class Tokenizer:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert tokenize is False
            assert add_generation_prompt is True
            return "rendered:" + messages[-1]["content"]

        def encode(self, text, *, add_special_tokens):
            assert add_special_tokens is False
            return list(range(len(text.split())))

    prompt = actor_prompt("What is 123 plus 456?", "instruct")

    token_ids = prompt_token_ids(prompt, Tokenizer())

    assert len(token_ids) == 5
