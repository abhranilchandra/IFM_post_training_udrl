# Prompts, targets, and masks

The canonical student system message is defined in
`ifm_miles/miles_runtime/prompts.py`:

```text
You are a math expert. Solve the problem step by step. Finally when you answer, end the answer in the format: Final Answer: The final answer is $\boxed{answer}$.
```

For Qwen instruction checkpoints the tokenizer renders:

```text
<|im_start|>system
<canonical system message><|im_end|>
<|im_start|>user
<actual question><|im_end|>
<|im_start|>assistant
```

The code uses the checkpoint's `apply_chat_template`, rather than maintaining
a second manually concatenated chat template. The displayed delimiters are
illustrative; exact tokens follow that checkpoint's pinned tokenizer.

## Outcome-conditioned UDRL

The final layouts append one of these assistant prefills after the template:

```text
Here is an incorrect way to solve it. The solution may have one or more incorrect steps:
```

```text
Here is a correct way to solve it. The solution has correct steps:
```

The target is the original sampled rollout, not the outcome tag, a gold
replacement solution, or a teacher's correction. Prompt tokens are masked.
Wrong-response terminal EOS is masked; correct-response terminal EOS is
supervised. The legacy `This was the original question ...` user-relabel layout
remains available explicitly, but is not silently used by finalized profiles.
Old source artifacts can contain `This is ...` tags; source auditing and final
rendering are separate operations.

## Teacher critique

For the wrong-only critique experiment, the assistant prefill becomes:

```text
Here is an incorrect way to solve it. The solution may have one or more incorrect steps. Feedback of why it was incorrect: <overall teacher critique>
```

The critique is also masked prompt context. The SFT target still consists of
the exact original wrong rollout tokens. Hidden teacher reasoning is not an SFT
target. The teacher sees the problem, candidate rollout, external label, and
gold solution for checking; it is instructed to summarize the main errors,
provide no replacement final value, and flag false-negative/unassessable cases
instead of inventing an error. Teacher flags and failed analyses cause logged
training exclusions, not changes to evaluation labels.

The teacher uses low reasoning with thinking enabled, temperature 0.2 and
top-p 1.0. These are critique-generation settings, distinct from the student's
temperature-1/top-p-0.95 rollout and evaluation protocol.

## Ordinary gold SFT and evaluation

Gold SFT adds no outcome prefill. It trains the unmodified human `solution`
field and a supervised EOS after the canonical prompt. It does not rewrite the
human solution into the system instruction's requested final-answer wording.

Evaluation also adds no outcome prefill or critique, regardless of training
method. The student code requests step-by-step work through the system message;
it does not enable an extra teacher-style hidden-thinking flag for evaluation.
The same prompt renderer and gold-answer verifier are used across methods.
