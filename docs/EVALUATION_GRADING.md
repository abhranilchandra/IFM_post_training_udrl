# Optional final-answer LLM fallback

The separate implementation is `ifm_miles/eval_llm_judge.py`. The original
symbolic verifier, generation, rewards, and dataset-selection algorithms are
unchanged. The new default applies to the public reporting launchers, not the
low-level symbolic evaluator used for generating training data.

For every completion, retain the original automated verdict. If it is correct,
do not call the LLM. Otherwise ask the judge whether the candidate's final
answer is equivalent to the gold answer in the context of the question. The
judge gets the extracted final answer, question and gold answer; only when
extraction found no answer does it receive the last 8,192 response characters
to find an explicit final answer. It must not solve the problem, repair an
answer, or grade the derivation. A normal, valid JSON boolean verdict is required.
The evaluation denominator and truncation accounting never change.

## Arguments and environment

All `scripts/train/*.sh` and `scripts/eval/*.sh` accept the following options.
They can appear before or after the normal positional arguments. The same
settings can be exported for controllers started directly in Python.

| Argument | Environment | Default |
| --- | --- | --- |
| `--grading-mode` | `EVAL_GRADING_MODE` | `math_verify_llm_judge`; alternative `math_verify` |
| `--judge-provider` | `LLM_JUDGE_PROVIDER` | `openai`; alternative `huggingface` |
| `--judge-model` | `LLM_JUDGE_MODEL` | Configure an available OpenAI model / `openai/gpt-oss-120b`, depending on provider |
| `--judge-base-url` | `LLM_JUDGE_BASE_URL` | `https://api.openai.com/v1` / `http://127.0.0.1:8000/v1` |
| `--judge-api-key-env` | `LLM_JUDGE_API_KEY_ENV` | `OPENAI_API_KEY` / `LLM_JUDGE_API_KEY`; this is a variable name |
| `--judge-workers` | `LLM_JUDGE_WORKERS` | 8 concurrent requests, maximum 64 |
| `--judge-timeout` | `LLM_JUDGE_TIMEOUT` | 120 seconds per request |
| `--judge-attempts` | `LLM_JUDGE_ATTEMPTS` | 3; authentication/configuration HTTP errors fail immediately |
| `--judge-max-tokens` | `LLM_JUDGE_MAX_TOKENS` | 4096 completion tokens, including backend reasoning |
| `--judge-error-policy` | `LLM_JUDGE_ERROR_POLICY` | `error`; optional `keep_wrong` explicitly retains failed requests as wrong |

Use a Chat Completions-compatible OpenAI model. Supply the real key only through
the selected environment variable; replace the model placeholder with a model
available to your account. The Hugging Face option calls a separately
served OpenAI-compatible endpoint, such as vLLM serving `openai/gpt-oss-120b`;
it does not load 120B weights into the controller or the student evaluation GPUs.
An unauthenticated local server needs no key. An authenticated open-model server
uses `LLM_JUDGE_API_KEY`, or the environment variable selected by the argument.
Use a hostname reachable from the controller, not localhost on a different node.

API request shape follows the [OpenAI Chat Completions reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).
Serving the open model follows the [official gpt-oss/vLLM guide](https://developers.openai.com/cookbook/articles/gpt-oss/run-vllm).
Backend/model sampling defaults apply; the actual verdict, response model/ID,
usage, prompt version, and configured limits are saved for auditing.

## Outputs and resume

- Original `summary.json`, shard summaries and evaluated outputs: math-only,
  immutable inputs for training data and historical comparisons.
- `llm_judge/summary.json`: combined `metrics`, original `math_verify_metrics`,
  `llm_judge_statistics`, `judge_complete`, judge settings and protocol hash.
- `llm_judge/shards/`: complete reviewed responses, original mathematical
  diagnostics, `math_verify_correct`, judge decisions, and ordinary shard metrics.
- `llm_judge/decisions.jsonl`: durable request-hash cache; repeated equivalent
  requests share a decision, and successful requests survive interruption.
- `llm_judge/JUDGE_CONFIG.json`: input hashes and non-secret judge settings.

Keys never enter command arguments, requests' message content, manifests or
ledgers. The reporting controller makes requests after student generation; no
judge credentials need to be forwarded into GPU workers.

By default, a failed/unparseable/truncated judge response raises an error and
does not create a complete combined report. Fix the endpoint and repeat the
same command to reuse committed decisions. With explicit `keep_wrong`, the
report records errors and `judge_complete=false`; no samples are dropped.

`run_llm_judge.sh --input-dir ... --output-dir /another/report` lets you compare
another judge on the same saved rollouts. It requires no regeneration. A changed
judge/source configuration cannot silently overwrite a previous report.

Combined scores can only increase or stay equal to their math-only scores,
because accepted symbolic answers are never downgraded. This does not make the
LLM infallible. Compare checkpoints using the same grading mode, judge model,
prompt and token caps; existing published math-only results are not retroactively
changed. Teacher critiques remain a separate training-data feature.
