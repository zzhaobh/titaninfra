# Offline checkpoint evaluation

[简体中文](../zh-CN/eval.md) · [Python · EvalConfig](public-api.md#evalconfig) · [README](../../README.md) · [Message system specification](message-system.md)

`python -m titaninfra.eval` manually evaluates a local training checkpoint without network access.
Prompt encoding and completion parsing always use the native TitanInfra family encoders
(`render_prompt` / `parse_completion` / `stop_policy_for`) over vLLM token-in/token-out inference;
the evaluation path never calls Jinja `apply_chat_template`.

Prepare a local vLLM installation, Transformers, tokenizer, and weights before disconnecting.
Install the `eval` extra for `math_verify`, `datasets` for `save_to_disk` datasets, and the training
stack for DCP conversion. Use `--trust-remote-code` only for reviewed local code.

## Run and compare

This comparison scores generated answers. To check the binary loss masks used by `full_preload` training, inspect the [encoded labels](api.md#to_ir_messages) separately.

Compare two Kimi-VL-A3B Thinking checkpoints (16B MoE) on the same text questions. Use the matching local tokenizer for both steps. Review `tokenization_moonshot.py` before allowing local Python code to run.

Point `--checkpoint` at each complete local HF directory. Change `--step` and `--output-dir` together. Keep the same task, data, renderer and decoding settings so that `compare` can match the two reports.

```bash
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# Evaluate an exported HF checkpoint
python -m titaninfra.eval run --checkpoint /models/kimi-vl/step-100 --family kimi_vl \
  --tokenizer /models/Kimi-VL-A3B-Thinking --trust-remote-code \
  --task gsm8k --data /data/gsm8k.jsonl --output-dir /eval/kimi-100 --step 100

# Change checkpoint, output directory and step together. Keep the tokenizer fixed.
python -m titaninfra.eval run --checkpoint /models/kimi-vl/step-200 --family kimi_vl \
  --tokenizer /models/Kimi-VL-A3B-Thinking --trust-remote-code \
  --task gsm8k --data /data/gsm8k.jsonl --output-dir /eval/kimi-200 --step 200

# Compare checkpoints on identical task, data, renderer, and sampling settings
python -m titaninfra.eval compare /eval/kimi-100/summary.json /eval/kimi-200/summary.json \
  --output-dir /eval/trend

# Script entry point (same CLI)
python scripts/eval/run_offline_eval.py run --checkpoint /models/Kimi-VL-A3B-Thinking --family kimi_vl \
  --task jsonl --data /data/questions.jsonl --output-dir /eval/kimi --trust-remote-code
```

Use separate new or empty directories for each export and report. Output directories must not
overlap the source checkpoint, HF assets, or export directory. DCP requires `.metadata` and matching
`--model-name` / `--hf-assets`. Use `--tokenizer` to override the local checkpoint tokenizer. Set
`--step` for directory names other than `step-N`. Set `--max-model-len` to fail before generation
when prompt length plus `--max-new-tokens` (default 1024) exceeds the context window. Each prompt
gets one completion (`n=1`, temperature `0` by default). The offline vLLM engine is closed after
each `run` to release GPU memory.

For direct DCP evaluation, `--checkpoint-format dcp` triggers a CPU export. Supply `--model-name kimi_k2_7/Kimi-VL-A3B`, matching `--hf-assets` and a fresh `--export-dir`. Keep `--tokenizer` pointed at the audited Thinking directory. The exporter does not copy `tiktoken.model` or `tokenization_moonshot.py`. If your backend needs additional model code, prepare complete local HF directories before using the commands above.

## Python API (Jupyter)

Each `Evaluator` loads the model once. `render` only encodes the prompt. Use `with Evaluator(...) as ev:` for automatic cleanup or call `ev.close()` as below. Results remain available after closing.

`run` accepts row iterables, local JSONL files and saved datasets. It submits 64 prompts per batch by default; `batch_size=None` submits all at once. `output_dir` is optional for `run` and `compare`. Use `save` later to write CLI-compatible files to a new or empty directory. Compare runs with matching data and settings. MoE outputs may vary between runs even at `temperature=0`.

```python
from titaninfra.eval import Evaluator, compare

ev = Evaluator("/models/Kimi-VL-A3B-Thinking", family="kimi_vl", max_model_len=8192, trust_remote_code=True)
try:
    display(ev.render("What is 6 * 7?"))
    display(ev.generate("What is 6 * 7?"))
    sample = ev.run("gsm8k", [{"question": "What is 6 * 7?", "answer": "#### 42"}])
    res = ev.run("gsm8k", "/data/gsm8k.jsonl", limit=16, batch_size=8, step=100)
finally:
    ev.close()

display(res, res.metrics, res.to_pandas())
res.wrong().show(5)
res.save("/eval/run-1")
compare([res, "/eval/other/summary.json"]).show()
```

## Tasks and input format

Input is a local `.jsonl` file or a `datasets.save_to_disk()` directory (`--split test` selects a
split from a `DatasetDict`). `--limit N` selects the first N rows.

- `gsm8k`: requires `question` and `answer` containing `#### <number>`; scores with `Decimal` numeric
  comparison (`numeric-v2` takes the last `#### <number>` or `\boxed{...}` in the output, or a bare
  numeric string if neither marker is present; commas and signs supported).
- `math500`: requires `problem` and `answer`; scores the `\boxed{}` prediction with `math_verify`.
- `jsonl`: requires `gold` and exactly one of `question` or `messages`; defaults to `exact` matching
  after newline and outer-whitespace normalization. Use `--scorer` to override the default scorer.

```jsonl
{"id":"one","question":"What is 1+1? Reply with a digit.","gold":"2"}
{"id":"two","messages":[{"role":"system","content":"Reply briefly."},{"role":"user","blocks":[{"type":"text","text":"Repeat hello"}]}],"gold":"hello"}
```

Only text prompts ending with a `user` turn are supported. Image, tool, and unsupported thinking
blocks fail loudly rather than falling back to Jinja. Families must declare a `stop_policy`; an
explicit empty `stop_token_ids` tuple is valid, while a missing policy aborts the run.

## Outputs and metrics

Each run writes `samples.jsonl` (per-sample prompt/completion token IDs, raw text, parsed content,
score, finish reason, and parser/scorer diagnostics) followed by `summary.json`
(`status: "complete"`). Partial runs never publish a completed summary.

- Only `parse_completion(...).content` is scored, so reasoning traces do not pollute extraction.
- `finish_reason == "length"` is counted as `truncated` and scores `0` even if a partial answer
  appears correct; `truncated_rate` and `accuracy_on_stopped` are reported alongside `accuracy`.
- Malformed model outputs that fail family parsing score `0` and increment `counts.unparseable`.
  If the engine reports stopping on a family stop/EOS token but drops the terminal token ID, the run
  fails loudly so engine stop-token retention issues are not mistaken for model regressions.
- `compare` validates matching data hash, rendered prompt-token hash, task, scorer, scorer version,
  prompt version, family, renderer version, stop token IDs, and sampling parameters before writing
  `comparison.csv` and `comparison.md` with adjacent accuracy deltas in percentage points.

## Run-to-run variance

`temperature=0` does not guarantee bit-identical generations across runs for MoE models on vLLM:
continuous batching and expert GEMM reduction order can flip near-tie tokens and change a reasoning
path. Do not gate training stability on tiny samples (e.g. 8 rows, where one flipped answer is
12.5 pp). Use a fixed evaluation set of at least a few hundred rows and judge trends across multiple
checkpoints, alongside `truncated_rate` and `unparseable_rate`.
