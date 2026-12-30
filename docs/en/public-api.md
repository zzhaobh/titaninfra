# Public Python API by task

[简体中文](../zh-CN/public-api.md) · [CPT walkthrough](api.md) · [Configuration](config.md) · [Evaluation](eval.md)

Start with the [Kimi-VL 16B MoE example](api.md). Import all configuration types from `titaninfra.config`. The last column lists the runtime or utility package to use with them.

| Task | From `titaninfra.config` | Runtime or utility |
|---|---|---|
| [Check local weights or fetch assets](#assets) | — | `titaninfra` · `diagnose_hf_checkpoint`, `download_hf_assets` |
| [Choose supervision or inspect a native action prompt](#messages) | `MessageMaskConfig` | `titaninfra` · `MessageCenter` |
| [Inspect a legacy formatter](#templates) | — | `titaninfra` · `list_templates`, `get_template`, `register_template` |
| [Set role and content block boundaries](#templateconfig) | `TemplateConfig`, `RoleTag`, `BlockTag` | `titaninfra.data.template_registry` · `get_template`, `register_template` |
| [Prepare and pack data](#records) | `StreamConfig`, `PackStrategy` | `titaninfra.data.grain_records` · `read`, `write`, `convert`, `inspect` |
| [Run and check training](#training) | `ModelConfig`, `TrainConfig` | `titaninfra` · `OfflineTrainer`, `TrainResult` |
| [Monitor training and control routing](#monitoring) | `LoggingConfig`, `PeriodicDiagnosticsConfig`, `ProfilingConfig`, `RLDiagnosticsConfig`, `BlockMetricsConfig`, `MoEBiasSchedule` | `titaninfra` · `MoEHealthPlugin` |
| [Train a policy](rl.md) | `RLConfig`, `GRPOConfig`, `PPOConfig`, `RolloutConfig` | `titaninfra` · `RLTrainer`, `titaninfra.rl` · `RLResult` |
| [Convert weights](#conversion) | — | `titaninfra` · `to_hf`, `from_hf` |
| [Compare curves and evaluate answers](#evaluation) | [`EvalConfig`](#evalconfig) | `titaninfra` · `compare_losses` and `titaninfra.eval` · `Evaluator`, `run_eval` |

<a id="assets"></a>

## Check the snapshot before launching workers

Use the [asset checks](api.md#asset-and-diagnostics-utilities) on the same directory you will pass as `hf_ckpt_path`. The helpers also live in `titaninfra.tools`.

- `download_hf_assets(repo_id, local_dir=..., asset_types=["tokenizer", "config"])` creates a subdirectory named after the repository. Inspect `ASSET_PATTERNS` before adding `additional_patterns`. For Kimi-VL include `tiktoken.model` and `tokenization_moonshot.py`. Review the code before trusting it. `download_all=True` can fetch large weights. The function returns a directory, with no revision pin or completeness guarantee.
- `diagnose_hf_checkpoint(hf_path, model_name=None, verbose=False)` returns a `DiagnosisResult`. Inspect `all_pass`, `missing_files` and `issues`. Check each file referenced by the weight index separately. This catches missing shards before allocating GPUs. Model-specific shapes and tokenizer compatibility still need separate checks.

<a id="messages"></a>

## Decide which tokens should contribute to loss

For Kimi-VL text, follow the [message conversion example](api.md#message-format-conversion-apis). Each step answers a different question.

1. `titaninfra.data.sft.message_converter.normalize_to_hf_messages(messages, system=None)` returns HF messages and aligned weights. Keep both. `to_ir_messages(messages, family="kimi_vl")` builds native blocks. Reattach the weights before encoding.
2. `titaninfra.data.schema.decode_sample` accepts JSON bytes or a JSON string. For small files, `decode_jsonl(path)` and `decode_json_array(path)` load lists of typed samples. A valid schema alone cannot guarantee a trainable reply.
3. Pass the original dictionary to `titaninfra.data.sft.dispatch.tokenize_sample(sample, tokenizer, family="kimi_vl")`. Omit `max_length` to inspect the full length. Check labels against `-100` before packing and again after next-token shifting. Use binary weights for this example.

To keep previous answers as context but supervise just the final answer, set `StreamConfig.message_mask` on a messages stream. This selects manual masking. Omit explicit `sft_mask_mode="auto"` and `thinking_scale`. Review existing per-message weights before switching. For this Kimi-VL example use plain text blocks with unit weights, no tools or reasoning fields and no text scaling.

```python
from titaninfra.config import MessageMaskConfig, PackStrategy, StreamConfig

chat = StreamConfig(
    local="/data/sft.jsonl",
    data_type="messages",
    family="kimi_vl",
    tokenizer_name="kimi_vl",
    # A single stream gets the whole sampling budget.
    proportion=1.0,
    pack_strategy=PackStrategy.FULL_SAMPLE,
    # Keep native role markers and check that complete samples fit.
    add_bos_eos=False,
    message_mask=MessageMaskConfig(
        # Leave earlier replies visible without training on them.
        history_scope="last_assistant",
    ),
)
```

`history_scope` also accepts `all_assistant` and `last_user_turn`. `type_overrides` supplies default multipliers by block type. Explicit block weights take precedence. Image, tool result and history summary blocks accept only zero. The `supervise_only` allowlist and `action` override are restricted to `inkling2_loop` and `qwen3`.

**Action protocols only.** `MessageCenter(tokenizer, family=...)` currently accepts those two families. For Kimi-VL inference use [Evaluator](#evaluation). For a supported action family, `render(messages)` exposes token IDs and stop policy. `encode_messages(messages, add_generation_prompt=False)` encodes a completed conversation. `decode_completion(token_ids, finish_reason=...)` parses the reply. The asynchronous `generate(messages, config=..., request_id=..., verify_action=True)` uses a configured vLLM token endpoint, checks the context budget and verifies prompt evidence. It returns the prompt, token IDs and parsed reply in a `MessageResult`.

<a id="templates"></a>

## Inspect a legacy prompt format

Use `titaninfra.data` for the legacy formatting functions. Kimi-VL training uses the native encoder above. Registering a template changes the local process registry only. It cannot add model support.

```python
from dataclasses import replace
from titaninfra import get_template, list_templates, register_template
from titaninfra.data import apply_template
from titaninfra.data.templates import validate_messages

messages = [
    {"role": "user", "content": "What is 6 times 7?"},
    {"role": "assistant", "content": "42"},
]
# Use a fresh lowercase name to avoid overwriting a formatter.
name = "local_chat_preview"
if name in list_templates():
    raise ValueError(name)
register_template(replace(get_template("chatml"), name=name))
report = validate_messages(messages, template_name=name)
if not report.is_valid:
    raise ValueError(report.errors)
for text, supervised in apply_template(get_template(name), messages):
    print(supervised, repr(text))
```

`list_templates()` includes aliases. `get_template(name)` resolves aliases case-insensitively and raises `ValueError` for unknown names. `register_template(template)` replaces an existing canonical definition under the same name. `ChatTemplate` holds formatting rules and `Role` holds the prefix and suffix. `infer_template_from_model_name(model_name)` is a heuristic that may return `None`.

`titaninfra.data.templates.validate_messages` returns a `ValidationResult` with errors and warnings. `apply_template` emits text and loss flags. Use `add_generation_prompt=True` to append the response prompt for supported templates. `encode_with_template(tokenizer, template, messages, max_length=4096, train_on_inputs=False)` also builds labels with `IGNORE_INDEX` for masked positions. `remove_thought(content, thought_words)` uses a pair of delimiters to strip reasoning text. Apply it only if the dataset calls for that change.

## `TemplateConfig`

Use `titaninfra.data.template_registry` for role and block delimiters. The root `get_template` looks up the `ChatTemplate` format above. Registering tags affects only the separate registry in the current process. Native encoders still require model support.

```python
from titaninfra.config import BlockTag, RoleTag, TemplateConfig
from titaninfra.data import template_registry

template = TemplateConfig(
    "local_preview",
    roles={"user": RoleTag("<user>", "</user>")},
    blocks={"text": BlockTag()},
)
template_registry.register_template(template)
assert template_registry.get_template("local_preview") is template
```

Supply a lowercase `name` and both mappings, `roles` and `blocks`. Both `RoleTag` and `BlockTag` default to `start=""` and `end=""`.
The remaining defaults are `bos=""`, `eos=""`, `image_placeholder=""`, `image_token_id=None` and `default_image_tokens=576`.
The frozen object still contains mutable dictionaries. Copy them and choose a new name when deriving a template.

<a id="records"></a>

## Check the original rows before packing

`titaninfra.data.grain_records.read` opens a local source as indexed `Records`. Give it the same `split` and `stream_id` you intend to track. For a bundle, open the manifest directory and inherit those fields. Set `media_root` for external image references on raw sources.

```python
from titaninfra.data.grain_records import read

rows = read("/data/raw/sft.parquet", stream_id="messages")
# Bound each read window independently of the training batch size.
budget = 16 * 1024 * 1024
assert len(rows) > 0
preview = rows.take(range(min(3, len(rows))), max_bytes=budget)
for record in preview:
    print(record.ordinal, record.content_digest, record.digest)
# Read in order without building a list of every record.
count = sum(len(batch) for batch in rows.batches(batch_size=16, max_bytes=budget))
assert count == len(rows)
```

`RecordV1.content_digest` covers the payload. `digest` also binds source ID, ordinal, split and stream ID. A smaller `batch_size` can help fit a window under `max_bytes`. A single oversized record still needs a larger budget. This controls reads, without imposing a total process memory limit.

For a [round trip](api.md#grain-cli-and-recordv1-api), pass the complete view to `write(records, dst, format=...)` or convert a path directly with `convert(src, dst, src_format=..., dst_format=...)`. Use a fresh destination. `inspect(dst, baseline=rows, stats=True)` checks order and identity. If `same_content` holds but `same_identity` fails, examine `ordinal` and `field` before reusing a saved cursor.

In `StreamConfig` use `PackStrategy.HARD_TRUNCATE` for continuous text and `PackStrategy.FULL_SAMPLE` for whole conversations. SFT drops conversations longer than `seq_len + 1` tokens before shifting. A fresh run with `proportion` on multiple streams targets nonpadding input shares by default. Recheck the actual supervised token mix after changing packing or sequence length.

<a id="training"></a>

## Run a job and check its result

The [five training blocks](api.md) form one script. `ModelConfig` sets the model and parallel layout. For [Kimi-VL](kimi-vl-5d.md) use `kimi_k2_7/Kimi-VL-A3B` with four ranks, `dp_shard=4` and `ep=4`. EP reuses ranks. Keep `dp_replicate=tp=cp=pp=1`. `TrainConfig` controls the optimizer, batch, schedule and outputs. Omit `data_loading` for Grain. For this mix of text and complete conversations, use `grain_budget_policy="cumulative"` and explicit `steps` for `proportion`. For [finite quotas](data.md#mixing-and-scheduling), omit `steps` with `choose` or `repeat`.

Import `OfflineTrainer` and `RLTrainer` from `titaninfra`. Both constructors record the request. Call `.run()` to start training. For example, `result = OfflineTrainer(model=model, train=train, streams=streams, hf_ckpt_path=hf).run()` returns a `TrainResult`. Mixing text and message streams selects CPT. Passing `task_name` can change the output directory. Call the function below with `result` to check the 1,000-step example at its default path.

```python
from pathlib import Path
from titaninfra import TrainResult
from titaninfra.eval import check_checkpoint_dir, check_train_result

def check_cpt(result: TrainResult) -> None:
    check_train_result(result, expected_stage="cpt", min_steps=1000)
    assert result.model_name == "kimi_k2_7/Kimi-VL-A3B"
    # Check the actual directory because ckpt_dir can be relative.
    root = Path("/outputs/kimi-api-cpt/checkpoints")
    assert (root / "step-1000" / ".metadata").is_file()
    # Inspect shard presence separately from data cursor recovery.
    check_checkpoint_dir(str(root), expect_dataloader_state=False)
```

`steps` reports the training horizon. `ckpt_dir` may be `None` when saving is off. The directory helper searches for a valid step on rank zero and may find an older one. Verify the intended step and its shards before export. For Grain recovery use `checkpoint_format="grain"` with `expected_next` set to the expected next cursor.

Other checks in `titaninfra.eval` answer narrower questions. These are assertion helpers. Keep Python assertions enabled.

| Question | Check |
|---|---|
| Did the schedule advance? | `check_checkpoint_resume_continuity(first, second)` checks stage and increasing steps. `check_repeat_scheduling(result, expected_max_steps=...)` bounds the inferred horizon. Neither verifies identical replay. |
| Is a CPU batch correctly masked? | `validate_sft_batch(step, input_dict, labels, seq_len=...)` checks a batch. `make_batch_validator(seq_len, every_n_steps=10)` builds a callback for step 1 and every tenth step. Only pass `expected_markers` or `stop_marker_token` after checking the tokenizer. |
| Are summary fields present? | `check_wandb_offline_metrics(dump_folder, required_keys=[...])` checks named fields. `check_per_stream_metrics(dump_folder, stream_ids)` looks for token counters. `check_resume_tokens_continuity(first_dir, second_dir)` checks that the total increased. |
| Are the reported metrics plausible? | Pass `dump_folder` to `check_training_health` and `check_moe_health_metrics`. Also supply the actual `vocab_size` to `check_sft_data_health` and `check_eval_metrics` for loss comparisons. |

The summary helpers read W&B files under `dump_folder/wandb`. Missing summaries can skip checks. Confirm that the expected run and fields exist before treating a clean return as evidence. Trackio and JSONL logs require their own readers.

<a id="monitoring"></a>

## Separate observation from changes to training

For the four-rank example, use the [independent logging schedules](config.md) to sample expert loads less often than training loss. A local sample shows skew on that rank. A group reduction adds communication and can reveal whether other ranks compensate. Use identical intervals across participating ranks. Scheduled probes require `pp=1`.

- Set `LoggingConfig` on `TrainConfig.logging`. Use `logging.diagnostics.resources` for system monitoring, `logging.profiling` for traces and `logging.rl` for optional rollout records. For supported Grain runs only, `BlockMetricsConfig(enabled=True, loss=True, token_counts=True)` goes in `logging.diagnostics.block_metrics`. Select at least one of loss or counts. Leave block metrics off for the Kimi-VL example.
- For custom loops, `MoEHealthPlugin(model_parts, parallel_dims=..., mode="sample")` observes due updates. `mode="window"` accumulates across updates. Call `begin_update(step, moe_health=..., ep_reduce=...)` once before the microbatches, then `finish_update(committed=...)` once after the update. For a group reduction, supply a positive `ep_reduce_interval` and parallel dimensions with a loss mesh when constructing the plugin. Pass `committed=False` on rollback. Remove hooks with `remove_hooks()` at shutdown. The older `collect(step, trainer)` interface requires `mode=None`.
- `titaninfra.monitoring.SVEntropyPlugin` samples weight matrices. Limit `max_layers` and increase `interval` to reduce CPU work. In asynchronous mode bound `max_pending` and `max_snapshot_bytes`, poll results and call `close(step)` at shutdown.
- `TrainConfig.moe_bias_schedule` changes routing on models with adjustable expert bias. `MoEBiasSchedule(calibration_steps=0, calibration_multiplier=50.0, freeze_after=None)` disables calibration and leaves bias updates unfrozen. A positive calibration period scales the bias update rate while the learning rate is zero. With `freeze_after=100`, step 100 still updates bias and step 101 freezes it. With `freeze_expert_bias=True`, keep only `calibration_steps` for a zero-LR phase. A custom multiplier requires positive calibration steps and active bias updates. Keep these settings fixed when measuring monitoring cost.

<a id="conversion"></a>

## Choose a checkpoint for the next task

- **Serve or evaluate.** [Export a complete step](api.md#checkpoint-conversion) with `to_hf(dcp_path, output_path, model_name, hf_assets_path=..., export_dtype="bfloat16")`. The default dtype is `float16`. A complete HF shard map takes priority over `max_shard_size`. Keep the original Kimi snapshot for the tokenizer and custom Python modules.
- **Initialize a new run.** `from_hf(hf_path, output_path, model_name)` converts unquantized HF weights to a model-only DCP. Both converters return a path. Give each a separate fresh output directory.
- **Resume.** Preserve the full training checkpoint with optimizer, scheduler and data state. A weights round trip loses these states.

<a id="evaluation"></a>

## Compare learning curves and answers

Use `compare_losses(log_dirs, labels=..., metric="loss", output_path=..., show=False)` for matched training experiments. Align the step axis and label order. The helper reads `tb/` events or the first CSV and returns steps and values by label. Check for empty curves. For task accuracy use `titaninfra.eval` on a separate inference worker.

The example requires a GPU with enough memory, a working vLLM installation, a reviewed Kimi snapshot and [GSM8K data](eval.md). The context manager closes the backend. Use `limit` to bound the total examples and `batch_size` to bound each generation call.

```python
from titaninfra.eval import Evaluator

with Evaluator(
    "/models/Kimi-VL-A3B-Thinking",
    family="kimi_vl",
    # Reserve context for both the prompt and response.
    max_model_len=8192,
    max_new_tokens=1024,
    # Enable only for a reviewed local snapshot.
    trust_remote_code=True,
) as ev:
    question = "What is 6 times 7?"
    print(len(ev.render(question).token_ids))
    answer = ev.generate(question, temperature=0.0)
    print(answer.finish_reason, answer.content, answer.diagnostics)
    result = ev.run(
        "gsm8k",
        "/data/gsm8k.jsonl",
        limit=16,
        batch_size=8,
    )
    result.wrong().show(5)
```

`generate` returns a `GenerationResult` with prompt and completion IDs. `run` returns an `EvalResult`. Give `run` a fresh `output_dir` to save predictions and summary, and `step` to label the checkpoint. `compare([result, "/eval/other/summary.json"])` returns a `ComparisonResult` with `show()`. Compare runs on the same examples, scorer and decoding settings.

### `EvalConfig`

For offline batches, pass an `EvalConfig` to `run_eval(job)` to get the summary dictionary. Periodic checks during RL use [`EvaluationConfig`](rl-settings.md#evaluationconfig).
Follow the [evaluation guide](eval.md) to prepare a GPU, vLLM, local weights and data. Review the local code before enabling it in this example.

```python
from pathlib import Path

from titaninfra.config import EvalConfig
from titaninfra.eval import run_eval

job = EvalConfig(
    checkpoint=Path("/models/Kimi-VL-A3B-Thinking"),
    data=Path("/data/gsm8k.jsonl"),
    output_dir=Path("/eval/kimi-100"),
    family="kimi_vl",
    task="gsm8k",
    limit=16,
    trust_remote_code=True,  # Only after reviewing the local tokenizer code.
)
summary = run_eval(job)
```

| Fields and defaults | How to choose |
|---|---|
| `checkpoint`, `data`, `output_dir`, `family`, `task` | All five are required. Use `pathlib.Path` for paths and an empty report directory separate from the inputs. |
| `checkpoint_format="hf"`, `model_name=None`, `hf_assets=None`, `export_dir=None`, `export_dtype="bfloat16"` | For `"dcp"` specify the model name, HF assets directory and a separate empty export directory. |
| `tokenizer=None`, `trust_remote_code=False`, `step=None` | The tokenizer defaults to the model directory. A checkpoint name such as `step-100` supplies the step when omitted. |
| `split="test"`, `limit=None`, `scorer=None` | Score the full selected split by default with the task's scorer. |
| `temperature=0.0`, `top_p=1.0`, `max_new_tokens=1024`, `max_model_len=None`, `seed=0` | An explicit context limit must fit the prompt and the maximum reply. |
| `tensor_parallel_size=1`, `gpu_memory_utilization=0.9`, `dtype="auto"` | Set tensor parallelism, GPU memory fraction and precision for vLLM inference. |
