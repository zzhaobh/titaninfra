# API Reference

[简体中文](../zh-CN/api.md) · [README](../../README.md) · [Configuration reference](config.md) · [Architecture](architecture.md) · [Research](research.md)

We provide a unified API for data conversion, model configuration, training, and checkpoint management. Pretrain, SFT, and CPT share `Trainer`. Native RL (GRPO and critic-free PPO, 1.3.0; actor-critic PPO, 1.4.0) is a separate public API under `titaninfra.rl` — see the [RL guide](rl.md).

**Grain** is the default and only `TrainConfig.data_backend`. After [installation](../../README.md#elastic-grain), pass [indexed streams](data.md#elastic-grain-input-budgets) to `Trainer`: text for pretraining, messages for SFT or both for CPT. See [supported layouts](training.md#grain-dcp).

[Grain CPT](../../examples/api_tour.py) reads JSONL and Parquet directly. Optional `convert_records(text, messages, output)` uses `read`, `write`, `convert` and `inspect` to export and compare two [RecordV1 bundles](data.md#recordv1). Use new destinations under an existing parent. `name` and `tokenization.name` are optional; the library manages digests. The stream IDs are `text` and `messages`. Export fails on a content or identity mismatch against the original stream. To use the bundles, change only each `local` to the full `text.parquet` or `messages.jsonl` directory, respectively.

## Root exports

```python
from titaninfra import (
    ModelConfig, TrainConfig, StreamConfig, PackStrategy,
    Trainer, TrainResult,
    to_hf, from_hf,
    download_hf_assets, compare_losses, diagnose_hf_checkpoint,
    get_template, list_templates, register_template,
    MoEHealthPlugin, MoEBiasSchedule,
)
```

## ModelConfig

`ModelConfig(name="qwen3/8B", ...)` selects a `<family>/<flavor>` and its distributed strategy.

### Required algorithm fields

| Field | Typical value | Meaning |
|---|---|---|
| `dtype` | `"bf16"` | Forward/backward compute precision. |
| `param_dtype` | `"fp32"` | Parameter/master-weight storage precision. |
| `attn_backend` | `"flex"` | Flex Attention backend; it is the only accepted backend. |
| `attn_mask_type` | `"block_causal"` or `"causal"` | Packed-document or standard causal masking. |
| `ac_mode` | `"none"`, `"selective"`, `"full"`, `"memory_budget"` | Activation recomputation policy. |
| `compile` | `False` | Whether to enable `torch.compile`. |

Common optional fields include `dp_shard=-1`, `dp_replicate=1`, `tp=1`, `cp=1`, `ep=1`, `cpu_offload=False`, and `kernel_impls=[]`. `pp` exists in the configuration model but Pipeline Parallelism is outside the current supported scope.

Use `dtype="bf16"`, `param_dtype="fp32"`, and `optimizer_state_dtype="fp32"` as the default mixed-precision starting point. Pure-bf16 master weights can lose small optimizer updates.

## TrainConfig

`TrainConfig` defines optimizer, scheduler, runtime, and checkpoint behavior.

### Required fields

```text
local_batch_size, global_batch_size, seq_len,
optimizer_name, lr, beta1, beta2, eps, weight_decay,
optimizer_state_dtype, min_lr_ratio, lr_decay_type, max_grad_norm
```

You must also explicitly choose **one** of `warmup_steps` or `warmup_ratio`. `steps` is required for `proportion` scheduling; `repeat` and `choose` derive total steps from the streams.

Frequently used optional fields include `ckpt_interval`, `keep_latest_k`, `resume_from`, `dump_folder`, `task_name`, `log_interval`, `seed`, `last_save_model_only`, and `last_save_in_hf`.

## StreamConfig

Each stream independently declares its Grain source, tokenizer, data type, packing, and mixing mode.

```python
StreamConfig(
    local="/data/general.jsonl",
    tokenizer_name="qwen3",
    data_type="text",
    proportion=0.7,
    pack_strategy=PackStrategy.HARD_TRUNCATE,
)
```

- `local` (required): a local source or complete bundle; with `remote`, a dedicated writable cache directory.
- `tokenizer_name` and `family`: optional; must match the model family when set. `TrainConfig.tokenizer_path` supplies the assets.
- `data_type`: `"text"` (default) or `"messages"`.
- `remote`: optional remote Parquet or Lance source.
- `pack_strategy`: `HARD_TRUNCATE`, `SENTENCE_BOUNDARY`, `FULL_SAMPLE`, or `NO_PACK`.
- `proportion`, `repeat`, `choose`: mutually exclusive mixing controls. All streams in one run must use the same mode.
- `history_policy`: optional per-block-type history `keep`/`drop`/family-supported `summarize` and `keep_last_n`; configured on the stream, not the sample. `insert_summary=True` replaces history with supplied summary blocks and is mutually exclusive with `keep_last_n`.
- `add_bos_eos`: text-only runtime option; do not explicitly set it to `True` for message streams.

Message streams default to `FULL_SAMPLE`; `HARD_TRUNCATE` is rejected because it can split chat-template and loss-mask boundaries.

## PackStrategy

| Value | Behavior |
|---|---|
| `HARD_TRUNCATE` | Fixed-length token windows with maximum utilization; text only. |
| `SENTENCE_BOUNDARY` | Prefer punctuation/sentence boundaries. |
| `FULL_SAMPLE` | Preserve complete samples where possible; the normal SFT choice. |
| `NO_PACK` | One sample per sequence with padding/truncation. |

## Trainer and TrainResult

```python
result = Trainer(
    model=model,
    train=train,
    streams=streams,
    hf_ckpt_path="/models/Qwen3-8B",  # optional
    task_name="my-run",               # optional
)
```

For `TrainConfig + list[StreamConfig]`, `Trainer` validates scheduling and precision compatibility, then calls the TorchTitan training engine. Text-only streams produce Pretrain; message streams produce SFT; mixed text/message streams produce CPT.

`TrainResult` fields are:

- `stage: str`
- `ckpt_dir: str`
- `steps: int`
- `model_name: str`

## RL API

Native RL lives in its own package and is imported explicitly; the root
`titaninfra` namespace does not re-export RL names:

```python
from titaninfra.rl import RLConfig, RLTrainer, RLResult, GRPOConfig, PPOConfig, CriticConfig
```

`RLConfig` nests the same `ModelConfig` and `TrainConfig` described above, plus
frozen sections for the algorithm (`GRPOConfig` with optional
`normalize_advantage=False`, `DAPOConfig(name="dapo")` Clip-Higher, critic-free
`PPOConfig`, or actor-critic
`PPOConfig(advantage_estimator="gae", critic=CriticConfig(...))`
with a shared value head and token-level GAE),
the environment (single-turn function, bounded N-turn message with optional
`CompactionConfig` / `PartialRolloutConfig` on synchronous GRPO, RLGym, IF gym,
or the opt-in CPU environment actor), the rubric (function or composed), the
optional decoupled `tis=TISConfig(...)` on GRPO/DAPO and critic-free PPO
(with optional paired IcePop `mask_low` / `mask_high` bounds),
schedule (`SyncConfig`, `PipelinedConfig` with age-0 DCP-save / age-1
lookahead overlap, or `AsyncConfig` bounded FIFO async with `wait`/`drop`/`correct`),
rollout budgets, Monarch resources, the vLLM generator,
weight transfer (`nccl` full BF16 or `sparse_nccl` sharded local BF16 delta),
and stability gates. `RLTrainer(config, hf_ckpt_path=...)`
constructs side-effect free; `run()` executes the configured schedule and
returns `RLResult` (`stage`, `ckpt_dir`, `steps`, `model_name`, `run_dir`,
`manifest_path`, `final_policy_version`).

`EvaluationConfig.seed` defaults to `None` (unpaired sampling) or accepts a
strict nonnegative integer. Setting it requires a non-null `generator.seed` and
pairs random draws by prompt, sibling and turn across policy versions.

RL requires `train.ckpt_interval >= 1` and `train.async_checkpoint="disabled"`.
The trainer saves a full DCP and atomic sidecar at policy versions divisible by
the interval, at step 1 with `enable_first_step_checkpoint`, and on the final
committed update. Resume replays later in-memory updates from the cursor in the
latest complete pair, independently of evaluation frequency.

The supported matrix is narrow (pinned `kimi_k2_7/Kimi-VL-A3B`, TP=PP=CP=1,
EP=2/4 over FSDP, synchronous GRPO, critic-free PPO or actor-critic PPO with
single-turn or bounded multi-turn environments, AdamW, fp32 master/state,
`kl_coef=0`, `token_mean`, controlled sampling, committed-barrier
checkpoints). Constructing and validating a configuration is the only
supported CPU path. See the [RL guide](rl.md) for the full contract, recipes,
and diagnostics.

## Checkpoint conversion

```python
to_hf(
    dcp_path="/outputs/run/checkpoints/step-1000",
    output_path="/exports/qwen3-8b",
    model_name="qwen3/8B",
    hf_assets_path="/models/Qwen3-8B",
    export_dtype="float16",
    max_shard_size="5GB",
)

from_hf(
    hf_path="/models/Qwen3-8B",
    output_path="/outputs/qwen3-8b-dcp",
    model_name="qwen3/8B",
)
```

`hf_assets_path` is required by `to_hf` so tokenizer/config assets and the HF index mapping are available.

## Asset and diagnostics utilities

- `download_hf_assets(repo_id, local_dir="./assets/hf", asset_types="tokenizer", download_all=False, hf_token=None, additional_patterns=None) -> str`
- `compare_losses(log_dirs, labels=None, metric="loss", output_path=None, show=True) -> dict`
- `diagnose_hf_checkpoint(hf_path, model_name=None, verbose=False) -> DiagnosisResult`

## Templates and monitoring

- `get_template`, `list_templates`, and `register_template` manage registered prompt templates.
- `MoEHealthPlugin` exposes MoE expert-utilization monitoring hooks.
- `MoEBiasSchedule(calibration_steps=0, calibration_multiplier=50.0, freeze_after=None)` configures expert-bias calibration and optional late freezing.

## Grain CLI and RecordV1 API

The CLI and Python API accept local JSONL, Parquet, Lance and RecordV1 bundles. Choose `jsonl`, `parquet` or `lance` for `--dst-format`. Use new destination directories.

```bash
python -m titaninfra.data.grain_cli read chat.jsonl --start 0 --count 2 --preview-chars 80
python -m titaninfra.data.grain_cli write chat.jsonl chat-copy --dst-format jsonl
python -m titaninfra.data.grain_cli convert chat.jsonl chat-bundle --dst-format parquet --check-messages --stream-id chat
python -m titaninfra.data.grain_cli inspect chat-bundle --stats --baseline chat.jsonl --baseline-stream-id chat
```

`read` previews records from a zero-based offset. `write` exports the complete source. `convert --check-messages` checks nonempty Qwen3-compatible message structure before export. `inspect --stats` counts raw content; `--baseline` compares ordered content and origin across formats (exit 1 on mismatch).

```python
from titaninfra.data.grain_records import read, write, convert, inspect

rows = read("chat.jsonl", stream_id="chat")
write(rows, "chat-lance", format="lance")
convert("chat.jsonl", "chat-parquet", dst_format="parquet", stream_id="chat",
        name="chat", tokenization={"name": "qwen3"})
report = inspect("chat-parquet", baseline=rows, stats=True)
assert report.same_content and report.same_identity
```

`read` returns indexed records. `write` reads back the bundle before publishing it; `convert` combines reading and writing. `name` and `tokenization` are optional labels, not strict tokenizer fingerprints.

## Message-format conversion APIs

For the complete schema, loss/history rules, capability matrix, RecordV1 contract,
and native encoding pipeline, see the [Message system specification](message-system.md).

These functions live in `titaninfra.data.sft.message_converter`. They convert
message structure only; they do not tokenize or write RecordV1.

### `normalize_to_hf_messages`

```python
from titaninfra.data.sft.message_converter import normalize_to_hf_messages

hf_messages, weights = normalize_to_hf_messages(
    messages=rich_messages,
    system="You are a helpful assistant.",
)
```

Returns `(hf_messages, weights)`. Text/thinking blocks are rendered into HF
`content`; reasoning text may be preserved in `reasoning_content`; `tool_use`
blocks become HF `tool_calls`; tool-result IDs use `tool_call_id`. `weights`
aligns with the returned messages. A supplied system prompt is inserted first
with weight zero. This is a compatibility conversion, not the final per-token
loss mask.

### `to_ir_messages`

```python
from titaninfra.data.sft.message_converter import to_ir_messages

rich_messages = to_ir_messages(hf_messages)
```

Converts HF or loose message dictionaries back to TitanInfra `blocks` IR.
Existing IR messages are preserved. HF `tool_calls`, `tool_call_id`,
`reasoning_content`, and text content are converted into the corresponding rich
blocks. The result can be embedded in the `messages` field of an SFT sample and
passed to `tokenize_sample`.

For the full schema, block table, loss-weight cascade, history policy, and a
complete tool-loop example, see [Message system and data formats](data.md#message-system-schema).
