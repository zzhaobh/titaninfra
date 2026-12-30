# API Reference

[简体中文](../zh-CN/api.md) · [README](../../README.md) · [Configuration reference](config.md) · [Architecture](architecture.md) · [Research](research.md) · [Public API by task](public-api.md)

Build a four-GPU CPT job for [Kimi-VL-A3B, a 16B MoE](kimi-vl-5d.md). Copy the first five Python blocks, from the imports through `OfflineTrainer.run()`, into `train_api.py` in order. Prepare the two files in the [training tutorial](training.md) and a complete trusted local model snapshot. Run the asset and message checks below separately before launching. The RL, conversion and inspection examples are independent of the training script.

## Imports for the training script

Import the six configuration types from `titaninfra.config`. The trainer and result type live in `titaninfra`. See [Public API by task](public-api.md) for the other entry points.

```python
from titaninfra import TrainResult
from titaninfra.config import AdamWConfig, CosineSchedulerConfig, ModelConfig, PackStrategy, StreamConfig, TrainConfig
```

## ModelConfig

`name` selects the model registry entry. `hf` holds both the initial weights and the native Moonshot tokenizer. The stream encoder has a third identifier, `kimi_vl`. Keep the snapshot and encoder paired when changing models.

### Required algorithm fields

```python
hf = "/models/Kimi-VL-A3B-Thinking"
model = ModelConfig(
    name="kimi_k2_7/Kimi-VL-A3B",
    # Four ranks share one shard group. EP uses the same ranks.
    dp_shard=4,
    dp_replicate=1,
    tp=1,
    pp=1,
    cp=1,
    ep=4,
    ep_backend="standard",
    # Use BF16 for mixed-precision compute.
    dtype="bf16",
    # Keep the master weights updated by AdamW in FP32.
    param_dtype="fp32",
    attn_backend="flex",
    attn_mask_type="block_causal",
    # Recompute selected activations to reduce peak memory.
    ac_mode="selective",
    compile=False,
)
```

`dtype` controls compute and `param_dtype` keeps small optimizer updates in FP32. With `flex` and `block_causal`, packed documents cannot attend across boundaries. Selective activation recomputation trades extra compute for memory. With `compile=False`, Kimi-VL keeps its [default local compilation settings](config.md#activation-and-compilation-regions). FlexAttention compiles separately.

Read the five dimensions together. DP = `dp_shard × dp_replicate`, and the process count is DP × TP × CP × PP = 4. EP partitions experts across the same four ranks. If you resize DP, check EP divisibility, the launcher process count and gradient accumulation against the [supported layouts](kimi-vl-5d.md).

## TrainConfig

### Required fields

Set the AdamW base rate in `train.optimizer.lr` and global clipping in `train.max_grad_norm`. For `train.scheduler`, specify `warmup_steps` or `warmup_ratio`. The example uses a fixed 100-step warmup. For the `proportion` mix below, set `steps` explicitly.

```python
train = TrainConfig(
    grain_budget_policy="cumulative",
    tokenizer_path=hf,
    # Accumulate whole rows toward a global input-token target.
    local_batch_size=1,
    global_batch_size=8,
    # Check memory and packed sample lengths when changing this width.
    seq_len=4_096,
    steps=1_000,
    optimizer=AdamWConfig(
        # Store AdamW first and second moments in FP32.
        state_dtype="fp32",
        lr=3e-4,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
    ),
    scheduler=CosineSchedulerConfig(
        # Shorten warmup as well when reducing steps for a trial.
        warmup_steps=100,
        min_lr_ratio=0.1,
    ),
    max_grad_norm=1.0,
    seed=42,
    shuffle=False,
    shuffle_seed=42,
    log_interval=10,
    # Use a fresh directory for new data or a different schedule.
    dump_folder="/outputs/kimi-api-cpt",
    ckpt_subdir="checkpoints",
    ckpt_interval=500,
    keep_latest_k=3,
    # Keep optimizer and data loader state for full resume.
    last_save_model_only=False,
)
```

The target is `8 × 4,096 = 32,768` nonpadding input tokens per update. Grain aligns cumulative progress to whole rows. The actual row count, microbatches and supervised label count can vary. For a shorter trial, also check warmup, checkpoint cadence and retention. Use a fresh `dump_folder` to avoid resuming an older run.

Omit `TrainConfig.data_loading` to use Grain. Existing `"streaming"` recipes use the same path. Grain allocates workers from the available CPU and memory at startup. Check the [model and budget requirements](training.md#grain-dcp) and verify this Kimi-VL AdamW configuration before training.
[RL](rl.md) requires omitting `train.data_loading`. Rollouts supply batches
directly. Select prompts through `environment.dataset` and `dataset_kwargs`.

## StreamConfig

A pretraining row in `/data/raw/pretrain.jsonl` has one string in `text`. The loader supplies document boundaries when `add_bos_eos=True`. Check for duplicate markers if the source already includes them.

```json
{"text":"The Moon reflects sunlight."}
```

For `/data/raw/sft.parquet`, store a nested `messages` column. This JSON view shows one row. The native encoder adds role markers and constructs assistant labels. Use plain text blocks here, excluding reasoning, tools and media. Supply enough rows in each file to form packed input.

```json
{"messages":[
  {"role":"user","blocks":[{"type":"text","text":"Why does the Moon shine?"}]},
  {"role":"assistant","blocks":[{"type":"text","text":"It reflects sunlight."}]}
]}
```

```python
# If you lower seq_len, recheck that complete conversations still fit.
streams = [
    StreamConfig(
        local="/data/raw/pretrain.jsonl",
        stream_id="text",
        data_type="text",
        family="kimi_vl",
        tokenizer_name="kimi_vl",
        proportion=0.7,
        pack_strategy=PackStrategy.HARD_TRUNCATE,
        add_bos_eos=True,
    ),
    StreamConfig(
        local="/data/raw/sft.parquet",
        stream_id="messages",
        data_type="messages",
        family="kimi_vl",
        tokenizer_name="kimi_vl",
        proportion=0.3,
        pack_strategy=PackStrategy.FULL_SAMPLE,
        add_bos_eos=False,
    ),
]
```

Keep one mixing mode across all streams. On a fresh run, these proportions target 70/30 of the nonpadding inputs. Masking prompts can change the supervised split. For [finite quotas](data.md#mixing-and-scheduling), use `choose` or `repeat` and omit `steps`. For a single stream, set its proportion to 1.0. Use `history_policy` on the stream if you filter history, then recheck the assistant labels.

## PackStrategy

| Strategy | Selection rule |
|---|---|
| `HARD_TRUNCATE` | Cut continuous text into windows. Message streams reject this mode. |
| `SENTENCE_BOUNDARY` | Prefer sentence boundaries for text. |
| `FULL_SAMPLE` | Pack complete conversations. Drop any conversation longer than `seq_len + 1` encoded tokens. |
| `NO_PACK` | Use one sample per row. SFT applies the same length limit and drops overlong conversations in full. |

## OfflineTrainer and TrainResult

```python
if __name__ == "__main__":
    from titaninfra import OfflineTrainer

    trainer = OfflineTrainer(
        model=model,
        train=train,
        streams=streams,
        hf_ckpt_path=hf,  # Initialize weights from the matching snapshot.
    )
    result: TrainResult = trainer.run()
    print(result.stage, result.steps, result.model_name, result.ckpt_dir)
```

```bash
torchrun --standalone --nproc-per-node=4 train_api.py
```

`OfflineTrainer(...)` records the request. Call [`trainer.run()`](../../titaninfra/engine/train_step.py) once per instance to start training and receive a `TrainResult`. Create a fresh trainer for another run.

The temporary [`Trainer(...)`](../../titaninfra/trainer.py) compatibility function still executes immediately. When migrating, replace the whole call with `OfflineTrainer(...).run()`.

Text alone selects `pretrain`, messages alone select `sft` and both select `cpt`. A nonempty `task_name` argument overrides `train.task_name` and changes the output path. `steps` reports the schedule horizon. `ckpt_dir` can be `None` when saving is disabled. Verify the completed step directory before exporting.

## RL API

Import the controller from `titaninfra` and the result type from `titaninfra.rl`. Existing `from titaninfra.rl import RLTrainer` imports remain valid.

```python
from titaninfra import RLTrainer
from titaninfra.config import CriticConfig, DAPOConfig, GRPOConfig, PPOConfig, RLConfig
from titaninfra.rl import RLResult
```

`RLConfig` nests the same `ModelConfig` and `TrainConfig` described above, plus
frozen sections for the algorithm (`GRPOConfig` with optional
`normalize_advantage=False`, `DAPOConfig(name="dapo")` Clip-Higher, critic-free
`PPOConfig`, or actor-critic
`PPOConfig(advantage_estimator="gae", critic=CriticConfig(...))`
with a shared value head and token-level GAE),
the environment (single-turn function, bounded N-turn message with optional
`CompactionConfig` / `PartialRolloutConfig` on synchronous GRPO, RLGym, IF gym,
a CPU actor or a simulator adapter on a dedicated GPU), the rubric (function or composed), the
optional decoupled `tis=TISConfig(...)` on GRPO/DAPO and critic-free PPO
(with optional paired IcePop `mask_low` / `mask_high` bounds),
schedule (`SyncConfig`, `PipelinedConfig` with age-0 DCP-save / age-1
lookahead overlap, or `AsyncConfig` bounded FIFO async with `wait`/`drop`/`correct`),
rollout budgets, [GPU placement](rl-settings.md#5-placement)
(`ColocatedGPUConfig` or `DisjointGPUConfig`), the vLLM server
(`RLGeneratorConfig`),
weight transfer (`nccl` full BF16 or `sparse_nccl` sharded local BF16 delta),
and stability gates. `RLTrainer(config, hf_ckpt_path=...)`
records the request. Calling `.run()` executes the configured schedule and
returns `RLResult` (`stage`, `ckpt_dir`, `steps`, `model_name`, `run_dir`,
`manifest_path`, `final_policy_version`).

To inspect GPU ownership before launch, pass `normalize_legacy_placement(config.resources)`
and a `ClusterConfig` to [`resolve_placement`](config.md#check-rl-gpu-ownership).
The result includes unassigned slots in `resolved.idle`.

For synchronous GRPO, set `RLConfig.environment` to a
[`VectorEnvironmentConfig`](rl-settings.md#vectorenvironmentconfig) from `titaninfra.config`
to batch simulator requests. Use `DisjointGPUConfig.environment_gpus` to reserve one
device per actor. The `workers` field belongs to `ActorEnvironmentConfig` for CPU sessions.

`EvaluationConfig.seed` defaults to `None` (unpaired sampling) or accepts a
strict nonnegative integer. Setting it requires a non-null `generator.seed` and
pairs random draws by prompt, sibling and turn across policy versions.

For resumable RL, keep `train.ckpt_interval >= 1` and `train.async_checkpoint="disabled"`. Restore from a complete DCP and its matching sidecar. A logs-only run with `logging.save_weights=False` cannot provide this pair. Check the [RL guide](rl.md) for supported algorithms, model layouts and rollout settings before reusing a supervised recipe.

## Checkpoint conversion

Run the export once on a host with enough RAM for the complete model and conversion buffers. Use the completed step directory containing `.metadata` and its `.distcp` files. Update the step and destination together when you change the schedule. Both conversion functions need a fresh or empty, non-symlink destination separate from the sources.

```python
from titaninfra import to_hf

exported = to_hf(
    dcp_path="/outputs/kimi-api-cpt/checkpoints/step-1000",
    output_path="/exports/kimi-api-cpt",
    model_name="kimi_k2_7/Kimi-VL-A3B",
    # Match the original architecture, configuration and HF weight index.
    hf_assets_path="/models/Kimi-VL-A3B-Thinking",
    export_dtype="bfloat16",
    # Fallback target when the adapter lacks a complete shard mapping.
    max_shard_size="5GB",
)
print(exported)
```

An existing complete shard mapping takes precedence. A single tensor can exceed the fallback target. Some parameters and buffers retain their native precision. Keep the original snapshot available. The standard export copies selected config and tokenizer files but omits `tiktoken.model`, `tokenization_moonshot.py` and custom model code. Point the tokenizer loader at the original directory and check any custom code required by the serving runtime before moving the weights.

To initialize a new run from an unquantized HF snapshot, import the weights separately. This operation writes a model-only DCP. To resume an interrupted training run with its optimizer, schedule and data cursor, keep the original full training DCP.

```python
from titaninfra import from_hf

seed = from_hf(
    hf_path="/models/Kimi-VL-A3B-Thinking",
    output_path="/exports/kimi-api-seed-dcp",
    model_name="kimi_k2_7/Kimi-VL-A3B",
)
print(seed)
```

## Asset and diagnostics utilities

**Check the local snapshot first.** `diagnose_hf_checkpoint` checks the general HF layout. `model_name` labels the verbose report. Check the Moonshot files and every shard referenced by the index explicitly. File presence cannot establish tensor shapes, integrity or tokenizer compatibility.

```python
import json
from pathlib import Path
from titaninfra import diagnose_hf_checkpoint

root = Path("/models/Kimi-VL-A3B-Thinking")
report = diagnose_hf_checkpoint(
    hf_path=str(root),
    model_name="kimi_k2_7/Kimi-VL-A3B",
    verbose=True,
)
if not report.all_pass:
    raise RuntimeError((report.missing_files, report.issues))

required = {"config.json", "tokenizer_config.json", "tiktoken.model", "tokenization_moonshot.py"}
index = root / "model.safetensors.index.json"
if index.is_file():
    weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    if not weight_map:
        raise ValueError("Empty weight index")
    required.update(weight_map.values())
else:
    required.add("model.safetensors")
missing = sorted(name for name in required if not (root / name).is_file())
if missing:
    raise FileNotFoundError(missing)
```

**Optional online asset download.** Use a separate directory to inspect tokenizer and config files. The default tokenizer patterns omit the two Moonshot files below. The helper has no revision argument and can return a directory even if files are missing. Review the code and match it to the exact weights before use. This selection excludes weights.

```python
from titaninfra import download_hf_assets

assets = download_hf_assets(
    repo_id="moonshotai/Kimi-VL-A3B-Thinking",
    local_dir="/scratch/tokenizers",  # The helper appends the repository basename.
    asset_types=["tokenizer", "config"],
    additional_patterns=["tiktoken.model", "tokenization_moonshot.py"],
)
print(assets)
```

**Compare loss curves.** Give each run a directory containing `tb/` with TensorBoard events or a single CSV with `step` and `loss` columns. The reader looks for `tb/` first and uses the first CSV when falling back. It does not scan nested attempts, `metrics.jsonl` or Trackio. Use the same step axis and loss definition in both runs.

```python
from titaninfra import compare_losses

curves = compare_losses(
    log_dirs=["/reports/base", "/reports/trial"],
    labels=["base", "trial"],  # Keep the same order as log_dirs.
    metric="loss",
    show=False,
)
for label, curve in curves.items():
    if not curve["steps"]:
        raise ValueError(f"No loss samples for {label}")
    print(label, curve["steps"][-1], curve["values"][-1])
```

## Templates and monitoring

`list_templates`, `get_template` and `register_template` operate on the prompt-template registry. For Kimi-VL, use the native `kimi_vl` encoder below. `MoEHealthPlugin` monitors expert utilization. `MoEBiasSchedule(calibration_steps=0, calibration_multiplier=50.0, freeze_after=None)` leaves the calibration phase disabled and sets no freeze point. Changing the bias schedule affects routing, so keep it fixed when comparing monitoring overhead.

## Grain CLI and RecordV1 API

Inspect and convert local records without launching a trainer. The CLI accepts JSONL, Parquet, Lance and [RecordV1 bundles](data.md#recordv1). Choose a new destination under an existing parent. `read` previews a zero-based range. `write` and `convert` export the entire input. Preserve the original stream ID when comparing ordered content and identity.

```bash
out=$(mktemp -d)
python -m titaninfra.data.grain_cli read /data/raw/pretrain.jsonl --start 0 --count 1 --preview-chars 80
python -m titaninfra.data.grain_cli write /data/raw/pretrain.jsonl "$out/text.parquet" --dst-format parquet --stream-id text
python -m titaninfra.data.grain_cli convert /data/raw/sft.parquet "$out/messages.jsonl" --dst-format jsonl --stream-id messages
python -m titaninfra.data.grain_cli inspect "$out/messages.jsonl" --stats --baseline /data/raw/sft.parquet --baseline-stream-id messages
```

`inspect --stats` counts raw records. The text command requires both BOS and EOS IDs in the local tokenizer. If either is absent, disable `add_bos_eos` on the text stream and pass `--no-bos-eos` only to the text command. To measure actual token lengths, install `tiktoken` and run the native encoder on trusted local assets. Match `--seq-len` and `--sft-mask-mode` to the message stream. These data checks do not qualify a model for Grain training.

```bash
# Text uses BOS/EOS here. Add --no-bos-eos if the text stream disables them.
python -m titaninfra.data.grain_token_stats /data/raw/pretrain.jsonl \
  --stream-id text --data-type text --family kimi_vl \
  --tokenizer /models/Kimi-VL-A3B-Thinking --trust-local-code \
  --seq-len 4096

# Messages use the native role markers and supervision policy.
python -m titaninfra.data.grain_token_stats /data/raw/sft.parquet \
  --stream-id messages --data-type messages --family kimi_vl \
  --tokenizer /models/Kimi-VL-A3B-Thinking --trust-local-code \
  --seq-len 4096 --sft-mask-mode auto
```

Check `accepted`, `excluded`, `pending` and `reasons` before using the counts. For a single accepted plain-text record with no embedded special tokens, count once with markers and once with `--no-bos-eos`. The matching Kimi tokenizer adds exactly two tokens. For the example chat, expect `0 < valid_labels < encoded_tokens`. These are document counts before packing and shifting. Use the final batch labels to measure the training denominator.

The same operations are available in Python. `name` and `tokenization` are optional metadata. A label cannot pin a tokenizer revision. When consuming a bundle, point `local` at its full directory, including the manifest. Omit `stream_id` and `split` to inherit their values.

```python
from pathlib import Path
from tempfile import mkdtemp
from titaninfra.data.grain_records import read, write, convert, inspect

out = Path(mkdtemp())
text = read("/data/raw/pretrain.jsonl", stream_id="text")
write(text, out / "text.parquet", format="parquet")
source = "/data/raw/sft.parquet"
rows = read(source, stream_id="messages")
convert(
    source, out / "messages.jsonl",
    dst_format="jsonl",
    stream_id="messages",  # Match the baseline identity.
    name="chat",
    tokenization={"name": "kimi_vl"},
)
report = inspect(out / "messages.jsonl", baseline=rows, stats=True)
assert report.same_content and report.same_identity
print(out)
```

## Message-format conversion APIs

Run the next three Python blocks in order. The first two convert message structure. The last checks the native token sequence and training labels. See the [message specification](message-system.md) for family-specific blocks and the [data guide](data.md#message-system-schema) for the schema.

### `normalize_to_hf_messages`

```python
from titaninfra.data.sft.message_converter import normalize_to_hf_messages

rich_messages = [
    {"role": "user", "blocks": [{"type": "text", "text": "Why does the Moon shine?"}]},
    {
        "role": "assistant",
        "blocks": [{"type": "text", "text": "It reflects sunlight."}],
        "weight": 1.0,  # Supervise the answer. Use 0.0 to mask an earlier reply.
    },
]
hf_messages, weights = normalize_to_hf_messages(
    messages=rich_messages,
    system="You are a helpful assistant.",  # Omit if a system turn is already present.
)
assert weights == [0.0, 0.0, 1.0]
print(hf_messages)
```

The system prompt becomes the first message. Keep the returned weights alongside HF `content`. They align with messages and still need to be applied during encoding.

### `to_ir_messages`

```python
from titaninfra.data.sft.message_converter import to_ir_messages

messages = to_ir_messages(hf_messages, family="kimi_vl")
for message, weight in zip(messages, weights, strict=True):
    message["weight"] = weight
sample = {"messages": messages}
```

`to_ir_messages` reconstructs `blocks`. This example uses binary supervision. `auto` maps positive assistant weights to 1 and preserves explicit zero. After shifting, ordinary cross-entropy ignores labels set to `-100`.

```python
import json
from titaninfra.data.schema import decode_sample
from titaninfra.data.sft.dispatch import tokenize_sample
from titaninfra.data.sft_utils import load_tokenizer

decode_sample(json.dumps(sample))  # Validate the schema. The encoder takes the original dict.
tokenizer = load_tokenizer(
    "/models/Kimi-VL-A3B-Thinking",
    trust_remote_code=True,  # Review tokenization_moonshot.py before loading.
    local_files_only=True,
)
encoded = tokenize_sample(
    sample, tokenizer,
    family="kimi_vl",
    sft_mask_mode="auto",  # Match the CPT message stream.
)
# Inspect the untruncated length before packing and shifting.
seq_len = 4096
n = len(encoded.input_ids)
assert n == len(encoded.labels) == len(encoded.positions)
assert n <= seq_len + 1
valid = [i for i, label in enumerate(encoded.labels) if label != -100]
assert valid and len(valid) < n
assert encoded.loss_weights is None  # Binary supervision is represented by the labels.
print(n, len(valid), encoded.positions[:5])
```

`-100` marks ignored labels. If the length check fails, shorten the conversation or raise `seq_len` and repeat the memory and token-budget checks. If every label is ignored, inspect the assistant content and weights before packing.

**Optional encoder-only check.** Using the tokenizer and sample above, inspect how `manual` encodes a fractional message weight. The copy keeps the training example binary. A successful encoding or token count only verifies data processing.

```python
from copy import deepcopy

probe = deepcopy(sample)
probe["messages"][-1]["weight"] = 0.5
weighted = tokenize_sample(probe, tokenizer, family="kimi_vl", sft_mask_mode="manual")
assert weighted.input_ids == encoded.input_ids
assert weighted.labels == encoded.labels
assert weighted.loss_weights is not None
assert any(weighted.loss_weights[i] == 0.5 for i in valid)
```
