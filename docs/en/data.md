# Elastic Data Pipeline and Formats

[简体中文](../zh-CN/data.md) · [README](../../README.md) · [Message system specification](message-system.md)

## Choose how to load training data

For pretraining, CPT and SFT, set `TrainConfig.data_loading` in `titaninfra.config`.
Both loaders use TorchTitan. Select one mixing mode across all training streams.

| Setting | What each process loads | Budget |
|---|---|---|
| `data_loading="streaming"` (default) | Grain reads indexed records in windows. The defaults are `num_workers=1` per rank and `prefetch_depth=2`. Set `num_workers=0` for inline loading. | `choose` counts admitted records. Omit `steps` for finite `choose` or `repeat`. Grain derives updates after packing. |
| `data_loading="full_preload"` | Every process reads, tokenizes and packs all sources in host RAM before selecting its DP rows. Budget for all local ranks. Omit `num_workers` or set it to zero. Omit prefetch settings. | `choose` weights packed-row draws and requires explicit `steps`. Omit `steps` for `repeat`. |
| [RL](rl.md) | Omit `train.data_loading`. Rollouts supply batches directly. Neither ordinary loader nor its workers start. | `environment.dataset` and `dataset_kwargs` select tasks. `dataset_mode` controls prompt traversal. |

For example, with `choose=7` and `choose=3` on two streams, streaming selects
seven and three admitted records before packing. Full preload draws packed
rows with probabilities 0.7 and 0.3 over the requested updates. With either
loader, supply `steps` for `proportion` or when all streams omit a quota.
Check the [streaming budget](#choose-a-budget-for-your-data) or follow the
[Kimi-VL full preload example](training.md).

For `full_preload` training, `repeat` sets a sampling budget. The loader rounds
up to a full optimizer step, including all accumulation groups and pipeline
microbatches. For example, a budget of three packed rows with two rows per
update yields two updates. The sampler draws a fourth row and can reuse a
row from the next pass. Validation does not add a training step.

For streaming, use an indexable source on a [supported layout](training.md#grain-dcp).
Grain can index local files or read a complete RecordV1 bundle. The tools below can
also check Kimi-VL inputs independently of full-model training.

**Resume with the same input path.** Keep sources, tokenizer and seeds fixed.
Streaming restores the committed Grain plan and cursor. RL resumes from the
committed task cursor. For older exports,
[verify the archive before migration](training-settings.md#read-an-old-manifest).

`full_preload` rebuilds packed rows and replays draws. Keep source order,
stream weights, `seq_len`, global rows per update and model parallelism fixed.
At a completed update, a v2 loader checkpoint lets you change the DP degree
and `local_batch_size`. For v1, keep the original `local_batch_size`.
Restore the [loader and training state together](training.md#6-checkpoint-resume).

## End-to-end flow

From the repository root in the [Grain environment](../../README.md#elastic-grain), check the AIME evaluation split. `--stats` counts records, messages and roles without loading a tokenizer.

```bash
src=tests/fixtures/datasets/aime/sft/eval/aime.jsonl
python -m titaninfra.data.grain_cli inspect "$src" --stats
```

Optional: export a [RecordV1 bundle](#recordv1) and compare it with the source in the same shell. Point `local` at the entire bundle directory, including its manifest. Raw input can be a JSONL or Parquet file, a flat directory of one format, or a Lance table.

```bash
out=$(mktemp -d)
python -m titaninfra.data.grain_cli convert "$src" "$out/chat.parquet" --stream-id messages
python -m titaninfra.data.grain_cli inspect "$out/chat.parquet" --baseline "$src" --baseline-stream-id messages
```

For [Kimi-VL-A3B (16B MoE)](kimi-vl-5d.md), start with two small training files. Use a `text` column for pretraining and a `messages` column for SFT. The AIME fixture above checks record structure only. Its reasoning blocks require a different encoder. For this example use plain user and assistant text as shown below.

```python
from titaninfra.config import StreamConfig

# For CPT, change both proportions together and set an explicit step count.
text = StreamConfig(
    local="/data/text.jsonl", stream_id="text", data_type="text",
    family="kimi_vl", tokenizer_name="kimi_vl", add_bos_eos=False,
    pack_strategy="hard_truncate", proportion=0.7,
)
chat = StreamConfig(
    local="/data/chat.jsonl", stream_id="messages", data_type="messages",
    family="kimi_vl", tokenizer_name="kimi_vl", sft_mask_mode="manual",
    pack_strategy="full_sample", add_bos_eos=False, proportion=0.3,
)
streams = [text, chat]
```

The loader samples packed rows with probabilities 0.7 and 0.3. For one stream, set its proportion to 1.0. Check lengths after changing the tokenizer or packing strategy. The loss denominator counts valid labels, while the input budget counts shifted positions.

These are input definitions. Use the [Kimi-VL guide](kimi-vl-5d.md) for training and the five parallel dimensions. Grain can check Kimi data on CPU. Its full-model `Trainer` has separate [model and mesh requirements](training.md#grain-cp-sft). Registered dense Qwen3 and Qwen2.5 models support text and image-free messages with Flex, world DP, PP=1 and no MTP. The experimental CP message path requires a complete local RecordV1 bundle.

## Pretrain text input

Save this line in `/data/text.jsonl`. The reader looks for `text` by default.

```json
{"text": "Language models learn statistical structure from data."}
```

Use `add_bos_eos=False` to count raw Kimi text. Before enabling the option, check that the tokenizer defines both markers and repeat the token count.

## SFT message input

**Our Message system is built for training.** It carries the information needed
by native family encoders, loss masks, history policy, exact token statistics,
and packing—not only the text displayed in a chat UI.

Save the next line as `/data/chat.jsonl`. Each conversation occupies one line.

```jsonl
{"messages":[{"role":"user","blocks":[{"type":"text","text":"2+2?"}]},{"role":"assistant","blocks":[{"type":"text","text":"4"}]}]}
```

### Message system schema

The canonical schema is defined in `titaninfra.data.schema` and validated with
`decode_sample` / `decode_jsonl`. Prefer `blocks` in new datasets. Legacy
`content` and HF-style fields are normalized for compatibility, but rich blocks
are the stable training representation.

| Field | Meaning |
|---|---|
| `messages` | Ordered `Message` objects with `role`, `blocks`, and optional `weight`, `name`, `task`. |
| `system` | Optional top-level system prompt, masked by default. |
| `tools` | Tool declarations using `name`, `description`, and JSON Schema `input_schema`. |
| `loss_config.type_overrides` | Optional per-block-type loss multipliers. |
| `thinking_intent` | Optional sample-level `mode: on/off` and `effort: low/medium/high`. |

Supported block types:

| Block | Required payload | Default loss behavior |
|---|---|---|
| `text` | `text` | Assistant text trains; system/user/tool text is masked. |
| `thinking` | `text` | Reasoning content, subject to the same weight cascade. |
| `tool_use` | `id`, `name`, `input` object | Paired with a later `tool_result.tool_use_id`. |
| `tool_result` | `tool_use_id`, `text`, optional `is_error` | Tool output is masked by default. |
| `image` | `source` object such as `{type: bytes, data: ...}` in Parquet/Lance | Image tokens are masked. |
| `history_summary` | `text`, optional `compressed_turn_count` and `style` | Compressed history supplied by upstream; normalize does not invent summaries. |

A complete tool-loop record therefore looks like:

```json
{
  "tools": [{
    "name": "search",
    "description": "Search an index",
    "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}}
  }],
  "messages": [
    {"role": "user", "blocks": [{"type": "text", "text": "Find the answer."}]},
    {"role": "assistant", "blocks": [
      {"type": "tool_use", "id": "call_1", "name": "search", "input": {"query": "TitanInfra"}}
    ]},
    {"role": "tool", "blocks": [
      {"type": "tool_result", "tool_use_id": "call_1", "text": "TitanInfra documentation"}
    ]},
    {"role": "assistant", "blocks": [{"type": "text", "text": "Use the documentation."}]}
  ]
}
```

### Loss weights and history

For `full_preload` training, keep the assistant weight at 1 for a supervised reply or 0 to mask it. The ordinary cross-entropy path reads shifted labels. Masked positions use `-100`. The loader rejects any remaining label whose effective weight differs from 1. Stream sampling probabilities such as 0.7 and 0.3 are independent of these token weights.

The encoder applies the selected policy before packing.

- **`sft_mask_mode="auto"` (default):** assistant messages have weight 1 and
  other roles have weight 0. An explicit message `weight: 0` is always
  respected. Non-zero custom assistant weights are normalized back to 1.
- **`sft_mask_mode="manual"`:** the encoder preserves message weights. See the [encoder-only check](api.md#to_ir_messages) for fractional weights.
- **`loss_config.type_overrides`:** family encoders can scale specific block
  types, such as thinking or tool-call segments. Support is family-specific;
  it is not a universal multiplier for every block.

Use either `content` or `blocks` on each message. For `kimi_vl` use only text blocks. Other families have their own constraints. Qwen3 merges the text blocks of a reply and requires equal effective text weights.

For multi-turn plain text with Grain `kimi_vl`, set `message_mask.history_scope` to `all_assistant`,
`last_user_turn` or `last_assistant`. All turns stay in context. Each selected answer and its `<|im_end|>`
inherit the assistant message weight, including zero. Prompts and excluded turns have label `-100`.
This path requires unit text block multipliers and rejects tools and thinking.

For Grain data processing with `inkling2_loop` and single-turn Kimi, `StreamConfig.message_mask` selects manual supervision.
Multiply the assistant message weight once by the first available value: explicit `block.weight` (including zero),
sample `loss_config.type_overrides`, stream `message_mask.type_overrides`, or 1. Explicit weights are in [0, 1];
type multipliers may exceed 1 within the finite float32 range. Stops inherit the message weight. Inputs and tool
results are masked. Inkling supports `text`, `thinking` and `tool_use`; Kimi supports `text` and adds `thinking`
for Thinking-2506. `history_scope` keeps context and selects all assistants (`all_assistant`), all assistant
messages after the final user (`last_user_turn`), or the final assistant (`last_assistant`).

`block.weight` exists in the schema, but it is not a universal native-training
knob. Use it only with a family that explicitly supports per-block weights;
other families warn and ignore it. Direct `tokenize_sample` calls also accept
`train_on_inputs=True`, which gives every message weight 1; `StreamConfig` does
not expose that switch.

For message streams, set **`StreamConfig.history_policy`** in the recipe or omit it
to use the encoder's defaults. To filter older blocks, set both `keep_last_n`
(the number of recent assistant turns to preserve, at least 1) and a nonempty `per_type`. For example,
`history_policy={"keep_last_n": 1, "per_type": {"thinking": {"action": "drop"}}}`
keeps the latest assistant turn intact and removes earlier thinking blocks.
Unlisted types default to `keep`. Built-in encoders support only `keep` and
`drop` for individual blocks, so omit `summary_template` and avoid `summarize`.
To replace history with a supplied summary, set `history_policy={"insert_summary": True}`
and omit both `keep_last_n` and `per_type`. Supply exactly one `history_summary`
block (`HistorySummaryBlock`) with nonblank `text` before the last user query. Only `kimi_vl`
(`style="system_prefix"`, the default) and `deepseek_v4` (set `style="latest_reminder"`)
support this option. A missing summary or unsupported style fails validation.

### Validation and direct use

Review `tokenization_moonshot.py` before loading the local Kimi-VL-A3B-Thinking tokenizer. Keep it together with its matching `tokenizer_config.json` and `tiktoken.model`. Read one plain conversation from the file above and check that the reply has labels.

```python
import json
from titaninfra.data.schema import decode_sample
from titaninfra.data.sft.dispatch import tokenize_sample
from titaninfra.data.sft_utils import load_tokenizer

with open("/data/chat.jsonl", encoding="utf-8") as source:
    raw = next(source)
decode_sample(raw)
# Change the tokenizer and encoder family together when switching models.
tokenizer = load_tokenizer(
    "/models/Kimi-VL-A3B-Thinking", local_files_only=True, trust_remote_code=True,
)
encoded = tokenize_sample(json.loads(raw), tokenizer, family="kimi_vl", sft_mask_mode="manual")
valid = [i for i, label in enumerate(encoded.labels) if label != -100]
assert valid and len(valid) < len(encoded.labels)
assert encoded.loss_weights is None  # This plain reply uses binary supervision.
print(len(encoded.input_ids), len(valid))
```

Invalid tool ID pairing, unsupported block shapes, and empty assistant content
fail loudly instead of silently producing zero-loss samples. `thinking_intent`
is sample-wide: `mode` controls the reasoning branch; `effort` is honored by
GPT-OSS, while other families warn and ignore it.


Native families include `kimi_vl`, `qwen3`, `qwen2_5`, `llama3`, `deepseek_v3`, `deepseek_v4`, `gpt_oss`, and `gemma4`. The encoder determines protocol markers, assistant loss, thinking/tool blocks, and family-specific rendering; production training does not render messages with a Jinja fallback.

Tool samples place `tools` at the sample top level. `tool_use.id` pairs with `tool_result.tool_use_id`. Optional `loss_config.type_overrides` can rescale or suppress block-type losses.

## RecordV1 bundles

Use `grain_cli` or `grain_records` for `.jsonl`, `.parquet`, `.lance` and complete bundle directories. A bundle contains `manifest.json` and `payload/data.{jsonl,parquet,lance}`. Point `local` at the directory. For example, export a conversation dataset into a new directory and compare ordered content and source identity:

```bash
python -m titaninfra.data.grain_cli convert /data/chat.jsonl chat-bundle --dst-format parquet --stream-id chat
python -m titaninfra.data.grain_cli inspect chat-bundle --stats --baseline /data/chat.jsonl --baseline-stream-id chat
```

Optional `name` and `tokenization={"name": "kimi_vl"}` labels do not bind a tokenizer fingerprint. Training uses the local tokenizer assets.

### Two-layer packing

1. **Global plan:** Grain packs each stream independently and mixes whole rows into an ordered update plan. A row of `n` tokens contributes `n - 1` real inputs after shifting.
2. **Runtime packing:** Workers reconstruct the assigned rows from source records with the same packing rules. Use `HARD_TRUNCATE` for continuous text and `FULL_SAMPLE` for whole conversations. Messages reject `HARD_TRUNCATE`.

SFT checks each complete conversation after rendering and tokenization. Grain and `full_preload` accept up to `seq_len + 1` tokens with both `full_sample` and `no_pack`. The final token serves only as a prediction target. With `seq_len=4096`, 4,097 tokens fit. A longer conversation is dropped in full, even if the extra labels are masked.

After shifting the labels, a conversation needs at least one supervised target. Masking earlier replies is fine when the final answer still contributes to loss. Check the `overlength` and `no_supervision` counts before choosing a fixed record quota. Remove `truncate_at_last_segment` from older recipes and start with a fresh data cursor when the admitted records change.

### Mixing and scheduling

Use one mode across training streams. `proportion` weights packed rows and requires explicit `steps`; token shares can differ. For finite quotas use `choose` (record count) or `repeat` (pass multiplier) and omit `steps`. Grain derives updates from actual packing, the input budget and the end policy. By default `exact` requires whole rows to hit each target and `strict` rejects a short final batch.

### Distributed data sharding

Grain assigns the global plan to DP ranks in stripes, balancing input and compute costs. Empty slots receive dummy work with zero inputs and labels. The engine checks each rank’s real input and valid-label counts against the plan. Only acknowledged updates advance the committed cursor.

## Checkpoint and resume

DCP resume can restore model, optimizer, LR scheduler, train state, and dataloader state. By default, the trainer looks below `dump_folder/ckpt_subdir`; `resume_from` can select another checkpoint for migration. Use `exclude_from_loading` only when intentionally excluding supported state categories.

## Test fixtures

Downloadable tokenizer assets are not tracked in the public branch. Bootstrap them with:

```bash
python tests/fixtures/tokenizers/download_all.py
# Or download just the Instruct tokenizer fixture:
python tests/fixtures/tokenizers/download_all.py kimi_vl
```

The `kimi_vl` fixture pins **Instruct** for tests. The [training tutorial](training.md) uses the **Thinking** checkpoint. Use the tokenizer from the snapshot you train or evaluate, even when both use the `kimi_vl` encoder.

`HF_ENDPOINT` can override the download endpoint. Some upstream repositories require access approval or may be unavailable; those external fixtures are an integration-test prerequisite, not bundled model weights. Small synthetic datasets needed by unit tests remain under `tests/fixtures/`.

## Elastic Grain: input budgets

Grain Trainer uses the local tokenizer’s `pad_token_id` for training, validation and dummy rows, falling back to 0 when absent.

The Kimi token counter requires both BOS and EOS when markers are enabled. Use `--no-bos-eos` for the raw text stream above. A cut inside one document does not create another document boundary.

`shuffle_seed` is independent of the training `seed` and controls packed-row mixing even with `shuffle=False`. For finite `choose` and `repeat`, the Grain Trainer probes the raw text or messages once per snapshot and recipe. Rank zero atomically publishes `<resolved dump_folder>/grain-metadata/<key>.jsonl` on a single-writer POSIX filesystem. Keep this private directory separate from sources, media and remote file caches. The transcript contains occurrence and business IDs, lengths, label counts, cuts, digests and exclusion reasons. Each descriptor is limited to 16 MiB.

Startup and restore verify source integrity and replay selection and packing in full, retaining compact descriptors in memory. A hit skips corpus tokenization; each rank still encodes its assigned records and checks them against the plan. Snapshot, tokenizer, processing code, stream settings, sequence length or shuffle changes can cause a miss. A missing file rebuilds automatically. For a corrupt file, stop the job, check storage and move the affected JSONL aside before retrying. I/O failures stop planning. The cache is disposable and independent of DCP, DP size and workers. Explicit-step streaming and validation use independent bounded reads without sidecars.

The experimental planner reads local JSONL, Parquet and Lance. JSONL is for plain-text contexts only; multimodal streams with `resolution_policy` must use Parquet or Lance binary columns (`images` as binary or `media.media_bytes` as binary, and binary `source.type="bytes"` image blocks in `messages`). JSONL rows containing multimodal media are rejected with a readable error before decoding. The [Mini read-only check](training.md#inkling-2-mini) accepts multimodal messages in Parquet or Lance. This exception covers neither arbitrary raw image bytes nor multimodal Trainer runs. Use Python 3.12+ with `grain==0.2.19`. For replay, keep the source snapshot, tokenizer and media available. For a remote source, use a separate writable cache.

Follow the [separate installation](../../README.md#elastic-grain). Point `local` at one `.jsonl` or `.parquet` file, a flat directory of one such format or one `.lance` table; optional `split` names one child. `text_key` selects a string, `messages_key` a JSON string or list of structs with `role`; preserve optional `id`, `system` and `tools`. The Lance adapter handles `text_segments`, `image_positions` and `images` or `image_refs`; [Trainer](training.md#grain-dcp) is text and messages only, without images or `resolution_policy`. For remote input use `remote` with ambient credentials and a separate writable `local` cache (`cache_limit` defaults to 1 GiB). Retain files and Lance versions; fix snapshot drift or read errors before retrying.

**Kimi-VL-A3B-Thinking-2506 CPU data check.** From the repository root in a Grain test environment, point this command at a trusted local directory containing `tiktoken.model`, `tokenizer_config.json` and `tokenization_moonshot.py` (loaded as Python code). It checks JSONL, Parquet and Lance conversion, text-only messages and lower-level GrainLoader resume for text and interleaved PNG pretraining (`image_refs` bundles). Grain accepts one user turn with PNG image blocks (binary `source.type="bytes"` in Parquet/Lance) and a text assistant reply. The standalone Kimi encoder remains text-only. Official pixel preprocessing parity and Kimi model training require separate validation.

[Thinking-2506](https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking-2506/tree/aa1730989e7558695b44ee493623e03bd325a994) Single-turn Grain messages use explicit `family="kimi_vl_thinking_2506"`, `full_sample` and `manual`. Supply optional assistant `thinking` then `text`. `thinking_scale` applies to reasoning including `◁think▷…◁/think▷`; answer and stop have weight 1. At zero scale the reasoning and markers stay in the input but are excluded from labels and the loss denominator. Omit `resolution_policy` for text.

For the separate Thinking-2506 Grain data check, keep fractional weights out of `full_preload` training. In single-turn `manual` mode, multiply assistant message weight (default 1) by each explicit block weight. Reasoning including markers defaults to `thinking_scale`, text to 1. `<|im_end|>` inherits the message weight. Use weights in [0,1] and stable token boundaries between different weights. Zero weights, prompts and images are excluded from the denominator.

Use `blocks` in both `user` and `assistant` messages. Interleave user `text` blocks with binary `image` blocks (`{"type":"image","source":{"type":"bytes","data":...}}`) in Parquet/Lance; JSONL is text-only and cannot carry multimodal rows. Use one assistant `text` block, optionally preceded by one `thinking` block. Example low-level stream:

```python
from titaninfra.config import ResolutionPolicy, StreamConfig
stream = StreamConfig(local="chat.parquet", stream_id="kimi",
                      family="kimi_vl_thinking_2506", thinking_scale=0.25,
                      data_type="messages", pack_strategy="full_sample", sft_mask_mode="manual",
                      resolution_policy=ResolutionPolicy(min_pixels=1))
```

```bash
KIMI_VL_TOKENIZER_DIR=/path/to/Kimi-VL-A3B-Thinking-2506 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_grain_kimi_pipeline.py
```

### Elastic Grain JSONL

For a finite data check, replace the proportions with `repeat=1.0` on both streams. These definitions select the same two files as before. Use explicit Kimi identifiers for reproducible token counts.

```python
from titaninfra.config import StreamConfig

pretrain = StreamConfig(
    local="/data/text.jsonl", stream_id="text", family="kimi_vl", tokenizer_name="kimi_vl",
    data_type="text", pack_strategy="hard_truncate", add_bos_eos=False,
    repeat=1.0,
)
sft = StreamConfig(
    local="/data/chat.jsonl", stream_id="messages",
    family="kimi_vl", tokenizer_name="kimi_vl", sft_mask_mode="manual",
    data_type="messages", add_bos_eos=False,
    pack_strategy="full_sample",
    repeat=1.0,
)
```

On a supported Grain training profile, omit `steps` for finite quotas. Check `seq_len`, the input budget and [final batches](#elastic-grain-final-batches) after packing. The default `strict` policy requires an aligned final batch under `exact`.

- **Local, read-only input:** Omit `remote`. Use one `.jsonl` file or a flat directory containing only `.jsonl` files, read in filename order. For example, `local="tests/fixtures/datasets/aime/sft", split="train"` selects the training directory. Remote caching supports only Parquet and Lance.
- **Open and restore:** Each scan validates every line and rebuilds an in-memory index of 64-bit byte offsets per file, bound to its size and SHA-256. Reads check for snapshot drift before and after I/O. Nothing is written beside the source. Each line must be one UTF-8 JSON object, at most 16 MiB including its line ending. Blank lines, duplicate keys at any depth, nonfinite numbers and decimals that cannot round-trip through Python float fail validation. The source allows up to 65,536 distinct top-level keys.
- **Read budget:** Each window accepts up to 1,024 requests. `max_bytes` counts full line bytes before projection, including each repeated request, separately from the training token budget.

### RecordV1

Use `read`, `write`, `convert` and `inspect` to check the two streams before CPT. Preserve their IDs (`text` and `messages`), choose new destinations under an existing directory and compare both content and identity. Point `local` at each complete bundle after conversion.

[Static math tasks](rl.md#recordv1-rl)

From the repository root, open a local JSONL or Parquet file, a flat directory of either format, or a `.lance` table. Omit `format` to infer it. The view reads raw records without filtering or tokenization. `rows[i].payload` retains field order, missing vs null and inline bytes. Supported values are null, booleans, integers, finite floats, strings, bytes, lists and string-keyed objects.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from titaninfra.data.grain_records import convert, inspect, read, write

rows = read("tests/fixtures/datasets/aime/sft", "jsonl", split="train", stream_id="aime")
assert [r.ordinal for r in rows.take([2, 0, 2])] == [2, 0, 2]
with TemporaryDirectory() as tmp:
    first = Path(tmp) / "first.parquet"
    second = Path(tmp) / "second"
    m = write(rows, first, batch_size=8, name="demo")
    n = convert(first, second, dst_format="lance")
    report = inspect(second, baseline=rows)
    assert report.same_identity and report.same_content
    assert n.name == m.name == report.name == "demo"
    print(n.count, n.accepted, n.written, n.read_back, n.excluded, n.pending)
```

`write` takes a complete nonempty view from `read`. `convert` also supports same-format rewrites. Choose a new directory under an existing parent. Use a `.jsonl`, `.parquet` or `.lance` suffix or pass `format` (`dst_format` for conversion) for a suffixless directory. Writes stage batches on the same filesystem, independently compare every record and atomically rename without replacement on Linux or macOS. Keep `manifest.json` and `payload/` together. Pass the directory to `read`, `inspect` or `convert` to retain the original identity.

For `m.encoding == "native"`, training-compatible fields are available via `IndexedSource(m.data_path)`. Opening that inner path creates a new identity. Heterogeneous columns use ordered key and reversible value lists. JSONL with bytes uses string escaping and Base64. Decode these representations through the directory. Outputs exceeding read budgets or JSONL line limits are rejected.

`rows.batches()` and `inspect` default to 32 records and 256 MiB per source window (`max_bytes`, subject to the source's group limits). `inspect` scans in order. Identity also binds the initial snapshot ID, zero-based ordinal, split and stream. Independently opened copies at different paths can have `same_content=True` and `same_identity=False`. Compare two views for different splits or streams. Check `ordinal` and `field` for the first payload or count difference, then origin differences if content matches.

For local Grain text or messages, point `StreamConfig.local` at the entire bundle. Training, validation and resume inherit omitted `stream_id` and `split` from the manifest. Explicit values must match. IDs must be unique within each group, even for different directories. `convert` defaults to `"default"`; assign distinct IDs when converting multiple streams. Raw files still default to the local basename. Opening verifies ordered records in batches.

`read`, `write`, `convert` and `inspect` accept optional `name="demo"` and `tokenization={"name": "moonshotai/Kimi-VL-A3B-Thinking"}` (CLI: `--name demo --tokenization moonshotai/Kimi-VL-A3B-Thinking`). Each nonblank label overrides just that field. Views and reports are temporary; writes inherit labels into the new bundle. Raw inputs and older bundles may omit both. Conversion never guesses a tokenizer. Edit these top-level `manifest.json` labels and reopen the directory; no hashes need updating. Labels leave identity, comparisons and same-named payload fields intact.

#### SFT adapters

For normalized `messages`, use [RecordV1 conversion](#recordv1-cli) directly. For raw formats, use `prepare_sft.py` with a matching adapter. Both write a new `.jsonl`, `.parquet` or `.lance` bundle directory. From the repository root:

```bash
set -e
work=$(mktemp -d)
printf '%s\n' '{"id":1,"messages":[{"role":"user","content":"2+2?"},{"role":"assistant","content":"<think>Add.</think>4","weight":0.75}],"loss_config":{"type_overrides":{"thinking":0}}}' > "$work/raw.jsonl"
python scripts/data/prepare_sft.py --format openai-thinking --input "$work/raw.jsonl" --output "$work/chat.parquet" --stream-id messages
python -m titaninfra.data.grain_cli inspect "$work/chat.parquet" --stats
```

- `alpaca`: `instruction` or `prompt`, optional `input`, and `output`.
- `qa`: `question`/`input`/`prompt`/`instruction` and `answer`/`response`/`output`/`solution`. `qa-system` can prepend `system`/`context`/`system_prompt`.
- `sharegpt`: `conversations` with `from`/`value` (`human` → `user`, `gpt` → `assistant`). `sharegpt-alt` also accepts `role`/`content` pairs.
- `freetext`: `Speaker: text` paragraphs in `content`. Adjacent turns of the same role merge.
- `openai-thinking`: `messages` with `role` and string `content`. Original turns go to `source_messages`. If present, one leading `<think>…</think>` must precede a nonempty answer. The adapter splits reasoning and answer into blocks. Existing `loss_config.type_overrides` win by key over the default thinking multiplier of `0.5`. The zero masks reasoning. The 0.75 weight illustrates format preservation only. Keep this record out of the ordinary Kimi-VL training stream.

ShareGPT and OpenAI preserve turn weights in [0, 1]. Top-level `weight`, invalid loss settings, malformed turns and field conflicts (`source_messages` for OpenAI, `messages` otherwise) fail the command. Existing destinations are never overwritten.

No converted messages (`incomplete_dialogue`) or a missing user or assistant (`missing_role`) exclude a row. Stderr gives the stream, zero-based source ordinal and reason. All rows excluded is an error. Check `reasons`, `excluded` and `pending` in stdout and compare `accepted`, `written` and `read_back`. For Grain, point `local` at the entire `chat.parquet` directory with `data_type="messages"` and `stream_id="messages"`.

#### MATH-500

Run from the checkout root. The default input is `tests/fixtures/datasets/math500.jsonl`; use `--input` for another raw JSONL file. Keep these evaluation questions out of ordinary training streams. Original fields and order are retained. The user receives `problem` and the assistant receives `solution` verbatim, without added prompts or reasoning. Use `--hf` for `content` strings instead of text blocks. Each mode has its own source identity, stable across new `.jsonl`, `.parquet` and `.lance` bundle directories for the same snapshot.

```bash
python scripts/eval/convert_math500.py --output /data/math500.parquet --stream-id math500
python -m titaninfra.data.grain_cli inspect /data/math500.parquet --stats
```

#### UltraData Math

`scripts/ultradata/convert_math.py` normalizes dialogue in `content`. Use `Student: question` followed by a blank line and `Tutor: answer`. A speaker label starts at the beginning or after `\n\n`, begins with an uppercase ASCII letter, contains one to four words and ends with a colon followed by whitespace. The parser removes `**…**` markup, trims each turn and skips empty turns.

Distinct speakers receive `user`, `assistant`, `user`, … in order of first appearance. Each keeps its role. Adjacent turns with the same role merge into one text block separated by `\n\n`.

Replace the two positional paths with `--input` and `--output`. Read local JSONL, Parquet, Lance or a complete RecordV1 bundle. Choose a new directory outside the source ending in `.jsonl`, `.parquet` or `.lance`. Allow space beside it for temporary JSONL.

```bash
python scripts/ultradata/convert_math.py --input /data/math.parquet --output /data/dialogue.lance --stream-id math-dialogue
python -m titaninfra.data.grain_cli inspect /data/dialogue.lance --stats
```

Accepted rows keep source order, original `content`, `uid` if present and other JSON-compatible fields, and add `messages`. Existing `messages`, missing or non-string `content`, or a retained field that cannot be serialized as strict JSON abort the run.

Blank strings (`empty_content`) and fewer than two nonempty turns or two merged messages (`insufficient_dialogue`) are excluded. Save stderr for each reason, stream ID and zero-based source ordinal. If no rows qualify, the command fails. On success, stdout reports `count` (input rows), `messages`, `accepted`, `written`, `read_back`, `excluded`, `pending`, `reasons` and `stream_id`.

The source snapshot and `ultradata/math-dialogue-v1` define the normalized origin. Export the same snapshot with the same stream ID to compare `same_content` and `same_identity` across formats. For Grain training set `local="/data/dialogue.lance"`, `stream_id="math-dialogue"` (the CLI default) and `data_type="messages"`.

#### FSB v1 think

Use `prepare_fsb.py` below for raw JSONL with string `messages[].content`. If the messages already contain normalized `blocks`, convert the JSONL directly with `python -m titaninfra.data.grain_cli convert /data/blocks.jsonl /data/fsb.parquet --stream-id fsb`. Choose one path and write to a new bundle directory.

Grain validates JSONL number precision and line length. The source snapshot and `fsb-v1-think/normalize-v1` determine normalized identity. Use the same source for comparisons across formats. For single-turn user/assistant FSB with reasoning blocks, preserve the blocks and select the separate `kimi_vl_thinking_2506` processor with its own tokenizer.

From the checkout root, normalize raw UTF-8 JSONL into a new bundle. Each message in `messages` needs only `role` and string `content` (system/user/assistant); include a user prompt and end with assistant answer text. The script strips known foreign markers, splits leading assistant `<think>...</think>` from the answer and retains top-level fields. Errors identify stream and zero-based row. Use lossless conversion below for existing blocks.

```bash
python scripts/data/prepare_fsb.py --input /data/fsb_v1_think.jsonl --output /data/fsb.parquet --stream-id fsb
python -m titaninfra.data.grain_cli inspect /data/fsb.parquet --stats
```

Allow room for temporary normalized JSONL. Read the whole bundle directory so the manifest supplies `stream_id` and `split`. Check the accepted and excluded counts with the Thinking-2506 command below, substituting `/data/fsb.parquet` for the input. Skip this path for plain text without reasoning blocks.

#### Grain document token counts

`inspect --stats` counts raw structure. These commands scan local JSONL, Parquet, Lance or complete bundles through native Grain document processing. Use `--trust-local-code` only with audited Kimi tokenizer files.

```bash
# Keep the text marker policy aligned with add_bos_eos=False.
tok=/models/Kimi-VL-A3B-Thinking
python -m titaninfra.data.grain_token_stats /data/text.jsonl --family kimi_vl \
  --tokenizer "$tok" --trust-local-code --seq-len 4096 --no-bos-eos
# When changing seq_len, check the exclusion reasons for complete replies.
python -m titaninfra.data.grain_token_stats /data/chat.jsonl --family kimi_vl \
  --tokenizer "$tok" --trust-local-code --seq-len 4096 --data-type messages --sft-mask-mode manual
# Optional reasoning and vision checks require their own assets.
python -m titaninfra.data.grain_token_stats /data/chat.parquet --data-type messages --family kimi_vl_thinking_2506 --tokenizer /models/Kimi-VL-A3B-Thinking-2506 --trust-local-code --seq-len 4096 --message-mask '{"history_scope":"all_assistant","type_overrides":{}}'
python -m titaninfra.data.grain_token_stats /data/chat.jsonl --family inkling2_loop --tokenizer /models/Mini --seq-len 4096 --data-type messages --vision
```

For Kimi-VL Thinking, reuse the same tokenizer directory for both commands. After changing `--seq-len`, inspect `reasons` for conversations that no longer fit. The last two commands are optional and use different models and inputs.

Mini (`--family inkling2_loop`) adds no BOS and one EOS (200006) per text document. `--no-bos-eos` counts raw text. For text chat use `--data-type messages`; add `--vision` for mixed image and text chats with the `vision-sft` resolution policy. Only this mode reports `images` and `image_tokens` (image placeholders). Pre-shift label counts differ from shifted batch counts and sums of loss weights.

Grain training and token statistics use the same `StreamConfig` defaults for Thinking-2506 messages: `manual` and `message_mask={}`, including when only `manual` is explicit. Sample `loss_config.type_overrides` override stream defaults. Explicit `auto` is unsupported. `thinking_scale` (including zero) selects legacy manual handling without a mask: it conflicts with an explicit mask and rows with nonempty `loss_config` are excluded as `invalid_messages`. The report lists the resolved `message_mask`, `sft_mask_mode` and `thinking_scale`.

For messages, `full_sample` keeps complete conversations. Check `count = accepted + excluded + pending`. The fields `encoded_tokens`, `valid_labels` (labels other than -100) and `max_length` cover accepted documents before packing, shifting and padding. Use `--batch-size` and `--max-bytes` to bound read windows. These limits do not set the optimizer batch size.

#### RecordV1 CLI

Read-only overview: `python -m titaninfra.data.grain_cli inspect /data/chat.jsonl --stats` or `inspect(path, stats=True).stats`. Use raw JSONL, Parquet, Lance or a complete bundle; add `--media-root` for external files. `count` counts rows; `text_rows` counts plain text and `message_rows` conversations. `messages`, `roles` and `user_turns` count messages, roles and user messages. `image_rows` can overlap conversations. `images` counts image blocks or top-level images including repeated references. `other_rows` counts remaining custom rows. Only the primary source contributes, under the same window limits. Structural errors identify the stream and zero-based ordinal. No tokenization or image decoding is performed.

Use `read --count` to sample rows and `inspect --stats` to count records across the source. Omit `--preview-chars` to display full payloads.

```bash
python -m titaninfra.data.grain_cli read tests/fixtures/datasets/math_tools_multiturn.jsonl --start 0 --count 1 --preview-chars 80
src=tests/fixtures/datasets/aime/sft
out=$(mktemp -d)
python -m titaninfra.data.grain_cli write "$src" "$out/a.parquet" --split eval --stream-id aime
python -m titaninfra.data.grain_cli convert "$out/a.parquet" "$out/b.lance" --batch-size 8
python -m titaninfra.data.grain_cli inspect "$out/b.lance" --baseline "$src" --baseline-split eval --baseline-stream-id aime
```

`read` starts at a nonnegative zero-based `--start` (default 0) and returns up to `--count` rows (1–1024, default 3), stopping at EOF. Opening verifies the snapshot. Full output encodes bytes as `~b` plus Base64 and escapes a leading `~` in string values by doubling it. stdout contains one JSON value; diagnostics go to stderr.

`--preview-chars N` requires a positive integer. Each long payload string becomes `{preview, length, truncated}` with its first N characters and original length. `role` and `type` up to 32 characters stay intact. The limit applies per value, so total output can exceed N. `digest` covers the original RecordV1 identity and full payload before previewing.

Preview hides bytes and strings containing `data:image/` or nested under `media`, `media_bytes`, `images`, `image`, `image_url`, `image_base64`, `base64`, `data`, `video` or `audio` (case-insensitive). Stringified `messages` and `source_messages` are parsed as lists and previewed recursively; invalid lists are hidden. Custom fields can still expose text or encoded data. Review output before sharing.

`write` and `convert` process the complete source into a new directory. Specify formats with `--src-format` or `--dst-format`. `--max-bytes` is a positive source-window budget (default 268435456 bytes). `read` uses one window before truncating strings; other commands take `--batch-size` (default 32). Use `--split` and `--stream-id` for a raw root. Configure the baseline independently with `--baseline-format`, `--baseline-split` and `--baseline-stream-id`. For a bundle on either side, pass the whole directory and omit that side’s split and stream to inherit identity. Exit 0 means success; 1 means baseline content, count or identity differs (see `ordinal` and `field`); 2 means argument, format, data or I/O error.

#### RecordV1 image references

For raw `image_refs`, explicitly supply a trusted flat local directory: `read(src, media_root=assets)`, `convert(src, dst, media_root=assets)` or `inspect(dst, baseline=src, baseline_media_root=assets)`. `write` uses the opened view. Each reference must name a single regular file without symlinks or hard links. Supply one nondecreasing `image_positions` entry per reference, from 0 through `len(text_segments)`. Reads retain duplicates and order and expose original bytes in `payload["images"]`. Each file is limited to 64 MiB. Media has a separate per-window `max_bytes` limit counting every occurrence.

Opening scans references and pins SHA-256 hashes. Allow space for one copy per distinct referenced file; the entire manifest is limited to 1 MiB. Move `media/`, `payload/` and `manifest.json` together and omit the media root when reopening a bundle. Choose a destination outside the source media directory.

```bash
work=$(mktemp -d)
mkdir "$work/assets"
python - "$work" <<'PYMEDIA'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
for name, color in [('a.ppm', b'\xff\x00\x00'), ('b.ppm', b'\x00\x00\xff')]:
    (root / 'assets' / name).write_bytes(b'P6\n1 1\n255\n' + color)
row = dict(text_segments=['q', 'a'], image_positions=[0, 1, 1], image_refs=['b.ppm', 'a.ppm', 'b.ppm'])
(root / 'raw.jsonl').write_text(json.dumps(row) + '\n')
PYMEDIA
python -m titaninfra.data.grain_cli convert "$work/raw.jsonl" "$work/a.parquet" --media-root "$work/assets"
python -m titaninfra.data.grain_cli convert "$work/a.parquet" "$work/b.lance"
python -m titaninfra.data.grain_cli inspect "$work/b.lance" --baseline "$work/raw.jsonl" --baseline-media-root "$work/assets"
```

### Run the four-GPU example

Plan the rows for four data-parallel ranks on CPU. The following counts are illustrative. Replace each pair with the shifted input and valid label counts from one packed row. Do not substitute the pre-shift counts from `grain_token_stats`. To launch the 16B MoE model, use the [Kimi-VL guide](kimi-vl-5d.md).

```python
from titaninfra.data.elastic_plan import PackedRow, build_step_plan, place_rows

counts = [(600, 150), (700, 220), (900, 650), (400, 230), (500, 200)]
rows = [
    PackedRow(i, "chat", f"row-{i}", inputs, labels, trajectories=1)
    for i, (inputs, labels) in enumerate(counts)
]
# Keep the input target fixed while comparing DP layouts.
plan = build_step_plan(rows, step=0, target=sum(n for n, _ in counts), finite=True)
grid = place_rows(plan, dp=4, local_batch_size=1)
slots = [slot for rank in grid for wave in rank for slot in wave]
print(plan.global_input_tokens, plan.global_loss_tokens, len(grid[0]), slots.count(None))
```

Expect 3,100 inputs and 1,450 valid labels. Five rows need two waves at `dp=4` and local batch size 1. Three of the eight slots are empty. Change `dp` to 5 and check that one wave suffices without changing either token count. Use the data-parallel degree here, even if tensor, context or pipeline parallelism increases the GPU count.

### Choose a budget for your data

**Set the budget.** Let `S = seq_len`. For a positive `global_batch_size`, the real input budget per update is `T = global_batch_size × S`. With `global_batch_size = -1`, the planner uses the initial data-parallel degree × `local_batch_size` × pipeline microbatches per accumulation group × `S`. Four data-parallel ranks with one row each, one pipeline microbatch and `S = 4096` give `T = 16384`. Use the saved budget after a resize.

**Count after packing.** A row containing `n` tokens supplies `n - 1` inputs. Apply the causal shift once per row, even when it contains several conversations. Masked prompts and expanded visual positions count as inputs. Padding and dummy rows contribute zero. The loss denominator counts labels other than `-100` across every microbatch and rank in the update. Per-token weights scale the numerator.

For [Grain chunked CE](training.md#grain-chunked-ce), check divisibility against the local padded shape (`local_batch_size * seq_len`). Only valid labels contribute to the global loss denominator.

**Check the loss when migrating from a historical run.** Identical input tensors can yield different objectives. In a controlled AIME SFT test on the frozen baseline `29bdbc11` (dense model, non-chunked cross-entropy), only the samples set `loss_config.type_overrides`. With `thinking_scale` unset on every stream, the loss function received `loss_weights` but ignored them. On the same first batch (5,601 valid labels, weight sum 2,815.5), the loss was `12.590210914611816` without weighting and `6.3280229568481445` with stream-level `thinking_scale=0.5`. Both runs divided by 5,601. The scale was specific to this test.

**Check GPU placement.** In this example, three complete conversations occupy three rows of capacity 4,096. The columns show the data-parallel degree, microbatch waves per rank and total dummy rows.

```python
from titaninfra.data.elastic_plan import PackedRow, build_step_plan, place_rows

counts = [(3000, 600), (3000, 300), (2192, 124)]
rows = [
    PackedRow(i, "sft", f"demo-{i}", inputs, labels, trajectories=1)
    for i, (inputs, labels) in enumerate(counts)
]
plan = build_step_plan(rows, step=0, target=8192, finite=True)
assert (plan.global_input_tokens, plan.global_loss_tokens) == (8192, 1024)
for dp in (2, 3, 4):
    grid = place_rows(plan, dp=dp, local_batch_size=1)
    slots = [slot for rank in grid for wave in rank for slot in wave]
    print(dp, len(grid[0]), slots.count(None))
```

```text
2 2 1
3 1 0
4 1 1
```

With four GPUs, one rank runs a fully padded row. The 16,384 physical slots comprise 8,192 inputs, 4,096 padding positions inside real rows and 4,096 dummy positions. Every layout has 1,024 valid labels.

**Check every update boundary under `exact`.** `choose` counts admitted occurrences. `repeat = r` selects `ceil(N × r)` occurrences from `N` admitted records. Each stream packs in order before mixing. For a fixed order, every multiple of `T` through the last update must coincide with the end of a row.

Suppose two complete rows have 5,826 and 5,368 inputs. The cumulative count jumps from 5,826 to 11,194. A target of 8,192 falls inside the second row. Adjust the budget and rerun preflight. Changing rank count or setting `drop_last` cannot move that boundary.

**Choose `TrainConfig.grain_budget_policy`.** The default `exact` requires exactly `T` real inputs per update. To allow variable update sizes, set `cumulative` on Grain with `T >= S`, zero calibration steps **inside each planner** (including the [two-phase setup](training.md#two-phase-grain-sft-cp1)) and `data_type="messages"`, `pack_strategy="full_sample"` on every training stream. Validation is independent. Resume with the same policy; older checkpoints use `exact`.

At update `g` (starting at 1), Grain takes the ordered whole-row prefix closest to the cumulative target, choosing the shorter prefix on ties. Loss still divides by the actual global valid-label count for that update. Choose the target and [end policy](#elastic-grain-final-batches) together:

- **Fixed steps.** Set positive `steps` explicitly, with `proportion` or no quota. Use `grain_end_policy="strict"` (fail on a shortfall) or `"infinite"` (continue across epochs). Actual cumulative inputs `A` satisfy `-S <= 2 * (A - g*T) < S`.
- **Finite quotas.** Use `repeat` on all training streams or `choose` on all of them. Omit `steps` and use only `grain_end_policy="strict"`. After packing, let `N` be total real inputs and `L` the longest row in real inputs. Grain chooses the integer `K` closest to `N/T` in `1 <= K <= floor(N/L)`, breaking ties downward. Over these `K` updates, `-L <= 2 * (A - g*N/K) < L`. The last update brings `A` to exactly `N`, with no selected trajectories dropped.

**Compare fixed and finite input schedules.** For Kimi-VL plain text, construct two alternative streams from the same file. Pass one at a time to the data planner. The settings below describe Grain input budgeting only.

```python
from titaninfra.config import StreamConfig

# Fixed steps need a proportion. Use an explicit step count in the plan.
fixed = StreamConfig(
    local="/data/chat.jsonl", stream_id="chat", family="kimi_vl", tokenizer_name="kimi_vl",
    data_type="messages", pack_strategy="full_sample", sft_mask_mode="manual", add_bos_eos=False,
    proportion=1.0,
)
# For finite coverage, remove proportion and omit steps. Use repeat OR choose.
finite = StreamConfig(
    local="/data/chat.jsonl", stream_id="chat", family="kimi_vl", tokenizer_name="kimi_vl",
    data_type="messages", pack_strategy="full_sample", sft_mask_mode="manual", add_bos_eos=False,
    repeat=3.0,
)
```

For `cumulative` with `S = 2048` and `T = 8192`, use `global_batch_size=4`. With `fixed`, request four updates and use `infinite` if the input can wrap. With `finite`, select `strict` and omit `steps`. To select only two admitted occurrences, replace `repeat=3.0` with `choose=2` and recompute eligibility. An undersized selection can still fail.

**Migrating a new run from a historical run.** Keep historical results separate. Match the source, agreed coverage and quotas per stream, tokenization (including long-document cuts and BOS/EOS), whole conversations, supervision masks and weights, valid-label denominator, model, optimizer, learning-rate schedule and validation rules. Exact tensor, parameter and loss comparisons help diagnose differences; they are not migration requirements.

Agree on an aligned update window and small drift limits beforehand. There is no default. After each update, record the difference in cumulative real input tokens since the window began (Grain minus baseline, after shifting, excluding padding). Report the peak absolute difference and signed final difference. Within those limits, minor differences in row and microbatch splits, scheduling order and update boundaries are acceptable. Audit missing and duplicate occurrences separately from supervision changes. Drift cannot excuse lost samples, unintended repeats or a changed objective.

**Diagnose the loss.** On the same logits, compare the reported loss with `sum(CE) / N` and `sum(w * CE) / N` over valid labels. Grain uses the latter: verify the effective sample and stream weights `w`, the weighted numerator and the update-wide valid-label count `N`.

**Freeze the actual draws.** Save record IDs in draw order, prefetched records and unpacked suffixes. Matching shards and `shuffle=False` alone are insufficient.

**Check byte-for-byte replay separately.** Record the hardware, PyTorch/CUDA versions, data plan and tensor digests. On the same GPU with the same full Grain step-1 DCP, seed and three microbatches, a separate compilation cache yielded identical loss but different digests for the gradients checked and final parameters. A trusted copy of the original run’s compilation and kernel-selection caches reproduced the update byte for byte. Keep these caches separate from DCP and assume no portability across environments.

## Elastic Grain: final batches

With `grain_budget_policy="exact"`, `T=8` and packed row lengths `[3, 3, 2, 3]`, the first update consumes eight inputs. The final three depend on the global end policy:

- `strict` (default) reports an incomplete final update.
- `drop_last` discards one global tail after a completed update and records ordered row IDs, content digests, stream IDs, inputs, valid labels and trajectories by stream. An entirely undersized dataset fails.
- `infinite` carries the three inputs forward as a complete row. With `[3, 2]` next, the second update consumes exactly eight. The configured step count controls termination.

An empty worker queue calls for more input. Only verified global exhaustion permits a drop. Under `exact`, if the next whole row would exceed `T`, the scheduler reports the boundary conflict. A read error preserves the last committed cursor.

With a target of 768, 801 full rows of 256 inputs fill 267 updates. If three remaining rows contain 621 inputs in total, `strict` rejects the plan and `drop_last` records the three rows as dropped. The trained input count stays at 205,056.

### Cycle text streams

`infinite` carries whole rows across global epochs, so a short row can still cross an `exact` update boundary. With `grain_end_policy="cycle"`, each stream restarts independently. Grain fills `S + 1` positions from that same stream before shifting to `S` inputs. A short tail neither removes the stream nor changes its mixing weight. Shuffle follows each stream’s own epoch. Internal cuts add no BOS or EOS.

Use `cycle` only with Grain, explicit positive `steps`, `exact` and `proportion` or no quota. All training streams must use `text` and `hard_truncate`. This excludes media, SFT, `choose`, `repeat` and `cumulative`.

Keep `stream_id` fixed when checking the same text across formats. A new ID can change shuffle order. From the repository root, compare a raw file with a new bundle and measure both using the same Kimi-VL tokenizer.

```bash
out=$(mktemp -d)
python -m titaninfra.data.grain_cli convert /data/text.jsonl "$out/text.parquet" --stream-id corpus
python -m titaninfra.data.grain_cli inspect "$out/text.parquet" --baseline /data/text.jsonl --baseline-stream-id corpus
for source in /data/text.jsonl "$out/text.parquet"; do
  python -m titaninfra.data.grain_token_stats "$source" --stream-id corpus --family kimi_vl \
    --tokenizer /models/Kimi-VL-A3B-Thinking --trust-local-code --no-bos-eos --seq-len 256
done
```

Compare `same_content` and `same_identity`, then check the token counts. Start a fresh run when switching from raw input to a bundle. Cross-format Grain DCP recovery requires complete bundles with matching snapshot, stream identity and recipe.

### Two-step text pretraining

From the repository root, create a fresh file once:

```bash
python - <<'PY'
import pyarrow as pa
import pyarrow.parquet as pq
with open("grain-text.parquet", "xb") as out:
    pq.write_table(pa.table({"text": ["hello" + " hello" * 256] * 8}), out)
PY
```

Check the actual token count before planning two updates. The tokenizer can split repeated text differently across model families.

```bash
python -m titaninfra.data.grain_token_stats grain-text.parquet --family kimi_vl \
  --tokenizer /models/Kimi-VL-A3B-Thinking --trust-local-code --no-bos-eos --seq-len 256
```

With eight identical accepted documents, divide `encoded_tokens` by eight. If each document fills one row of 257 tokens, shifting yields 256 inputs per row. At four rows per update this gives 1,024 inputs per update and 2,048 over two updates. If the length differs, change the repetition count and run the check again. See [Kimi-VL training](kimi-vl-5d.md) for the model configuration.
