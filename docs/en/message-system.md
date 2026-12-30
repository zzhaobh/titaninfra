# TitanInfra Message System Specification

[简体中文](../zh-CN/message-system.md) · [README](../../README.md) · [API reference](api.md) · [Data pipeline](data.md)

**Our Message system is built for training.** It is the canonical representation
for SFT and mixed Pretrain+SFT data, carrying not only text but also reasoning,
tools, images, loss policy, and history semantics.

This document is the complete public specification for the current Message IR,
native encoding path, and RecordV1 integration. Exact signatures are also listed in
the [API reference](api.md#message-format-conversion-apis).

**Kimi-VL-A3B (16B MoE).** For plain-text conversations set `data_type="messages"`, `family="kimi_vl"`, `sft_mask_mode="manual"` and `pack_strategy="full_sample"`. Use binary message weights in this example. See [Kimi-VL training and parallelism](kimi-vl-5d.md) for model execution.

For SFT, Grain checks the entire encoded conversation before packing. With either `full_sample` or `no_pack`, up to `seq_len + 1` tokens fit because the final token is a target only. Grain skips longer conversations in full. Message streams reject `hard_truncate` and `sentence_boundary`.

## 1. Scope and design principles

The system covers:

- canonical `SFTSample` and `Message` schemas;
- text, thinking, tool, image, and history-summary blocks;
- assistant loss masks and supported per-message/per-block weights;
- `thinking_intent`, history policy, and turn truncation;
- native per-family encoding and capability checks;
- RecordV1 conversion, direct tokenization, packing, and validation.

The production training path uses native Python encoders. Jinja is not a
training renderer; it is retained only as a test-side oracle where applicable.
Native RL (GRPO/PPO) renders its prompts — including bounded multi-turn
conversations — through the same native encoders; the RL `renderer` selects the
family template (`kimi_vl`) and no separate RL message schema exists; see the
[RL guide](rl.md).

The central invariant is:

> **Tokens and their loss semantics are produced together.**

Do not render a string and then reconstruct assistant masks by string matching.

## 2. Canonical object model

### `SFTSample`

```python
SFTSample(
    messages=[...],                 # required, ordered Message list
    system="You are helpful.",     # optional top-level system prompt
    tools=[...],                    # optional tool declarations
    loss_config=LossConfig(...),    # optional block-type overrides
    thinking_intent=ThinkingIntent(...),
)
```

| Field | Type | Meaning |
|---|---|---|
| `messages` | `list[Message]` | Ordered conversation turns. Required and non-empty. |
| `system` | `str | None` | Top-level system prompt, masked by default. |
| `tools` | `list[Tool] | None` | Tool declarations rendered by the native family encoder. |
| `loss_config` | `LossConfig` | Per-block-type loss overrides through `type_overrides`. |
| `thinking_intent` | `ThinkingIntent | None` | Sample-level reasoning mode and effort. |

`titaninfra.data.schema.LossConfig` is a `msgspec.Struct` stored with a sample.
For supervision rules across a stream, import `MessageMaskConfig` from `titaninfra.config`.

Set `history_policy` on `StreamConfig` for SFT and on
`MessageEnvironmentConfig` for RL. This keeps the on-disk sample reusable
across recipes.

### `Message`

```python
Message(
    role="assistant",
    blocks=[...],
    weight=1.0,       # optional
    name=None,        # optional compatibility field
    task=None,        # DSv4-specific action/task transition tag
)
```

| Field | Type | Meaning |
|---|---|---|
| `role` | `str` | Usually `system`, `user`, `assistant`, or `tool`. DSv4 additionally models `developer` and `latest_reminder` internally. |
| `blocks` | `list[Block]` | Ordered rich content blocks. |
| `weight` | `float | None` | Optional message-level weight; normalized into the range `[0, 1]` by the canonical normalized message contract. |
| `name` | `str | None` | Optional compatibility name field. |
| `task` | `str | None` | DSv4-specific task tag such as `action`. |

New datasets should use `blocks`. Legacy `content` and HF-style fields are
accepted by normalization and conversion for compatibility, but rich blocks are
the stable training representation.

## 3. Block types

### `TextBlock`

```json
{"type": "text", "text": "Solve 2+2.", "weight": null}
```

Plain text. Assistant text normally trains; system/user/tool text is normally
masked.

### `ActionBlock` and the optional action recipe

See the [action recipe module](../../titaninfra/recipes/action/README.md) for the
model preparation, export and family extension contracts.

An assistant can emit textual actions. Each family owns its delimiters. Store only the payload in the dataset.

```json
{"role":"assistant","blocks":[{"type":"action","text":"1,2;","weight":0},{"type":"action","text":"3,4"}]}
```

Consecutive action blocks share one envelope. The first block here is a forced prefix.
Changing a weight inside a tokenizer merge rejects the sample. The default recipe uses
`supervise_only=["action"]`. Only the action payload and its custom delimiters receive
loss, with the opening delimiter following the first block and the closing delimiter
following the last. Native role, stop, image, tool and ordinary text tokens stay in
context. An explicit block weight cannot re-enable a type outside the allow-list.

```python
from titaninfra.recipes import ActionRecipe

recipe = ActionRecipe(family="inkling2_loop", reserved_ids={"<|content_action|>": 200007})
model = recipe.prepare("/models/mini-float", "/models/mini-action")
# In each worker, use model = recipe.attach("/models/mini-action").
# Merge model.train_options into a fresh TrainConfig and model.stream_options into StreamConfig.
# For RL, use str(model.path) as the HF model path and model.rollout_options in RolloutConfig.
center = model.message_center(reasoning_effort="none")
prompt = center.render([{"role": "user", "content": "Move the gripper."}])
# After training, run model.export(checkpoint, output, model_name="inkling2_loop/Mini").
```

Choose the reserved ID explicitly after reviewing the source model. The example targets
the released Mini tokenizer. Image ID 200054 is protected. Omitting reservations appends
new IDs and initializes the new rows from the original tokenization. Mini uses
`<|content_action|>` and its native message end. The packed vLLM Mini backend requires
the original matrix sizes, so use a reserved slot for RL. Qwen3 uses `<action>` and
`</action>` around a terminal action run without tool calls. Other families reject
the recipe. Weighted RL and expert replay remain incompatible.

The ordinary model is unchanged. The prepared HF directory and recipe-aware
`to_hf` safetensors export contain a tokenizer, `vocab_override.json` and a portable
`encoding/` package. The full DCP retains training state and the tokenizer revision.
Use the exported Python adapter from the model directory after reviewing its source.

```python
from encoding import load_encoder

encoder = load_encoder(reasoning_effort="none")
ids = encoder.encode_messages([{"role": "user", "content": "Move the gripper."}])
# Only newly sampled IDs, including the actual stop token, belong in decode_completion.
# result = encoder.decode_completion(new_ids, finish_reason="stop")
```

`encoder.apply_chat_template` handles one conversation. Use `encoder.render` to keep
multimodal evidence. The original Jinja template is removed from action exports.
The adapter is loaded explicitly and never auto-executes through AutoTokenizer.
For an existing vLLM token endpoint, call `await center.generate(messages, config=client_config,
request_id="case-1", verify_action=True)` with the same tokenizer, weights and thinking effort.
Verification compares the original sampled IDs and action positions against native SFT.
A full stop is required. Inkling single-turn verified replay also checks images and policy masks.

### `ThinkingBlock`

```json
{"type": "thinking", "text": "Add the numbers.", "weight": null}
```

Reasoning content. It participates in loss according to the resolved policy and
family support. Do not include `<think>` tags inside `text`; the native encoder
owns the wire envelope.

### `ToolUseBlock`

```json
{
  "type": "tool_use",
  "id": "call_1",
  "name": "search",
  "input": {"query": "TitanInfra"},
  "weight": null
}
```

An assistant-authored tool invocation. `id` pairs with the later tool result.
`input` is a dictionary, not a JSON string.

### `ToolResultBlock`

```json
{
  "type": "tool_result",
  "tool_use_id": "call_1",
  "text": "TitanInfra documentation",
  "is_error": false,
  "weight": null
}
```

The result returned by a tool. Tool output is masked by default. `tool_use_id`
must match a prior `ToolUseBlock.id`.

### `ImageBlock`

```json
{
  "type": "image",
  "source": {"type": "base64", "data": "<base64-encoded image>"},
  "weight": null
}
```

SFT accepts `base64` or `bytes` sources. Use binary `bytes` in Parquet/Lance
messages; JSONL is text-only and rejects multimodal rows. Qwen3.5 and Inkling 2
Mini support masked user images. Mini also supports tool images with a single
unambiguous call ID and separate responses to parallel calls.

### `HistorySummaryBlock`

```json
{
  "type": "history_summary",
  "text": "Earlier turns established the task constraints.",
  "compressed_turn_count": 3,
  "style": "system_prefix",
  "weight": null
}
```

An upstream-generated summary of historical turns. `normalize` does not invent
summary text. `style` is `latest_reminder`, `system_prefix`, or
`ephemeral_block`, subject to family support. `compressed_turn_count` records
how many turns the summary replaces.

### Block weight is not universal

Use `message.weight` for a whole message in manual mode. Check the native supervision table below before assigning an assistant `block.weight`.

## 4. Loss and mask semantics

### `sft_mask_mode="auto"`

This is the default:

- assistant messages have weight 1;
- system, user, and tool messages have weight 0;
- an explicit message `weight: 0` is always respected;
- non-zero custom assistant weights are normalized back to 1.

Auto is therefore binary assistant-only loss, with explicit silencing as the
only exception.

### `sft_mask_mode="manual"`

The encoder preserves per-message weights in `[0, 1]`. For binary supervision, use 0 to mask a reply and 1 to supervise it. Check the shifted labels and ignore `-100`. The [standalone encoder example](api.md#to_ir_messages) inspects fractional weights without training.

### `train_on_inputs=True`

Direct `tokenize_sample` and the lower-level utility path can set every message
weight to 1, including prompts. `StreamConfig` does not expose this switch.

### `loss_config.type_overrides`

Qwen3 `message_mask` uses native `tokenize_sample` validation for thinking settings, history policy and encoder capabilities. History scope limits supervision. Sample `loss_config.type_overrides` replace stream multipliers by key; explicit block weights take precedence.

Qwen3 multiplies the effective assistant weight by the multiplier for text, reasoning content and each complete tool call. Explicit block `weight` (0–1) wins over `type_overrides.text`, `.thinking` or `.tool_use` (default 1; finite nonnegative multipliers such as 3 are supported). `manual` respects message weights; `auto` resolves them by role. Zero masks labels. Reasoning markers and stops retain message weight. Merged same-type text blocks require equal multipliers.

**Grain data check only.** For single-turn Grain `kimi_vl`, set `sft_mask_mode="manual"` and `message_mask={}` on the stream to enable sample overrides. In the record below, an assistant message weight of 0.5 and a text multiplier of 0.5 give the answer weight 0.25. The stop retains weight 0.5. This example uses Grain's dedicated reply handling. Direct `tokenize_sample` and multi-turn Kimi text require a unit text multiplier.

```json
{
  "messages": [
    {"role": "user", "blocks": [{"type": "text", "text": "2+2?"}]},
    {"role": "assistant", "weight": 0.5, "blocks": [{"type": "text", "text": "4"}]}
  ],
  "loss_config": {"type_overrides": {"text": 0.5}}
}
```

### Labels and positions

The final `EncodedSample` contains:

- `input_ids`: token IDs;
- `labels`: token ID where loss contributes, otherwise `IGNORE_INDEX = -100`;
- `positions`: `0` at each document start, increasing within the document;
- optional `loss_weights`: per-token multipliers supplied by the active policy;
- optional `pixel_values` and `grid_thw` for multimodal input.

Padding belongs to the packer/dataloader and uses `-1` positions. The encoder
does not pad samples. FlexAttention document masks are derived downstream from
`positions == 0`, not from BOS/EOS markers.

## 5. Thinking intent

```text
{
  "thinking_intent": {"mode": "on", "effort": "high"},
  "messages": [...]
}
```

| Field | Values | Semantics |
|---|---|---|
| `mode` | `on`, `off`, or omitted | Enable/disable the sample's reasoning branch, where the family supports it. |
| `effort` | `low`, `medium`, `high`, or omitted; Mini also accepts `none`, `minimal`, `xhigh`, `max` and numbers in `[0, 0.99]` | GPT-OSS and Inkling 2 Mini render a reasoning-depth prompt. Other families warn and ignore the standard values. |

The intent is sample-wide, not per-message. This matches the inference model of
choosing the next response's reasoning behavior rather than editing historical
messages individually.

## 6. History policy

Set `history_policy` on a `StreamConfig` with `data_type="messages"`. This
example drops thinking and tool results from history and keeps the latest
assistant turn intact.

```python
history_policy = {
    "keep_last_n": 1,
    "per_type": {
        "thinking": {"action": "drop"},
        "tool_result": {"action": "drop"},
    },
}
```

### Fields

| Field | Meaning |
|---|---|
| `keep_last_n` | Count back N assistant messages. Include the preceding prompt up to the previous assistant or tool message. If there are at most N replies, the entire sample is current. |
| `per_type` | Map historical block types to actions. Use `keep` or `drop` with built-in encoders. Unlisted types default to `keep`. |
| `insert_summary` | Replace the history with a supplied summary. Defaults to `False`. |

**Default.** With `history_policy=None`, messages before the last user query
have `turn_role="history"`. A user observation with `user_query=False` does
not move this boundary. Without a query, all messages are current. The tag
alone does not mask loss. Dispatch does not apply `DEFAULT_HISTORY_POLICY`
automatically.

**Filter blocks.** Set both `keep_last_n >= 1` and a nonempty `per_type`.
Normalization sets historical message weights to zero, even for retained
blocks. Dropping all blocks can leave an empty message.

**No built-in encoder supports per-block `summarize`.** The `msgspec`
schema and `StreamConfig` accept it. Normalization creates a `TextBlock` for
each match using `summary_template` or, by default, `[history block summarized]`.
Only `summarize` accepts a template, which must be nonblank if supplied.
Encoding then fails the history capability check.

**Insert a supplied summary.** Use `history_policy={"insert_summary": True}`.
Omit `keep_last_n` and `per_type`. The recipe rejects a window or a nonempty
action map. Supply exactly one `HistorySummaryBlock` with nonblank text
before the last user query. The summary has zero loss. Kimi-VL renders
`system_prefix` (the default style) as a system turn. DeepSeek V4 requires
`latest_reminder`. A missing summary or unsupported style fails validation.
No built-in encoder supports `ephemeral_block`.

## 7. Tool declarations and conversion

### Tool schema

```python
Tool(
    name="search",
    description="Search an index",
    input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
)
```

The field is `input_schema`, not `parameters`. Native encoders project it into
the family's required declaration location and format.

### Rich → HF messages

```python
from titaninfra.data.sft.message_converter import normalize_to_hf_messages

hf_messages, weights = normalize_to_hf_messages(
    rich_messages,
    system="You are a helpful assistant.",
)
```

Returns `(hf_messages, weights)`. Text and thinking blocks are rendered into HF
content, reasoning can be preserved in `reasoning_content`, tool calls become
HF `tool_calls`, and tool results use `tool_call_id`. The returned weights align
with the messages; they are not the final per-token mask.

### HF messages → rich IR

```python
from titaninfra.data.sft.message_converter import to_ir_messages

rich_messages = to_ir_messages(hf_messages)
```

HF text, `reasoning_content`, `tool_calls`, and `tool_call_id` become rich blocks.
The reverse conversion preserves ordinary `thinking + text` block order and
content instead of collapsing them into one text block.

These functions convert message structure only. They do not tokenize or write
RecordV1.

## 8. Native encoder families and capability boundaries

All ten SFT encoders declare text, system, multi-turn, message weights and `FEATURE_HISTORY_POLICY_DROP`. Y = declared, — = undeclared. Tools includes declaration, call and result. Thinking covers current/history and mode. `gpt_oss` and `inkling2_loop` declare effort. The stop/parser column covers the nine families with RL message support.

| Family | Tools | Parallel | Thinking | Image | History | Summary block/style | Stop/parser |
|---|---|---|---|---|---|---|---|
| `qwen3` | Y | Y | Y | — | drop | — | Y |
| `qwen3_5` | Y | Y | Y | Y | drop | — | Y; Qwen3 bare-header trailer |
| `qwen2_5` | — | — | — | — | drop | — | Y |
| `llama3` | — | — | — | — | drop | — | Y |
| `deepseek_v3` | Y | Y | — | — | drop | — | Y |
| `deepseek_v4` | Y | — | Y | — | drop | `latest_reminder` | Y |
| `gpt_oss` | Y | Y | Y | — | drop | — | Y |
| `gemma4` | Y | Y | Y | — | drop | — | Y |
| `kimi_vl` | — | — | — | — | drop | `system_prefix` | Y |
| `inkling2_loop` | Y | Y | Y | Y | drop | — | — |

[Inkling 2 Mini](training.md#inkling-2-mini) uses native message encoding for text and image SFT. `mode="off"` renders effort 0; the default is 0.9. Each assistant turn has one supervised EOS. Image positions and padding are masked. The fixed three-pass network runs independently of effort.

DeepSeek V4 and Kimi-VL declare `FEATURE_HISTORY_SUMMARY_BLOCK` with
`FEATURE_HISTORY_SUMMARY_LATEST_REMINDER` and `FEATURE_HISTORY_SUMMARY_SYSTEM_PREFIX`,
respectively. Other families reject summaries. All reject per-type `summarize` and `ephemeral_block`.
`require_normalized_history` validates policy capabilities after normalization in
both SFT dispatch and RL prompt construction. Unsupported blocks produce
structured `capability_mismatch` warnings and are pruned; losing all assistant
content can raise `EmptyAssistantError`. Unsupported summary operations raise `ValueError`.

### Native supervision

`supervision_types(family)` in `titaninfra.data.sft.encoders` returns two declarations. A dash means no independently adjustable types. Tool rendering and message weights have separate capabilities.

| Native encoder | Type defaults | Explicit assistant `block.weight` |
|---|---|---|
| `qwen3`, `inkling2_loop` | `text`, `action`, `thinking`, `tool_use` | `text`, `action`, `thinking`, `tool_use` |
| `qwen3_5`, `gemma4`, `gpt_oss`, `deepseek_v4` | `thinking` | — |
| `qwen2_5`, `llama3`, `deepseek_v3`, `kimi_vl` | — | — |

`tokenize_sample` rejects unsupported changes with `ValueError`. Omit unsupported keys: a neutral value or a block weight equal to the type default can be redundant. Use finite nonnegative float32 multipliers and explicit weights in [0, 1]. `MessageMaskConfig` rejects unknown keys and nonfinite values; `image`, `tool_result` and `history_summary` require zero.

Grain's dedicated Kimi reply path resolves text blocks separately and also handles thinking blocks for Thinking-2506. It multiplies the reply weight by the explicit block weight (including zero) or the type default. The native `kimi_vl` row covers direct encoder dispatch.

### Stream and replay boundaries

Pretraining uses text targets. CPT keeps the objective of each stream. For SFT message streams, `history_policy` controls context. `message_mask.history_scope` selects all assistant replies (`all_assistant`), replies since the last user message (`last_user_turn`), or the last reply (`last_assistant`). Changing scope alone preserves input tokens.

`StreamConfig` calls `message_stream_options` for family defaults. `tokenize_sample` queries `get_capabilities` from the same registry as `get_encoder`. The table describes encoder declarations; check the selected document path too:

- Grain `kimi_vl_thinking_2506` uses manual masking. With neither `message_mask` nor legacy `thinking_scale`, it supplies an empty `MessageMaskConfig`. Explicit `auto` and combining both weight settings are rejected. Use one user/assistant pair. Supply assistant `text` or `thinking` followed by `text` as unwrapped blocks. Set `message_mask.type_overrides.thinking` to scale reasoning.
- RL `last_user_turn` uses the final sampled `Turn.query_start`. Set `EnvStep.user_query=False` for a plain observation wrapped as `user`: it preserves the query boundary and stays masked. The shared mask skips user messages marked `user_query=False` when locating the last query. Terminal feedback cannot change earlier supervision.
- For `kimi_vl` multi-turn masked text, use message weights and a unit text multiplier. RL can supervise sampled assistant tokens; environment inputs and tool results stay masked. Parsing a stop does not prove the server retained it. [Strict SFT replay](rl.md) checks original behavior IDs, retained stops, labels and effective weights against Grain. Continuous turns require exact `EXTEND` prefixes and explicitly zero-weighted prior assistant history. Replay rejects `length`, structured tool blocks, media and compaction; Thinking-2506 replay is single-turn.

## 9. Runtime encoding pipeline

```text
raw sample dict
  → dispatch.tokenize_sample
      → block/feature capability checks
      → normalize to NormalizedSample
      → LossPolicy.resolve_weights
      → native family router/encoder
      → Segment list
      → Assembler
  → EncodedSample
```

### Normalized structures

`NormalizedSample` carries normalized messages, system, tools, thinking intent,
and history policy. `NormalizedMessage` carries role, blocks, resolved weight,
turn role, and optional task. These structures are frozen so invalid encoder
outputs fail at the boundary.

### Segments and token classes

A `Segment` describes one wire-level unit with:

- text or pre-encoded token IDs;
- kind (`MARKER`, `STOP_MARKER`, `CONTENT`, `THINKING`, `TOOL_CALL`,
  `TOOL_RESULT`, `SYSTEM`, `TOOLS_HEADER`, or `IMAGE`);
- role, generation flag, and token class (`PROTOCOL`, `DECODED`, `METADATA`);
- scale factor and derived `loss_scale`.

The structural base mask trains only model-decoded assistant content, thinking,
tool calls, and stop markers. Protocol framing, tool results, system text, and
images are masked. Metadata is distinct from protocol tokens and must not be
silently treated as learnable content.

The Assembler merges compatible adjacent text segments before tokenization to
preserve BPE boundaries, then emits aligned IDs, labels, positions, and optional
weights. Direct callers can set `max_length` to end at a segment boundary.
The SFT loaders check the full conversation before packing.

### RL prompt and document boundaries

Pretraining text bypasses chat encoding. CPT applies SFT rules to its message
streams. RL shares normalization, routing, family segments and assembly, then
adds a generation boundary after a user message. Qwen3 also accepts exactly
`user → assistant(tool_use) → tool(tool_result)` when the single result matches the call ID.
`titaninfra.data.sft.renderer.render_prompt` returns `RenderedPrompt` with
`token_ids`, `stop_policy`, half-open `TokenSpan` ranges in `token_spans`, and a
`RenderReceipt` identifying family, encoder, renderer, available tokenizer
metadata, trailer and options. `KimiVLRenderer.render` exposes this view;
its `render_prompt` returns IDs only. `FamilyMessageRenderer(tokenizer, family)`
provides the family-aware rendering and parser bridge; `KimiVLRenderer` is its
Kimi specialization. All nine families expose CPU `stop_policy` and native
ID-level `parse_completion`. ChatML/DSv3, Harmony/Gemma4, Kimi and DSv4 parsers
validate their family grammar and stops. Qwen3.5 uses Qwen3's bare assistant
header for RL, while its SFT empty-thinking envelope remains a class-C recipe
difference. Gemma4 similarly uses the bare model header as RL trailer; template
channel framing is class-C formatting. Only DeepSeek V4 admits
`HistorySummaryBlock(style="latest_reminder")`, including multi-turn RL summary
compaction that preserves the system preamble and retained turns byte-for-byte
with a zero-loss reminder span (repeated summary compaction fails closed until
prior-summary composition is implemented). The golden matrix in
`tests/sft/test_golden_token_matrix.py` checks SFT masks/stops, RL prefix closure,
spans, receipts and summary admission, with exact multi-turn SFT/RL prompt prefix
parity across all nine families. GPT-OSS follows the official Harmony `loop.last`
rule: historical `final` turns close with `<|end|>` and only the final conversation
message uses `<|return|>`, so `bridge` refuses `EXTEND` across a sampled
`<|return|>` → `<|end|>` history rewrite and requires an explicit `FULL_RENDER`.
`HistoryPolicy.insert_summary` requires `FEATURE_HISTORY_SUMMARY_BLOCK` plus the
style capability; conflicting summary styles or multiple summary blocks in one
sample raise `ValueError`. CPU protocol, tokenizer fixture and engine evidence
remain distinct: only Kimi has real vLLM 0.33 stop-retention evidence; DeepSeek V4
`retains_stop_token` is unknown.

`RenderReceipt.options` records `max_length`, `generation_start` (first generated token offset), `prompt_end_role` (`tool` for a direct Qwen3 tool continuation), and `has_system` (top-level system supplied). Optional `requested_thinking_intent` records normalized mode/effort requests; the encoder determines their effect. `history_window` uses half-open message indices; `history_policy` records keep count, summary flag and per-type actions. Reuse the original input, system instruction and any summary templates when rendering again.

`EXTEND` requires a sampled stop and an exact prompt-plus-completion prefix.
Keep original sampled IDs and behavior logprobs; mask environment additions.

Choose one history mechanism per message environment.

- With `history_policy`, mark tool observations and correction prompts
  `user_query=False` so they preserve the current query boundary. RL can
  use the last real query when `keep_last_n` is omitted. Only a new query
  can trigger a policy rewrite. A changed prefix requires a
  `HistoryRewriteProof` matching the sampled parent, child prompt and policy.
  Re-rendering the observation as a continuation must reproduce the parent.
- With `compaction`, the token budget removes oldest complete interactions.
  `HistoryWindow` fixes the selected range. A `CompactionEvent` records the
  replacement and retained suffix. Compaction changes `cache_salt` for KV
  isolation and requires synchronous GRPO without R3, TIS or MTP.

Each verified `FULL_RENDER` starts a separate training document. All
documents from one response share its advantage. The SQLite turn ledger
retains the query boundary, pending rewrite proof and pending tool
correction when resuming a committed turn.
`weight_version_spans` trace sampled tokens; mixed versions default to rejection.
Audit counts do not authorize training on interrupted async rollouts.

### Summaries, recovery and image trajectories

- Kimi-VL renders a nonempty `HistorySummaryBlock(style="system_prefix")` as a separate zero-loss system turn before the first user. SFT and RL share `require_normalized_history` after normalization and require both the summary block and its family-specific style.
- Set `policy=PolicyCompactionConfig(enabled=True)` inside `MessageEnvironmentConfig.compaction` to summarize replaced interactions and prior memory with the current policy (128 tokens by default, enforced as a hard per-request `max_tokens` cap). Generation is opt-in. A nonempty plain-text summary stopped at the cap (`finish_reason="length"`) trains all capped content tokens; `stop` excludes the EOS token. Only `train_summary_tokens=True` projects the sampled summary and its behavior logprobs into a separate auxiliary document with the episode’s GRPO advantage. The summary in subsequent prompts always has zero loss. Version or weight-span mismatches always fail loudly; empty or over-cap policy summaries follow `on_invalid_summary` (`"drop_oldest"` by default prunes oldest interactions or carries forward prior memory without training a new summary, while `"fail"` raises).
- Set `turn_ledger` to a run-scoped shared SQLite path. Disable expert replay for this mode. The ledger cannot persist routed experts. On resume, `TurnLedger` checks checkpoint identity and reuses completed results. Continuing from a committed boundary requires the environment’s `resume_turn`; unsupported continuations are excluded. Interrupted `in_flight` turns are excluded as infrastructure errors to avoid repeating tool side effects.
- `TrajectoryTree` appends within a branch (`CLEAN`), branches from a parent segment (`FORK`), or replaces a suffix of the parent’s last response within an explicit `max_realign_tokens` budget (`REALIGN`). Training documents supervise shared prefixes once by default and preserve independent draws with identical IDs.
- Single-turn Kimi-VL message GRPO requires `generator.image_inputs=True` (default `False`), `max_turns=1`, `cp=1` and expert replay off. Before text encoding, RL converts user `ImageBlock` inputs to RGB PNGs with SHA-256 digests and grid placeholders. vLLM expands one placeholder per image using `content_parts`. `KimiImageBatcher` checks the processor grid against expanded positions for training with frozen vision encoder and projector. This adapter is separate from native SFT encoder image support.

## 10. RecordV1 export

Grain reads raw `messages` directly. To validate message structure and save a portable copy, use a new bundle directory:

```bash
python -m titaninfra.data.grain_cli convert chat.jsonl chat-bundle --dst-format parquet --stream-id chat
python -m titaninfra.data.grain_cli inspect chat-bundle --baseline chat.jsonl --baseline-stream-id chat
```

For Kimi-VL, check the exported records with [native token counts](data.md#grain-document-token-counts). The optional `--check-messages` flag uses Qwen3 structural rules and cannot validate Kimi-VL labels. See the [RecordV1 API](api.md#grain-cli-and-recordv1-api).

## 11. Direct tokenization API

```python
def tokenize_sample(
    sample_json,
    tokenizer,
    family,
    *,
    max_length=None,
    loss_config=None,
    truncate_at_last_segment=False,
    sft_mask_mode="auto",
    train_on_inputs=False,
    history_policy=None,
    resolution_policy=None,
    spatial_merge_size=None,
    decoded_images=None,
) -> EncodedSample: ...
```

`sample_json` is a raw dictionary, not an already-decoded `SFTSample` object.
Use `decode_sample` for schema validation, then pass `json.loads(raw)` to
`tokenize_sample` when direct tokenization is needed.

## 12. Validation and failure behavior

The system rejects or reports invalid input instead of silently producing
zero-loss samples:

- malformed schema or block fields fail decoding;
- unsupported blocks are warned and pruned according to capability rules;
- if pruning removes all assistant content, `EmptyAssistantError` is raised;
- invalid tool ID pairing fails;
- When calling `tokenize_sample` directly, a `max_length` inside a segment raises `ValueError` by default. For SFT, passing `truncate_at_last_segment=True` keeps only complete segments and raises `TruncatedToEmptyError` if the first segment cannot fit. This argument belongs to the direct API. Omit it from `StreamConfig`.

Do not bypass these checks by rendering a string outside the native pipeline.

## 13. Complete examples

### Kimi-VL plain text

Use this single-turn example with `family="kimi_vl"` and manual masking. Weight 1 keeps the answer supervised.

```json
{"messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4", "weight": 1.0}]}
```

### Single-turn reasoning SFT for Kimi-VL

Give the assistant a `ThinkingBlock` followed by a `TextBlock`. Supply only the contents. The stream adds `◁think▷…◁/think▷` and rejects the entire sample if it already contains these markers or `<think>…</think>`.

```json
{
  "messages": [
    {"role": "user", "content": "Solve 2+2."},
    {"role": "assistant", "blocks": [
      {"type": "thinking", "text": "Two pairs make four."},
      {"type": "text", "text": "\\boxed{4}"}
    ]}
  ]
}
```

For a single-example check, set `data_type="messages"`, `family="kimi_vl_thinking_2506"`, `tokenizer_name="kimi_vl"`, `pack_strategy="no_pack"`, `sft_mask_mode="manual"`, `message_mask={}` and `add_bos_eos=False` in `StreamConfig`. Grain encodes records through [`process_window` and `_kimi_chat`](../../titaninfra/data/grain_documents.py).

Training accepts binary masks only. This example masks the user prompt and assistant header and supervises reasoning, the answer and one `<|im_end|>`. Use `message_mask={"type_overrides": {"thinking": 0}}` to keep reasoning and its markers in the input while masking their labels.

`family` selects the message format. `hf_ckpt_path` selects the initial weights. Training `Kimi-VL-A3B-Instruct` to use this reasoning format is experimental. For subsequent GRPO, render prompts with `kimi_vl` and preserve the original sampled IDs and per-token behavior logprobs. Extract the final answer only for scoring.

### Reasoning SFT

```json
{
  "system": "You are a careful assistant.",
  "thinking_intent": {"mode": "on", "effort": "high"},
  "messages": [
    {"role": "user", "blocks": [{"type": "text", "text": "Solve 2+2."}]},
    {"role": "assistant", "blocks": [
      {"type": "thinking", "text": "Add the numbers."},
      {"type": "text", "text": "4"}
    ]}
  ]
}
```

`effort` controls the GPT-OSS and Inkling 2 Mini reasoning prompts. All nine RL-capable families reject Mini-only effort values in both SFT and RL prompts.

### Tool loop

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

### Interleaved multimodal message

```json
{
  "role": "user",
  "blocks": [
    {"type": "text", "text": "Compare these images."},
    {"type": "image", "source": {"type": "path", "data": "/data/first.jpg"}},
    {"type": "text", "text": "Then describe the second."},
    {"type": "image", "source": {"type": "path", "data": "/data/second.jpg"}}
  ]
}
```

## 14. Compatibility and extension rules

- Append new block fields rather than changing existing meanings.
- Keep family-specific wire behavior inside that family's encoder.
- Declare new capabilities explicitly and add tests for each behavior.
- Preserve `input_ids`, `labels`, `positions`, and optional `loss_weights`
  alignment by token position.
- Verify native encoding and supervision masks with the training tokenizer.
- Use the same pinned TitanInfra and TorchTitan revisions when comparing
  behavior across environments.

For usage, continue with [Data formats](data.md), [API reference](api.md), and
[Training recipes](training.md). For design rationale, see [Research](research.md).

### Kimi-VL image sessions

`image_inputs=True` supports 1–8 message turns with Kimi-VL-A3B GRPO, `cp=1`, expert replay off and no compaction. Each request carries all images in order. EXTEND checks sampled tokens and prior image identity; only sampled assistant tokens train. An optional async `score_session(session_id, policy_version)` returns a private `SessionScore` before close. `require_session_score=True` excludes missing receipts. Invalid identity, turn count or non-finite scores exclude the rollout.

`user_query` is optional and accepts a JSON boolean only on `user` messages. Omission or `true` starts a query. `false` keeps an observation in the prompt without moving the default history or `last_user_turn` boundary. The observation stays masked; the preceding action and final answer remain in scope. Schema round trips preserve explicit booleans and omit absent keys.

Qwen3 strict replay: `verified_sft_record` supports a single user → assistant tool call → paired tool result → optional `Observation:` → assistant text (optionally explicit thinking). Use manual SFT and the same `MessageMaskConfig` on both sides; only `tool_use` may override the multiplier. For the five-message LocalToolEnv form, both turns require `query_start=0` and the exact EXTEND prompt. The saved user observation requires `user_query=false` and stays masked. Grain re-encodes either form, masks the separator after the first stop, excludes the final separator and omits the injected empty thinking envelope for plain replies. Keep both turns of `rl_replay` and the original messages together.

## Shared-prompt preference encoding

Pass an SFTSample or mapping with shared messages, system, tools and thinking_intent, then two Message sequences. Qwen3 and Inkling Mini support text and sequential paired tool exchanges. The returned offset is the unshifted prompt length. Both EncodedSample branches use manual weights; prompt history and tool receipts are masked. Prefix drift, identical input or supervised token sequences (including differences confined to tool receipts or masked content), branches without positively weighted assistant content or calls and overlength branches reject the pair.

`tokenize_preference` accepts only the two families listed above. For Kimi-VL, check each plain-text reply with [direct tokenization](data.md#validation-and-direct-use). This checks the labels for one reply at a time and does not produce a preference pair.
