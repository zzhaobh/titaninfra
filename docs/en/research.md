# Research and Design Rationale

[README](../../README.md) · [Architecture](architecture.md) · [Data formats](data.md) · [Configuration reference](config.md)

This guide collects the research reasoning behind TitanInfra's main design
choices. It is a narrative companion to the API documentation, not a collection
of experiment logs. Where a result depends on a particular model, topology, or
training recipe, we state that boundary rather than generalizing it.

## Native training encoders instead of Jinja on the training path

### Formatting is part of the training distribution

A chat template is not just presentation. Whitespace, role markers, reasoning
envelopes, and tool-call boundaries become tokens that the model learns to
produce. Small changes can therefore change the learned distribution.

Research on prompt sensitivity supports treating this as a first-order concern:

- FORMATSPREAD reports large accuracy spreads from formatting changes
  ([Sclar et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/6c0e99d736da621403018ca7b32b1a4d-Paper-Conference.pdf)).
- Prompt paraphrases can change model rankings, so a single template is not a
  neutral measurement choice
  ([Mizrahi et al., TACL 2024](https://aclanthology.org/2024.tacl-1.52.pdf)).
- Hugging Face's chat-template work explains the need for explicit assistant
  masking support and the `{% generation %}` mechanism
  ([Transformers #30650](https://github.com/huggingface/transformers/pull/30650)).

These results do not imply that one template is universally correct. They imply
that training needs an explicit, testable token/loss contract rather than a
string-rendering convention that happens to work for a simple example.

### Why string-span masking is fragile

A common SFT approach renders a conversation to text and searches for assistant
start/end delimiters. This can break when:

- a BPE merge crosses a delimiter boundary;
- a template version changes whitespace;
- tool messages alter the assistant rendering branch;
- reasoning content is present in some turns but not others;
- a special token appears inside ordinary text.

Even when the rendered text is correct, a one-token mask offset can train the
wrong target. The production path should therefore produce labels and weights
while constructing the token sequence, not recover them afterward by string
matching.

### TitanInfra's canonical builder

TitanInfra uses rich message blocks as the training-side source of truth:

```text
SFTSample / Block schema
  → capability checks
  → canonical normalization
  → native per-family encoder
  → Segment list with role, kind, scale, and token class
  → Assembler tokenization
  → input_ids + labels + loss_weights
```

Jinja remains useful as an inference-side reference and a test oracle. It is not
the production training renderer. This gives each family a small, testable
Python encoder instead of a second, training-specific Jinja implementation.

The key rule is **tokens and their loss semantics are produced together**. A
parity test can then compare the native output with an official rendering where
that comparison is meaningful, while intentional differences remain explicit.

## Token classes and capability boundaries

Every token needs a deliberate decision based on how inference produces it:

| Class | Meaning | Training behavior |
|---|---|---|
| Protocol | Role markers, system/user delimiters, and other framework-injected structure. | Keep in `input_ids`, normally masked from loss. |
| Decoded | Assistant text, reasoning content, tool-call payloads, and autonomous stop tokens. | Train with the resolved message/block weight. |
| Metadata | Dynamic or inference-only additions that do not belong in the training stream. | Remove structurally where the family encoder defines that behavior. |

The distinction between masking and deletion matters. A masked token still
occupies a position and can change KV offsets. A genuinely unwanted dynamic
metadata token should not simply be assigned zero loss if it changes the
sequence layout.

Family capability declarations make unsupported features visible. If a block or
feature is not supported, the encoder warns or fails according to the contract
instead of silently producing a plausible but incorrect sample.

## Tool use, reasoning, and history

### Tool calls are structured training data

Tool declarations use `name`, `description`, and JSON Schema `input_schema`.
Calls and results use explicit IDs:

```json
{
  "tools": [{
    "name": "search",
    "description": "Search an index",
    "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}}
  }],
  "messages": [
    {"role": "assistant", "blocks": [
      {"type": "tool_use", "id": "call_1", "name": "search", "input": {"query": "TitanInfra"}}
    ]},
    {"role": "tool", "blocks": [
      {"type": "tool_result", "tool_use_id": "call_1", "text": "Documentation"}
    ]}
  ]
}
```

Native encoders translate this IR into each family's actual tool wire format.
Tool results are normally masked, while assistant-authored calls can be trained
when the family and loss policy allow them. Invalid ID pairing fails loudly.

`normalize_to_hf_messages` and `to_ir_messages` provide compatibility conversion
between rich blocks and HF-style dictionaries. The conversion preserves tool
calls/results and reasoning fields; tokenization and RecordV1 export are separate steps.

### Thinking and effort

Thinking is a block type with explicit loss policy, not a hidden string section.
`thinking_intent.mode` controls whether the reasoning branch is enabled for a
sample. `thinking_intent.effort` supports `low`, `medium`, and `high`, but is
currently consumed by GPT-OSS; other families warn and ignore it.

History policy is configured on `StreamConfig`, not embedded as a mutable sample
implementation detail. It supports per-type `keep`/`drop`/family-supported
`summarize`, `keep_last_n`, and `insert_summary` with author-supplied summary
blocks. Current-turn blocks are not modified by the history policy.

The design goal is to make reasoning/history choices visible in the recipe while
keeping family-specific wire behavior inside the encoder.

## Elastic data and mixed training

### Why a common stream abstraction matters

Separate pretrain and post-training stacks introduce repeated conversion,
different loss normalization, and incompatible optimizer/checkpoint state.
TitanInfra instead treats text and messages as two data types flowing through the
same engine.

For the 16B Kimi-VL MoE, start with the model and training settings in the
[four-GPU tutorial](kimi-vl-5d.md). Keep `data_loading="full_preload"` and
replace its single stream with these two inputs. Pass `streams=streams`
to `Trainer`. Supply text-only conversations for the Kimi-VL message encoder.

```python
from titaninfra.config import PackStrategy, StreamConfig

streams = [
    StreamConfig(
        local="/data/general.jsonl",  # Read the text field in each JSON object.
        family="kimi_vl", tokenizer_name="kimi_vl",  # Match the Kimi-VL tokenizer.
        data_type="text",  # Use next-token targets across the text.
        pack_strategy=PackStrategy.HARD_TRUNCATE,  # Split long documents across rows.
        proportion=0.7,  # Weight packed rows, independent of source file size.
    ),
    StreamConfig(
        local="/data/sft.parquet",  # Read the messages column.
        family="kimi_vl", tokenizer_name="kimi_vl",  # Render the native conversation format.
        data_type="messages",  # Apply role-aware supervision.
        pack_strategy=PackStrategy.FULL_SAMPLE,  # Keep each conversation together.
        proportion=0.3,  # Adjust both weights together to change the mix.
    ),
]
```

The `full_preload` loader builds separate packed pools and draws rows according
to the stream weights. For example, 70 text rows and 30 conversation rows
could yield a much smaller message share of the loss if most conversation
tokens are masked. Compare the number of supervised targets per stream as
well as the row mix. Neither a 70/30 file split nor a 70/30 count of source
records determines that ratio.

[Native RL](rl.md) changes where the targets come from. A math dataset
supplies questions and reference answers. The policy samples replies and
the rubric scores them. Changing a stream proportion cannot change the
number of replies per prompt. Use `algorithm.group_size` for that.

### Token-aware scheduling

File count and byte size are poor proxies for training work.
For models using the separate Grain backend, Grain plans updates from packed rows. A row of `n` tokens contributes `n - 1`
real inputs after shifting. The default exact budget requires the sum to reach
`global_batch_size × seq_len` at a row boundary. Physical placement across DP
ranks follows selection, so the logical order is independent of placement.

## Muon and MuonAdamW recipe design

### Two LR conventions

MuonAdamW uses Muon for eligible 2D matrices, 3D expert tensors and packed 4D
W13 weights. AdamW updates the remaining trainable parameters. The Muon learning
rate and update scale work together.

For a matrix of shape `m × n`, the scaling part of the optimizer is:

```text
scale = muon_scale_factor × sqrt(max(m, n))
weight change = -muon_lr × scale × orthogonalized update
```

Newton–Schulz orthogonalization gives an update matrix with approximately
`sqrt(min(m, n))` Frobenius norm. Spread across `m × n` entries, the per-element
RMS is approximately `1 / sqrt(max(m, n))`. Multiplying by
`0.2 × sqrt(max(m, n))` yields an approximately shape-independent update RMS of
0.2, close to the AdamW RMS estimate for `beta1=0.9`.

This explains the two practical conventions:

| Convention | `muon_scale_factor` | Muon LR relative to AdamW |
|---|---:|---|
| KellerJordan-style independent Muon LR | `1.0` | Usually independently tuned and substantially larger. |
| Moonlight/Kimi K2-style shared LR | `0.2` | `muon_lr` can equal the AdamW `lr`. |

The 0.2 factor is not a universal theorem. It is an empirical RMS-matching choice
supported by the Muon/Moonlight lineage. Use the current model, batch size, and
training-scale evidence to choose between the conventions.

### Parameter routing and stability

The [MuonAdamW eligibility rules](config.md#muonadamw) apply the
`muon_min_ndim_size` threshold to each whole trainable tensor. Setting
`muon_include_router=True` removes only the 2D `gate` name exclusion.
Layer learning-rate overrides scale the assigned optimizer's rate.

Muon uses momentum, optional Nesterov acceleration and a configurable number
of Newton–Schulz (NS) steps in `bf16` or `fp32`. For sharded 2D matrices,
`muon_gather_mode=True` gathers the full matrix before NS. For 3D and 4D
experts, NS operates on a batch of local matrices. Each expert's packed W13
contributes two matrices, one for the gate projection and one for the up
projection. Sharding across experts keeps each matrix intact. With gathering
enabled, the Muon constructor rejects a row or column split of any such matrix.
BlockMuon (`muon_gather_mode=False`) and DistMuon retain their own layout rules.

Open questions remain for per-shard versus full-matrix NS at very large scale,
bf16 versus fp32 NS stability, and model-specific LR multipliers. Recipes should
record these choices explicitly and monitor loss, gradient norms, expert health,
and singular-value entropy.

### QK-Clip thresholds

[Kimi K2](https://arxiv.org/pdf/2507.20534#page=3) uses the maximum attention
logit observed per query head. The native `kimi_k2_7` FlexAttention hook
uses a fixed threshold of 100. When using `MuonAdamWConfig`, leave
`train.optimizer.muon_qk_clip_tau` unset so only the native hook runs.

The optional [MuonAdamW hook](config.md#muonadamw) computes a weight
proxy after each optimizer step. For each head it uses
`s = ‖Wq‖_F × ‖Wk‖_F / sqrt(width)`, where `F` denotes the Frobenius norm.
An observed logit can exceed the threshold even when this proxy does not.
For `s > tau`, separate Q and K heads each receive a factor of `sqrt(tau / s)`.
When GQA shares a key, only Q receives the full factor `tau / s`.
For MLA the score and width use only the NoPE rows. The rotary Q rows
receive the full factor and the shared rotary K stays unchanged.

## Multimodal data organization

### Caption and interleaved data are complementary

Caption data supports direct image-language alignment. Interleaved image-text
data supports in-context learning and multi-image reasoning. A balanced recipe
normally uses both, plus pure text to preserve language ability.

The research literature supports mixing these data types rather than treating
one as a complete replacement for the other. Resolution and token budgets should
also be stage-aware: coarse visual alignment can use fewer visual tokens, while
fine-grained document/OCR or SFT tasks may need more.

TitanInfra represents interleaved content directly in the block list:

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

### Image-token and packing invariants

An image becomes a contiguous sequence of vision markers plus a computed number
of image-pad tokens. Offline token estimation and runtime expansion must agree on
that count; otherwise packing statistics and actual sequence lengths diverge.

The multimodal collator flattens patches into the model's packed patch contract,
keeps `grid_thw` aligned with placeholder order, and constructs MRoPE positions
where supported. Text-only batches follow the same token/mask path without
injecting image tensors.

One family-specific implementation, Qwen3.5, uses a hybrid GatedDeltaNet/full-attention decoder with a vision tower,
patch merger, and MRoPE. Kimi-VL combines MoonViT, a projector, and a DeepSeek-V3
language tower. These are family-specific paths, not generic multimodal claims
for every model.

## Distributed stability and validation limits

Distributed training introduces both new failure modes and amplified versions of
single-node problems:

- BF16 reduction order and accumulation can affect reproducibility at scale.
- Uneven per-rank token distributions can change gradient variance.
- MoE routing can create dead or overloaded experts.
- EP dispatch/combine can become a communication bottleneck.
- Incorrect parameter sharding or adapter FQNs can silently break resume.

TitanInfra addresses these with DP-aware data sharding, a shared update plan,
family-specific parallel declarations, checkpoint adapters, MoE health metrics,
and explicit validation boundaries. No single test suite proves every model,
kernel, and topology combination.

For reproducible work, pin the TitanInfra commit and its documented TorchTitan
revision, record the data statistics and complete recipe, and run the relevant
CPU/GPU tests for the exact configuration.

Continue with [Architecture](architecture.md), [Training recipes](training.md),
or the [API reference](api.md).
