# TitanInfra Architecture

[README](../../README.md) · [API reference](api.md) · [Configuration reference](config.md) · [Research rationale](research.md)

Pretraining, supervised fine-tuning (SFT) and mixed continued pretraining
(CPT) share the `Trainer` entry point. Native RL uses `RLTrainer` to generate
and score rollouts before the optimizer sees them. Both paths reuse model,
optimizer and distributed settings.

## Data streams as the composition boundary

For the 16B Kimi-VL MoE, start with the model and training settings in the
[four-GPU tutorial](kimi-vl-5d.md). Keep `data_backend="in_memory"` and
replace its single stream with these two inputs. Pass `streams=streams`
to `Trainer`. Supply text-only conversations for the Kimi-VL message encoder.

```python
from titaninfra import PackStrategy, StreamConfig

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

The stage follows the stream types:

- text only → Pretrain;
- messages only → SFT;
- text + messages → CPT.

Native RL (GRPO and critic-free PPO, 1.3.0; actor-critic PPO, 1.4.0) is a separate
public module, `titaninfra.rl`, with its own facade and rollout/update
runtime: it reuses `ModelConfig`/`TrainConfig` but does not share the
stream-driven trainer. Its synchronous and pipelined schedules, bounded
multi-turn message environments, shared value head with token-level GAE,
synchronous multi-turn expert replay, Monarch + vLLM runtime, NCCL weight
publishing, and committed-barrier checkpoints are described in the
[RL guide](rl.md).

## End-to-end path

Choose the input route by the work the job needs to do.

| Entry point | Source and scheduling | Input to the training engine |
|---|---|---|
| `Trainer` with `data_backend="grain"` (default) | Indexed rows, per-stream packing and an elastic planner | Assigned rows reconstructed on each data-parallel rank |
| `Trainer` with `data_backend="in_memory"` | Each rank reads the input and builds deterministic packed pools for the epoch | Each data-parallel rank takes its slice of the global microbatch |
| `RLTrainer` | `environment.dataset` supplies tasks. Rollout workers sample responses from vLLM and apply the rubric. | Admitted trajectories with sampled token IDs, behavior log probabilities and advantages |

The in-memory loader accepts the legacy spelling `"torchtitan"`. Size host
memory for the input and packed pools on each process. Grain and the
in-memory loader both use the native document encoders. Their scheduling
and checkpoint cursors differ. For RL, omit `data_backend`. The [RL
controller](../../titaninfra/rl/trainer.py) owns prompt traversal and policy
versions, even when a task reader opens a RecordV1 bundle.

## Elastic data pipeline

### Indexed input and packing

For compatible Grain recipes, Grain indexes raw records or reads a complete [RecordV1 bundle](data.md#recordv1).
The tokenizer and native message encoder turn source records into documents.
Each stream packs its own rows, preserving document boundaries for masking.
Continuous text can use `HARD_TRUNCATE`; messages default to `FULL_SAMPLE`.

### Mixing and scheduling

`proportion` weights packed rows for an explicit number of steps. With finite
`choose` or `repeat` quotas, Grain plans updates from selected records after
packing. Each row contributes its shifted length to the real input budget.
The default `exact` policy requires whole rows to meet each target. See
[input budgets and end policies](data.md#elastic-grain-input-budgets).

The planner separates logical row order from physical placement. Workers
reconstruct assigned rows and the engine verifies per-rank input and label
counts. Only acknowledged updates advance the committed cursor. A full
[Grain checkpoint](training.md#grain-dcp) preserves the plan and progress.

## Message system for training

**Our Message system is built for training, not only for chat formatting.** Rich
blocks preserve the information needed to produce the correct tokens, labels,
loss weights, history behavior, and token statistics.

The schema supports text, thinking, tool_use, tool_result, image, and
history_summary blocks. A sample can also carry system text, tool declarations,
loss overrides, and `thinking_intent`.

The runtime path is:

```text
raw message JSON
  → capability checks
  → normalize to canonical blocks
  → native per-family encoder
  → Segment list
  → Assembler
  → EncodedSample(input_ids, labels, loss_weights)
```

Native encoders own family-specific wire formats and protocol markers. Jinja is
not a production training renderer; retained Jinja implementations are used as
test oracles where applicable.

Loss policy is explicit:

- `sft_mask_mode="auto"` gives binary assistant-only loss while respecting an
  explicit message `weight: 0`;
- `sft_mask_mode="manual"` preserves continuous per-message weights;
- `loss_config.type_overrides` applies family-supported per-block scaling;
- history policies can keep, drop, or summarize supported historical blocks.

`thinking_intent.effort` is currently consumed by GPT-OSS. Other families warn
and ignore it. This distinction matters: a schema field is not automatically a
training guarantee for every model family.

## Model adaptation

We support heterogeneous model families on a TorchTitan base without assuming
that every layer is identical. The adaptation ladder is:

1. **Configure:** express the model with existing nested configs when the base
   architecture already supports it.
2. **Subclass and override:** replace only the methods that differ, such as
   attention, masks, norms, or forward control flow.
3. **Self-own a component:** maintain a family-specific component when its
   parameter layout or forward signature is structurally incompatible with the
   generic one.

We self-own a component only when reuse would silently produce incorrect
numerics, sharding, or checkpoint behavior. Numeric differences alone usually
need only a subclass and a test.

Important adaptation axes include per-layer attention types, RoPE variants,
normalization counts, QKV biases, expert parameter layout, multimodal towers,
and state-dict FQNs. Checkpoint adapters and distributed sharding must preserve
the model's real parameter names and shapes.

See [Model families](../../README.md#model-families) for the supported navigation
map. Upstream families may expose either `model_registry` or the newer
`build_model_config`; TitanInfra forwards the real parallelism, `seq_len`, and
attention backend. Kimi-VL/Kimi K2.7 can use the upstream registry with an HF
fallback tokenizer for tiktoken assets while standard tokenizer families keep
the native loader. Support for TP/CP/EP and custom kernels is family-specific
and must be validated for the exact configuration.

## Distributed execution

### Parallel dimensions

| Dimension | Config | Role |
|---|---|---|
| FSDP/HSDP | `dp_shard`, `dp_replicate` | Shard or replicate parameters and optimizer state. |
| Tensor Parallel | `tp` | Shard large per-layer matrices. |
| Context Parallel | `cp` | Split long sequences across ranks. |
| Expert Parallel | `ep` | Distribute MoE experts. |

Pipeline Parallel fields exist for compatibility, but PP is outside the current
supported scope.

The [Kimi-VL mesh tutorial](kimi-vl-5d.md) shows why EP reuses ranks.
Only the two DP axes increase the number of independently loaded rows.

```text
dp_world_size = dp_replicate × dp_shard
```

Grain distributes stripes of packed rows across DP ranks, balancing token and
compute costs. Empty slots use dummy rows with zero real inputs and labels.
In supported CP layouts, peers share a DP assignment.

With Grain’s exact budget, the target is `global_batch_size × seq_len` real inputs per update. With
`global_batch_size=-1`, the initial DP degree times `local_batch_size` sets
the batch size. The number of microbatches depends on row placement.

## Custom kernels and optimizers

Custom GPU kernels are opt-in and registered by operator name. The kernel layer
provides wiring, parity checks, and standard fallback paths. Current registered
paths cover DeepSeek V4 hyper-connection/CSA gather and Kimi MoonViT RoPE/
patch-merge operations; this is not a blanket claim of equal speedup across all
models.

MuonAdamW splits parameters between Muon and AdamW. Eligible 2D matrices and
named 3D expert tensors use Newton–Schulz orthogonalized momentum, while
embeddings, norms, lm_head, and routers normally remain in AdamW. Routers can
be moved to Muon explicitly with `muon_include_router=True`. `muon_scale_factor`, NS precision, gather mode,
and QK-Clip control the numerical recipe. The [research guide](research.md)
explains the two LR conventions and their rationale.

Precision is deliberately split into compute (`ModelConfig.dtype`), master
weights (`param_dtype`), and optimizer state (`TrainConfig.optimizer_state_dtype`).
The standard starting point is bf16 compute + fp32 master + fp32 moments.

## MoE stability and monitoring

MoE stability is a family-level architectural property, not a universal switch.
DeepSeek-style families can declare bias and auxiliary-loss balancing; families
without those declarations do not acquire them by setting a coefficient.

Available mechanisms include:

- family-declared expert-bias updates and optional auxiliary loss;
- `MoEBiasSchedule` for HF cold-start calibration and optional late freezing;
- `MoEHealthPlugin` for utilization CV, min/max load, imbalance ratio, and a
  sliding-window dead-expert ratio;
- optional EP-global metric reduction and WandB reporting.

Expert bias is persistent state in DCP checkpoints. DCP resume therefore does
not need to repeat HF cold-start calibration.

## Checkpoints, conversion, and observability

A full DCP resume restores model, optimizer, LR scheduler, train state, and dataloader
state. `resume_from` selects a checkpoint for migration; the normal path uses the
latest checkpoint under `dump_folder/ckpt_subdir`.

`to_hf` and `from_hf` convert DCP and Hugging Face safetensors using the model's
state-dict adapter. HF assets are required for tokenizer/config metadata and
index mapping.

WandB, metric plugins, MoE monitoring, torch.profiler traces, and operator
attribution use the same run configuration across Pretrain, SFT, and CPT.

## Current validation boundary

The public tests cover configuration, conversion, native messages, packing,
scheduling, resume, model construction, and feasible CPU/GPU regressions. GPU
and kernel support still depends on the exact model family, topology, and
backend.

For rolling development, pin the TitanInfra commit and the documented TorchTitan
revision together. The API and configuration documents in that same commit are
the contract for that revision.

Continue with [Training and complete recipes](training.md) or
[Research rationale](research.md).
