# TitanInfra Architecture

[README](../../README.md) · [API reference](api.md) · [Configuration reference](config.md) · [Research rationale](research.md)

Pretraining, supervised fine-tuning (SFT) and mixed continued pretraining
(CPT) share the `Trainer` entry point. Native RL uses `RLTrainer` to generate
and score rollouts before the optimizer sees them. Both paths share the model, optimizer and distributed settings in
`titaninfra.config`.

## Data streams as the composition boundary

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

Text streams select pretraining, message streams select SFT and a mixture selects CPT.
Native GRPO and PPO use `RLTrainer` from `titaninfra.rl`. The [RL guide](rl.md)
covers sampling, task scheduling, expert replay, value learning, weight publication
and the committed recovery barrier.

## End-to-end path

Import training settings from `titaninfra.config`. The public surface has 103 names,
including [three optimizer choices and four schedulers](config.md#optimizer-and-lr-scheduling).
`TrainConfig` binds these to input loading, update budgets, gradient clipping and logging.

1. [Preflight](config.md#plan-a-gpu-allocation-on-cpu) validates the original recipe on CPU.
   One candidate per node count describes trainer ranks, the mesh and the input budget.
   `plan.explain` compares those decisions with optional receipts without starting workers.
2. [Trainer](../../titaninfra/trainer.py) checks the requested optimizer and binds any
   launcher plan before opening stream bundles. It validates the actual mix and precision
   before calling [run_train](../../titaninfra/engine/pretrain.py).
3. The [engine adapter](../../titaninfra/engine/_pretrain_helpers.py) builds the chosen
   loader and optimizer groups. The scheduler scales each group over the training horizon.
   [Trace a rate to a worker](training-settings.md#check-planned-and-observed-values) by
   matching the rank, update, optimizer index and group index.
4. [Checkpoint recovery](training-settings.md#full-dcp-compatibility) verifies continuity of
   model, optimizer, scheduler and input state. The [manifest reader](training-settings.md#read-an-old-manifest)
   can recover earlier training settings after the caller verifies the archived digest.

Choose the input route by the work the job needs to do.

| Entry point | Source and scheduling | Input to the training engine |
|---|---|---|
| `Trainer` with `data_loading="streaming"` (default) | Indexed rows, per-stream packing and an elastic planner | Assigned rows reconstructed on each data-parallel rank |
| `Trainer` with `data_loading="full_preload"` | Each rank reads the input and builds deterministic packed pools for the epoch | Each data-parallel rank takes its slice of the global microbatch |
| `RLTrainer` | `environment.dataset` supplies tasks. Rollout workers sample responses from vLLM and apply the rubric. | Admitted trajectories with sampled token IDs, behavior log probabilities and advantages |

With `full_preload`, budget host memory for all input and packed pools per
process. Grain and `full_preload` share native document encoders. Their
scheduling and checkpoint cursors differ. For RL, omit `train.data_loading`.
The [RL controller](../../titaninfra/rl/trainer.py) owns prompt traversal and policy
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
| Pipeline Parallel | `pp`, `num_pp_microbatches` | Split layers and schedule microbatches on eligible `full_preload` training paths. |
| Context Parallel | `cp` | Split long sequences across ranks. |
| Expert Parallel | `ep` | Distribute MoE experts. |

Check the [batch and stage constraints](config.md#parallelism-and-memory)
before using PP. Grain emits one microbatch per group. RL publication needs
all policy layers on a trainer rank. Both require `pp=1`.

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

`train.optimizer` owns the base rates and ordered group rules. `AdamWConfig`
uses `lr` for all trainable groups. `MuonAdamWConfig` and `DistMuonConfig` use
`muon_lr` for matrix groups and `lr` for the remaining AdamW groups. A matched
`layer_lr_overrides` entry scales the group's own base rate. A shared layer has
one set of parameters regardless of how often the model visits it.

MuonAdamW selects eligible matrices, expert tensors and packed W13 weights.
`muon_gather_mode` determines whether sharded 2D weights are gathered before
Newton–Schulz. A shard-local update requires the same DP and shard degrees on
Grain resume. DistMuon reconstructs complete logical matrices for its supported
K3 and Mini layouts. See [matrix settings](config.md#muonadamw) and
[the LR conventions](research.md).

`train.scheduler` selects cosine, linear, square-root or constant evolution after
warmup. `train.max_grad_norm` clips gradients before the update. Keep compute
precision (`model.dtype`), master weights (`model.param_dtype`), AdamW moments
(`train.optimizer.state_dtype`) and Newton–Schulz precision (`muon_ns_dtype`)
separate when evaluating a change.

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
