# Configuration Reference

[简体中文](../zh-CN/config.md) · [README](../../README.md) · [API reference](api.md)

We use three Pydantic configuration classes to describe a run. Algorithm-defining
fields are explicit so a recipe can be reproduced without hidden defaults.

| Class | Responsibility |
|---|---|
| `ModelConfig` | Model family/flavor, precision, attention, activation recomputation, and parallel strategy. |
| `TrainConfig` | Optimizer, LR schedule, batch/step semantics, checkpoint, validation, monitoring, and profiling. |
| `StreamConfig` | Source, tokenizer, packing, history and stream mixing. |

Supporting classes are `MoEBiasSchedule`, `TrainResult`, and
the message schemas documented in [Data formats](data.md). Resume uses the new
configuration; checkpoints provide weights and state rather than silently
overriding the recipe.

**Which settings belong together?** Follow [the Kimi-VL training guide](training.md)
for the complete scripts. Start with the mesh and batch sizes below. Before
a restart, review [checkpoint selection, logging and diagnostic costs](training-settings.md).
TitanInfra builds the TorchTitan v0.5.0 trainer configuration from these
objects. The Grain extra pins `0.5.0+titaninfra.grain019`. Stream budgets,
the experiment archive and diagnostic schedules are TitanInfra policies.

## Choose an input backend

The [Kimi-VL-A3B 16B MoE SFT script](../assets/kimi_vl/train_sft.py) uses
`data_backend="in_memory"` for ordinary training. TorchTitan runs the model
with either backend. Older recipes can still pass `"torchtitan"` as the
loader name. Validation and serialization normalize it to `"in_memory"`.
For RL, omit `train.data_backend`. Rollouts supply batches directly.

**In memory.** Each rank reads every source and packs rows in host RAM
before selecting its share. Start with a representative subset. Choose one
mixing mode for all training streams.

| Mode | How to set `steps` | What one draw means |
|---|---|---|
| `proportion` or no quota | Set a positive value explicitly | Select a stream by relative weight, then take its next packed row. Unspecified weights are uniform when all streams omit them. |
| `choose` | Set a positive value explicitly | Finite record quota for Grain. Relative sampling weight with explicit `steps` for `in_memory`. |
| `repeat` | Omit it | Grain pass multiplier. With `in_memory`, scales the packed-row count used to plan draws. |

An exhausted stream starts another pass. Keep data, tokenizer, seeds, batch
sizes and mesh unchanged on resume because the loader replays past draws.
The loader accepts binary loss masks and rejects fractional weights on
supervised targets. Stream sampling weights can still be fractional.

**Grain** is the default for supported models. Kimi-VL-A3B requires
`in_memory` for Pretrain, SFT and CPT. On Grain, give each stream a distinct
`stream_id` within its group. Use explicit `steps` for `proportion` or no quota.
Finite `choose` and `repeat` derive the step count. With the default
`grain_budget_policy="exact"`, an explicit count must agree with that plan.
For [cumulative message SFT](data.md#choose-a-budget-for-your-data), omit
`steps` for finite quotas and use `grain_end_policy="strict"`.
Other end policies include `drop_last`, `infinite` and
[exact hard-truncated text cycling](data.md#cycle-text-streams).
Check [budgets](data.md#elastic-grain-input-budgets),
[resume](training.md#grain-dcp) and [CP constraints](training.md#grain-cp-sft)
before changing the layout.

Save `TrainConfig` and each `StreamConfig` with `model_dump()` or `model_dump_json()` and reload with `model_validate()` or `model_validate_json()`. Omitted scheduling options stay implicit. For older dumps containing expanded defaults, re-export from the original recipe: an explicit `steps=100` still requests 100 steps.

## ModelConfig

### Core fields

| Field | Default | Meaning |
|---|---|---|
| `name` | required | TorchTitan registry key, here `kimi_k2_7/Kimi-VL-A3B`. |
| `dtype` | required | Compute precision. Use `bf16` for this profile. Other schema values are `fp16`, `fp32` and `mxfp8`, subject to device and model support. |
| `param_dtype` | required | Persistent parameter precision, `fp32` or `bf16`. Choose `fp32` to preserve small updates. |
| `attn_backend` | required | Kimi-VL requires `flex` for QK clipping. Only specific families support `varlen`. |
| `attn_mask_type` | required | `causal` for ordinary attention or `block_causal` for packed documents. |
| `ac_mode` | required | `none` saves activations, `selective` uses the TorchTitan default rematerialization policy, `full` recomputes more during backward. Conversion rejects `memory_budget`. |
| `compile` | required | Enables `torch.compile` when `True`. |

Start with the model section of the SFT script. The next example uses
the same `hf` path and imports. Point `hf` at a trusted checkpoint that
includes Kimi's tokenizer code, vocabulary and weight index.

```python
from titaninfra import ModelConfig, PackStrategy, StreamConfig, TrainConfig, Trainer
from titaninfra.monitoring.config import CheckpointSchedule, LoggingConfig, MetricsConfig

hf = "/models/Kimi-VL-A3B-Thinking"
model = ModelConfig(
    name="kimi_k2_7/Kimi-VL-A3B",
    dp_replicate=1,  # One copy of the sharded group.
    dp_shard=4,  # Shard dense parameters across trainer ranks.
    tp=1,  # Keep each attention projection on one rank.
    pp=1,  # Each rank runs every decoder layer.
    cp=1,  # Each rank processes the full sequence.
    ep=4,  # Distribute routed experts over the same ranks.
    ep_backend="standard",  # 64 routed experts / 4 ranks = 16 per rank.
    dtype="bf16",  # FSDP casts parameters for mixed-precision computation.
    param_dtype="fp32",  # Keep persistent weights in FP32 for small updates.
    attn_backend="flex",
    attn_mask_type="block_causal",  # Isolate packed documents and conversations.
    ac_mode="selective",  # Recompute selected activations to save memory.
    compile=False,  # Avoid the initial graph compilation cost.
)
```

**Precision.** `dtype="bf16"` selects mixed-precision computation.
`param_dtype="fp32"` keeps the weights that receive optimizer updates in
FP32 so small changes survive rounding. AdamW's `optimizer_state_dtype="fp32"`
uses the parameter dtype for its first and second moments, so keep FP32
parameters for FP32 moments. Requesting BF16 moments selects fused AdamW
and requires FP32 master weights. On supported Hopper+ GPUs, `dtype="mxfp8"`
applies the MXFP8 linear transform with BF16 base computation.

### Parallelism and memory

| Field | Default | Meaning |
|---|---|---|
| `dp_shard` | `-1` | FSDP shard degree; `-1` derives it from the device mesh. |
| `dp_replicate` | `1` | HSDP/DDP replica degree. `dp_replicate × dp_shard` is the DP world size. |
| `tp` | `1` | Tensor Parallel degree. |
| `pp` | `1` | Pipeline stages split layers. Keep one for this Kimi profile and scheduled whole-model probes. |
| `cp` | `1` | Context Parallel degree for long sequences. |
| `ep` | `1` | Expert Parallel degree for MoE. |
| `ep_backend` | `"standard"` | Standard uses all-to-all. `deepep` and `hybridep` need compatible hardware, libraries and shapes. With EP=1 these fall back to standard. |
| `fsdp_reshard_after_forward` | `"default"` | FSDP reshard policy; `always` favors memory and `never` favors communication. |
| `fsdp_explicit_prefetch` | `False` | Leave off for Kimi. PP warns and skips it. The DeepSeek V3 path rejects it. |
| `pipeline_parallel_schedule` | `"1F1B"` | Determines forward/backward ordering on supported PP paths. No effect on a single stage. |
| `context_parallel_load_balancer` | `"ptrr"` | For CP, `ptrr` distributes FlexAttention work, `headtail` pairs early and late positions, `None` disables balancing. Keep the profile fixed for replay. |
| `enable_async_tensor_parallel` | `False` | Requests communication overlap on supported compiled TP paths. Requires a TP mesh and compilation to have an effect. Keep off for this example. |
| `ac_memory_budget` | `0.5` | Legacy setting. TorchTitan v0.5.0 uses named rematerialization regions. Compiling does not restore the old budget search. |
| `ac_offload_block_input` | `False` | Offload saved block inputs only on ordinary CUDA Grain Mini runs with `ac_mode="full"`, `compile=False` and `cpu_offload=False`. |
| `cpu_offload` | `False` | FSDP moves sharded parameters and gradients to the host. Budget CPU RAM and transfer time. Incompatible with partial AdamW moment offload. |
| `kernel_impls` | `[]` | Opt into registered custom kernels by operator name; unknown names fail loudly. |

**Read the [five dimensions](kimi-vl-5d.md).** The dense mesh has four
ranks. EP shares these ranks. Each rank owns 16 of the 64 routed experts
per MoE layer. Keep TP, PP and CP at one in this example.

```text
dp_world_size = dp_replicate × dp_shard
world_size = dp_world_size × cp × tp × pp
gradient_accumulation_steps = global_batch_size / (local_batch_size × dp_world_size)
input_positions_per_step = global_batch_size × seq_len
```

Gradient accumulation must be a positive integer. With one row per rank,
raising the global batch from four to eight doubles accumulation from one
to two microbatches. Padding and masked labels reduce the supervised count.

### MoE model options

| Field | Default | Meaning |
|---|---|---|
| `freeze_router` | `False` | Inkling-2 only. Fix router parameters independently of expert-bias updates. |
| `freeze_expert_bias` | `False` | On supported MoE models, keep the expert selection bias in routing and disable its updates. |
| `moe_load_balance_coeff` | `None` | Override the family-declared expert-bias step size. It cannot enable balancing on a family without that declaration. |
| `moe_aux_loss_coeff` | `None` | Override family-declared auxiliary-loss weight; scope comes from the model's balance spec. |
| `moe_top_k` | `None` | Override the number of experts selected per token. |

Balancing is an architectural property of the model family, not a switch that can
be enabled arbitrarily on every model. See the MoE section below.

### LoRA

On supported paths, start from base weights with `initial_load_model_only=True`.
Keep the base available when restoring an adapter checkpoint. Frozen base
weights are excluded from step checkpoints. Keep the adapter layout and
targets fixed. The Kimi tutorial trains full weights.

| Field | Default | How to choose |
|---|---|---|
| `lora_rank` | `None` | Positive rank enables adaptation. Use a multiple of eight for GroupedLinear. |
| `lora_alpha` | `16.0` | The update scales by alpha divided by rank. Adjust both to preserve scale. |
| `lora_target_modules` | `None` | All supported projections by default. Supply qualified name suffixes, without glob syntax. An empty list matches none. |
| `lora_trainable_modules` | `[]` | Config paths whose full parameters remain trainable and need checkpoint space. |
| `lora_expert_adapter_layout` | `"per_expert"` | Independent pairs per expert. `shared_outer` replicates the model-side factors (W13 A and W2 B) across EP. |

## TrainConfig

### Required fields

| Field | Default | How to choose |
|---|---|---|
| `local_batch_size` | required | Rows per DP rank per microbatch. Lower for activation memory, then recalculate accumulation. |
| `global_batch_size` | required | Rows per update for in-memory training. `-1` derives the initial batch from DP and local rows. Grain preserves the resolved token budget on resume. |
| `seq_len` | required | Row width. Increasing it also increases the Grain budget and changes packing. |
| `optimizer_name` | required | Use `AdamW` here. `Adam` is rejected because the engine has no separate Adam implementation. `MuonAdamW` and `DistMuon` require specific profiles. |
| `lr` | required | Base peak rate before group multipliers and scheduling. |
| `beta1` | required | Adam first-moment decay. Higher values smooth more past gradients. |
| `beta2` | required | Second-moment decay. Larger values adapt more slowly to gradient scale changes. |
| `eps` | required | Positive denominator stabilizer for small second moments. |
| `weight_decay` | required | AdamW decoupled decay. Set Muon decay separately. |

Also supply `optimizer_state_dtype`, `min_lr_ratio`, `lr_decay_type` and `max_grad_norm` as described in the optimizer table below.
Specify `warmup_steps` or `warmup_ratio`. If both are explicit the ratio
wins with a warning. Shorten warmup when reducing the run length.
This excerpt from [train_sft.py](../assets/kimi_vl/train_sft.py) uses
one message stream with `proportion=1.0`. See [the training guide](training.md)
for the stream definition and launch command.

```python
logging = LoggingConfig(
    # Log scalars frequently and keep the three most recent checkpoints.
    metrics=MetricsConfig(interval=10),
    checkpoint=CheckpointSchedule(
        interval=500,
        keep_latest_k=3,
        save_last=True,
    ),
)
train = TrainConfig(
    tokenizer_path=hf,
    data_backend="in_memory",  # Materialize packed rows in host RAM on each rank.
    num_workers=0,  # Packing runs in this process.
    shuffle_seed=42,  # Fix the draw order for reproducible replay.
    # One local row per rank gives four rows per optimizer update.
    local_batch_size=1,  # Rows per data rank per microbatch.
    global_batch_size=4,
    seq_len=8_192,  # Maximum input positions per row, including padding.
    steps=1_000,
    optimizer_name="AdamW",
    optimizer_state_dtype="fp32",  # Keep AdamW first and second moments in FP32.
    lr=1e-5,  # Peak rate before per-group scaling.
    beta1=0.9,
    beta2=0.95,
    eps=1e-8,
    weight_decay=0.1,  # Decoupled AdamW weight decay.
    # AdamW matches parameter names in order. Unmatched weights keep the base LR.
    layer_lr_overrides={
        r"^layers\.[0-3]\.": 0.5,  # Blocks 0 to 3 peak at 5e-6.
        r"^tok_embeddings\.": 0.1,  # Token embeddings peak at 1e-6.
    },
    warmup_steps=100,  # Ramp up the learning rate for this many updates.
    lr_decay_type="cosine",
    min_lr_ratio=0.1,  # Set the decay floor relative to each group's peak.
    max_grad_norm=1.0,  # Clip the global gradient norm before the update.
    seed=42,
    dump_folder="/outputs/kimi-sft",
    last_save_model_only=False,  # Keep optimizer and loader state for recovery.
    logging=logging,
)
```

### TorchTitan runtime and overrides

For prerequisites and a runnable example, see the [Ascend NPU platform deployment guide](ascend.md).

`use_torchtitan_npu` defaults to `False`. Enable it to load a compatible
TorchTitan-NPU plugin before training. Independently, `torchtitan_overrides`
accepts a list of trusted `module.function` paths to registered TorchTitan
override factories. The default is an empty list.

For the separate Kimi debug recipe on Ascend NPU, pass these arguments to `TrainConfig`:

```python
use_torchtitan_npu=True,
torchtitan_overrides=["torchtitan_npu.override.common.rope.workaround"],
```

TorchTitan imports the listed modules and applies each factory to matching
components. Enabling the plugin alone does not select a RoPE override.

### Optimizer and LR scheduling

| Field | Default | Meaning |
|---|---|---|
| `steps` | `100` | Set explicitly for `proportion` and for `in_memory` with `choose`. |
| `optimizer_implementation` | `"fused"` | Use `fused` on GPU. Other accepted names are `foreach`, `for-loop` and `fused_opt_states_bf16`. Select moment precision with `optimizer_state_dtype`. |
| `optimizer_state_dtype` | required | `fp32` normally; `bf16` moments require `param_dtype="fp32"`. |
| `adamw_moment_cpu_offload_fraction` | `0.0` | Fused Grain AdamW on CUDA/ROCm. Move a fraction (0–1) of local moment bytes to pinned host memory, rounded up by parameter. The GPU accesses these over the host link. Start with the smallest fraction that fits. Disable FSDP CPU offload. |
| `warmup_steps` | `200` | Explicit warmup steps, or use `warmup_ratio` instead. |
| `warmup_ratio` | `None` | Warmup fraction in `(0, 1]`; overrides step-derived warmup when set. |
| `min_lr_ratio` | required | Final LR as a fraction of the base LR. |
| `lr_decay_type` | required | `cosine`, `linear`, `sqrt`, or `constant`. |
| `decay_ratio` | `None` | Warmup-Stable-Decay fraction; e.g. `0.2` decays only in the final 20% of steps. |
| `max_grad_norm` | required | Use a positive global norm limit. Zero clips nonzero gradients to zero on the pinned engine. |
| `chunked_loss` | `False` | Enable native [Grain chunked CE](training.md#grain-chunked-ce) for dense Qwen3 Flex with world DP. |
| `loss_num_chunks` | `1` | When enabled, this count must divide `local_batch_size * seq_len`. Keep it fixed on resume. |
| `neftune_noise_alpha` | `None` | Add NEFTune embedding noise with strength α; typical SFT values are 5–15. |

NEFTune uses `Embedding(input) + Uniform(-1, 1) × α / √(L × d)`, where `L` is
sequence length and `d` is hidden size.

### MuonAdamW

MuonAdamW sends eligible 2D linear weights to Muon and the remaining parameters
to AdamW. The table lists the public controls:

| Field | Default | Meaning |
|---|---|---|
| `muon_lr` | `0.02` | Muon learning rate, normally larger than the AdamW LR. |
| `muon_momentum` | `0.95` | Momentum EMA factor. |
| `muon_nesterov` | `True` | Apply Nesterov momentum before Newton–Schulz orthogonalization. |
| `muon_ns_steps` | `5` | Newton–Schulz iterations, from 1 to 20. |
| `muon_weight_decay` | `0.0` | Muon decoupled weight decay. |
| `muon_min_ndim_size` | `4096` | Minimum numel for a 2D weight to enter Muon. |
| `muon_include_router` | `False` | Keep router/gate weights in AdamW; enabling it is model-specific. |
| `muon_ns_dtype` | `"bf16"` | Newton–Schulz compute precision; `fp32` is also available. |
| `muon_scale_factor` | `1.0` | Update scaling: `1.0` for KellerJordan or `0.2` for Moonlight/Kimi K2. |
| `muon_gather_mode` | `False` | Gather 2D shards for exact full-matrix Newton–Schulz instead of per-shard NS. On Grain FULL resume, `False` requires unchanged logical DP; `True` allows resizing if all other checks pass. |
| `dist_muon_compile_ns` | `None` | Explicit `False` selects eager Mini Grain DistMuon, `True` compiles Newton–Schulz. Omit outside this profile. |
| `dist_muon_ns_backend` | `None` | The Mini candidate defaults to TitanInfra quintic NS (`titaninfra`). The `torchtitan` reference requires eager BF16. Keep backend fixed across restarts. |
| `muon_ns_inductor_deterministic` | `None` | Pin Inductor determinism to true or false for MuonAdamW or compiled Mini DistMuon. Omit for native reference and eager Mini. Match replay. |
| `muon_qk_clip_tau` | `None` | Enable QK-Clip at threshold τ, normally 30–100. |

Two useful recipes are independent Muon LR (`muon_lr=0.02`,
`muon_scale_factor=1.0`) and shared LR (`muon_lr == lr`,
`muon_scale_factor=0.2`). Keep `optimizer_state_dtype="fp32"` and
`param_dtype="fp32"` unless you have specifically validated another precision
recipe.

For `MuonAdamW` and Mini Grain `DistMuon`, explicitly supply all ten
fields from `muon_lr` through `muon_gather_mode` above, even when using the
displayed defaults. Mini text SFT DistMuon requires complete logical matrices,
`muon_gather_mode=True`, scale 0.2, threshold 4096, momentum below one,
AdamW routers and `freeze_params=["vision_encoder"]`. Omit QK clipping and
`vision_training`. Changing the redistribution layout changes the checkpoint
contract. Do not apply this profile to the Kimi example.

### Parameter groups

**Kimi-VL with AdamW and `in_memory`.** Match registered parameter names
in declaration order. The first match claims a parameter. The leading
`^` anchors each pattern at the start of the name, so the text-layer
rule skips `vision_encoder.layers.*`.

| Parameter | Multiplier | Peak LR | Cosine floor at `min_lr_ratio=0.1` |
|---|---:|---:|---:|
| Text layers 0–3 | 0.5 | `5e-6` | `5e-7` |
| Token embeddings | 0.1 | `1e-6` | `1e-7` |
| Other trainable parameters | 1 | `1e-5` | `1e-6` |

Changing `lr` scales all three groups. To change only one group, edit
its multiplier. After gradient accumulation, `max_grad_norm=1.0` limits
the global norm before AdamW applies the group rates. Each group must
claim at least one trainable parameter in every model part. Keep `pp=1`
and verify names again when switching models.

For this model, ordinary training applies `layer_lr_overrides` before
`freeze_params`, followed by a catch-all group. A freeze pattern creates
a zero-LR group that still participates in gradient computation. Keep
patterns disjoint and keep the same groups on resume. RL freezes matching
parameters before constructing the optimizer, so exclude them from LR rules.
[Inkling 2 Mini](training.md#inkling-2-mini) has separate grouping rules.

**Standard Grain.** This path rejects `layer_lr_overrides`. Its supported freeze setting is `freeze_params=["vision_encoder"]`. It requires AdamW, `pp=tp=cp=ep=1`, text streams only (no media or validation streams), and a model that declares only `vision_encoder` as a multimodal encoder. The entire module is frozen before optimizer construction and excluded from optimizer groups. FULL checkpoints retain its weights; resume with the same freeze layout. [Model and layout restrictions](training.md#grain-dcp) still apply.

| Field | Default | How to choose |
|---|---|---|
| `layer_lr_overrides` | `None` | Ordered regular expressions with finite, nonnegative LR multipliers. Use the first matching group. |
| `freeze_params` | `None` | Freeze rules depend on the training path above. Recheck group membership after a rename. |
| `vision_training` | `None` | Use a model with declared vision groups. Grain requires AdamW and disallows concurrent `freeze_params`. |

In `VisionTrainingConfig`, set at least one of `backbone` (vision tower
excluding the connector) and `connector` (merger or projector). Both default
to `None` and inherit the stage. In each `VisionGroupTrainingConfig` supply
`freeze`, `lr_multiplier` or both. Each defaults to `None`. Set `freeze=True`
to remove the group from updates. For a trainable group, a positive finite
multiplier scales its scheduled base rate. A frozen group has no rate.

### MoE bias scheduling

| Field | Default | Meaning |
|---|---|---|
| `moe_bias_schedule` | `None` | `MoEBiasSchedule(calibration_steps=..., calibration_multiplier=..., freeze_after=...)`. |

The [Mini recipe](training.md#inkling-2-mini) uses the family default `bias_gamma=0.001` without a schedule or auxiliary balancing loss. For Mini, keep `moe_load_balance_coeff=None` to inherit the default or supply a positive override. Zero is rejected; use `freeze_expert_bias=True` to stop updates.

`MoEBiasSchedule` inherits the family's base bias step size unless `ModelConfig.moe_load_balance_coeff` overrides it. Before forward/backward, the engine uses the 1-based step `num_completed_steps + 1`. Resuming after step 20 therefore uses step 21.

- `calibration_steps=N` (default `0`) adds N steps with parameter learning rate zero. On steps 1 through N, `calibration_multiplier` (default `50.0`) scales the base bias step size. The base rate applies afterward.
- `freeze_after=K` (default `None`) sets the bias step size to zero from step K+1, even during calibration.
- `freeze_expert_bias=True` takes precedence over the bias schedule. Configured learning-rate calibration still runs.

### Validation, data loading, and checkpoint

| Field | Default | Meaning |
|---|---|---|
| `data_backend` | `"grain"` | Choose `in_memory` for Kimi. Changing readers changes scheduling and recovery. |
| `grain_budget_policy` | `"exact"` | `exact` targets each step. `cumulative` chooses the nearest whole-row prefix across steps for full-sample messages, with zero calibration steps and `strict` or `infinite`. |
| `grain_end_policy` | `"strict"` | Require alignment, discard a short tail (`drop_last`), continue across passes (`infinite`) or cycle individual text streams (`cycle` requires explicit steps, exact hard truncation and no media or quotas). |
| `grain_trim_alignment` | `None` | Mini SFT only. Drop shared right padding after rounding the longest DP row up to a multiple of this value. Use multiples of 128 dividing `seq_len` and divisible by `loss_num_chunks`. Requires local batch one, AdamW, chunked CE and block-causal Flex. Shapes may affect rounding. |
| `grain_max_bytes` | `None` | Raw input cap per window. `None` or zero selects 1 GiB text or 32 GiB multimodal. More concurrent windows can increase RAM even with a fixed cap. |
| `grain_max_pixels` | `None` | Decoded pixels per window. `None` or zero selects 64 Mi pixels for text and 1 Gi pixels with media. |
| `grain_device_memory_budget` | `268435456` | 256 MiB per rank for device input tensors including visual patches. Account for model and activation memory separately. |
| `val_streams` | `None` | Validation streams using the same `StreamConfig` type. |
| `eval_freq` | `500` | Validation interval in optimizer steps. |
| `eval_steps` | `-1` | Must be positive when `val_streams` is used. |
| `tokenizer_path` | `None` | Tokenizer path, usually the model asset directory. |
| `num_workers` | `1` | Grain workers per rank. Use `0` for `in_memory`, which packs in the current process. |
| `prefetch_factor` | `None` | Compatibility fallback when `prefetch_depth` is omitted. Increase after checking worker RAM and data wait. |
| `image_decode_workers` | `None` | Legacy image decoder pool, auto up to eight threads. Grain uses its own worker pool. Pure text ignores it. |
| `image_decode_prefetch` | `None` | Legacy decoder future queue, defaults to twice its worker count. For Grain tune `prefetch_depth`. |
| `prefetch_depth` | `2` | Grain worker prefetch depth (1–64); falls back to `prefetch_factor` when unset, otherwise `2`. |
| `multimodal_worker_cpu_ratio` | `1.0` | Ratio of bound cores for multimodal image-decode tasks versus tokenization tasks. Scheduling is by CPU task kind, not by stream: tokenization work enters the tokenization pool and image/video decoding enters the multimodal pool; mixed ranks split their domain by this ratio and merge per-sample results in order. Unsplit multimodal paths (structured interleaved, `kimi_vl` `_kimi_chat`) keep the legacy whole-job multimodal pool behavior. |
| `worker_cpu_cores` | `None` | Explicit per-rank (per-GPU) worker core count override; `None` derives it from usable CPUs ÷ local DP ranks/GPUs. |
| `shuffle` | `False` | Shuffle records within each stream before packing. |
| `shuffle_seed` | `9176` | Controls stream draws even when `shuffle=False`. Separate from model `seed`. |
| `persistent_workers` | `False` | Compatibility field. The in-memory loader runs without a worker pool. |
| `pin_memory` | `True` | Compatibility field. The in-memory loader does not read this setting. |
| `skip_corrupted_samples` | `True` | The in-memory loader skips rejected records and propagates unexpected errors regardless of this flag. |
| `max_consecutive_errors` | `10` | The in-memory loader does not enforce this limit. A stream with no usable rows fails. |
| `logging.save_weights` | `True` | Set to `False` for logs-only runs. This skips all checkpoint writes, including the last one. Leave `last_save_model_only` and `last_save_in_hf` off. |
| `logging.checkpoint` | `None` | Optional `CheckpointSchedule` with `enabled`, `interval`, `save_first`, `save_last` and `keep_latest_k`. Set each control once. Conflicting legacy values are rejected. |
| `ckpt_subdir` | `"checkpoints"` | Checkpoint directory under the run output. Use a fresh destination when starting a new stage. |
| `grain_checkpoint_hash_workers` | `4` | Use 1–8 workers for Grain checkpoint hashing. Reduce on shared storage when other readers stall. |
| `initial_load_path` | `None` | Initial HF directory or DCP root/step. Overrides the trainer HF argument for initialization. |
| `initial_load_in_hf` | `False` | Set true for an explicit HF path. Leave false for DCP. |
| `initial_load_model_only` | `None` | Weights only for HF by default, full state for DCP. Use true for a fresh optimizer on supported migrations and LoRA base loading. |
| `ckpt_interval` | `500` | Checkpoint interval in optimizer updates. For [RL](rl.md#checkpoint-and-verification-costs), empty draws do not advance it. |
| `keep_latest_k` | `3` | Keep the latest k checkpoints; `0` keeps all, `1` is not supported. |
| `resume_from` | `None` | Optional checkpoint path for migration instead of the normal latest checkpoint. |
| `exclude_from_loading` | `[]` | State categories to skip: `optimizer`, `lr_scheduler`, `dataloader`, `train_state`. |
| `async_checkpoint` | `"disabled"` | `disabled`, `async`, or `async_with_pinned_mem`. |
| `last_save_model_only` | `False` | Save only model weights at the end. |
| `last_save_in_hf` | `False` | Also export final HF safetensors; requires `last_save_model_only=True`. |
| `export_dtype` | `"float32"` | HF export precision: `float16`, `bfloat16`, or `float32`. |
| `enable_first_step_checkpoint` | `False` | Save once at step 1 to validate checkpoint storage early. |

### Logging

See [training settings](training-settings.md) for `logging` and `diagnostics` defaults, archive paths, probes and recovery decisions.

**Set independent intervals.** To add diagnostics to the SFT example,
replace its `logging = LoggingConfig(...)` block before building `TrainConfig`.
Keep the imports above and add the following ones.

```python
from titaninfra.monitoring.config import MoEHealthConfig, PeriodicDiagnosticsConfig

logging = LoggingConfig(
    metrics=MetricsConfig(interval=10),  # Report training scalars every 10 updates.
    diagnostics=PeriodicDiagnosticsConfig(
        interval=50,  # Default interval for enabled probes.
        moe_health=MoEHealthConfig(
            enabled=True,
            ep_reduce_interval=200,  # Reduce expert counts less often than local sampling.
        ),
    ),
    checkpoint=CheckpointSchedule(
        interval=500,  # Checkpoint writes follow their own schedule.
        keep_latest_k=3,
        save_last=True,
    ),
)
```

At update 50 this requests local routing statistics. Update 200 also
requests an EP reduction. The first periodic checkpoint is at update 500.
Increase the reduction interval to reduce communication, or set it to
zero for local data only. Scheduled MoE, singular-value and weight-norm
probes require `pp=1`. Specify each schedule once, avoiding duplicate
legacy overrides.

| Field | Default | Meaning |
|---|---|---|
| `deterministic_training` | `False` | Requires `seed`. Check the same device mesh, data order and kernel choices when comparing replays. |
| `seed` | `None` | Optional global training RNG seed. |
| `log_interval` | `10` | Metric/log interval in steps. |
| `dump_folder` | `./outputs` | Output root. |
| `task_name` | `None` | Optional suffix for output and checkpoint directories. |
| `comm_init_timeout_seconds` | `3600` | Process-group initialization timeout. |
| `comm_train_timeout_seconds` | `3600` | Collective-communication timeout during training. |
| `fsdp_gas_no_sync` | `False` | Legacy setting, retained for loading old recipes. With DP replication, TorchTitan 0.5 automatically runs cross-replica all-reduce on the last accumulation group. This flag changes neither that timing nor the intra-shard reduce-scatter. |
| `enable_wandb` | `False` | Enable Weights & Biases logging. |
| `wandb_project`, `wandb_entity`, `wandb_run_name`, `wandb_run_id` | `None` | WandB project, team, display name, and resume ID. |
| `wandb_tags`, `wandb_notes` | `None` | Optional comma-separated tags and notes. |
| `wandb_mode` | `"offline"` | `offline`, `dryrun`, or `online`. |

## DiagnosticsConfig

Use `TrainConfig.diagnostics` for pretraining, SFT and CPT, and `RLConfig.diagnostics` for RL. Pass the corresponding object below as `diagnostics=`. The block-metrics snippet below applies only to Grain training.

```python
from titaninfra import BlockMetricsConfig, DiagnosticsConfig

train_diagnostics = DiagnosticsConfig(
    resources={"enabled": True},
    block_metrics=BlockMetricsConfig(enabled=True, loss=True, token_counts=True),
)
rl_diagnostics = DiagnosticsConfig(block_metrics=True, rollout_parquet=True)
```

- **Resources:** `resources.enabled` defaults to `False`. Enable it for resource journals and sampling (every five seconds by default), including before selecting `training_memory` or `vllm_scrape`. Training memory reports host observations. Set scalar cadence through `logging.metrics.interval` or the legacy `log_interval`.
- **Grain:** enable loss or token counts (or both). See [block metrics](training.md#grain-block-metrics).
- **RL:** use a boolean `block_metrics`. Configure heavy diagnostics such as `record_rollouts`, `rollout_parquet`, `logprob_ulp` and `record_gae_evidence` on `RLConfig.diagnostics`; see [RL diagnostics](rl.md#diagnostics-boundaries). RL rejects nondefault values for the training-only fields below.

MoE health observes expert load. `TrainConfig.moe_bias_schedule` optionally changes the bias update rate. Without `logging.metrics` or `logging.diagnostics`, use a multiple of `log_interval` for a positive EP reduction interval.

| Field | Default | Meaning |
|---|---|---|
| `enable_moe_health_monitor` | `False` | Collect per-expert utilization, CV, imbalance, and dead-expert metrics. |
| `moe_health_ep_reduce_interval` | `0` | EP-global reduction interval; `0` keeps local metrics only. |
| `enable_sv_entropy_monitor` | `False` | Sample Muon weights and report singular-value entropy. |
| `sv_entropy_interval` | `100` | Sampling interval. In legacy mode, use a multiple of `log_interval`. |
| `sv_entropy_max_layers` | `4` | Maximum sampled layers per collection. |
| `enable_profiling` | `False` | Enable torch.profiler traces. |
| `profile_freq` | `100` | Trace cycle frequency. |
| `profile_active` | `2` | Active steps per cycle. |
| `profile_warmup` | `3` | Warmup steps before active profiling. |
| `profile_skip_first` | `5` | Steps skipped before the first cycle. |
| `profile_export_dir` | `"profile_traces"` | Fallback trace output directory; managed runs place traces under the run's `profiles/traces` directory. |
| `profile_memory` | `False` | Enable memory snapshots for OOM diagnosis. |
| `profile_with_stack` | `False` | Record Python stacks; significant overhead. |
| `profile_with_flops` | `True` | Collect FLOPs estimates for MFU analysis. |

Legacy top-level training diagnostic options and `logging.resources` are accepted. Specify each option once.

## StreamConfig

### Source and tokenization

| Field | Default | Meaning |
|---|---|---|
| `local` | required | Local source or bundle; dedicated writable cache directory with `remote`. |
| `remote` | `None` | Remote Parquet or Lance source. |
| `split` | `None` | Dataset split name. |
| `cache_limit` | `None` | Per-stream remote file cache limit (1 GiB when omitted), excluding metadata in the output directory. |
| `tokenizer_name` | `None` | For Kimi-VL use `kimi_vl`. Load assets from `TrainConfig.tokenizer_path`. |
| `data_type` | `"text"` | `text` or `messages`. |
| `text_key` | `"text"` | Source text field for `text`. |
| `messages_key` | `"messages"` | Source conversation field for `messages`. |
| `family` | `None` | Use `kimi_vl` for Kimi messages. Grain resolves its encoder from the model. |
| `image_budget` | `None` | Only Inkling messages with `resolution_policy`, `FULL_SAMPLE`, no segment truncation and no template alignment check. |
| `resolution_policy` | `None` | Optional multimodal image-resolution budget. Multimodal sources must use Parquet or Lance binary media columns (`images` or `media.media_bytes`); JSONL is text-only. |
| `add_bos_eos` | `True` | Text-only BOS/EOS insertion; do not explicitly set it to `True` for messages. |
| `validate_template_alignment` | `False` | Compare early samples with HF tokenization as a diagnostic. |

Text and message streams share conversion, scheduling, packing, and resume.
Message tokenization uses native family encoders, not a Jinja training fallback.
Document boundaries come from `positions == 0`, not from BOS/EOS markers.

### Packing, mixing, and history

| Field | Default | Meaning |
|---|---|---|
| `pack_strategy` | `HARD_TRUNCATE` | Text defaults to `HARD_TRUNCATE`. Messages default to `FULL_SAMPLE` and reject hard truncation. Other enum values are `SENTENCE_BOUNDARY` and `NO_PACK`. Check reader support. |
| `sentence_end_tokens` | `[]` | Custom sentence terminators for `SENTENCE_BOUNDARY`. |
| `proportion` | `None` | Packed-row weight; set `steps` explicitly. |
| `repeat` | `None` | Pass multiplier for finite selection. |
| `choose` | `None` | Record quota for finite selection. |
| `stream_id` | `None` | Unique within each group; match the bundle ID when provided. |
| `message_mask` | `None` | Selects manual supervision on messages. Omit `thinking_scale` and explicit `sft_mask_mode="auto"`. |
| `sft_mask_mode` | `"auto"` | Binary assistant targets with explicit zero respected. `manual` preserves message weights. Use binary masks with `in_memory`. |
| `thinking_scale` | `None` | Stream-level thinking loss scale; overrides per-sample thinking override. |
| `thinking_mode` | `None` | Stream-level `on`/`off` override for the reasoning branch. |
| `max_turns` | `None` | Keep only the last N turns, preserving system and whole-message boundaries. |
| `truncate_at_last_segment` | `False` | Allow segment-aligned truncation with a warning instead of fail-loud overflow. |
| `history_policy` | `None` | Per-type `keep`/`drop`/`summarize`, `keep_last_n`, or `insert_summary`. |

All streams in one run must use the same mixing mode. `insert_summary=True`
replaces history with supplied `HistorySummaryBlock` content and is mutually
exclusive with `keep_last_n`; it does not consume `per_type`. Other history
policies require `keep_last_n` and `per_type` together. Current-turn blocks are
never modified. See [RecordV1 import and export](api.md#grain-cli-and-recordv1-api).

### Nested stream controls

- `MessageMaskConfig.history_scope` defaults to `all_assistant`. Narrow it to `last_user_turn` or `last_assistant`. `type_overrides` defaults to `{}` and sets nonnegative block multipliers. External images, tool results and summaries require zero. `supervise_only` defaults to `None`. A nonempty allowlist selects from `action`, `text`, `thinking` and `tool_use`. The allowlist and action overrides require Inkling or Qwen3 messages. Keep the Kimi training mask binary.
- `HistoryPolicy.per_type` defaults to `{}`. Each `HistoryAction` needs an `action`. For `summarize`, supply `summary_template` (default `None`) containing `{content}`. `insert_summary` defaults to `False` and `keep_last_n` to `None`.
- `ResolutionPolicy.min_pixels` and `max_pixels` default to 65,536 and 16,777,216. Keep the lower bound positive and no greater than the upper one. Resizing depends on the encoder. Mini uses a padded 40-pixel grid.
- Supply all four `ImageBudgetConfig` limits. Keep `40 ≤ min_side ≤ max_side ≤ 4096` pixels for Mini. Both `max_tokens_per_image` and `max_tokens_total` must admit the minimum grid. The group must also fit the available prompt space. Omit both image settings in the Kimi text tutorial.
