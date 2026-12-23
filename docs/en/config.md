# Configuration Reference

[简体中文](../zh-CN/config.md) · [README](../../README.md) · [API reference](api.md)

We use three Pydantic configuration classes to describe a run. Algorithm-defining
fields are explicit so a recipe can be reproduced without hidden defaults.

| Class | Responsibility |
|---|---|
| `ModelConfig` | Model family/flavor, precision, attention, activation recomputation, and parallel strategy. |
| `TrainConfig` | Optimizer, LR schedule, batch/step semantics, checkpoint, validation, monitoring, and profiling. |
| `StreamConfig` | Grain source, tokenizer, packing, history and mixing quotas. |

Supporting classes are `MoEBiasSchedule`, `TrainResult`, and
the message schemas documented in [Data formats](data.md). Resume uses the new
configuration; checkpoints provide weights and state rather than silently
overriding the recipe.

**Elastic Grain.** `TrainConfig.data_backend` accepts only `"grain"` (default). `grain_budget_policy` selects `"exact"` (default, fixed real inputs per update) or [`"cumulative"` for message SFT with fixed steps or finite quotas](data.md#choose-a-budget-for-your-data). On data exhaustion, `grain_end_policy` is `"strict"` (default), `"drop_last"`, `"infinite"` or [`"cycle"` for exact `hard_truncate` text](data.md#cycle-text-streams). Use distinct `stream_id`s within each group. Use one mixing mode across training streams: finite `choose` or `repeat` derives steps (omit `steps` for `cumulative`; under `exact` an explicit value must match); With `proportion` or no quota, set positive `steps` explicitly for `infinite` or `cycle`. A step-bound shortfall fails. See [budgets](data.md#elastic-grain-input-budgets) and [validation and resume](training.md#grain-dcp). Grain accepts `AdamW` or `MuonAdamW` and rejects `layer_lr_overrides`. See [the only supported freeze setting](#parameter-groups). Set the required Muon fields explicitly. See [experimental CP message SFT](training.md#grain-cp-sft) for additional batch, quota, optimizer and parallelism constraints.

Save `TrainConfig` and each `StreamConfig` with `model_dump()` or `model_dump_json()` and reload with `model_validate()` or `model_validate_json()`. Omitted scheduling options stay implicit. For older dumps containing expanded defaults, re-export from the original recipe: an explicit `steps=100` still requests 100 steps.

## ModelConfig

### Core fields

| Field | Default | Meaning |
|---|---|---|
| `name` | required | `family/flavor`, such as `qwen3/8B` or `deepseek_v3/debugmodel`. |
| `dtype` | required | Forward/backward compute precision; use `bf16` for the standard recipe. |
| `param_dtype` | required | Parameter/master-weight storage; use `fp32` for normal mixed precision. |
| `attn_backend` | required | `flex`; it is the only supported attention backend. |
| `attn_mask_type` | required | `causal` for ordinary attention or `block_causal` for packed documents. |
| `ac_mode` | required | `none`, `selective`, `full`, or `memory_budget`. |
| `compile` | required | Enables `torch.compile` when `True`. |

`dtype`, `param_dtype`, and `TrainConfig.optimizer_state_dtype` are independent:
compute, master weights, and optimizer moments should not be driven implicitly by
one flag. The usual starting point is bf16 compute + fp32 master + fp32 moments.
Pure-bf16 master weights can round away small optimizer updates.
`dtype="mxfp8"` enables the MXFP8 linear transform on supported Hopper+ GPUs;
its compute base remains bf16 and it does not change master-weight semantics.

### Parallelism and memory

| Field | Default | Meaning |
|---|---|---|
| `dp_shard` | `-1` | FSDP shard degree; `-1` derives it from the device mesh. |
| `dp_replicate` | `1` | HSDP/DDP replica degree. `dp_replicate × dp_shard` is the DP world size. |
| `tp` | `1` | Tensor Parallel degree. |
| `pp` | `1` | Pipeline Parallel degree exists in the config but PP is outside the current supported scope. |
| `cp` | `1` | Context Parallel degree for long sequences. |
| `ep` | `1` | Expert Parallel degree for MoE. |
| `ep_backend` | `"standard"` | Expert communication backend; `deepep`/`hybridep` need supported hardware and libraries. |
| `fsdp_reshard_after_forward` | `"default"` | FSDP reshard policy; `always` favors memory and `never` favors communication. |
| `fsdp_explicit_prefetch` | `False` | Opt-in explicit FSDP forward/backward prefetch where supported. |
| `pipeline_parallel_schedule` | `"1F1B"` | PP schedule field; not a claim of current PP support. |
| `context_parallel_load_balancer` | `"ptrr"` | CP load-balancing strategy for FlexAttention. |
| `enable_async_tensor_parallel` | `False` | Async TP; requires `compile=True`. |
| `ac_memory_budget` | `0.5` | Memory/speed balance for `ac_mode="memory_budget"` and `compile=True`. |
| `cpu_offload` | `False` | Offload optimizer states to CPU. |
| `kernel_impls` | `[]` | Opt into registered custom kernels by operator name; unknown names fail loudly. |

Batch semantics are:

```text
dp_world_size = dp_replicate × dp_shard
gradient_accumulation_steps = global_batch_size / (local_batch_size × dp_world_size)
tokens_per_step = global_batch_size × seq_len
```

### MoE model options

| Field | Default | Meaning |
|---|---|---|
| `freeze_expert_bias` | `False` | On supported MoE models, keep the expert selection bias in routing and disable its updates. |
| `moe_load_balance_coeff` | `None` | Override the family-declared expert-bias step size. It cannot enable balancing on a family without that declaration. |
| `moe_aux_loss_coeff` | `None` | Override family-declared auxiliary-loss weight; scope comes from the model's balance spec. |
| `moe_top_k` | `None` | Override the number of experts selected per token. |

Balancing is an architectural property of the model family, not a switch that can
be enabled arbitrarily on every model. See the MoE section below.

## TrainConfig

### Required fields

```text
local_batch_size, global_batch_size, seq_len,
optimizer_name, lr, beta1, beta2, eps, weight_decay,
optimizer_state_dtype, min_lr_ratio, lr_decay_type, max_grad_norm
```

Also choose exactly one of `warmup_steps` or `warmup_ratio`. `steps` is required
for `proportion`; with `repeat` or `choose`, omit it so Grain can plan steps from packed rows.

### TorchTitan runtime and overrides

For prerequisites and a runnable example, see the [Ascend NPU platform deployment guide](ascend.md).

`use_torchtitan_npu` defaults to `False`. Enable it to load a compatible
TorchTitan-NPU plugin before training. Independently, `torchtitan_overrides`
accepts a list of trusted `module.function` paths to registered TorchTitan
override factories. The default is an empty list.

For a Kimi recipe on the Ascend NPU platform, pass these arguments to `TrainConfig`:

```python
use_torchtitan_npu=True,
torchtitan_overrides=["torchtitan_npu.override.common.rope.workaround"],
```

TorchTitan imports the listed modules and applies each factory to matching
components. Enabling the plugin alone does not select a RoPE override.

### Optimizer and LR scheduling

| Field | Default | Meaning |
|---|---|---|
| `steps` | `100` | Total optimizer steps; required explicitly for `proportion`. |
| `optimizer_implementation` | `"fused"` | `fused`, `foreach`, or `for-loop`; fused is the normal GPU choice. |
| `optimizer_state_dtype` | required | `fp32` normally; `bf16` moments require `param_dtype="fp32"`. |
| `warmup_steps` | `200` | Explicit warmup steps, or use `warmup_ratio` instead. |
| `warmup_ratio` | `None` | Warmup fraction in `(0, 1]`; overrides step-derived warmup when set. |
| `min_lr_ratio` | required | Final LR as a fraction of the base LR. |
| `lr_decay_type` | required | `cosine`, `linear`, `sqrt`, or `constant`. |
| `decay_ratio` | `None` | Warmup-Stable-Decay fraction; e.g. `0.2` decays only in the final 20% of steps. |
| `max_grad_norm` | required | Gradient clipping threshold; `0` disables clipping. |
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
| `muon_qk_clip_tau` | `None` | Enable QK-Clip at threshold τ, normally 30–100. |

Two useful recipes are independent Muon LR (`muon_lr=0.02`,
`muon_scale_factor=1.0`) and shared LR (`muon_lr == lr`,
`muon_scale_factor=0.2`). Keep `optimizer_state_dtype="fp32"` and
`param_dtype="fp32"` unless you have specifically validated another precision
recipe.

### Parameter groups

**Grain.** The only supported setting is `freeze_params=["vision_encoder"]`. It requires AdamW, `pp=tp=cp=ep=1`, text streams only (no media or validation streams), and a model that declares only `vision_encoder` as a multimodal encoder. The entire module is frozen before optimizer construction and excluded from optimizer groups. FULL checkpoints retain its weights; resume with the same freeze layout. [Model and layout restrictions](training.md#grain-dcp) still apply.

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
| `val_streams` | `None` | Validation streams using the same `StreamConfig` type. |
| `eval_freq` | `500` | Validation interval in optimizer steps. |
| `eval_steps` | `-1` | Must be positive when `val_streams` is used. |
| `tokenizer_path` | `None` | Tokenizer path, usually the model asset directory. |
| `num_workers` | `1` | DataLoader workers; multi-stream runs should not increase this casually. |
| `prefetch_depth` | `2` | Grain worker prefetch depth (1–64); falls back to `prefetch_factor` when unset, otherwise `2`. |
| `multimodal_worker_cpu_ratio` | `1.0` | Ratio of bound cores for multimodal image-decode tasks versus tokenization tasks. Scheduling is by CPU task kind, not by stream: tokenization work enters the tokenization pool and image/video decoding enters the multimodal pool; mixed ranks split their domain by this ratio and merge per-sample results in order. Unsplit multimodal paths (structured interleaved, `kimi_vl` `_kimi_chat`) keep the legacy whole-job multimodal pool behavior. |
| `worker_cpu_cores` | `None` | Explicit per-rank (per-GPU) worker core count override; `None` derives it from usable CPUs ÷ local DP ranks/GPUs. |
| `shuffle` | `False` | Shuffle Grain source records. |
| `shuffle_seed` | `9176` | Data-shuffle seed, distinct from model `seed`. |
| `persistent_workers` | `False` | Keep workers alive across epochs when workers > 0. |
| `pin_memory` | `True` | Use CUDA pinned memory for host-to-GPU copies. |
| `skip_corrupted_samples` | `True` | Warn and skip corrupt samples instead of failing immediately. |
| `max_consecutive_errors` | `10` | Stop after this many consecutive sample errors. |
| `logging.save_weights` | `True` | Set to `False` for logs-only runs. This skips all checkpoint writes, including the last one. Leave `last_save_model_only` and `last_save_in_hf` off. |
| `logging.checkpoint` | `None` | Optional `CheckpointSchedule` with `enabled`, `interval`, `save_first`, `save_last` and `keep_latest_k`. Set each control once. Conflicting legacy values are rejected. |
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

| Field | Default | Meaning |
|---|---|---|
| `seed` | `None` | Optional global training RNG seed. |
| `log_interval` | `10` | Metric/log interval in steps. |
| `dump_folder` | `./outputs` | Output root. |
| `task_name` | `None` | Optional suffix for output and checkpoint directories. |
| `comm_init_timeout_seconds` | `3600` | Process-group initialization timeout. |
| `comm_train_timeout_seconds` | `3600` | Collective-communication timeout during training. |
| `fsdp_gas_no_sync` | `False` | For supported non-PP GAS>1 runs, skip HSDP cross-replica all-reduce until the last microbatch. |
| `enable_wandb` | `False` | Enable Weights & Biases logging. |
| `wandb_project/entity/run_name/run_id` | `None` | WandB project, team, display name, and resume ID. |
| `wandb_tags/notes` | `None` | Optional comma-separated tags and notes. |
| `wandb_mode` | `"offline"` | `offline`, `dryrun`, or `online`. |

## DiagnosticsConfig

Use `TrainConfig.diagnostics` for pretraining, SFT and CPT, and `RLConfig.diagnostics` for RL. Pass the corresponding object below as `diagnostics=`. The training example requires `data_backend="grain"`.

```python
from titaninfra import BlockMetricsConfig, DiagnosticsConfig

train_diagnostics = DiagnosticsConfig(
    resources={"enabled": True},
    block_metrics=BlockMetricsConfig(enabled=True, loss=True, token_counts=True),
)
rl_diagnostics = DiagnosticsConfig(block_metrics=True, rollout_parquet=True)
```

- **Resources:** `resources.enabled` defaults to `False`. Enable it for resource journals and sampling (every five seconds by default), including before selecting `training_memory` or `vllm_scrape`. Training memory reports host observations. Keep run identity in `TrainConfig.logging.run_id` and log cadence in `TrainConfig.log_interval`.
- **Grain:** enable loss or token counts (or both). See [block metrics](training.md#grain-block-metrics).
- **RL:** use a boolean `block_metrics`. Configure heavy diagnostics such as `record_rollouts`, `rollout_parquet`, `logprob_ulp` and `record_gae_evidence` on `RLConfig.diagnostics`; see [RL diagnostics](rl.md#diagnostics-boundaries). RL rejects nondefault values for the training-only fields below.

MoE health observes expert load. `TrainConfig.moe_bias_schedule` optionally changes the bias update rate. With health monitoring and EP > 1, use a multiple of `log_interval` for a positive EP reduction interval.

| Field | Default | Meaning |
|---|---|---|
| `enable_moe_health_monitor` | `False` | Collect per-expert utilization, CV, imbalance, and dead-expert metrics. |
| `moe_health_ep_reduce_interval` | `0` | EP-global reduction interval; `0` keeps local metrics only. |
| `enable_sv_entropy_monitor` | `False` | Sample Muon weights and report singular-value entropy. |
| `sv_entropy_interval` | `100` | Sampling interval; when enabled, use a multiple of `log_interval`. |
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
| `tokenizer_name` | `None` | Defaults to the model family; must match it. Assets come from `TrainConfig.tokenizer_path`. |
| `data_type` | `"text"` | `text` or `messages`. |
| `text_key` | `"text"` | Source text field for `text`. |
| `messages_key` | `"messages"` | Source conversation field for `messages`. |
| `family` | `None` | Native encoder family; Grain resolves it from the model. |
| `resolution_policy` | `None` | Optional multimodal image-resolution budget. Multimodal sources must use Parquet or Lance binary media columns (`images` or `media.media_bytes`); JSONL is text-only. |
| `add_bos_eos` | `True` | Text-only BOS/EOS insertion; do not explicitly set it to `True` for messages. |
| `validate_template_alignment` | `False` | Compare early samples with HF tokenization as a diagnostic. |

Text and message streams share conversion, scheduling, packing, and resume.
Message tokenization uses native family encoders, not a Jinja training fallback.
Document boundaries come from `positions == 0`, not from BOS/EOS markers.

### Packing, mixing, and history

| Field | Default | Meaning |
|---|---|---|
| `pack_strategy` | `HARD_TRUNCATE` | `HARD_TRUNCATE`, `SENTENCE_BOUNDARY`, `FULL_SAMPLE`, or `NO_PACK`. |
| `sentence_end_tokens` | `[]` | Custom sentence terminators for `SENTENCE_BOUNDARY`. |
| `proportion` | `None` | Packed-row weight; set `steps` explicitly. |
| `repeat` | `None` | Pass multiplier for finite selection. |
| `choose` | `None` | Record quota for finite selection. |
| `stream_id` | `None` | Unique within each group; match the bundle ID when provided. |
| `sft_mask_mode` | `"auto"` | Binary assistant loss with explicit zero respected; `manual` preserves continuous message weights. |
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
