# Training settings and recovery

[简体中文](../zh-CN/training-settings.md) · [Configuration](config.md) · [Training](training.md) · [RL](rl.md)

## Separate update, sample and write costs

Start with [Kimi-VL SFT](../assets/kimi_vl/train_sft.py). Replace only the `logging` assignment before constructing `TrainConfig`. Here `train.logging` controls what is due on each optimizer update. `train.diagnostics` controls ordinary profiling and Grain block metrics. RL-specific recording belongs to `RLConfig.diagnostics`.

```python
from titaninfra.monitoring.config import (
    CheckpointSchedule, LoggingConfig, MetricsConfig, MoEHealthConfig,
    PeriodicDiagnosticsConfig, ResourceMonitorConfig,
)

logging = LoggingConfig(
    project="kimi-vl",
    experiment_name="sft",
    metrics=MetricsConfig(interval=10),  # Count completed optimizer updates.
    diagnostics=PeriodicDiagnosticsConfig(
        interval=50,  # Inherited by enabled probes without an interval.
        moe_health=MoEHealthConfig(enabled=True, ep_reduce_interval=200),
        resources=ResourceMonitorConfig(enabled=True, interval_seconds=5.0),
    ),
    checkpoint=CheckpointSchedule(interval=500, keep_latest_k=3, save_last=True),
)
```

The script trains for 1,000 updates. Update 10 emits scalars. Update 50 adds a local routing sample. Update 200 also requests a group reduction. At 500 the first periodic checkpoint is due. At 1,000 the periodic and final requests produce one save. Resource samples follow wall time. Compare similar update windows with the same checkpoint cadence when timing a change.

## Locate an experiment

`LoggingConfig` defaults to an empty configuration on `TrainConfig.logging`. Set `project`, `experiment_name`, `wandb` or `trackio` to select the project layout, even when the supplied backend object has `enabled=False`. Without those fields, the legacy layout omits the project level.

```text
<log_root>/<project>/<task>/<run_id>/attempt-0001/
<log_root>/trackio/
```

| Field | Default | Effect |
|---|---|---|
| `log_root` | `None` | Defaults to `dump_folder/logs`. All ranks need a consistent path. |
| `project` | `None` | Defaults to `titaninfra` in project layout. Reserve `trackio` for the inbox. |
| `task` | `None` | Inferred as `pretrain`, `sft`, `cpt` or `rl`. |
| `experiment_name` | `None` | Fresh project runs use this prefix or the task plus a UTC timestamp. Project and prefix start with a letter or digit, allow letters, digits and `._-` and occupy at most 160 bytes each. |
| `run_id` | `None` | Explicit directory identity, one safe path component. A fixed ID groups attempts. It does not select training state. |
| `attempt` | `None` | Auto-allocate from one. A fixed run with an occupied explicit attempt fails. Keep allocation consistent across ranks. |
| `wandb`, `trackio` | `None` | Independent optional backends. Keep both unset for the base tutorial. |

`WandbConfig(enabled=True, mode="offline")` and `TrackioConfig(enabled=True, mode="local")` show the object defaults and only supported typed modes. Keep legacy `enable_wandb` and `wandb_mode` settings separate. Install the `trackio` extra for its native JSONL inbox. The local dashboard command in `run.json` points to that inbox. It does not read the training journal or offline W&B files. Leave tracking off when isolating disk or logging overhead.

## Choose the recovery point

1. **Continue an interrupted run.** Keep the output and `ckpt_subdir` stable. For Grain, the latest complete destination DCP wins over initialization. `resume_from` also resolves the latest completed step in the source directory, including when given a step path. Existing destination history must agree with the source or descend from it. A sealed nonzero Grain resume can recover the archive ID from the recorded events.
2. **Start another stage.** Choose a new empty output, omit `resume_from`, supply `initial_load_path` and request `initial_load_model_only=True`. For HF set `initial_load_in_hf=True`. For DCP leave it false. Check architecture compatibility and use the new optimizer, schedule and input cursor. Preserve the source checkpoint.
3. **Measure without saves.** Set `logging.save_weights=False` and omit explicit final exports. No new recovery point is created. For normal Grain saves use synchronous full state, `async_checkpoint="disabled"`, no loading exclusions and no final model-only or HF export. See [Grain recovery](training.md#grain-dcp).

`logging.checkpoint` defaults to `None`. `CheckpointSchedule` maps to the following controls. Specify each once. Inconsistent explicit values fail validation. Changing the scalar interval has no effect on checkpoint cadence.

| Field | Default | Meaning |
|---|---|---|
| `enabled` | `True` | Same switch as `logging.save_weights`, including the final write. |
| `interval` | `500` | Positive update period, equivalent to `ckpt_interval`. Empty RL draws do not count. |
| `save_first` | `False` | Same as `enable_first_step_checkpoint`. Useful for testing storage early. |
| `save_last` | `True` | Force a final save. Turning this off still permits a periodic save at the last step. Incompatible with explicit final export when disabled. |
| `keep_latest_k` | `3` | Set to zero for all or at least two. Budget space for simultaneous old and new checkpoints. |

## Schedule measurements

Both `logging.metrics` and `logging.diagnostics` default to `None`. Setting either selects independent probe scheduling. Otherwise legacy MoE monitoring accumulates a window at `log_interval`. Use the [legacy options](config.md#diagnosticsconfig) only once per control. Avoid copying a fully expanded set of defaults over explicit values.

- `MetricsConfig.interval=10` controls scalar updates and maps to `log_interval`. `flush_interval_seconds=5.0` controls flushing where supported. Shorter flush intervals increase I/O without adding samples.
- `PeriodicDiagnosticsConfig.interval=100` supplies the default period for `moe_health`, `sv_entropy` and `weight_norm`. All three inherit `ProbeConfig` settings of `enabled=False`, `interval=None` and `offset=0`. For enabled probes the rule is `step % effective_interval == offset`, with a positive interval and `0 ≤ offset < effective_interval`. An offset of 5 with interval 100 samples steps 5, 105 and 205. Stagger expensive probes away from saves.
- `MoEHealthConfig.mode="sample"` counts sampled updates. `"window"` keeps collecting across the window. `ep_reduce_interval=0` disables global requests. A positive value requests reductions at its own multiples, independent of offset. Inkling reports rank-local data even with EP reduction requested and requires TP=CP=PP=1.
- `SVEntropyConfig.max_layers=4` limits sampled matrices. `asynchronous=False` selects synchronous calculation. Enabling it moves SVD to the CPU worker. Gathering and copying snapshots still cost time. Keep `max_pending=1` and `max_snapshot_bytes=268435456` (256 MiB) initially. `on_busy="skip"` is the only policy. Expect missing samples when busy, over budget or saving. Read delayed results against their source step.
- `weight_norm` uses `ProbeConfig` directly. Computing whole-model norms touches weights across ranks. Scheduled norm, SV and MoE probes require PP=1 because pipeline stages own different model parts.

For a quick policy choose `LoggingConfig.preset("smoke")`, `"debug"`, `"research"` or `"production"`. Overrides merge into nested settings. Smoke and debug disable checkpoints. All except smoke enable local Trackio, resource sampling, MoE, asynchronous SV and weight norms. Check model compatibility first.

## Bound host diagnostics

Configure `resources` once in `PeriodicDiagnosticsConfig` or `DiagnosticsConfig`. `LoggingConfig.resources` is the compatibility input. `ResourceMonitorConfig` uses wall time and a bounded sampler queue.

| Field | Default | Meaning |
|---|---|---|
| `enabled` | `False` | Start resource journals and sampling. Required for both optional probes below. |
| `interval_seconds` | `5.0` | Positive sampling period. Increase it if sampling competes with loader workers. |
| `queue_capacity` | `32` | 1–1,024 samples per sampler. Overflow drops and counts samples. |
| `training_memory` | `False` | Unsynchronized observations at training and forward boundaries can miss transient peaks. |
| `vllm_scrape` | `False` | Poll owned replicas for metrics and health. Leave off in ordinary SFT. |
| `scrape_timeout_seconds` | `0.5` | Per request, positive and at most five seconds. |
| `scrape_max_bytes` | `262144` | Bound each response to 1,024–1,048,576 bytes. |

`DiagnosticsConfig.block_metrics` defaults to `False`. In ordinary Grain training, `BlockMetricsConfig` starts with `enabled=False`, `loss=True` and `token_counts=True`. Enable it with at least one of those measurements. `accuracy` and `entropy` accept only `False`. Use a boolean on RL. For profiler windows and trace paths see [DiagnosticsConfig](config.md#diagnosticsconfig).

## RL recording and comparison

Use the remaining fields only on [RLConfig.diagnostics](rl.md#diagnostics-boundaries). The switches below default to `False`. Turn them on for a bounded run and account for host copies, retained data and output size.

- `record_rollouts` writes raw JSONL. `rollout_parquet` writes columnar samples. `rollout_parquet_prompt_mode="full"` retains complete prompts, `"delta"` uses increments. `rollout_parquet_queue_size=8` bounds pending work. Protect these files as training data.
- `metric_queue=None` leaves the optional RL scalar queue unset. `MetricQueueConfig` bounds each sink including active work with `max_items=64` batches and `max_bytes=1048576` encoded bytes. `timeout_seconds=10.0` bounds admission or close waits. The local journal remains synchronous.
- `weight_ulp_sample_size=1024` samples each served tensor. `logprob_ulp` recomputes token log probabilities from logits. `parity` uses `RolloutParityConfig` with `mode="off"`. `"native"` checks each rank's packed step against `max_ulp=1073741824.0`, `max_mean_abs_diff=0.05` and an allowed fraction `max_exceed_fraction=0.1` above `abs_tolerance=0.1`. `"bitwise"` ignores these numeric tolerances.
- `record_gae_evidence` writes per-rank evidence for each committed GAE update. `packed_extent_shadow` observes padding on the host for GRPO without TIS at TP=CP=PP=1. It can retain one batch and leaves training widths unchanged.
- For deterministic Mini GRPO with MTP, `inkling2_forward_probe` samples first-microbatch digests. Add `inkling2_router_probe` for complete first-layer router inputs, then `inkling2_mix_probe` for block mixing. Each requires its predecessor. `inkling2_mtp_loss_probe` requires Mini MTP. Sampled digests do not prove whole-tensor equality.
- Both Muon probes require deterministic Mini GRPO with MTP, expert replay and MuonAdamW with BF16 NS and gather disabled. `inkling2_muon_expert_probe` also requires the forward probe and copies local expert update digests. `inkling2_muon_runtime_probe` reports compiler options and requires one DP replica, DP shards and EP both eight, TP=CP=PP=1 and `muon_ns_inductor_deterministic=False`.
