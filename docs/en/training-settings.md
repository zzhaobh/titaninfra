# Training settings and recovery

[简体中文](../zh-CN/training-settings.md) · [Configuration](config.md) · [Training](training.md) · [RL](rl.md)

## Separate update, sample and write costs

Pretraining, CPT, SFT and RL all use `TrainConfig.logging`. Set scalar cadence with `metrics`, periodic probes and resource sampling with `diagnostics`, traces with `profiling` and rollout records with `rl`. The `checkpoint` section controls saves independently.

In [Kimi-VL SFT](../assets/kimi_vl/train_sft.py), replace only the `logging` assignment before constructing `TrainConfig`.

```python
from titaninfra.config import (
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

**Choose which work to skip.** Pass one of these alternatives as `logging` to `TrainConfig`. The first keeps saves, the second keeps scalars and skips saves, and the third samples expert load without training scalars or comparisons between passes.

```python
from titaninfra.config import (
    CheckpointSchedule, LoggingConfig, MetricsConfig, MoEHealthConfig,
    PeriodicDiagnosticsConfig,
)

quiet = LoggingConfig(
    enabled=False,
    checkpoint=CheckpointSchedule(interval=500, save_last=True),
)
report = LoggingConfig(
    metrics=MetricsConfig(interval=10),
    checkpoint=CheckpointSchedule(enabled=False),
)
load_only = LoggingConfig(
    metrics=MetricsConfig(enabled=False),
    diagnostics=PeriodicDiagnosticsConfig(
        moe_health=MoEHealthConfig(enabled=True, loop_drift=False),
    ),
)
```

`LoggingConfig.enabled` defaults to `True`. Setting it to `False` overrides individual probes and skips optional sampling, profiling, scalar exports, raw rollout files and tracker initialization. Run identity, errors, required RL step and sample records, the Grain cursor, training losses, clipping, stability and weight checks remain active. Evaluation, publication and checkpointing run independently.

To disable one destination, set `tensorboard`, `wandb` or `trackio` to `TensorBoardConfig(enabled=False)`, `WandbConfig(enabled=False)` or `TrackioConfig(enabled=False)` respectively. TensorBoard defaults on. Enable W&B and Trackio separately. With `metrics.enabled=False`, independent probes can still run. Scalar reporting includes `mtp/loss` automatically when an MTP head trains. Hiding it leaves the objective unchanged.

Grain validation reports `validation_metrics/throughput(tps)` using
TorchTitan's per-device convention. It counts local positions including
padding before context sharding, then divides by elapsed time and the
non-data-parallel group size. The validation log reports global input and
supervised token counts separately. Use the supervised count as the loss
denominator.

## Edit a recipe

Use `model_copy(update=...)` on the outer config to change related settings
together. It validates the changes and the resulting combination, leaving
the original untouched. A direct assignment to a writable field also checks
its owning config before committing. If validation fails, the previous value
and `model_fields_set` stay intact.

Run this example from the repository root with the [SFT recipe](../assets/kimi_vl/train_sft.py).

```python
from pydantic import ValidationError
from docs.assets.kimi_vl.train_sft import train

trial = train.model_copy(update={"optimizer": {"lr": 5e-6}})
assert train.optimizer.lr == 1e-5
assert trial.optimizer.lr == 5e-6
assert trial.optimizer.layer_lr_overrides == train.optimizer.layer_lr_overrides
previous = trial.global_batch_size
try:
    trial.global_batch_size = 0
except ValidationError as exc:
    print(exc.errors()[0]["loc"])  # ('global_batch_size',)
assert trial.global_batch_size == previous
```

This edit preserves the parameter groups and cosine schedule. When changing
optimizer type, decay curve or warmup mode, replace that branch with a complete
object. For example, replacing `scheduler` with
`LinearSchedulerConfig(warmup_ratio=0.1, min_lr_ratio=0.1)` avoids carrying over
the old `warmup_steps`. See [optimizer and LR scheduling](config.md#optimizer-and-lr-scheduling).

For frozen fields and nested settings, pass the changes through the outer
config. For example, update `logging.save_weights` and `logging.diagnostics.resources`
through `TrainConfig.model_copy`. Replace lists and dictionaries as a whole.
Editing an item in place can bypass validation.

For a logging schedule, a nested dictionary changes only the keys you supply.
For example, `train.model_copy(update={"logging": {"checkpoint": {"interval": 20}}})`
keeps the current save switch. Replacing that schedule with
`CheckpointSchedule(interval=20)` also resets the other checkpoint
settings to their defaults, including `enabled=True`. Clearing an existing
schedule with `None` removes its mirrored settings. To keep saves off
when replacing a schedule, explicitly pass `enabled=False`.

### Check planned and observed values

1. **Read the inputs.** Import the [four-GPU Kimi-VL SFT recipe](../assets/kimi_vl/train_sft.py)
   from the repository root. `train.optimizer.lr` is the peak before AdamW grouping.
   This recipe omits `train.data_loading` to use Grain. Inspect the original
   recipe separately from `trial`.
2. **Resolve on CPU.** `preflight` computes the topology and input budget.
   `plan.explain` reuses the selected candidate. Pass the original recipe. Regenerate the
   plan if you change a rate, rule order or loader.

```python
from docs.assets.kimi_vl.train_sft import model, train
from titaninfra.config import ClusterConfig, preflight

plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=4))
trace = plan.explain(model=model, train=train)
print(trace.data_loading, trace.grain_pools)
print(trace.global_batch_size, trace.batch_unit, trace.dp, trace.ep)
for group in trace.learning_rates:
    print(group.optimizer_type, group.rule, group.initial_lr, group.step_lr.status)
```

Grain binds worker pools at startup. The preview has no observed pool sizes. Both DP and EP are four.
The target is `4 × 8,192 = 32,768` input tokens per update. Grain keeps whole rows
and aligns cumulative progress. Actual row counts can vary. The base rate is `1e-5`. The first four
layers peak at `5e-6`, and token embeddings at `1e-6`. Each field records
`requested`, `resolved`, `source` and `observed`. Omitted loader inputs can
show `requested=None`. Fields without observations stay `pending`.

3. **Trace execution.** [`OfflineTrainer.run()`](../../titaninfra/engine/train_step.py) binds the launch plan before
   resolving data bundles, then checks the actual streams and precision. The
   [engine](../../titaninfra/engine/pretrain.py) constructs the loader. The
   [optimizer adapter](../../titaninfra/engine/_pretrain_helpers.py) builds parameter groups
   and binds the scheduler. Check the worker mesh, loader and optimizer groups before the update.
4. **Use existing evidence.** The helper reads the `grain` section of `run.json` written
   by [Grain](../../titaninfra/engine/grain.py). Supply the plan, original recipe, node
   count and reporting rank for the same run. Leave observations pending if no worker record is available.

```python
from titaninfra.planning.resolution import RuntimeReceipt


def check_grain(plan, model, train, run, *, nodes, rank):
    grain = run["grain"]
    physical = grain["physical"]
    observed = RuntimeReceipt(
        rank=rank,
        token_target=grain["target"],
        dp=physical["dp"],
        grain_pools=physical.get("worker_pools"),
    )
    return plan.explain(model=model, train=train, nodes=nodes, observed=observed)
```

`RuntimeReceipt` contains observations. Supply only measured fields. Use `rows_per_step`
for historical preload runs, `token_target` for the global Grain input token target, and
`rollout_slots` for RL requests before filtering. With `global_batch_size=-1`, inspect
`source` for a shared elastic or restored budget. A matching field becomes `verified`.
A mismatched value, unit or trainer mesh raises `ValueError`. Inspection needs no
monitoring, reads no files and leaves the saved plan intact.

**Check finite `no_pack` message batches.** For [ordered conversation quotas](data.md#choose-a-budget-for-your-data),
check that `global_batch_size / (DP × local_batch_size)` is a positive integer.
This is the number of microbatches per rank per update. Divide the selected record
count across all passes by `global_batch_size` to verify the inferred update count.
The division must be exact even when a batch spans two passes.

**Check group rates.** For a group audit, include the one-based `update_step` and a tuple
of `optimizer_groups` in the same `RuntimeReceipt`. Each `OptimizerGroupReceipt` from the
same module identifies `optimizer_type`, `optimizer_index` and `group_index`. For layer
overrides, set `rule` to the matched regex. Use `None` for the base group.
Compare `initial_lr` with the group peak, `lr` with the pre-step reading and `actual_step_lr`
with the rate applied during the update. Supply `scheduler_lr` only from an independent
reading for that group and update.
A ratio derived from `lr / initial_lr` cannot verify scheduling. Without independent evidence
`step_lr` remains `pending`. On a known restore, compare the first update after the checkpoint.
Muon applies matrix shape scaling separately.

The default `role="standard"` covers the base group and layer overrides.
For a separate PPO value head, use `role="value_head"` with `rule=None`.
Its initial AdamW rate includes `rl.algorithm.critic.lr_multiplier`.
For a historical zero-rate group in `full_preload`, use `role="freeze"` and the original
`train.freeze_params` pattern. Streaming and RL exclude frozen parameters
before building the optimizer.

For ordinary streaming vision SFT with `train.vision_training` configured,
report each active AdamW vision group to `plan.explain` by the parameters it owns.
Use `role="vision_backbone"` or `role="vision_connector"` with `rule=None`.
An active group without an explicit `lr_multiplier` uses 1. Frozen parameters
form no group. Never infer ownership from generated regexes, rates or group order.

When two `train.optimizer.layer_lr_overrides` patterns match a parameter,
the first one sets its multiplier. Keep the same declaration order on
every rank and on restart. If you upgrade a run that has multiple rules,
start a fresh launcher from the verified checkpoint with the original
rule order. An older `TITANINFRA_RUN_IDENTITY` lacks the order check
and will be rejected. Leave the saved manifest and checkpoint unchanged.

### Read an old manifest

Verify the original digest and run identity before passing a copy to the reader.
With multiple LR rules, keep their original order. New runs also record
`resolved_layer_lr_sha256` in `run.json`. A legacy key-sorted digest alone
cannot establish which overlapping rule matched first.
Only historical readers migrate flat training settings. New constructors, `model_validate`
and `model_copy` require nested fields. Mixing the two layouts fails even if values agree.

| Archived key | Current path |
|---|---|
| `data_backend="grain"` | Ordinary training uses `train.data_loading="streaming"`. RL rejects this archive. |
| `data_backend="in_memory"` or `"torchtitan"` | The archive reader preserves `train.data_loading="full_preload"` for old offline runs. Omit the field for new Grain recipes. Read archived RL runs with the whole-recipe reader. |
| `optimizer_name`, `optimizer_implementation`, `optimizer_state_dtype` | `train.optimizer.name`, `train.optimizer.implementation`, `train.optimizer.state_dtype` |
| `lr`, `beta1`, `beta2`, `eps`, `weight_decay`, `layer_lr_overrides` and applicable Muon fields | Same names under `train.optimizer` |
| `lr_decay_type` | `train.scheduler.name` |
| `warmup_steps`, `warmup_ratio`, `min_lr_ratio`, `decay_ratio` | Same names under `train.scheduler` |

Keep `train.max_grad_norm` at the training level and omit `train.data_loading`
for RL. Leave the original archive intact. Regenerate [offline plans](training.md#launch-with-a-saved-plan) produced with
flat recipes. Full checkpoints still need [compatible training state](#full-dcp-compatibility).

Use the `from_manifest` readers below for archived monitoring settings. They move recognized inputs into `logging.diagnostics`, `logging.profiling` or `logging.rl` and reject conflicts. Build new recipes with `LoggingConfig` and keep original archives intact for recovery.

Remove the retired FSDP, TP and activation settings below from new recipes. Constructors and `model_validate`
reject even their old defaults. Only the explicit readers below can discard the
inactive values shown. Pass each reader its own saved section.

| Reader | Historical values it can discard |
|---|---|
| `ModelConfig.from_manifest(model_fields)` | `fsdp_explicit_prefetch=False`, `enable_async_tensor_parallel=False`, `ac_memory_budget=0.5` |
| `TrainConfig.from_manifest(train_fields)` | `fsdp_gas_no_sync=False` and the complete unused Muon defaults in older AdamW exports, including the original two-step action SFT recipe |
| `RLConfig.from_manifest(rl_fields)` | The same values in the saved `model` and `train` sections and the unused Muon rate in the original Mini vision AdamW profile |

For a saved RL attempt, read `resolved_config.json` and verify the recipe
against `run.json` in the same directory. The separate `manifest.json`
does not hold the recipe. Use the original files from a trusted attempt.
The [order check](../../titaninfra/monitoring/output.py) runs before migration.
If it warns about missing evidence, check the rule order against the original recipe before resuming.

```python
import hashlib
import json
import warnings
from pathlib import Path

from titaninfra.config import RLConfig
from titaninfra.monitoring.output import resolved_layer_lr_digest


def read_archived_recipe(attempt: Path) -> RLConfig:
    fields = json.loads((attempt / "resolved_config.json").read_text(encoding="utf-8"))
    run = json.loads((attempt / "run.json").read_text(encoding="utf-8"))
    saved = fields.pop("sha256")
    payload = json.dumps(fields, sort_keys=True, allow_nan=False).encode("utf-8")
    if hashlib.sha256(payload).hexdigest() != saved or run["resolved_config_sha256"] != saved:
        raise ValueError("Archived RL configuration digest mismatch")
    order = resolved_layer_lr_digest(fields, saved)
    if "resolved_layer_lr_sha256" in run:
        if order is None or order != run["resolved_layer_lr_sha256"]:
            raise ValueError("Archived layer_lr_overrides order mismatch")
    elif order is not None:
        warnings.warn("Check the original recipe. This archive cannot verify LR rule order.", RuntimeWarning)
    return RLConfig.from_manifest(fields, model_execution=run.get("model_execution"))
```

Pass the actual attempt directory to `read_archived_recipe`. With default
logging the first attempt is at `<dump_folder>/logs/rl/<run_id>/attempt-0001`.
If you set `log_root` or enable a project archive, use the directory that
contains both files. Only `RLConfig.from_manifest` can interpret a verified
older RL recipe with omitted or historical inline defaults as direct rollout
input. New RL recipes must omit `train.data_loading`. Keep the original files,
saved identity and committed task cursor for recovery.

For ordinary training, check the digest first. Use `TrainConfig.from_manifest(fields["train"])`
to recover historical Grain input as `"streaming"` and historical inline loading
as `"full_preload"`. Reject mixed keys and incompatible settings. This reader
restores configuration only. Preserve the original data order, cursor and checkpoint
identity. See [recovery across input modes](data.md#choose-how-to-load-training-data). Use
`ModelConfig.from_manifest(fields["model"], model_execution=run.get("model_execution"))`
for the model. Three requests need evidence from the original
trainer because earlier factories ignored them.

- Qwen2.5 with `attn_backend="varlen"` needs confirmation that every layer used Varlen.
- Gemma4 with `moe_top_k` different from the flavor default needs matching
  router and dispatcher settings in every layer. The defaults are 4 for
  `debugmodel` and 8 for `26B-A4B`, including the `_titaninfra` variants.
- DeepSeek V3/V4 with positive `moe_aux_loss_coeff` needs a matching
  per-document loss attached to the trainer. A positive number in an
  old recipe alone does not prove that it affected gradients.

For these cases, the built-in trainer records the checked setting and a digest
of the saved model section in `run.json`. RL requires agreement across trainer
ranks. Missing or inconsistent evidence stops the reader. Replay the original
code with the unchanged archive if the setting cannot be verified. Other
recipes, including Gemma4 with the default fan-out, need no new metadata.

Enabled flags, other budgets and `ac_mode="memory_budget"` fail validation.
TorchTitan selects FSDP prefetching automatically. EP and current-stream
unsharding can install an explicit prefetch chain. There is no asynchronous
TP switch. Replica synchronization is automatic. Choose `model.fsdp_defer_gradient_reduction`
separately for [gradient accumulation](config.md#parallelism-and-memory).
The training reader also strips the older top-level data keys `encoder_mode`,
`chat_template` and `train_on_inputs`. Remaining unknown keys still fail.

## Locate an experiment

`TrainConfig.logging` defaults to `LoggingConfig()`. Set `project`, `experiment_name`, `wandb` or `trackio` to select the project layout, even when the supplied backend object has `enabled=False`. Without those fields, the legacy layout omits the project level.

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

### Read hyperparameters and results

Trackers keep their existing keys. `lr` comes from `train.optimizer.lr` and
`lr_decay_type` from `train.scheduler.name`. Use the nested paths when editing a recipe.

W&B and Trackio receive the same selected settings. Check `lr`, `muon_lr`
when applicable, the schedule and the batch size in the run configuration.
With automatic sizing, compare `global_batch_size=-1` with
`resolved_global_batch_size` once available. The keys in `layer_lr_overrides`
number rules from zero in declaration order. The original expressions and
full recipe stay in the local `resolved_config.json`. Treat this file as private.

Compare `performance.requested` with `performance.resolved` in the archived
`run.json` or either tracker. `performance.execution_source="trainer_config"`
uses the trainer's settings. The RL driver records `"recipe"` before workers
start, so `auto` may still be undecided. Once the built-in RL trainers agree,
check `trainer_performance.resolved` in `run.json` and the enabled trackers'
configuration for the settings each rank received. Runtimes without a
startup report omit this entry. Trackio creates its first record when a
metric arrives. If a resumed run is already complete and emits no metrics,
check `run.json` instead. Look for `Accelerator graph mode=` in the
trainer log to see why a mode was selected. Measure throughput and peak
memory separately before adopting a change.

`steps` counts main training updates. A changed request appears in
`requested_steps`. With MoE calibration, `resolved_steps` also includes
`calibration_steps`. If warmup exceeds the available steps, check
`resolved_warmup_steps`. A configured decay ratio yields
`resolved_decay_steps`. Constant schedules keep a minimum factor of 1.

Use `train/lr/<optimizer>` to see the rate used for a reported update.
If the optimizer has several active groups, each curve ends in a group
index, as in `train/lr/AdamW/0`. Group indices follow the optimizer's
parameter groups and can differ from rule numbers. A skipped RL update
adds no learning-rate point.

W&B's summary includes the last observed values under `final/` and the
logger's elapsed time for this attempt in `elapsed_seconds`. When measured,
`best/` records the lowest validation loss or highest evaluation mean reward
and the corresponding training step or policy version.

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

### Full DCP compatibility

A full resume checks the selected checkpoint’s own `.metadata`, even when
you skip `train_state` in `exclude_from_loading` or disable new saves.
This check is independent of [reading an archived recipe](#read-an-old-manifest)
and needs no experiment tracker. For these models, keep the following
settings consistent with the saved training behavior.

| Model | Allowed without a marker | Required with a marker |
|---|---|---|
| Qwen2.5 | `attn_backend="flex"` | `attn_backend="varlen"` |
| Gemma4 | Default `moe_top_k` of 4 for `debugmodel` or 8 for `26B-A4B` | The same nondefault number of experts |
| DeepSeek V3/V4 | No [per-document auxiliary loss](config.md#moe-model-options) | The same positive `moe_aux_loss_coeff` |

A mismatch stops the load in either direction. A marked checkpoint also
requires the same family and flavor. Changing the DP layout alone leaves the
marker unchanged. Other layout and optimizer checks still apply.
The unmarked column lists the settings the reader accepts. If you cannot
verify the original behavior, replay with the original code.
Editing `run.json` cannot change the checkpoint’s marker.

To change one of these settings, [start a new stage](#choose-the-recovery-point)
with compatible weights. A completed training step in the destination takes
precedence over `initial_load_model_only=True`, so use an empty destination.

## Schedule measurements

Both `logging.metrics` and `logging.diagnostics` default to `None`. Ordinary training reports scalars every `log_interval` updates, ten by default. RL reports each committed update when `metrics` is omitted. Set `MetricsConfig(interval=...)` for a specific cadence.

- `MetricsConfig.interval=10` controls scalar updates and maps to `log_interval`. `flush_interval_seconds=5.0` controls flushing where supported. Shorter flush intervals increase I/O without adding samples.
- `PeriodicDiagnosticsConfig.interval=100` supplies the default period for `moe_health`, `sv_entropy` and `weight_norm`. All three inherit `ProbeConfig` settings of `enabled=False`, `interval=None` and `offset=0`. For enabled probes the rule is `step % effective_interval == offset`, with a positive interval and `0 ≤ offset < effective_interval`. An offset of 5 with interval 100 samples steps 5, 105 and 205. Stagger expensive probes away from saves.
- `MoEHealthConfig.mode="sample"` counts sampled updates. `"window"` accumulates committed updates and reports any partial window at the scheduled final update. `ep_reduce_interval=0` disables global requests. A positive interval requests reductions at its own multiples, independent of offset, and for the final partial window in window mode. Inkling reports rank-local data even with EP reduction requested and requires TP=CP=PP=1.
  - On Inkling Mini, MoE health reports `moe_local/loop_set_drift_0_1` and `moe_local/loop_set_drift_1_2` for the first and second transitions. Each compares the top eight experts at the same token and physical layer within one forward. Reordering scores zero and replacing two experts scores 0.25. Variation across passes is expected and does not establish a numerical mismatch between backends.
  - Each forward samples up to 64 positions at a fixed stride, then excludes padding. `moe_local/loop_sampled_tokens` counts valid sampled tokens in the reporting interval. Each valid token and recurrent layer pair has equal weight. All three metrics are omitted for an empty sample. Load metrics still cover every valid token.
- `SVEntropyConfig.max_layers=4` limits sampled matrices. `asynchronous=False` selects synchronous calculation. Enabling it moves SVD to the CPU worker. Gathering and copying snapshots still cost time. Keep `max_pending=1` and `max_snapshot_bytes=268435456` (256 MiB) initially. `on_busy="skip"` is the only policy. Expect missing samples when busy, over budget or saving. Read delayed results against their source step.
- `weight_norm` uses `ProbeConfig` directly. Computing whole-model norms touches weights across ranks. Scheduled norm, SV and MoE probes require PP=1 because pipeline stages own different model parts.

`MoEHealthConfig.loop_drift` defaults on. For expert load alone on Mini, use `MoEHealthConfig(enabled=True, loop_drift=False)`. This skips adjacent-pass buffers and comparisons and keeps counts for every valid token.

## Compare loss by stream

For pretraining, CPT or SFT, set `train.logging.metrics` to
`MetricsConfig(stream_loss=True, interval=10)`. Give each stream a distinct
`stream_id` within its split, such as `books` or `code`. The default ID is
the last component of `local`. Training and validation resolve independently.

Use Grain with the standard main CE and `pp=tp=1`. Eligible fixed-shape
dense text training can also use explicit `all_groups` or `per_group`
replay. The graph returns per-stream counts and sums for each group.
Only committed updates contribute to the window. Use eager execution
for validation and weighted examples. This option excludes RL and the
TorchTitan NPU path. Omission
(`None`) skips single streams and enables only verified multi-stream paths.
For now, opt in explicitly. Setting `stream_loss=False`, disabling metrics
or disabling logging skips collection. Block diagnostics are independent.

Enabled W&B, TensorBoard and Trackio writers use the optimizer step.
Each training window pools successful updates across microbatches and
distinct data and context shards. A final partial window is reported once.
Only valid shifted main targets with positive supervision count. Ordinary
text has unit weight. Auxiliary losses and draft predictions are excluded.

| Key for stream `s` | How to read it |
|---|---|
| `loss_stream/{s}` | Mean unweighted cross-entropy over the stream’s valid targets. |
| `tokens_stream/{s}` | Number of those targets in the window, including zero for an absent stream. |
| `ratio_stream/{s}` | Share of valid targets across all streams. |
| `input_ratio_stream/{s}` | Share of nonpadding inputs in the window. Includes prompt tokens masked from the loss. |
| `data_epoch_stream/{s}` | Most recent committed progress through that stream, when known. See [how the loaders count passes](data.md#mixing-and-scheduling). |
| `loss_contribution_stream/{s}` | Stream’s weighted CE sum divided by the sum of global main CE normalizers, counted once per update. |
| `eval_loss_stream/{s}` | Unweighted mean CE on the held-out stream at validation. |

Zero denominators omit the corresponding metric. Summing contributions
reconstructs weighted main CE for that window. Compare it with a reference
pooled over the same updates, since a single step can have a different mix.

## Bound host diagnostics

Set `ResourceMonitorConfig` on `logging.diagnostics.resources`. It uses wall time and a bounded sampler queue. Configure GPU placement separately under `RLConfig.resources`.

| Field | Default | Meaning |
|---|---|---|
| `enabled` | `False` | Start resource journals and sampling. Required for both optional probes below. |
| `interval_seconds` | `5.0` | Positive sampling period. Increase it if sampling competes with loader workers. |
| `queue_capacity` | `32` | 1–1,024 samples per sampler. Overflow drops and counts samples. |
| `training_memory` | `False` | Unsynchronized observations at training and forward boundaries can miss transient peaks. |
| `vllm_scrape` | `False` | Poll owned replicas for metrics and health. Leave off in ordinary SFT. |
| `scrape_timeout_seconds` | `0.5` | Per request, positive and at most five seconds. |
| `scrape_max_bytes` | `262144` | Bound each response to 1,024–1,048,576 bytes. |

For Grain, set `BlockMetricsConfig` on `logging.diagnostics.block_metrics`. It starts with `enabled=False`, `loss=True` and `token_counts=True`. Enable at least one of those measurements. `accuracy` and `entropy` accept only `False`. RL uses the boolean `logging.rl.block_metrics`, off by default. For trace windows and paths see [ProfilingConfig](config.md#profilingconfig).

### Diagnose slow RL checkpoint saves

Keep `train.logging.enabled=True`. To time an existing save, set
`train.logging.diagnostics.resources` to `ResourceMonitorConfig(enabled=True)`
and leave `train.logging.checkpoint` unchanged. This starts resource
sampling too. Neither vLLM scraping nor a GPU profiler is required.

In the [attempt directory](#locate-an-experiment), open
`resources/<host>/trainer-*.jsonl` and find `checkpoint_timing` events.
Group them by `policy_version` and `step_serial`. A draw without an
update can advance the cursor at the same policy version.

| Field | How to read it |
|---|---|
| `phases.dcp_save.seconds` | Compare the slowest trainer with its peers. Rank times overlap. |
| `phases.integrity_scan.seconds` | On rank 0, when full verification applies, inspect `integrity_readback.shards` for sizes, start offsets and elapsed times. `integrity_workers` reports the active shard reader count and `integrity_prefetch_depth` reports the configured depth during the scan. |
| `phases.sidecar_commit.seconds` | Rank 0 publishes the recovery record. `integrity_reuse` indicates that an empty draw reused verified shards. |

With full RL checkpoint verification, `resources.checkpoint_hash_workers`
controls how many shards can be read at once. Set `resources.checkpoint_prefetch_depth`
to 1–4 to prefetch 8 MiB blocks within each active `.distcp` shard. This
applies to integrity scans when saving, verifying a restore point or copying
a verified restore point. Zero (the default) keeps sequential reads within
each shard. Four active readers at depth 3 budget up to 96 MiB for prefetch
payloads, apart from other process and filesystem memory. SHA-256 coverage
and the commit barrier stay the same. Compare the scan and overall save
time on the intended storage before raising either setting.

Use the driver's elapsed save time for the overall cost. A missing phase
does not imply zero cost. Disabling monitoring removes the timing events
while scheduled checkpoints and required integrity checks remain active.

## RL recording and comparison

Set `RLDiagnosticsConfig` on `logging.rl` for [RL diagnostics](rl.md#diagnostics-boundaries). The switches below default to `False`. Turn them on for a bounded run and account for host copies, retained data and output size.

- `record_rollouts` writes raw JSONL. `rollout_parquet` writes columnar samples. `rollout_parquet_prompt_mode="full"` retains complete prompts, `"delta"` uses increments. `rollout_parquet_queue_size=8` bounds pending work. Protect these files as training data.
- `spec_decode_metrics` records a DSpark summary for each completion that returns one. Enable logging, select `generator.inkling2_dspark="factory"` or `"online"`, and enable at least one rollout export. The summary appears as the `spec_decode_metrics` JSON object in JSONL or as a JSON string in Parquet. A missing field, missing column or null means the summary is unavailable. A present `num_spec_steps=0` records zero speculative steps. `num_verified_draft_tokens` can be unknown independently. Sum counts before dividing, use accepted over drafted tokens for the draft acceptance rate and leave zero denominators undefined. The acceptance histogram counts accepted draft tokens per step and excludes the bonus token.
- `metric_queue=None` leaves the optional RL scalar queue unset. `MetricQueueConfig` bounds each sink including active work with `max_items=64` batches and `max_bytes=1048576` encoded bytes. `timeout_seconds=10.0` bounds admission or close waits. The local journal remains synchronous.
- `weight_ulp_sample_size=1024` sets the sample budget per served tensor. Disabling optional monitoring preserves this verification budget.
- Enable `logprob_ulp` to recompute action log probabilities from logits. For [routine comparisons](rl.md#train-and-rollout-precision), pool valid actions across ranks under the same policy and inputs. Use MAE ≤ 0.1 as a guide and report how often and by how much the gap exceeds 0.1.
- `parity` uses `RolloutParityConfig` with `mode="off"`. `"native"` checks each rank's packed step against `max_ulp=1073741824.0`, `max_mean_abs_diff=0.05` and an allowed fraction `max_exceed_fraction=0.1` above `abs_tolerance=0.1`. `"bitwise"` ignores these numeric tolerances.
- `record_gae_evidence` writes per-rank evidence for each committed GAE update. `packed_extent_shadow` observes padding on the host for GRPO without TIS at TP=CP=PP=1. It can retain one batch and leaves training widths unchanged.
- For deterministic Mini GRPO with MTP, `inkling2_forward_probe` samples first-microbatch digests. Add `inkling2_router_probe` for complete first-layer router inputs, then `inkling2_mix_probe` for block mixing. Each requires its predecessor. `inkling2_mtp_loss_probe` requires Mini MTP. Sampled digests do not prove whole-tensor equality.
- Both Muon probes require deterministic Mini GRPO with MTP, expert replay and MuonAdamW with BF16 NS and gather disabled. `inkling2_muon_expert_probe` also requires the forward probe and copies local expert update digests. `inkling2_muon_runtime_probe` reports compiler options and requires one DP replica, DP shards and EP both eight, TP=CP=PP=1 and `muon_ns_inductor_deterministic=False`.
