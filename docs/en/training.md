# Training and Complete Recipes

[简体中文](../zh-CN/training.md) · [README](../../README.md)

We use one TorchTitan-backed engine for Pretrain, SFT, and CPT. The data streams determine the training stage, so you can keep the same model and distributed configuration across recipes. See the [configuration reference](config.md) for all fields.

These three **Kimi-VL-A3B (16B MoE)** recipes train on text. Each starts
from the same local Thinking checkpoint and writes to a separate directory.
Save each Python block in its own file and edit the paths before launching.
The examples show the configuration for four GPUs. Verify memory use and
checkpoint recovery on your hardware before a long run.

The model uses the TorchTitan registry name `kimi_k2_7/Kimi-VL-A3B`.
The stream encoder uses `kimi_vl`. Omit `train.data_loading` for Grain. Existing
`"streaming"` recipes keep the same behavior. Check the [Grain support matrix](#grain-cp-sft)
for your model and layout. Kimi-VL with AdamW uses block-causal FlexAttention,
standard EP, `tp=pp=cp=1` and the native router. If you freeze `vision_encoder`,
omit validation streams and layer learning-rate overrides. Verify these examples
on your allocation before a long run.

**Edit the training settings.** Inside `TrainConfig`, use `optimizer=AdamWConfig(...)`
for the base `lr` and moment `state_dtype`. Use `scheduler=CosineSchedulerConfig(...)`
for warmup and decay. Keep `max_grad_norm` on the outer config.
Check [which fields apply](config.md#optimizer-and-lr-scheduling) before switching optimizers.
After a rate change, [inspect each group's peak](training-settings.md#check-planned-and-observed-values)
before requesting GPUs.

<a id="1-prepare-grain-inputs"></a>

## 1. Prepare Kimi-VL weights and data

Install the [training dependencies](../../README.md#elastic-grain), including
the pinned TorchTitan engine, and make `tiktoken` available. Every rank needs
access to the complete HF checkpoint at `/models/Kimi-VL-A3B-Thinking` and
its matching `tiktoken.model`, `tokenizer_config.json` and
`tokenization_moonshot.py`. Use a trusted revision because the tokenizer
loader can execute local Python code.

Grain accepts local JSONL, Parquet, Lance and complete
[RecordV1 directories](data.md#recordv1) on supported streams.
For a bundle, point `local` at its directory and omit
`stream_id` and `split` to inherit the manifest values. Keep distinct IDs
for each stream.

Grain plans indexed windows and reconstructs the rows assigned to each data rank.
Grain automatically sizes the worker pools. Each script uses explicit `steps` and the default `strict` end
policy. Supply enough valid data after filtering and packing. An undersized
source can prevent the run from reaching its budget. Multiple streams with
explicit proportions target shares of nonpadding inputs by default.

If the smaller CPT or pretraining source would run out early, add
`grain_end_policy="infinite"` to `TrainConfig`. Each stream can now
start its next pass independently while Grain tracks its running share.
For example, a 30% code stream can wrap several times during the first
pass over general text. Check [the mixing rule](data.md#mixing-and-scheduling)
before changing the update count or the budget.

For finite coverage, replace all proportions with
`choose` or `repeat` and omit `steps`. For example, `choose=700` and
`choose=300` select 700 general records and 300 code records without
replacement. Check both streams have enough usable records. Packing
determines the steps, so recheck warmup before launching.
See [finite quotas and legacy preload runs](data.md#mixing-and-scheduling).

## 2. Complete Pretrain recipe

Save as `train_pretrain.py`. Provide a plain `text` string per record in
both sources. Supply unmarked text. The tokenizer handles document boundaries,
and `HARD_TRUNCATE` can split a document across rows. General text and code
target 70% and 30% of input positions. This run continues from HF weights.
The default `exact` budget requires `4 × 16,384 = 65,536` nonpadding input tokens per update.

```python
from titaninfra.config import (
    AdamWConfig,
    CheckpointSchedule,
    CosineSchedulerConfig,
    LoggingConfig,
    MetricsConfig,
    ModelConfig,
    PackStrategy,
    StreamConfig,
    TrainConfig,
)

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
    compile=False,  # Keep Kimi-VL defaults. FlexAttention compiles separately.
)
# A fresh run targets a 70/30 split of nonpadding inputs across these two streams.
streams = [
    StreamConfig(
        family="kimi_vl",  # Use Kimi's native message and text conventions.
        tokenizer_name="kimi_vl",
        local="/data/general.jsonl",
        stream_id="general-text",
        data_type="text",
        proportion=0.7,  # Target share of nonpadding inputs.
        pack_strategy=PackStrategy.HARD_TRUNCATE,
        add_bos_eos=True,
    ),
    StreamConfig(
        family="kimi_vl",  # Use Kimi's native message and text conventions.
        tokenizer_name="kimi_vl",
        local="/data/code.parquet",
        stream_id="code-text",
        data_type="text",
        proportion=0.3,  # Target share of nonpadding inputs.
        pack_strategy=PackStrategy.HARD_TRUNCATE,
        add_bos_eos=True,
    ),
]
logging = LoggingConfig(
    # Log scalars frequently and keep the three most recent checkpoints.
    metrics=MetricsConfig(interval=10),
    checkpoint=CheckpointSchedule(
        interval=1_000,
        keep_latest_k=3,
        save_last=True,
    ),
)
train = TrainConfig(
    tokenizer_path=hf,
    shuffle_seed=42,  # Fix the draw order for reproducible replay.
    # One local row per rank gives four rows per optimizer update.
    local_batch_size=1,  # Rows per data rank per microbatch.
    global_batch_size=4,
    seq_len=16_384,  # Maximum input positions per row, including padding.
    steps=100_000,
    optimizer=AdamWConfig(
        state_dtype="fp32",  # Keep AdamW first and second moments in FP32.
        lr=3e-4,  # Peak rate before per-group scaling.
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,  # Decoupled AdamW weight decay.
    ),
    scheduler=CosineSchedulerConfig(
        warmup_steps=2_000,  # Ramp up the learning rate for this many updates.
        min_lr_ratio=0.1,  # Set the decay floor relative to each group's peak.
    ),
    max_grad_norm=1.0,  # Clip the global gradient norm before the update.
    seed=42,
    dump_folder="/outputs/kimi-pretrain",
    last_save_model_only=False,  # Keep optimizer and loader state for recovery.
    logging=logging,
)

if __name__ == "__main__":
    from titaninfra import OfflineTrainer

    result = OfflineTrainer(model=model, train=train, streams=streams, hf_ckpt_path=hf).run()
    print(result)
```

```bash
torchrun --standalone --nproc-per-node=4 train_pretrain.py
```

**Choose precision by purpose.** `dtype` selects BF16 mixed-precision
computation. `param_dtype` keeps the master weights in FP32 so small updates
can accumulate. `train.optimizer.state_dtype` separately controls the two AdamW
moment buffers. If memory is tight, first try a shorter sequence. Changing
precision also changes numerical behavior, so compare loss and gradient
norms on the same batches before a long run.

**Try a short run first.** Set `steps=10`, `scheduler.warmup_steps=2`, `MetricsConfig(interval=1)`
and `CheckpointSchedule(interval=5)` in a fresh output directory. Check that the loss and
gradient norm stay finite and that step 5 is saved. A shorter `seq_len`
reduces activation memory but also reduces the input capacity of each update.
Start the full run in another directory to avoid resuming the trial.

## 3. Complete SFT recipe

Save as `train_sft.py`. Use text-only conversations in `/data/sft.jsonl`.
Use plain text for the user and assistant turns. Leave out images, tool
calls and separate thinking blocks. The native encoder supplies the chat
boundaries and assistant labels.
With `FULL_SAMPLE`, 8,193 encoded tokens fit in 8,192 input positions.
The last token is a prediction target only. The loader skips longer conversations in full.
Grain aligns the cumulative budget to whole rows, targeting `4 × 8,192 = 32,768` nonpadding inputs per update. Provide enough conversations for 1,000 steps.

```json
{"messages":[{"role":"user","content":"2+2?"},{"role":"assistant","content":"4"}]}
```

```python
from titaninfra.config import (
    AdamWConfig,
    CheckpointSchedule,
    CosineSchedulerConfig,
    LoggingConfig,
    MetricsConfig,
    ModelConfig,
    PackStrategy,
    StreamConfig,
    TrainConfig,
)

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
    compile=False,  # Keep Kimi-VL defaults. FlexAttention compiles separately.
)
# The Kimi message encoder inserts role boundaries and the assistant stop marker.
streams = [
    StreamConfig(
        family="kimi_vl",  # Use Kimi's native message and text conventions.
        tokenizer_name="kimi_vl",
        local="/data/sft.jsonl",
        stream_id="instruction-messages",
        data_type="messages",
        proportion=1.0,  # One stream with an explicit step budget.
        pack_strategy=PackStrategy.FULL_SAMPLE,
        add_bos_eos=False,
    ),
]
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
    grain_budget_policy="cumulative",  # Stay close to the token budget without splitting messages.
    shuffle_seed=42,  # Fix the draw order for reproducible replay.
    # Target four full rows of input tokens. Keep the last conversation intact.
    local_batch_size=1,  # Rows per data rank per microbatch.
    global_batch_size=4,
    seq_len=8_192,  # Maximum input positions per row, including padding.
    steps=1_000,
    optimizer=AdamWConfig(
        state_dtype="fp32",  # Keep AdamW first and second moments in FP32.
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
    ),
    scheduler=CosineSchedulerConfig(
        warmup_steps=100,  # Ramp up the learning rate for this many updates.
        min_lr_ratio=0.1,  # Set the decay floor relative to each group's peak.
    ),
    max_grad_norm=1.0,  # Clip the global gradient norm before the update.
    seed=42,
    dump_folder="/outputs/kimi-sft",
    last_save_model_only=False,  # Keep optimizer and loader state for recovery.
    logging=logging,
)

if __name__ == "__main__":
    from titaninfra import OfflineTrainer

    result = OfflineTrainer(model=model, train=train, streams=streams, hf_ckpt_path=hf).run()
    print(result)
```

```bash
torchrun --standalone --nproc-per-node=4 train_sft.py
```

**Tune the learning rate by layer.** AdamW matches regular expressions
against registered parameter names in order. At a base rate of `1e-5`,
layers 0–3 use `5e-6`, token embeddings use `1e-6` and unmatched parameters
keep `1e-5` before schedule scaling. Changing `train.optimizer.lr` scales all groups.
The first matching group wins. Omit `optimizer.layer_lr_overrides` in a
new run if you want a single rate or set `freeze_params=["vision_encoder"]`.

**Check the source before training.** This optional conversion compares exported rows with the source. Verify assistant labels separately using the [native tokenizer](api.md). Choose a
new destination. To use it, change `local` to `/data/chat.parquet`. Token lengths
and supervision still depend on the tokenizer. To fine-tune the result of
section 2, export its checkpoint as in section 7. Change only the
`hf_ckpt_path` argument in the SFT call to the exported directory.
Keep `tokenizer_path=hf` pointing at the original trusted snapshot.

```bash
python -m titaninfra.data.grain_cli convert /data/sft.jsonl /data/chat.parquet --stream-id instruction-messages
python -m titaninfra.data.grain_cli inspect /data/chat.parquet --baseline /data/sft.jsonl --baseline-stream-id instruction-messages --stats
```

## 4. CPT: mix text and messages

Edit the paths in [train_cpt.py](../assets/kimi_vl/train_cpt.py) and run it from
the repository root. Use the text schema from section 2 and the conversation
schema from section 3. The loader skips conversations longer than 4,097
encoded tokens, including the final prediction target.
The target is `8 × 4,096 = 32,768` nonpadding input tokens per update. With
`grain_budget_policy="cumulative"`, Grain keeps complete rows together. Row
counts and microbatch counts can vary. Masked prompts reduce supervision.

```python
from titaninfra.config import (
    AdamWConfig,
    CheckpointSchedule,
    CosineSchedulerConfig,
    LoggingConfig,
    MetricsConfig,
    ModelConfig,
    PackStrategy,
    StreamConfig,
    TrainConfig,
)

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
    reduce_dtype="fp32",  # Keep gradient reduction precision fixed across runs.
    fsdp_defer_gradient_reduction=False,  # Reduce FSDP gradients after each group.
    attn_backend="flex",
    attn_mask_type="block_causal",  # Isolate packed documents and conversations.
    ac_mode="selective",  # Recompute selected activations to save memory.
    compile=False,  # Keep Kimi-VL defaults. FlexAttention compiles separately.
)
# A fresh run targets a 70/30 split of nonpadding inputs across these two streams.
streams = [
    StreamConfig(
        family="kimi_vl",  # Use Kimi's native message and text conventions.
        tokenizer_name="kimi_vl",
        local="/data/raw/pretrain.jsonl",
        stream_id="text",
        data_type="text",
        proportion=0.7,  # Target share of nonpadding inputs.
        pack_strategy=PackStrategy.HARD_TRUNCATE,
        add_bos_eos=True,
    ),
    StreamConfig(
        family="kimi_vl",  # Use Kimi's native message and text conventions.
        tokenizer_name="kimi_vl",
        local="/data/raw/sft.parquet",
        stream_id="messages",
        data_type="messages",
        proportion=0.3,  # Target share of nonpadding inputs.
        pack_strategy=PackStrategy.FULL_SAMPLE,
        add_bos_eos=False,
    ),
]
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
    grain_budget_policy="cumulative",  # Stay close to the token budget without splitting messages.
    shuffle_seed=42,  # Fix the draw order for reproducible replay.
    # Target eight full rows of input tokens. Whole conversations can change the group count.
    accelerator_graph="off",  # EP=4 already requires eager execution.
    # Compare preparing all groups up front with preparing each just before use.
    preprocess_microbatch_groups_lazily=False,  # Set True for the second run.
    local_batch_size=1,  # Rows per data rank per microbatch.
    global_batch_size=8,
    seq_len=4_096,  # Maximum input positions per row, including padding.
    steps=1_000,
    optimizer=AdamWConfig(
        state_dtype="fp32",  # Keep AdamW first and second moments in FP32.
        lr=3e-4,  # Peak rate before per-group scaling.
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,  # Decoupled AdamW weight decay.
    ),
    scheduler=CosineSchedulerConfig(
        warmup_steps=100,  # Ramp up the learning rate for this many updates.
        min_lr_ratio=0.1,  # Set the decay floor relative to each group's peak.
    ),
    max_grad_norm=1.0,  # Clip the global gradient norm before the update.
    dump_folder="/outputs/kimi-cpt",
    last_save_model_only=False,  # Keep optimizer and loader state for recovery.
    logging=logging,
)

if __name__ == "__main__":
    from titaninfra import OfflineTrainer

    result = OfflineTrainer(model=model, train=train, streams=streams, hf_ckpt_path=hf).run()
    print(result)
```

```bash
torchrun --standalone --nproc-per-node=4 docs/assets/kimi_vl/train_cpt.py
```

## 5. Distributed strategies

### 5D parallelism for Kimi-VL

Read the five dimensions together. Changes to the dense mesh affect how
many processes read different data. Expert parallelism partitions the MoE
work across ranks in that mesh. See [Kimi-VL](kimi-vl-5d.md) for the layout.

| Dimension | What it distributes | Four-GPU setting |
|---|---|---|
| DP | Different rows, with model state sharded within a group and replicated across groups | `dp_replicate=1`, `dp_shard=4` |
| TP | Tensor operations within one layer | `tp=1` |
| PP | Consecutive layers across pipeline stages | `pp=1` |
| CP | Positions within a sequence | `cp=1` |
| EP | Routed experts and their tokens | `ep=4`, `ep_backend="standard"` |

The dense world size is `dp_replicate × dp_shard × cp × tp × pp`.
Here `1 × 4 × 1 × 1 × 1 = 4`. EP reuses those four ranks. Only DP and EP
span multiple GPUs. Keep TP at one because a two-way Kimi-VL TP trial
failed at the first optimizer update during QK clipping. The examples
do not establish PP or CP support for this model.

**Check accumulation.** With four DP ranks, `local_batch_size=1` and
[one microbatch per group](config.md#parallelism-and-memory), each group
holds up to `4 × seq_len` input positions. One full group reaches the Pretrain
or SFT target and two reach the CPT target. SFT and CPT use cumulative
budgets, so the actual number of complete rows and microbatches can vary by
update. In `grain.jsonl`, inspect `gas` for the microbatch count per rank
and `per_stream` for the input and supervised token counts.

### Launch with a saved plan

The [shared launcher](../../scripts/tools/launch_multinode.sh) accepts an
optional `TITANINFRA_PLAN` path. Generate the JSON from the exact recipe
you will run. Regenerate it when the recipe or allocation changes.

For pretraining and SFT, give every worker the same saved plan, including
the full set of candidate node counts. Workers compare the verified plan
digest before creating the run directory. Local paths and JSON whitespace
may differ. If a worker lacks the plan or reads a different one, check
`TITANINFRA_PLAN` and the mounted file on each node before retrying.

Suppose `train_mini.py` in the repository root uses the
[two-replica layout](config.md#plan-a-gpu-allocation-on-cpu), defines
`model` and `train` at module scope and starts training only under
`if __name__ == "__main__":`. Run the following once before submission
from the repository root. Choose a writable output directory that every
node can read.

```python
from pathlib import Path

from titaninfra.config import ClusterConfig, preflight
from train_mini import model, train

cluster = ClusterConfig(nodes=2, gpus_per_node=8, gpu_memory_gb=96)
report = preflight(cluster=cluster, model=model, train=train, node_counts=range(1, 9))
report.require_valid(nodes=2)
Path("/shared/mini-plan.json").write_text(report.to_json(), encoding="utf-8")
```

Call `report.explain(model=model, train=train, nodes=2)` before launch for the requested
values, resolved values and their sources alongside `report.summary()`. Plan version 2
fingerprints nested optimizer and scheduler settings. Regenerate older plans with the
equivalent new recipe. Preserve the archive when [reading old manifests](training-settings.md#read-an-old-manifest).

Saving the plan leaves GPU allocation to the scheduler. Request **two
nodes with eight GPUs each**. Run this command once per pod from the
repository root, using the scheduler’s node rank, rendezvous address and
GPU count.

```bash
export TITANINFRA_PLAN=/shared/mini-plan.json
bash scripts/tools/launch_multinode.sh train_mini.py
```

With `ELASTIC=1` (default) and `TITANINFRA_PLAN`, the launcher gives all
workers the same `generation` at each rendezvous. A surviving agent carries
the job’s `owner` forward. Keep training calls in the same order on every
worker. Their zero-based index is the `slot`. Check both generation and slot
in `run.json` under `elastic_membership`.

Without a plan, elastic jobs use ordinary c10d restarts. Static launches
(`ELASTIC=0`) still check a supplied plan. Neither mode can write to a
protected Grain checkpoint directory.

For elastic jobs, the entire `N:M` range must pass, including both
endpoints and every integer in between. Here `2:8` includes 3, 5 and 7,
which cannot form EP8 groups. Request a fixed size from
`report.valid_node_counts` or submit the discrete choices to a scheduler
that supports them. Check [Grain recovery](#grain-dcp) before resizing.

Compare `token_target` across planned sizes. For a [Grain restart](#6-checkpoint-resume),
pass `checkpoint=` to preflight and check the saved budget and next cursor before
resizing. A historical `full_preload` report uses `rows_per_step` instead.
Its automatic row count could change across DP sizes.

For RL, generate a [separate single-host plan](config.md#single-host-rl)
and use the launcher's `--controller` option on one host. The controller
starts the trainer and generator workers itself.

## 6. Checkpoint resume

For the examples above, follow [Grain DCP](#grain-dcp). For a new stage,
use exported weights and a fresh directory. Keep the original checkpoint
and recipe intact when moving a run between loaders.

**Historical `full_preload` recovery.** Use the original revision and load the
latest complete DCP under `dump_folder/checkpoints`. Recover the model,
optimizer, scheduler, `dataloader` and `train_state` together. A mode rename
cannot convert the loader cursor. The remaining notes apply to this old format.

For [older preload quotas](data.md#mixing-and-scheduling), keep the original
`choose` or `repeat` recipe on resume. Migrate to proportional row sampling
only in a fresh run.

Keep source contents and order, tokenizer, stream weights or quotas, shuffle settings
and seed, `seq_len`, model parallelism (TP, PP, CP, EP) and global packed rows
per update fixed. The loader rebuilds packed rows and replays prior draws.
Replay can take longer late in a run.

Resize only at a completed optimizer step. The original rows per update must
be divisible by `DP × local_batch_size × num_pp_microbatches` on the new mesh.
The quotient gives the new gradient accumulation steps (GAS). If automatic
batching would change the row count, set `global_batch_size` explicitly.
Regenerate any launch plan after changing the recipe.

- **Loader v2.** You can change DP and `local_batch_size` together. The loader
  converts the consumed global rows to the new microbatch count.
- **Loader v1.** Use the original `local_batch_size` even when changing DP.
  The checkpoint omits the original local batch size and sequence length.
  Verify both against the original recipe before resuming.

After loading both states, the runtime checks the cursor against completed
updates and cumulative input tokens, then adjusts the per-rank token count
for the new DP degree. A mismatch stops recovery. Multi-node resizing still
needs validation.

## 7. Export Hugging Face weights

After CPT finishes, run the conversion once on a host with enough CPU memory
for the model and export buffers. For a different run, change the input step
and the destination together. Use the same tokenizer and configuration as
the source run. Keep the DCP for training recovery.

```python
from titaninfra import to_hf

to_hf(
    dcp_path="/outputs/kimi-cpt/checkpoints/step-1000",
    output_path="/exports/kimi-vl-cpt",
    model_name="kimi_k2_7/Kimi-VL-A3B",
    hf_assets_path="/models/Kimi-VL-A3B-Thinking",
    export_dtype="bfloat16",
    max_shard_size="5GB",
)
```

**Keep the original tokenizer.** The export copies standard configuration
files but omits the Kimi tokenizer files `tiktoken.model` and
`tokenization_moonshot.py` from the snapshot root. Supply the original
tokenizer directory separately when loading these weights.

Use `from_hf` to import HF weights into DCP. See the [API reference](api.md).

## 8. Native RL (GRPO and PPO)

Import `ModelConfig`, `TrainConfig`, `RLConfig` and the algorithm settings from
`titaninfra.config`. Import the controller with `from titaninfra import RLTrainer`
and its result type with `from titaninfra.rl import RLResult`. The controller collects messages, scores
responses, updates the policy and publishes it to the serving replicas.
Omit `train.data_loading` for both GRPO and PPO. Rollout batches reach the
trainer directly. `environment.dataset` and `dataset_kwargs` select the tasks.
See the [RL settings](rl-settings.md) for the supported combinations of GRPO,
PPO, expert replay, scheduling and recovery.

The recipes under [examples/rl/](../../examples/rl/) — from
[kimi_math.py](../../examples/rl/kimi_math.py) to
[kimi_ppo.py](../../examples/rl/kimi_ppo.py) and
[kimi_if.py](../../examples/rl/kimi_if.py) — are import-safe and construct
their frozen configuration on CPU; only configuration construction is
supported on CPU. See the [RL guide](rl.md) for the full contract.

## Grain compatibility notes

Apply these checks only to the models and layouts listed. The Kimi-VL AdamW
examples use exact text budgets and cumulative message budgets. Support for
calibration, validation streams and elastic resume must be checked separately.

**Check the worker before scaling up.** For dense Qwen3, compare the
[fused activation](config.md#kernelconfig) with the native activation on
the same Grain rows, using FlexAttention and `tp=pp=cp=ep=1`. Match the
saved or recomputed projections. The CPU checks cover planning, collated
labels and the bound layer policy. Verify forward loss and gradients on
CUDA before comparing training speed.

For [dense TP or PP](config.md#parallelism-and-memory), start with AdamW
and unweighted text. Small Gloo controls exercise partitioned components.
They do not establish full training or recovery on the requested GPU mesh.
For [Kimi K3 DistMuon](config.md#optimizer-and-lr-scheduling), keep the exact
text budget and native tokenizer. Check the optimizer groups and saved
backend separately from [cursor continuity](data.md#choose-how-to-load-training-data).

### Grain block metrics

For Qwen3 Grain message training and fixed message validation, use the [Grain logging example](config.md#profilingconfig) with `TrainConfig.logging.diagnostics`. CPT pretraining targets count as `text`.

Each train log window and validation pass sums across microbatches and DP ranks. `loss_block/tool_use` is mean unweighted CE; `tokens_block/tool_use` and `token_ratio/tool_use` give counts and fractions. `loss_contribution/tool_use` divides the weighted sum by all valid targets in the window. Other groups: `thinking`, `text`, `stop`. Validation keys start with `eval_`. Empty groups omit CE.

## Grain chunked CE

The dense Grain SFT profile with Flex and world DP supports chunked CE. Eight chunks split an 8,192-position microbatch into groups of 1,024 positions.

TorchTitan keeps the output head on `ChunkedLossWrapper`. For weighted streams the inner `WeightedCELoss` applies token weights. Training divides the summed CE by the global valid-label count for the update. Validation sums the CE numerator across batches and ranks before dividing by the total valid validation labels. Weights scale the numerator only.

Keep `chunked_loss` and the enabled `loss_num_chunks` fixed across DCP resume. This recipe excludes MoE/EP, Inkling and images.

## GPT-OSS 20B Grain text

Use `gpt_oss/20b_titaninfra` on two ranks (`dp_shard=2`, `dp_replicate=tp=pp=cp=ep=1`), Flex `block_causal`, BF16 parameters and compute, full activation checkpointing and `compile=False`. Use MuonAdamW with `muon_gather_mode=False` and `muon_include_router=False`. Set `grain_budget_policy="exact"`, `grain_end_policy="infinite"`, local/global batch 1/2, sequence length 4096, 30 steps and shuffle seed 42. Keep `dump_folder` separate from the HF checkpoint and input.

Point one local `text` stream at raw JSONL or a complete RecordV1 bundle. Use `family=tokenizer_name="gpt_oss"`, `proportion=1.0`, `hard_truncate` and `add_bos_eos=True` with the checkpoint tokenizer. BOS and EOS occur once per document, including across row boundaries. Only the two-rank CPU/Gloo input path has been verified.

## Grain CP SFT

The standard Grain path uses registered dense Qwen3 or Qwen2.5 models with Flex and world DP (`tp=pp=cp=ep=1`), with AdamW or MuonAdamW. Use `block_causal` for packing or explicit `no_pack` for causal. The table lists all experimental CP message SFT configurations. Small CPU/Gloo tests cover sharding, accounting and recovery. GPU training, DeepEP communication and distributed checkpoint recovery on 16 or 32 ranks still need validation.

The CP profiles below require a single local RecordV1 message bundle, full-sample packing, a cumulative budget, a local tokenizer and Flex block-causal attention. All use eight DP shards, one replica and TP=PP=1. They exclude media, validation streams, LoRA, MTP, expert bias schedules and chunked CE.

| Model | CP / EP | Global / local batch | `seq_len` | Stream quota or steps | Optimizer |
|---|---:|---:|---:|---|---|
| `qwen2_5/32B-Instruct_titaninfra` | 4 / 1 | 64 / 4 | 4–36864 | `repeat=10` | AdamW |
| `qwen3/30B-A3B_titaninfra` | 2 / 8 | 32 / 4 | 32768 | `repeat=2` | AdamW |
| `qwen3/30B-A3B_titaninfra` | 4 / 8 | 96 / 6 | 32768 | `repeat=3` | MuonAdamW |
| `qwen3/30B-A3B_titaninfra` | 4 / 8 | 96 / 6 | 32768 | `proportion=1.0`, `steps=50` | MuonAdamW |

For dense CP4 set `compile=False` and use a sequence length divisible by four. Both MoE layouts require `ep_backend="deepep"`, `compile=True` and `ac_mode="selective"`. Keep the default top-8 router, leave `moe_top_k`, auxiliary loss and load-balancing coefficients unset, and do not freeze expert bias.

Both MoE CP4 rows (Math Agent and Agentic Think) also require `dtype="bf16"`, `param_dtype="fp32"`, `shuffle=True`, `shuffle_seed=9176`, `muon_gather_mode=True`, `muon_include_router=True` and `muon_min_ndim_size=4096`. Supply the other required Muon fields explicitly. Set `add_bos_eos=False` and `sft_mask_mode="auto"` on the stream; omit `message_mask` and `thinking_scale`.

For the first three rows set `grain_end_policy="strict"` and omit `steps` to derive the horizon from all selected trajectories. For the last row use `grain_end_policy="infinite"` without `repeat` or `choose` to complete 50 steps across epochs. Each update takes the whole-row prefix closest to the [cumulative target](data.md#choose-a-budget-for-your-data). Only eight logical DP coordinates own data. World size is DP × CP; EP partitions experts within that world. Padding in short rows and dummy slots contributes neither shifted inputs nor routing tokens. Each CP shard contributes loss once. Weights scale the numerator; the denominator counts globally valid labels (`!= -100`).

### Two-phase Grain SFT (CP1)

The separate CP1 profile uses eight DP shards and DeepEP EP8 on
`qwen3/30B-A3B_titaninfra`. Its AdamW schedule uses a global batch of 32,
a local batch of one and a width of 36,096. During the first 100 updates,
the learning rate stays at zero while AdamW moments advance. This model
has no expert bias feedback. Update 101 begins the independent three-pass
message quota and its warmup. Full resume restores both data cursors,
the shared optimizer and the scheduler.

## Grain DCP

Give each job its own checkpoint directory on shared POSIX storage. Verify
cross-host `flock` on the actual mount. Grain stages shards privately, then
checks the writer and parent under lock before publishing `.metadata`.
Keep `.grain-commit.lock` and `.grain-writer.json` intact. If the lock is busy
or the parent changes, stop the old writers and verify the latest complete
checkpoint before retrying. Two-host recovery and resizing still need validation.

- **Automatic restart.** The first restore must match any step pinned by
  the plan. A later generation with the same owner, plan and slot may load
  a newer FULL checkpoint in the same directory if its history proves
  descent from the pinned receipt and step. `TORCHELASTIC_RESTART_COUNT`
  is local to each agent and cannot authorize a later step.
- **New job.** Replacing all agents creates a new owner even with the same
  `JOB_ID`. Stop the old writers. To reuse a protected directory, relaunch
  with `ELASTIC=1` and a new plan approving the latest committed FULL
  checkpoint in that directory as the exact parent. For its trusted step directory `path`, use
  `titaninfra.checkpointing.grain` to obtain `receipt = verify(path, full=True)`
  and `data, info = header(path)`. Pass
  `checkpoint={"data": data, "info": info, "receipt": receipt}` to `preflight`.
- **Writer changed without a commit.** If no checkpoint matches the
  recorded writer, choose a fresh `dump_folder`. Set `resume_from` to the
  last verified source root and replan. If no checkpoint exists, start
  from the original inputs. Read-only recovery (`train.logging.save_weights=False`)
  never claims write access.

The saved `weighted` flag applies only to training, including older weighted text runs. Validation uses weighted loss only when its own streams include messages, both before and after resume.

Full Grain resume preserves legacy `pad=0`. Other saved padding IDs must match the tokenizer.

Local text and message GrainLoader state binds each ordered stream digest. Switch to a complete [RecordV1 bundle](data.md#recordv1) with the same origin, split, stream ID, processor and recipe. Legacy states without digests require original sources. Validation has its own cursor. Cross-format testing covers CPU loaders; full GPU DCP recovery needs separate verification.

The experimental Grain MoE text profiles for `qwen3/30B-A3B_titaninfra` cover
two DP ranks with local experts or standard EP2, and eight DP ranks with
local experts or DeepEP EP8. Both require complete hard-truncated text rows
under `exact` with `grain_end_policy="infinite"` for either a single source or a mix. Their optimizer, attention and checkpoint
requirements are specific to those layouts.

On Grain profiles that support validation, training and validation bind
tokenizers independently. Validation restarts in source order and repeats to
its configured limit, independently of training quotas and shuffling.

- Set `async_checkpoint="disabled"`, `last_save_model_only=False`, `last_save_in_hf=False`, leave `exclude_from_loading` empty. Use `enable_first_step_checkpoint=True` to test access and `ckpt_interval` for periodic saves. One job writes each shared POSIX destination. All ranks need read/traverse access and permission to create and rename there. Budget space for full model, optimizer, LR, RNG, train and loader state, staging copies and retained steps; hashing and synchronous publication add I/O.
- For supported Qwen3 `hard_truncate` text recipes with eight data-parallel ranks, use the same position scheme on every rank and across restarts. `causal` counts positions across the entire row. EP8 also supports `block_causal`, which resets positions at document boundaries. Both the loader and FULL resume reject a mismatch before fetching a batch. Older checkpoints cannot distinguish the two schemes and are read as `block_causal`. If the old run used continuous positions, start a new `causal` run in a fresh directory and load only the weights.
- `train.grain_checkpoint_hash_workers` controls concurrent readers for full Grain checkpoint verification. It accepts an integer from 1 to 8, defaults to 4 and uses at most one reader per shard. Measure both reader counts on the same checkpoint in both orders. Page-cache hits can shorten the second pass. Each pass still checks every shard.
- Grain MoE FULL checkpoints record the expert parallel degree whenever `ep > 1`. Resume with the same degree. A missing `expert_parallel_degree` is treated as EP1, so a legacy checkpoint without this field cannot resume as EP8.
- On Grain FULL resume with `MuonAdamW`, `muon_gather_mode=False` requires the same DP degree and the same shard count per replica. With `muon_gather_mode=True`, Muon updates full 2D matrices and DP may change if all other resume checks pass. CUDA results need not match byte for byte.
- Grain selects the latest `checkpoints/step-N` with `.metadata` under `dump_folder` and checks it against the plan when supplied. Keep the same logical recipe, tokenizer, snapshot, horizon and shifted budget. Changing DP size or local batch changes placement and GAS; `global_batch_size=-1` reuses the saved target. A conflicting explicit budget fails. Restore the original settings or start a new output with weights only.
- For migration set `resume_from="/shared/old/checkpoints"` and a fresh `dump_folder`. Even a `step-N` argument selects the latest sibling. A populated destination must match or descend from that source and takes precedence.
- When a FULL checkpoint records an elastic writer, Grain reads it from the source until the first local save. The destination manages its own writer. Keep the source unchanged and accessible while `resume_from` points to it, including on retries. After verifying the first local FULL checkpoint, you can omit `resume_from` on a new launch and regenerate the plan against that checkpoint.
- Only without a selected resume does `initial_load_path` override `OfflineTrainer(..., hf_ckpt_path=...)`. For HF set `initial_load_in_hf=True`; for DCP use `False` and a root or exact step. Use `initial_load_model_only=True` for compatible legacy weights in an empty run; step zero is a seed. Full Grain resume requires an intact transaction including `READY`.
- Audit `logs/<stage>/*/attempt-*/grain.jsonl` for `gas`, `per_stream`, `occurrences`, `exclusions`, `pending`, `spans`, padding, skew and plan digests. Reconcile admitted = trained + pending + dropped. Use `titaninfra.tools.training_checks.check_checkpoint_dir(root, checkpoint_format="grain", expected_next=expected_next)` on a checkpoint root. For nonterminal steps obtain the next-plan evidence independently from matching replay, never from the checkpoint under test; omit it at the end.
- New committed events and DCP `steps.jsonl` store source snapshot digests by stream in `coordinates.sources`. Each `rows` entry is `[stream_id, slices]` in global packing order; its row ID is `first_row` plus the zero-based index. Each slice `[epoch, ordinal, index, start, stop]` identifies the epoch, draw ordinal, source record index and half-open range `[start, stop)` in the encoded document before shifting. Includes complete messages; excludes prefetch and dummy rows. Older logs may lack coordinates.

For example, if the latest checkpoint under the target root is `step-2`, use one `grain.jsonl` from an independent uninterrupted run with the same recipe, snapshot and seeds. Two updates have completed, so the next zero-based event is 2. Substitute your paths:

```python
import json
from titaninfra.data.grain_packing import digest
from titaninfra.tools.training_checks import check_checkpoint_dir

with open("reference/grain.jsonl", encoding="utf-8") as log:
    event, = (e for e in map(json.loads, log) if e["step"] == 2)
expected_next = digest([event[k] for k in ("step", "plan_digest", "row_hashes", "per_stream")])
check_checkpoint_dir("interrupted/checkpoints", checkpoint_format="grain", expected_next=expected_next)
```

For a terminal checkpoint use a separate check: `check_checkpoint_dir("finished/checkpoints", checkpoint_format="grain")`.

## Inkling 2 Mini

The Mini recipes read the expert count and learning-rate rules on CPU.
Use `loop.num_experts` to choose an expert parallel degree that divides both
the local GPU count and the expert count. Pass `loop.layer_lr_overrides` as the optimizer’s
`layer_lr_overrides`. Set `loop_lr_multiplier=None` to omit the shared-layer rule.

```python
from titaninfra.config import inkling2_loop_settings

loop = inkling2_loop_settings("Mini", loop_lr_multiplier=0.5)
```

The [Python SFT recipe](../../recipes/inkling2_mini/sft.py) uses AdamW and
freezes the vision encoder. It applies `train.optimizer.layer_lr_overrides` once to each
shared parameter in layers 6–17. Gradients from all three visits contribute to one update at half the scheduled rate.

The [command-line example](../../examples/inkling2_loop.py) has separate
options. Its `--router-lr-multiplier 0.3` gives gates 0.3 times the scheduled
rate outside the loop and 0.15 times inside. Both multipliers must be finite
and positive. `--freeze-router` takes precedence and freezes only the gate
weights. The model controls expert bias separately. Use `--legacy-unscaled-loop` for
old unscaled schedules. Keep the same groups and freeze settings on resume.

### DeepEP v2

In the [Mini recipes](../../recipes/inkling2_mini/README.md) for pretraining,
SFT and GRPO, change only `ep_backend="standard"` to `ep_backend="deepep"`
in `ModelConfig`. Keep `tp=cp=pp=1`. The recipes set `ep` to the greatest
common divisor of the resolved `dp_shard` and the expert count (128).
DeepEP requires `ep>1`. With eight shards and EP8, each rank owns 16 experts
per layer. For GRPO, keep ordered expert replay (R3) enabled and leave
`inkling2_pre_w2=False` in `RLConfig`.

Each worker needs CUDA, an SM90 or newer GPU, DeepEP v2 and NCCL GIN.
When logging is enabled, check `deepep_execution` for the expected
`ep_group_ranks` and `dispatcher="GroupUniformDeepEPTokenDispatcher"`.

**Check precision.** Standard EP applies router scores after the expert output
projection (W2). DeepEP applies them before W2, which can change BF16 rounding.
Compare loss, gradients and updated weights on identical batches. For GRPO,
match the ordered expert IDs and [compare log probabilities for the same actions](rl.md#train-and-rollout-precision).
Test deterministic restart separately on the same backend and mesh.

**Measure useful tokens/s per GPU.** Match hardware, mesh, initial weights,
optimizer, token budget and checkpoint cadence. After warm-up, count valid
labels (`grain/window_labels`) once per Grain logging window or effective
action tokens (`train/num_loss_tokens`) once per GRPO update. Divide the
global total by elapsed wall time in seconds and GPU count.
Mini DeepEP is experimental. End-to-end training, recovery and speedups
remain unverified.

### DistMuon for text SFT

The [Mini SFT recipe](../../recipes/inkling2_mini/sft.py) uses **DistMuon**. Keep the [AdamW recipe](../../recipes/inkling2_mini/sft_adamw.py) for existing runs and separate comparisons.
A separate two-update EP8 comparison on eight GPUs
measured negative log-likelihood on 20 answer tokens from general questions.
It increased by 0.132 nats per token with TitanInfra and 0.120 with TorchTitan.
Both exceeded the 0.02 limit for this small sample. Longer-run stability,
quality and any sustained speedup remain unverified.

1. Copy [`sft.py`](../../recipes/inkling2_mini/sft.py) to `recipes/inkling2_mini/distmuon_sft.py`. Keep its imports and model settings, including `freeze_expert_bias=True` and `ep_backend="standard"` for this baseline. Set `hf` to the converted floating-point Mini directory without `vocab_override.json`.
2. In the single `StreamConfig`, set `local` to a text-only `messages` Parquet file such as `"/data/chat.parquet"` or a Parquet RecordV1 bundle. Keep `full_sample`, `add_bos_eos=False` and no `resolution_policy`. Each conversation must fit in `seq_len + 1` tokens before shifting.
3. Replace the copy from `logging = LoggingConfig(` to the end with the code below. Choose a fresh `dump_folder` visible to every rank. Use 512 or 1,024 positions to reproduce the short run. For other widths, check the [Mini DistMuon constraints](config.md#mini-distmuon). Leave QK clipping and `vision_training` unset.

```python
from titaninfra.config import DistMuonConfig

logging = LoggingConfig(
    metrics=MetricsConfig(interval=1),
    checkpoint=CheckpointSchedule(interval=1, keep_latest_k=2),
)
base_lr = 5e-6
train = TrainConfig(
    grain_budget_policy="cumulative",
    grain_end_policy="infinite",
    seq_len=512,
    local_batch_size=1,
    global_batch_size=8,
    steps=2,
    scheduler=CosineSchedulerConfig(
        warmup_steps=1,
        min_lr_ratio=0.1,
    ),
    seed=42,
    deterministic_training=True,
    shuffle=False,
    shuffle_seed=42,
    chunked_loss=True,
    loss_num_chunks=8,
    freeze_params=["vision_encoder"],
    optimizer=DistMuonConfig(
        layer_lr_overrides=loop.layer_lr_overrides,
        state_dtype="bf16",
        lr=base_lr,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        muon_lr=base_lr,
        muon_momentum=0.95,
        muon_nesterov=True,
        muon_ns_steps=5,
        muon_ns_dtype="bf16",
        muon_weight_decay=0.01,
        muon_min_ndim_size=4096,
        muon_scale_factor=0.2,
    ),
    max_grad_norm=1.0,
    logging=logging,
    dump_folder="/runs/mini-distmuon",
    tokenizer_path=hf,
    initial_load_path=hf,
    initial_load_in_hf=True,
)

if __name__ == "__main__":
    preflight(model=model, train=train, cluster=cluster).require_valid()
    from titaninfra import OfflineTrainer

    OfflineTrainer(model=model, train=train, streams=streams).run()
```

Run the [shared launcher](../../scripts/tools/launch_multinode.sh) once per
pod from the repository root. With eight GPUs on one host the recipe uses
one DP replica, eight shards and EP8. Two four-GPU pods give HSDP 2×4
and EP4. The adapter accepts only these layouts. Check multi-host performance and recovery separately.

```bash
bash scripts/tools/launch_multinode.sh recipes/inkling2_mini/distmuon_sft.py
```

These eight explicit Muon settings select the Mini matrix policy. The adapter supplies `muon_gather_mode=True` and `muon_include_router=False`. W13 gate and up projections receive separate updates. Shared loop layers accumulate gradients into one update per physical weight. AdamW handles the remaining trainable parameters, including routers.

This recipe runs eager BF16 Newton–Schulz on `"titaninfra"`. Omitting `dist_muon_compile_ns` has the same effect as `False`. For a separate eager BF16 reference, set `dist_muon_ns_backend="torchtitan"`. Only Mini EP4 on `"titaninfra"` can use `dist_muon_compile_ns=True`, with optional `muon_ns_inductor_deterministic`. See [Mini layouts](config.md#mini-distmuon) for precision options and [Mini GRPO](rl-settings.md#mini-distmuon) for rollout training.

Check both updates for finite loss and gradient norms. For a [restart](#grain-dcp)
comparison, choose a fresh `dump_folder` and point `initial_load_path` at the
original `checkpoints/step-1`. Set `initial_load_in_hf=False` and
`initial_load_model_only=False`. Leave `resume_from` unset because it can
select a later step. Keep the mesh, input, backend, optimizer groups and
two-step schedule fixed. Compare the second update with the uninterrupted
run. To change optimizer or backend, load only model weights and start a new schedule with fresh optimizer state.

### Vision settings for AdamW

For the command-line example, `vision-sft` accepts the following
`train.vision_training` setting to train only the connector in the vision stack.

```shell
--vision-training '{"backbone":{"freeze":true},"connector":{"lr_multiplier":0.25}}'
```

The connector receives one quarter of the scheduled base rate. Mini
places it inside the vision encoder. The layout can also describe a
separate projector. In SFT an omitted group remains trainable with a
multiplier of 1. Multipliers must be positive and finite. An explicit
freeze excludes a group from updates, optimizer state and clipping.
Use these controls independently of `freeze_params` and keep language
LR rules disjoint from the two vision groups. Changing groups starts
a new optimizer schedule. Resume a full Grain checkpoint with the same
settings. In RL, both vision groups remain frozen and requests to train
either group are rejected pending weight-publication verification.

In the command-line example, `--freeze-vision-encoder` freezes the full tower
and its merger for message SFT. The Python SFT recipe already sets
`freeze_params=["vision_encoder"]`. Clear that field before setting
`vision_training` on an AdamW run. A frozen tower still participates in
the forward pass. On a `vision-sft` stream you can set
`image_budget` as below. The window includes text, image markers and the
answer. The adapter rejects a whole sample if any view cannot fit while
preserving its aspect ratio.

```python
from titaninfra.config import Inkling2ImageBudgetConfig, ResolutionPolicy, StreamConfig

budget = Inkling2ImageBudgetConfig(
    min_side=40, max_side=4096, max_tokens_per_image=1024, max_tokens_total=2048
)
stream = StreamConfig(
    local="/data/messages.parquet", family="inkling2_loop", tokenizer_name="inkling2_loop",
    data_type="messages", pack_strategy="full_sample", add_bos_eos=False,
    resolution_policy=ResolutionPolicy(min_pixels=1, max_pixels=4096**2),
    image_budget=budget,
)
```

`StreamConfig.image_budget` defaults to `None`, preserving existing serialization
and encoding. The example uses Mini's default limits. For
[Kimi-VL, including Thinking-2506](data.md#kimi-vl-image-preprocessing), use `ImageBudgetConfig`,
`ResolutionPolicy()` and manual masking. Both models require complete `messages`
with `full_sample` or a [supported finite `no_pack` training stream](data.md#choose-a-budget-for-your-data).
Grain reserves space for the full reply and stop marker within the unshifted
`seq_len + 1` tokens. RL training does not support this budget.

[RL preparation](rl.md#inkling-2-mini-experimental) uses the same floating-point conversion. Text rollout is experimental; image rollout remains gated.

The [Mini training recipe](../../examples/inkling2_loop.py) uses the dedicated `inkling2_loop/Mini` family. The [released checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini) has 24 physical layers. Layers 6–17 share weights across three fixed passes. Each pass starts from the same prefix; passes two and three read the previous pass through separate Q, K, V, and MLP gates. This gives 48 layer visits per token, one final cross-entropy loss, and gradients through all three passes. `thinking_intent.effort` sets a reasoning prompt; the checkpoint configuration sets the pass count.

Run the [converter](../../scripts/tools/convert_inkling2_loop.py) in a separate `transformers==5.25.0` environment. It keeps the original FP32 scales while decoding NVFP4 experts in the first 20 layers and MXFP8 experts in the last four. The floating-point HF directory includes the vision tower, tokenizer, chat template, and processor. `mtp.safetensors` contains a separate drafter. Use new or empty directories outside the input trees for conversion and export.

```bash
hf download thinkingmachines/Inkling-2-Mini --revision 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c --local-dir /models/mini-raw
python scripts/tools/convert_inkling2_loop.py /models/mini-raw /models/mini-hf
```

### Read-only Grain data check

The [CLI example](../../examples/inkling2_loop.py) defaults to `train.seq_len=32768`
for scratch training, continued pretraining, text SFT, vision SFT and data
preflight. Its `--check-data` command checks the CLI recipe only. It does
not load edits from the Python DistMuon recipe above. The CLI derives the
mesh from the `torchrun` world size. On eight ranks, fresh Mini jobs use
one eight-way shard group and EP8 at all sequence lengths. Each rank
owns 16 complete experts per MoE layer. For the historical two-group
layout use `--dp-shard 4 --ep 4`. To reproduce an eight-way shard group
with EP4 use `--dp-shard 8 --ep 4`. Other sizes default to one full-world group. Use
`--dp-shard` and `--ep` for explicit overrides. EP must divide both the shard
degree and the 128 experts. The historical four-rank pretraining and SFT
defaults are EP2 and EP4 respectively. Replicated vision SFT requires
`--freeze-vision-encoder` or explicit `--vision-training` controls.

With `global_batch_size=-1`, Grain derives the initial input budget from
sequence length, DP width, local batch size and pipeline microbatches. For
Mini at 32K with one row per rank, four ranks target 131,072 real input
tokens and eight ranks target 262,144. EP shares those ranks and contributes
no additional data replicas.

Restoring a Grain cursor reuses its saved target. An explicit
`--global-batch-size` must reproduce that target. In the 32K CPU/Gloo
check, restoring one DP8 cursor on 1, 2, 4 and 8 ranks yielded the same
21 packed rows, 255,339 inputs and 53,760 labels. The four layouts used
21, 11, 6 and 3 accumulation waves respectively. Full DCP continuation
still requires a compatible model and optimizer topology.

On `--resume-step`, a sealed Grain checkpoint supplies the width, budget
policy and optional trim alignment. Explicit values must agree. At the same
DP size the recipe also inherits the saved shard and EP degrees when present.
Older eight-rank checkpoints without a mesh hint retain the two-group default.
Specify the original `--dp-shard` and `--ep` for a custom legacy run. For an
unsealed 2,048-token checkpoint, pass `--seq-len 2048` explicitly.

For ordinary Mini AdamW SFT, `--grain-trim-alignment 128` opts into trimming
the padding shared by all ranks at the end of each microbatch. The alignment
must be a multiple of 128, divide `seq_len` and be divisible by `loss_num_chunks`.
Use one row per rank and block-causal FlexAttention. Each rank derives the
same rounded width from the full plan, including ranks with an empty row.
The plan, data cursor and global loss and routing counts stay fixed. Changed
execution shapes can affect floating-point results. Compare
`grain/window_slots` and `grain/window_executed_slots` alongside effective
input and supervised token throughput. Omit the option for full-width
execution on a fresh run.

For fused Grain AdamW, `train.optimizer.adamw_moment_cpu_offload_fraction` or
`--adamw-moment-cpu-offload-fraction` sets the share of local first and
second moments held in pinned host memory. The range is 0 (default, all
on device) to 1 (all on host). Each optimizer rounds up to whole parameters,
including the separate loop group. Leave FSDP CPU offload disabled. Start
with the smallest share that fits. Check host memory and step time as
the GPU reads and writes those moments over the host link. For large
tensors append `pinned_max_round_threshold_mb:1` to `PYTORCH_ALLOC_CONF`
before launching. A new process uses the configured fraction for that run.

From the repository root, point `--hf-path` at the local Mini tokenizer and `--data` at a local Grain source. `--check-data` runs `check_streams()` with the launched CPU ranks using Gloo. Omit `--output`. `--resume-step` is unavailable during preflight.

Preflight needs only the tokenizer and data. It builds the training recipe’s TorchTitan `Trainer.Config`, creates the tokenizer and data loader from it, and binds the training steps and warmup to the loader’s actual per-step token budget. The recipe checks context length, EP settings and expert bias freezing; an over-limit `--seq-len` fails before the first batch.

The following small previews explicitly use 2,048 tokens. Omit
`--seq-len 2048` to preview the 32K training recipe on its actual data.

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py pretrain --check-data --hf-path /models/mini-hf --data /data/text.jsonl --seq-len 2048
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py sft --check-data --hf-path /models/mini-hf --data /data/chat.jsonl --seq-len 2048 --grain-budget-policy cumulative
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py vision-sft --check-data --hf-path /models/mini-hf --data /data/vision-chat.jsonl --seq-len 2048 --grain-budget-policy cumulative
```

For a complete RecordV1 bundle, pass its directory (e.g. `--data /data/vision-chat.lance`) containing `manifest.json`. The check inherits `stream_id` and `split`.

When converting a raw file, pass its stream ID explicitly to reproduce the shuffle order with the same seed and recipe. For example, the check uses `vision-chat.jsonl` for `/data/vision-chat.jsonl`, while conversion defaults to `default`.

```bash
python -m titaninfra.data.grain_cli convert /data/vision-chat.jsonl /data/vision-chat.parquet --stream-id vision-chat.jsonl
```

The example uses `sft_mask_mode="auto"`: positive assistant message weights become 1 and zero stays zero. Explicit block weights still scale content. EOS inherits the resolved message weight.

- `scratch` and `pretrain` check 20 steps of `text` with `hard_truncate`. Mini has no BOS and appends EOS `200006` once per document. `sft` checks 15 steps of text-only `messages` with `full_sample`; each conversation must fit in `seq_len + 1` tokens before shifting.
- `vision-sft` checks 15 steps of `full_sample` image conversations. Use local Parquet or Lance with `messages`: include a user `image` block with binary `source.type="bytes"` and raw image bytes in `source.data`, a text prompt and an assistant reply. JSONL is text-only. Allow room for the expanded image positions before shifting. Compare `images` (image occurrences) with `image_tokens` (expanded image positions). Image positions count toward `inputs` and stay masked. `labels` counts valid targets; `weight` sums their effective weights.
- Choose a sequence length divisible by 8. The default `exact` policy requires the resolved budget of real, non-padding inputs each step. The four-rank example at 2,048 targets 8,192 per step: 163,840 over 20 steps or 122,880 over 15.
- Both `sft` and `vision-sft` support [cumulative budgeting](data.md#choose-a-budget-for-your-data) in training and preflight. They read across epochs (`infinite`) for the requested number of updates. The four-rank preview at `seq_len=2048` targets 122,880 inputs. After each completed step `g`, cumulative inputs `A` must satisfy `-1024 <= A - g*8192 < 1024`. Each rank’s actual counts must match its plan.
- Rank 0 prints JSON with zero-based `step`, per-rank `inputs` and valid `labels`, and `coordinates`. The final report includes `check_data`, `dp`, `ep`, `steps`, total `inputs`, valid `labels` and `weight` (summed loss weights, or the valid-label count for unweighted data).

The final report includes the resolved `dp`, `dp_shard` and `ep`. Preflight does not call `OfflineTrainer.run()`, load model weights or restore DCP checkpoints. GPU training and expert communication require separate validation.

For normalized text and image conversations, use separate new RecordV1 directories for the four-rank Grain checks. Multimodal Parquet/Lance messages use binary image bytes in `source.data` with `source.type="bytes"`; JSONL is text-only.

```bash
python -m titaninfra.data.grain_cli convert /data/chat.jsonl /data/chat.parquet --stream-id chat.jsonl
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py sft --check-data --hf-path /models/mini-hf --data /data/chat.parquet --grain-budget-policy cumulative
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py vision-sft --check-data --hf-path /models/mini-hf --data /data/vision-chat.parquet --grain-budget-policy cumulative
```

The `--check-data` run checks Grain input and budget accounting only. Use the [Grain DCP guide](#grain-dcp) for supported training layouts and resume requirements.
