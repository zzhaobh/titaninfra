# Inkling-2-Mini

[中文指南](../../docs/zh-CN/recipes.md) · [Installation](../../README.md#installation) · [RL runtime](../../docs/en/rl.md#runtime-environment)

Choose one file. Edit its paths and Pydantic objects in place. Run the
[shared launcher](../../scripts/tools/launch_multinode.sh) from the repository root.
These three recipes reject arguments after the script path. The launcher
forwards arguments to custom scripts that define their own command line.

Import all configuration types from `titaninfra.config`. Your IDE can show the available fields and jump to their definitions. Use `Trainer` from `titaninfra` for stream training and `RLTrainer` from `titaninfra.rl` for GRPO.

| Recipe | Edit first | Short run |
| --- | --- | --- |
| [pretrain.py](pretrain.py) | `hf`, `streams[0].local`, `train.dump_folder` | 20 AdamW updates on text, exact input budget |
| [sft.py](sft.py) | `hf`, `streams[0].local`, `train.dump_folder` | 15 AdamW updates on conversations, cumulative input budget |
| [grpo.py](grpo.py) | `hf`, `raw`, `output`, `resources`, `algorithm`, `rollout` | 2 math GRPO updates with colocated vLLM |

```bash
bash scripts/tools/launch_multinode.sh recipes/inkling2_mini/pretrain.py
bash scripts/tools/launch_multinode.sh recipes/inkling2_mini/sft.py
bash scripts/tools/launch_multinode.sh --controller recipes/inkling2_mini/grpo.py
```

These are independent runs. Use a fresh persistent directory for each
experiment. An existing Grain checkpoint in the output directory takes
precedence over the initial weights. Keep the original Python file and data
revision with each run.

## Inspect the configuration on CPU

Set `preview = ClusterConfig(nodes=..., gpus_per_node=...)` in the recipe
to the allocation you want to check. The defaults describe one Grain rank
or four logical GRPO GPUs. Importing the recipe builds the typed configuration
without reading training data, initializing CUDA or launching workers.

```python
from recipes.inkling2_mini import grpo, sft
from titaninfra.config import preflight

training = preflight(cluster=sft.cluster, model=sft.model, train=sft.train)
sampling = preflight(cluster=grpo.cluster, rl=grpo.config)
for report in (training, sampling):
    print(report.summary())
    report.require_valid()
```

At launch, the recipes derive the topology from the actual allocation.
The Grain examples use one replica per node. GRPO uses a single host and
draws one group per two GPUs. Changing the allocation can therefore
change the recipe itself. Regenerate a [saved plan](../../docs/en/training.md#launch-with-a-saved-plan)
after editing the recipe or changing its preview. For an elastic sweep,
keep the same model and training settings for every candidate, as in the
[fixed-replica example](../../docs/en/config.md#plan-a-gpu-allocation-on-cpu).

## Weights and inputs

Convert the pinned Mini snapshot in a separate `transformers==5.25.0`
environment. The following paths match the recipes. Set `hf` to the
converted directory. GRPO also needs the original packed weights at `raw`.

```bash
hf download thinkingmachines/Inkling-2-Mini \
  --revision 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c --local-dir /models/mini-raw
python scripts/tools/convert_inkling2_loop.py /models/mini-raw /models/mini-hf
```

Return to the training environment. For GRPO, cache the training shard
used by [hard_math](../../examples/rl/inkling2_mini_grpo.py) under the same
`HF_HUB_CACHE` visible to the controller.

```bash
hf download nvidia/OpenMathInstruct-2 data/train_1M-00000-of-00003.parquet \
  --repo-type dataset --revision 469216e3f46f4dacf476b382e192485ea51a143e
```

For pretraining, provide a JSONL corpus with a `text` field and enough
inputs for the full schedule. For SFT, use one complete conversation per row.

```json
{"messages":[{"role":"user","content":"What is 6 times 7?"},{"role":"assistant","content":"42"}]}
```

For image conversations, replace the `streams` assignment in [sft.py](sft.py).

```python
from titaninfra.config import ResolutionPolicy, StreamConfig

streams = [
    StreamConfig(
        local="/data/vision.parquet",
        data_type="messages",
        family="inkling2_loop",
        tokenizer_name="inkling2_loop",
        pack_strategy="full_sample",
        add_bos_eos=False,
        resolution_policy=ResolutionPolicy(min_pixels=1, max_pixels=4096**2),
    ),
]
```

Use [Parquet or Lance with binary image blocks](../../docs/en/training.md).
Inspect expanded image tokens, assistant labels and supervision weights.
The SFT recipe freezes the vision encoder.

## Kubernetes and local launch

Start the shared launcher once per pod. Mount the same code, inputs, weights
and output across workers. Keep local GPU counts uniform. The launcher
configures NCCL and node-local caches. The launcher flags `ELASTIC`, `DEBUG`
and `CLEANUP_STALE` accept only `0` or `1`. For torchrun jobs, the launcher
defaults to `1`, `0` and `0`, respectively. With `DEBUG=1`, set
`TORCHRUN_LOG_DIR` on persistent storage for torchrun logs.
Enable host-wide cleanup only on dedicated workers.

- **Pretraining and SFT** use one torchrun worker per allocated GPU.
  The launcher prefers `PET_NPROC_PER_NODE`, then `CHOGORI_VGPU`,
  `NPROC_PER_NODE`, `GPUS_PER_NODE` and finally visible GPUs.
  The shard width is `LOCAL_WORLD_SIZE`. The replica count is
  `WORLD_SIZE // LOCAL_WORLD_SIZE`. EP divides the shard and expert count.
  Three four-GPU pods give 12 data ranks, three replicas and EP4.
- **Cluster allocation** comes from `PET_NNODES`, `PET_NODE_RANK` and
  `PET_MASTER_ADDR`, with `NNODES`, `NODE_RANK` and `MASTER_ADDR` as
  fallbacks. Pod-level `WORLD_SIZE` and `RANK` also work. For an elastic
  range such as `2:4`, supply a shared leader, a unique `JOB_ID` or
  `PET_RDZV_ID` and the same rendezvous port on every pod.
- **GRPO** uses one controller on a single host. `--controller` lets
  Monarch create the worker groups. Allocate an even number of GPUs.
  `ColocatedGPUConfig(gpus=gpus, shared_gpu_memory_utilization=0.45)`
  shares each GPU between a trainer and a vLLM replica. The 45% target
  applies to vLLM. With `SyncConfig()`, replicas sleep before training
  and wake for weight updates. Keep `visual.*` on the server because
  the trainer publishes only language weights.
  Each pair of trainer ranks adds one prompt with four responses per step.
  The EP degree is the greatest common divisor of the trainer count and
  128 experts. Six ranks therefore use EP2. Check memory for the full
  training and serving workload before choosing a smaller allocation.
  The default `hard_math` pool contains eight distinct prompts.
  On eight GPUs the two updates consume all eight. Choose a larger dataset
  in `environment` for longer runs. Check for mixed rewards, eligible actions
  and a committed policy version before scaling.

## Logging and recovery

The short runs log scalars every step. The checkpoint intervals are 10 for
pretraining, 5 for SFT and 1 for GRPO. Changing `train.steps` leaves these
intervals unchanged. To change an SFT schedule, edit `logging` above `train`.
This example records loss every update, samples MoE health every 50
updates and saves weights every 500 updates.

```python
from titaninfra.config import (
    CheckpointSchedule,
    LoggingConfig,
    MetricsConfig,
    MoEHealthConfig,
    PeriodicDiagnosticsConfig,
)

logging = LoggingConfig(
    metrics=MetricsConfig(interval=1),
    diagnostics=PeriodicDiagnosticsConfig(
        interval=50,
        moe_health=MoEHealthConfig(enabled=True),
    ),
    checkpoint=CheckpointSchedule(interval=500, keep_latest_k=2),
)
```

With this schedule, compare `moe_local/loop_set_drift_0_1` and
`moe_local/loop_set_drift_1_2` every 50 updates. These rank-local curves
show the fraction of experts replaced between adjacent passes. Check
`moe_local/loop_sampled_tokens` for coverage. See the
[sampling rules](../../docs/en/training-settings.md) before comparing runs.

To skip optional monitoring while keeping the recipe's save cadence, add
`enabled=False` to its `LoggingConfig(...)` and keep `checkpoint` unchanged.
To skip only saves, use `checkpoint=CheckpointSchedule(enabled=False)`.
For GRPO, set rollout recording under `logging.rl` and resource sampling
under `logging.diagnostics.resources`. Use `config.resources` for GPU
placement and runtime budgets.

For a new Grain run, `global_batch_size=-1` uses one row per data rank.
A restart reuses the saved token budget. Use a positive row count to
compare different allocations at a fixed budget. For SFT, try
`grain_trim_alignment=128` and compare labels, weights and executed slots.

To replay a specific Grain update in a fresh directory, set
`initial_load_path` to a complete `checkpoints/step-N`,
`initial_load_in_hf=False` and `initial_load_model_only=False`.
Keep the tokenizer, data, total steps, budget and trim alignment unchanged.
For GRPO, set `train.resume_from` to a committed step with its RL sidecar.
Compare the next update against an uninterrupted run.
