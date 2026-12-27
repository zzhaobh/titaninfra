# Configuration Reference

[简体中文](../zh-CN/config.md) · [README](../../README.md) · [API reference](api.md)

## Config inspection

Import all configuration types from `titaninfra.config`. Browse the
[configuration index](../../README.md) or use IDE completion after
`from titaninfra.config import`. Start with the setting you want to change.

| Public name | What it controls |
|---|---|
| [`ClusterConfig` and `preflight`](#plan-a-gpu-allocation-on-cpu) | Node count, GPUs per node and CPU checks for proposed allocations |
| [`CompileCacheConfig`](#compilecacheconfig) | Local compiler caches and verified seeds for restarts |
| [`KernelConfig` and `FusedSwiGLU`](#kernelconfig) | Optional activation replacement for dense Qwen3 training |
| [`ModelConfig`](#modelconfig) | Model family and flavor, precision, attention, [MoE routing and loss](#moe-model-options), recomputation and parallelism |
| [`StreamConfig`](#streamconfig) | Sources, tokenization, packing, history and stream mixing |
| [`TrainConfig`](#trainconfig) | [Data loading](#choose-how-to-load-training-data), optimizer, learning rate, batch size, steps, [graph capture and preprocessing](#graph-capture-and-preprocessing), and validation |
| [`AdamWConfig`, `MuonAdamWConfig`, `DistMuonConfig`](#optimizer-and-lr-scheduling) | Parameter groups, base rates, moments and matrix updates in `train.optimizer` |
| [`CosineSchedulerConfig`, `LinearSchedulerConfig`, `SqrtSchedulerConfig`, `ConstantSchedulerConfig`](#optimizer-and-lr-scheduling) | Warmup and decay curves in `train.scheduler` |
| [`LoggingConfig`](training-settings.md) | Scalar reporting, probes, [profiling](#profilingconfig), RL records and checkpoint writes |
| [`RLConfig`](rl-settings.md#1-recipe) | Tasks, sampling, algorithm, scheduling and policy publication |
| [`StreamTrainingConfig`](rl-settings.md#streamtrainingconfig) | Timing and group counts for serial, early and adaptive gradient accumulation |
| [`GPUSet`, `PlacementConfig`, `resolve_placement`](#check-rl-gpu-ownership) | Check which GPU slots each role owns on CPU |
| [`ColocatedGPUConfig` or `DisjointGPUConfig`](rl-settings.md#5-placement) | Trainer assignments, generator replicas, per-GPU memory and sleep |
| [`VectorEnvironmentConfig`](rl-settings.md#vectorenvironmentconfig) | Simulator factory, per-GPU session capacity and batch wait for synchronous GRPO |
| [`RLGeneratorConfig`](rl-settings.md#rlgeneratorconfig) | Sampling server, context, prefix caching and deadlines |

Run this on CPU to list all 114 public names in `titaninfra.config`. The example prints the
signatures of `preflight`, `normalize_legacy_placement`, `resolve_placement` and
[`inkling2_loop_settings`](training.md#inkling-2-mini).
For each Pydantic field, it prints the
type, required status or default, and constraint metadata.
`PackStrategy` and `ScheduleMode` list their allowed values. The example
reads definitions only. It never calls a default factory, opens data,
loads weights or starts workers.

```python
from dataclasses import is_dataclass
from enum import Enum
from inspect import signature

import titaninfra.config as config


def describe(cls):
    if not isinstance(cls, type):
        print(cls.__name__, signature(cls))
        return
    if issubclass(cls, Enum):
        print(cls.__name__, [member.value for member in cls])
        return
    if is_dataclass(cls):
        print(cls.__name__, signature(cls))
        return
    for name, field in cls.model_fields.items():
        if field.is_required():
            default = "<required>"
        elif field.default_factory is not None:
            default = "<factory>"
        else:
            default = repr(field.default)
        print(f"{cls.__name__}.{name}", field.annotation, default, field.metadata)


for name, cls in sorted(vars(config).items()):
    if name in config.__all__:
        describe(cls)
```

[`EvalConfig`](public-api.md#evalconfig), [`LLMJudgeConfig`](rl-settings.md#llmjudgeconfig)
and [`TemplateConfig`, `RoleTag`, `BlockTag`](public-api.md#templateconfig) are frozen dataclasses.
Use `inspect.signature(config.EvalConfig)` for argument order and defaults. Parameters
without defaults are required. These classes accept positional arguments and support
`dataclasses.replace(obj, ...)` for edits. They have no `model_fields` or `model_validate()`.

For one type, replace the final loop with `describe(config.TrainConfig)`.
`<required>` marks fields such as `ModelConfig.param_dtype` and
`RLConfig.schedule`. `<factory>` means the default is built at construction.
A literal `None` is a declared default. Validators can require an explicit
choice even when a field declares a default. For example, the inspector prints
`200` for `CosineSchedulerConfig.warmup_steps`. You still need to set
[one warmup input](#optimizer-and-lr-scheduling). For [MuonAdamW](#muonadamw),
supply all ten matrix settings. Check the validated recipe for the values used.

**Check the complete recipe before launch.** Field metadata shows bounds
such as `ge=1` for `TrainConfig.steps` (default `100`). Other rules live
in validators. For example, `CheckpointSchedule(interval=10, keep_latest_k=2)`
requests periodic saves every ten updates and keeps two checkpoints.
Set `keep_latest_k=0` to keep all of them. Setting it to `1` fails validation.

Keep `Trainer` and `TrainResult` in `titaninfra` and `RLTrainer` and
`RLResult` in `titaninfra.rl`. See [RL settings](rl-settings.md#2-tasks)
for trusted dataset builders stored in a recipe.

See `MoEBiasSchedule` for expert bias updates and [Data formats](data.md)
for message schemas. On resume, the current recipe supplies the settings.
The checkpoint supplies weights and training state. Check [full DCP compatibility](training-settings.md#full-dcp-compatibility) before changing attention, routing or the training objective.

**Which settings belong together?** Follow [the Kimi-VL training guide](training.md)
for the complete scripts. Start with the mesh and batch sizes below. Before
a restart, review [checkpoint selection, logging and diagnostic costs](training-settings.md).
TitanInfra builds the TorchTitan v0.5.0 trainer configuration from these
objects. The [training extra](../../README.md#elastic-grain) (`.[train]`) pins
`torchtitan==0.5.0+titaninfra.grain019` and `grain==0.2.19`. Stream budgets,
the experiment archive and diagnostic schedules are TitanInfra policies.

## Validate before launch

Construct Pydantic recipes directly or pass a mapping to `model_validate()`.
Both validate defaults and reject unknown fields, including misspelled nested
keys. Invalid values and incompatible settings raise `pydantic.ValidationError`.
Use `exc.errors()` to inspect the field path (`loc`) and reason (`msg`).
Keep numeric inputs finite and use numbers for batch sizes and learning rates.
For example, `global_batch_size=0`, `lr=True` and `muon_lr="0.02"` all fail.

Use [validated copies and assignments](training-settings.md#edit-a-recipe) for edits.
For old model and training sections, only the explicit [`from_manifest` readers](training-settings.md#read-an-old-manifest)
accept the retired flags at `False` and the historical activation budget of `0.5`.

## CompileCacheConfig

Use this launch policy for the default runtimes of `Trainer` and `RLTrainer`.
It leaves `TrainConfig`, `RLConfig`, checkpoint identity and the model's
[compilation settings](#activation-and-compilation-regions) unchanged.

| Field | Default | Meaning |
|---|---|---|
| `mode` | `"auto"` | Choose `auto`, `cold`, `warm` or `off` for this job. |
| `directory` | `None` | Trusted node-local cache root. Omit to let the deployment select it. |
| `shared_directory` | `None` | Trusted read-only directory containing the seed manifest `manifest.json`. |
| `seed_sha256` | `None` | SHA-256 of `manifest.json`, supplied through an independent trusted channel as 64 lowercase hexadecimal digits. |

Use disjoint absolute paths without whitespace, symlinks or `..` components.
Keep the local root private to the account running the job (mode `0700`).

For a shared seed, `shared_directory` locates `manifest.json`. The manifest
pins the absolute path of the source artifacts. Seal a stopped, trusted
build at its final path and mount that path read-only on each consuming
node. Moving the files and manifest together leaves the original path in
the manifest. If that path is missing on a local miss, `auto` starts fresh
and `warm` fails before launch.

The runtime checks the installed TorchTitan version even when the recipe
uses the default kernels. A seed with a different or missing `torchtitan`
entry is incompatible. Rebuild it with the target stack for `warm` runs.

The [Qwen3 chat GRPO](rl-settings.md#qwen3-chat-grpo) cache identity
includes the tied weight export check. Requesting fused SwiGLU also
selects a separate workspace for the trainer and generator pair.
Changes confined to those Qwen3 checks and bindings leave the default
Kimi RL cache identity unchanged. Changes to shared trainer or generator code still
select a new workspace. If an upgrade changes the fingerprint, refresh
any `warm` seed. Native compiler checks still determine which entries
the job can use.

On PyTorch 2.16.0, shared seeds can also carry the native CUDA
FlexAttention algorithm selection table when both jobs already use
`TORCH_COMPILE_ON_ONE_RANK=1`. The launcher leaves that setting unchanged.
Sealing skips empty tables and tables containing other operators. A count
under `by_cache.inductor_selector` in `cache_receipt.json` means the worker
received a private copy. Check actual tuning calls to verify reuse.

The launcher reads `TITANINFRA_COMPILE_CACHE` as JSON via
`CompileCacheConfig.from_env()`. If unset, it preserves recognized external
cache paths, such as `VLLM_CACHE_ROOT`, and otherwise defaults to `auto`.
For reuse across jobs, choose persistent node-local storage with `directory`
or `LOCAL_CACHE_ROOT`. With neither set, the launcher checks `/dev/shm`
first. If it is unavailable, full or mounted `noexec`, it checks the
system temporary directory and then `/tmp`. Check the selected path
and available space before a large job. Temporary caches can disappear
between jobs. Start concurrent jobs in separate processes.
Keep writable compiler caches on local SSD or a sufficiently large
local tmpfs. Shared storage works best for read-only seeds and job outputs.
If `TITANINFRA_COMPILE_CACHE` is unset, a custom `TRITON_CACHE_DIR` outside
the launcher default `$LOCAL_CACHE_ROOT/triton` bypasses managed caching.
Changing `LOCAL_CACHE_ROOT` alone will leave that custom path in use.
[vLLM 0.35](https://docs.vllm.ai/en/v0.35.0/design/torch_compile/)
preserves an explicit Triton directory. For a cold comparison with
externally managed paths, give each run a fresh `TRITON_CACHE_DIR`
as well as fresh vLLM and Inductor directories. For managed launches,
select `cold` below and leave earlier caches intact.
If your launcher sets `PYTORCH_KERNEL_CACHE_PATH`, create the directory
before starting workers and check that they can write to it. If PyTorch
disables this cache, check that path separately from Inductor and Triton.

- `auto` checks local artifacts first. Supply both seed fields to try a shared copy on a miss. A rejected seed leads to a fresh workspace.
- `cold` starts in a fresh private directory and allows reuse within the job.
- `warm` requires both seed fields. Launch fails if the manifest digest, workload compatibility or artifact checks fail. A verified private copy does not guarantee hits.
- `off` isolates the job and disables persistent reuse where supported. Native tools may still write private temporary files.

Omit both seed fields for `cold` and `off`. To try a cold run without
changing the parent process, pass `env=job_env` to `subprocess.run` when
starting the job. Set it before importing compiler backends in the child process.

```python
import os

from titaninfra.config import CompileCacheConfig

policy = CompileCacheConfig(mode="cold")
job_env = {**os.environ, **policy.to_env()}
assert CompileCacheConfig.from_env(job_env) == policy
```

**To measure restart cost**, run the same recipe twice in separate
processes with `auto`. Wait for the first process to exit successfully
before starting the second. Use the same private cache root and different
output directories. Check the launch receipts for the actual source of
each run. Two `local` results can occur after CPU preparation.

**To compare two recipes** compatible with the same verified seed, use
`warm` to give each arm a private copy. Match `train.seed`, data order and
rollout seeds across arms. Check the actions and loss-token counts before
comparing throughput. Equal seeds alone cannot guarantee equal work.

**Before launch**, pass the original recipe and the intended policy to
`plan.explain(model=model, train=train, compile_cache=policy).compilation.compile_cache`.
For RL, use `rl=rl` in place of `model` and `train`. Omitting the policy here
selects `auto` regardless of the environment. `eligible_regions` lists
candidates for cross-run reuse. `pending_facts` identifies what workers
must establish, including compatibility, accepted artifacts, hits, misses,
recompilations and native builds.

**For a short run**, check one region at a time. Import `CompileCostReceipt`
and `RuntimeReceipt` from `titaninfra.planning.resolution`. Pass the
measurement through `RuntimeReceipt(rank=rank, compile_cost=cost)` as
`observed` to `plan.explain`. Construct `cost` with a `region` from the plan or one
reported in `local_compile_regions` by the worker. Set `comparable=True`
only for matched shapes, software, device layout, numerical settings and
initial caches. Include preparation and drain in the exposed setup time.

The report's `compilation.compile_cache.break_even` is true only when
`expected_calls * measured_savings_per_call_s > exposed_setup_s`.
A tie returns `False`. Missing or unmatched measurements return `None`.
This evaluates compilation even in a cold run. It does not change any
settings or confirm a cache hit.

**For managed launches**, follow `receipt=` in the `Compiler cache` log entry. In
`launch-*.json`, `environment` gives the effective backend paths for that
rank or RL controller. Match `TITANINFRA_COMPILE_CACHE_LAUNCH_ID` to the
worker records, since successive jobs can share a path.
`effective_options` records the launcher's compiler settings, including
`PYTHONHASHSEED` and `TORCHINDUCTOR_FX_GRAPH_CACHE`. An unset variable
appears as `null`, distinct from `""` and `"0"`. Older receipts without
this field cannot establish which settings workers inherited.
`source` records `local`, `seed` or `fresh`, and
`reason` explains any fallback. A launch with `source=local` reopened a
compatible workspace. Check worker counters separately for actual hits.

If `reason` contains `local ready marker truncated`, the private `ready`
file was empty or contained only the start of a valid build name. In
`auto`, the launcher leaves the old build intact, tries the configured
seed and otherwise starts fresh. Only a successful launch can publish
the replacement. No manual deletion is needed.

For managed training ranks, RL controllers
and trainer or generator actors, check `compile_cache.environment` in
`run.json`. After the process finishes, `compile_cache.events` gives its
FX and AOT deltas. A CPU rollout worker can omit this section. A missing
count is unknown.

In a complete Dynamo history window, `dynamo_guarded_compiles` counts
successful forward compilations with guards. Its subset
`dynamo_recompiles` can increase even on FX hits. Both stay unknown
when the history is unavailable or too short to cover the observation.
Under `inductor`, `select_algorithm_autotune` counts benchmark calls.
On PyTorch 2.16, `async_compile_cache_miss` counts Triton requests,
including ones that also increment `async_compile_cache_hit`.
Verify native builds separately.

The [multinode launcher](../../scripts/tools/launch_multinode.sh) defaults
to `TORCHINDUCTOR_FX_GRAPH_CACHE=0`. Triton can still reuse compiled kernels.
For an FX restart comparison, use separate directories with identical
initial tuning data. Keep `TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE`
the same in both arms and check the effective options on every worker.
An FX hit can still lead to a different reduction kernel. Compare the
selected kernels, gradients, loss and MoE routes before comparing job time.
Measure a cold start, a fresh process resuming at the same sequence length
and a new length separately. A shorter first step can leave total job time
unchanged when new shapes still need tuning. Include checkpoint loading,
saving and process shutdown in the comparison.

TorchTitan can set `PYTHONHASHSEED` when it seeds a training rank. For a
verified change, `compile_cache.environment` retains the starting value and
`compile_cache.events.torchtitan_pythonhashseed` records the value available
to new child processes. The running interpreter keeps its original hash
behavior. Check each child's own receipt for its settings and cache hits.
Any unexplained difference in managed paths, launch ID, mode or tracked
options at exit invalidates the interval with `environment_changed`.

For vLLM, look for
`vllm_compiler_cache` in the generator's native logs. It reports worker
totals at the first weight channel check before group initialization.
Check its environment separately because vLLM can change compiler options
before that check. For one worker per generator, `inductor_layout` can
identify a model-specific `rank` or `aot` directory under `VLLM_CACHE_ROOT`.
This records where the worker writes, independently of cache hit counts.
Runs that skip this check or filter the log have no such evidence.

For FlashInfer 0.7.8, `Preloaded 21/21` means the worker read 21 tuning
records into memory. It logs `Config cache hit` with `source=managed cache`
only once per operator and runner. One line confirms at least one hit.
The hit rate by shape remains unknown. Compare the tuning interval inside
engine initialization and count it only once in total job time.

**Optional RL preparation.** Before allocation on the deployment host,
call `prepare_rl_cache(rl)` from `titaninfra.compile_cache.launch` with
the same recipe, policy, cache root and software environment as the
controller. Match `LOCAL_CACHE_ROOT`, `PYTHONHASHSEED` and
`TORCHINDUCTOR_FX_GRAPH_CACHE` explicitly when a shell launcher sets them.
For example, `launch_multinode.sh` defaults the FX flag to `0`. An unset
flag during preparation gives a different cache identity. A direct
Python launch can also select a different subdirectory under `/dev/shm`.
Only `auto` with `kimi_k2_7/Kimi-VL-A3B` supports this CPU
build of selected utilities on the [qualified SM90a GPU](../../titaninfra/compile_cache/flashinfer.py)
with matching `flashinfer-python` and `flashinfer-cubin` wheels. Use
`0.7.8` for the [repository image](../../Dockerfile). Existing deployments
on `0.7.6.post1` use a separate workspace. Both packages must match the
version recorded for that workspace. The helper checks the requested
libraries and their Ninja dependencies before skipping a local build. Use
`prepare_rl_cache(rl, include_sampling=True)` only when the generator uses
the FlashInfer sampler. If preparation is unavailable, the job can still
compile on demand. Record preparation time separately from GPU time.

The prebuild subprocess uses `umask 0077` and leaves the caller's file
permissions unchanged. If a training run logs `Untrusted local cache entry`,
check the owner and permissions of the reported path. A group-writable
file or directory prevents reuse. Start the next run in a private directory
with a restrictive file mask. Keep the integrity checks enabled.

**If startup is still slow**, compare the loaded libraries and Ninja build
logs with the preparation receipt. Then check the generator's FlashInfer
autotune log and saved entries for each operator and token count.
The CPU step builds utilities. GPU tuning can still retry the same shape
on every layer if no candidate succeeds. Count engine initialization
once in wall time, including any tuning it contains.

## KernelConfig

Omit `model.kernels` or pass `KernelConfig(overrides=())` to keep the
model's components. The only field, `overrides`, takes a tuple of typed
choices. For a dense Qwen3 CUDA run with `data_loading="full_preload"`,
try a copy with fused SwiGLU. You can construct both copies on CPU.

```python
from titaninfra.config import FusedSwiGLU, KernelConfig, ModelConfig

baseline = ModelConfig(
    name="qwen3/0.6B",
    dtype="bf16",
    param_dtype="fp32",
    ac_mode="none",
    compile=False,
    attn_backend="flex",
    attn_mask_type="block_causal",
)
choice = KernelConfig(overrides=(FusedSwiGLU(),))
candidate = baseline.model_copy(update={"kernels": choice})
assert baseline.kernels.overrides == ()
assert candidate.kernels == choice
restored = candidate.model_copy(update={"kernels": KernelConfig()})
assert restored.model_dump() == baseline.model_dump()
```

`FusedSwiGLU()` replaces the SwiGLU activation in eligible feed-forward
layers. It leaves attention, parameter names and the recipe's compilation
settings unchanged. Keep `model.cpu_offload=False`, `model.kernel_impls=[]`
and `train.torchtitan_overrides` empty. Omit `fused_binary_activation`
from `model.local_compile_regions` because the replacement bypasses that
region. The same conflict applies to dense Qwen3, Qwen2.5 and Llama 3
recipes that load `torchtitan_recipes.overrides.fused_swiglu.fused_swiglu`
through `train.torchtitan_overrides`.

Mini uses `SiTUGLU` with two soft caps, so this substitution would
change the model's math. Grain and NPU reject this choice.

For RL, only [Qwen3-0.6B chat GRPO](rl-settings.md#qwen3-chat-grpo)
accepts this override. Set `model.kernels` once for both roles and omit
`train.data_loading`. The example above uses FlexAttention for ordinary
training. RL requires `attn_backend="varlen"`.

For pretraining or SFT, build a new plan using
`plan = preflight(model=candidate, train=train, cluster=cluster)`.
Inspect `plan.explain(model=candidate, train=train).compilation.kernel_overrides`.
Check `kernel_overrides` in each owning worker's `run.json` after construction.
With `model.pp > 1`, a single rank's report stays `pending` even if it
lists every layer. Check layer ownership across all stages on the current
mesh. A bound component alone cannot establish numerical equivalence or
faster training.

## Plan a GPU allocation on CPU

Use `ClusterConfig` to describe an allocation before requesting GPUs.
The `preflight` function checks a pretraining or SFT recipe from its
`model` and `train` objects. It runs without starting workers, reading
training data or loading weights.

For Grain, preflight and the loader share the model and attention checks.
Use `attn_backend="flex"` for the supported Qwen3, Qwen2.5 and GPT-OSS
profiles. Choose `data_loading="full_preload"` for Qwen3.5. With Mini Grain,
omit `freeze_params` or set it to `["vision_encoder"]` for message SFT.
An empty list is invalid. The loader checks the actual streams and model
layout at startup.

For each candidate, preflight resolves `dp_shard=-1` from the trainer count
before checking the batch size, optimizer and end policy. For example, the
DP2 text recipe for `qwen3/30B-A3B_titaninfra` uses MuonAdamW and
`grain_end_policy="cycle"`. Moving it to four GPUs with DP4 fails the
recipe checks even if the model fits the mesh. With context parallelism,
the shard calculation also divides by `cp`. The recipe stays unchanged.

| Field | Default | Meaning |
|---|---|---|
| `nodes` | `1` | Node count to check when `node_counts` is omitted |
| `gpus_per_node` | Required | Number of GPUs available to this job on each node |
| `gpu_memory_gb` | `None` | Optional capacity per GPU in decimal GB (1 GB = 10⁹ bytes) |

### Check RL GPU ownership

Use `resolve_placement` to check a proposed layout on CPU. This example assigns
two slots to the trainer and one to the generator. Slot 3 stays idle.

```python
from titaninfra.config import ClusterConfig, GPUSet, PlacementConfig, resolve_placement

cluster = ClusterConfig(gpus_per_node=4)
request = PlacementConfig(
    trainer_only=GPUSet(nodes=(0,), gpus=(0, 1)),
    generator_only=GPUSet(nodes=(0,), gpus=(2,)),
)
result = resolve_placement(request, cluster)
assert result.resolved.trainer == ((0, 0), (0, 1))
assert result.resolved.generator == ((0, 2),)
assert result.resolved.idle == ((0, 3),)
```

A `GPUSet` lists zero-based `nodes` and local `gpus` in the order you want.
Omit `gpus` to use every granted slot on each listed node. Assign each slot
once in `PlacementConfig`. Put devices used by both roles in `shared` and
reserve simulator devices in `environment_only`. Both trainer and generator
must have at least one device.

The returned `PlacementResolution` keeps the `requested` selectors and the
`resolved` layout. In `ResolvedPlacement`, trainer order is `trainer_only`
followed by `shared`. Generator order is `shared` followed by `generator_only`.
The `idle` field lists unassigned slots as (node, local slot) pairs.

For a runnable recipe, keep [`RLConfig.resources`](rl-settings.md#5-placement).
If you also set `RLConfig.placement`, it must match
`normalize_legacy_placement(resources)` for the current single-host launcher.
Resolving a multi-node layout alone does not verify launch or recovery.

### Mini with two data replicas

This complete CPU example tests one through eight nodes. Passing
`node_counts` checks exactly those sizes. The original `dp_shard=-1`
keeps shard sizing automatic for each candidate.

```python
from titaninfra.config import AdamWConfig, ClusterConfig, CosineSchedulerConfig, ModelConfig, TrainConfig, preflight

cluster = ClusterConfig(nodes=2, gpus_per_node=8, gpu_memory_gb=96)
model = ModelConfig(
    name="inkling2_loop/Mini",
    dtype="bf16",
    param_dtype="fp32",
    attn_backend="flex",
    attn_mask_type="block_causal",
    ac_mode="full",
    compile=False,
    freeze_expert_bias=True,
    dp_replicate=2,
    dp_shard=-1,
    tp=1,
    cp=1,
    pp=1,
    ep=8,
    ep_backend="standard",
)
train = TrainConfig(
    data_loading="streaming",
    local_batch_size=1,
    global_batch_size=192,
    seq_len=2048,
    steps=100,
    optimizer=AdamWConfig(
        state_dtype="bf16",
        lr=1e-4,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
    ),
    chunked_loss=True,
    loss_num_chunks=8,
    scheduler=CosineSchedulerConfig(
        warmup_steps=5,
        min_lr_ratio=0.1,
    ),
    max_grad_norm=1.0,
    seed=42,
)

report = preflight(cluster=cluster, model=model, train=train, node_counts=range(1, 9))
print(report.summary())
print(report.valid_node_counts)
print(report.invalid_node_counts)
candidate = report.require_valid(nodes=2)
plan_json = report.to_json()
```

**Select two nodes.** With eight GPUs per node and two replicas, the
shard size is `8 × nodes / 2`. Each EP8 group needs eight ranks in the
same replica. Within each EP8 group, each rank owns 16 of Mini’s 128
routed experts. Each replica needs a multiple of eight ranks.

| Nodes | Ranks per replica | EP8 result |
|---|---|---|
| 2, 4, 6, 8 | 8, 16, 24, 32 | Each replica holds whole EP8 groups |
| 1, 3, 5, 7 | 4, 12, 20, 28 | Each replica has four ranks left over |

For example, three nodes supply 24 GPUs. Each replica gets 12 ranks, so
the second EP8 group would be four ranks short. `report.require_valid(nodes=3)`
raises `ValueError`. A valid choice returns its candidate plan. Omitting
`nodes` selects `cluster.nodes`, which must be among the checked sizes.

Use `report.summary()` to review the checks and `report.to_json()` to
[save a plan for the launcher](training.md#launch-with-a-saved-plan).
Both omit local paths and sensitive values. A `pending` check still needs
evidence. Grain packing and sample availability depend on the data.
Measure peak GPU memory and communication time on hardware, and verify
checkpoint compatibility separately before a resize.

Inspect `report.explain(model=model, train=train, nodes=2)`. Here `dp_shard` resolves
from `-1` to `8`, giving DP16 and EP8. The request for `192` rows becomes a Grain target
of `192 × 2048 = 393216` input tokens. Omitting `num_workers` selects one loader worker
per process. See [how to check runtime values and group rates](training-settings.md#check-planned-and-observed-values).

#### Check memory and recovery before launch

In the example above, set `analyze_shapes=True` in `preflight(...)` to
include parameter layouts and estimated memory by phase. Inspect
`candidate.shapes.local_parameters`, `candidate.costs.assumptions` and
`candidate.pending`. Only a known lower bound above the stated capacity
rules out a device on memory grounds. To calibrate the estimate, call
`candidate.costs.compare_peaks("step", measured)` with a mapping from
logical device ID to peak allocated bytes for the same warmed-up step.
A negative relative error means the estimate was low.

Mini counts 48 hidden inputs per microbatch and four FP32 message streams
on each of the 24 visits after the first core pass. At 512 tokens per rank,
the messages alone add 432 MiB of logical inputs. With
`ac_offload_block_input=True`, the estimate also counts 112 FP32 snapshot
inputs passed to successive layers. The four message streams stay on the
GPU. For each eligible storage of at least 1 MiB, TorchTitan rounds the
pinned buffer up to a power of two. The training phase includes this pool
in `host_offload_bytes`. See `candidate.costs.assumptions` for the one-way
copy volume before rounding.

For example, at 32,768 tokens per rank with BF16 hidden states the estimated
copies total 38.25 GiB per rank and the pool needs 68 GiB per rank. Allow
544 GiB for eight ranks on one host, plus optimizer offload and other host
allocations. Check actual packed widths, storage sharing and reload timing
on the workers. Rebuild saved plans after a change to cost estimates.

For colocated RL, budget host RAM across all serving replicas, including
those on generator-only GPUs. After the first level-1 sleep, vLLM reuses
the CPU weight backup even after wake. Each warm phase includes one BF16
policy copy per replica in `host_offload_bytes`. Sum the ranks for one
phase at a time. At level 2, preserved tensors can share allocations,
so the host total is `None`. Check the allocator's CPU backup log and
sample available RAM during checkpoint saves. The estimate excludes
checkpoint staging and file cache.

With Grain and `global_batch_size=-1`, a sweep keeps one token target across
sizes. It uses `cluster.nodes` if valid, then the smallest valid candidate.
On restart, pass the decoded Grain data plan as `checkpoint=` or include
both `data` and `info` from the selected checkpoint. If available, pass
`next_step=dataclasses.asdict(step_plan)` from the same planner to check row
placement. When only the saved token target is known, use `saved_target=`
alone. A budget check leaves cursor, data and weight checks to the loader.

Include the original `info.schedule` when checking a restart. Preflight
compares the saved optimizer recipe, order of layer overrides, learning
rate schedule, deterministic seed and trim alignment. Warmup ratios use
main training steps, excluding calibration. Inspect `candidate.recovery.pending`
for checks that need more metadata. Keep the original header intact. At
launch, the loader checks the full schedule and checkpoint state again.

For `cycle`, each text row must fill `seq_len` and every token must be
supervised. With `seq_len=8`, two rows of eight fit a 16-token step. Rows
of eight, five and three fail even though their total matches. For finite
cumulative schedules, keep the saved total and longest row. They determine
the step count. Mini DistMuon also binds the expert layout and optimizer
settings. Keep EP4 with two replicas of four shards or EP8 with one replica
of eight. Only the original EP4 header can omit `source_mesh`.

### Single-host RL

For the [GRPO recipe](../assets/kimi_vl/train_grpo.py), run this after
constructing `config` and before calling `RLTrainer`. Pass only `rl=config`
alongside the cluster. The `RLConfig` already owns its model, training,
placement and schedule.

```python
from titaninfra.config import ClusterConfig, preflight

cluster = ClusterConfig(gpus_per_node=3)
report = preflight(cluster=cluster, rl=config)
print(report.summary())
candidate = report.require_valid()
precision = report.explain(rl=config).rl_numerics
print(precision.trainer_master_dtype.resolved, precision.trainer_compute_dtype.resolved)
print(precision.settings.transfer_dtype, precision.generator_dtype.status)
```

The two trainers determine the training mesh. The third GPU serves one
vLLM replica. [Shared placement](rl-settings.md#5-placement) counts
overlapping GPUs once. The RL controller currently runs on one host.
For the [vector environment template](rl-settings.md#vectorenvironmentconfig),
set `gpus_per_node=4` to include the dedicated environment GPU. Only the two
trainer GPUs enter the mesh. A valid plan cannot verify the simulator or its memory use.

**Check precision by role.** The master weights, forward pass, gradient
reduction and weight export can use different dtypes. `precision.settings`
also lists the base sampling settings. A transfer in BF16 leaves the
generator's compute dtype `pending` when vLLM selects it at startup.

After a run, match the worker records to the same recipe and attempt.
Pass a `RuntimeReceipt` to `report.explain(rl=config, observed=receipt)`.
Include `recipe_sha256` and the trainer `rank`. Copy `trainer_performance`
from that rank's `run.json`. For a managed launch, copy the optional
`numerics` object from `vllm_compiler_cache` into `generator_numerics`
and supply the corresponding `generator_replica` index. Omit both
generator fields if either is unavailable. Supplying just one fails validation.
The report compares backend settings. A worker can still preserve selected
parameters in FP32 or cast individual activations.

With logging enabled, `trainer_numerics` in the trainer's `run.json`
records local observations. `loss` uses the version before the update and
requires the [logprob observer](rl.md#train-and-rollout-precision).
`export` uses the published version and reports only the dtypes this rank
owned during a completed weight traversal. Check receiver verification
separately.

<a id="choose-an-input-backend"></a>

## Choose how to load training data

`TrainConfig.data_loading` has two values for pretraining, CPT and SFT. Both use TorchTitan.

- `data_loading="streaming"` (default) uses Grain to read indexed sources in windows.
  Start with one worker per rank. Set `num_workers=0` for inline reads.
- `data_loading="full_preload"` is required for Kimi-VL-A3B pretraining,
  [SFT](../assets/kimi_vl/train_sft.py) and CPT. Every process reads and packs all
  sources in host RAM before selecting its DP rows. Budget for every local rank.
  Omit `num_workers` or set it to zero. Leave out worker and prefetch tuning.
- For [RL](rl.md), omit `train.data_loading`. Both explicit values fail validation.
  Rollouts deliver batches directly. Select prompts through `environment.dataset`
  and `dataset_kwargs`. No ordinary loader workers start.

**Full preload.** Use one mixing mode across all training streams.

| Mode | How to set `steps` | What one draw means |
|---|---|---|
| `proportion` or no quota | Set a positive value explicitly | Select a stream by relative weight, then take its next packed row. Unspecified weights are uniform when all streams omit them. |
| `choose` | Set a positive value explicitly | A positive integer gives the relative sampling weight for packed rows. |
| `repeat` | Omit it | Positive pass multiplier for finite selection. |

An exhausted stream starts another pass. Keep data, tokenizer, seeds, batch
sizes and mesh unchanged on resume because the loader replays past draws.
The loader accepts binary loss masks and rejects fractional weights on
supervised targets. Stream sampling weights can still be fractional.

**Streaming (Grain).** Give each stream a distinct
`stream_id` within its group. Use explicit `steps` for `proportion` or no quota.
For a finite `choose` record quota or `repeat` count, omit `steps` to derive the step count. With the default
`grain_budget_policy="exact"`, an explicit count must agree with that plan.
For [cumulative message SFT](data.md#choose-a-budget-for-your-data), omit
`steps` for finite quotas and use `grain_end_policy="strict"`.
Other end policies include `drop_last`, `infinite` and
[exact hard-truncated text cycling](data.md#cycle-text-streams).
Check [budgets](data.md#elastic-grain-input-budgets),
[resume](training.md#grain-dcp) and [CP constraints](training.md#grain-cp-sft)
before changing the layout.

Save current recipes with `model_dump()` or `model_dump_json()` and reload with
`model_validate()` or `model_validate_json()`. Omitted scheduling options stay
implicit. An explicit `steps=100` requests 100 steps. For RL, export the entire
`RLConfig` so `train.data_loading` stays absent. New recipes reject retired
fields, old loader names and mixed keys. For a verified archive use the
[historical readers](training-settings.md#read-an-old-manifest) and retain the original
checkpoint identity and data cursor.

## ModelConfig

### Core fields

| Field | Default | Meaning |
|---|---|---|
| `name` | required | Use a registered `family/flavor` with two nonempty components and no surrounding spaces, here `kimi_k2_7/Kimi-VL-A3B`. |
| `dtype` | required | Compute precision. Use `bf16` for this profile. Other schema values are `fp16`, `fp32` and `mxfp8`, subject to device and model support. |
| `param_dtype` | required | Persistent parameter precision, `fp32` or `bf16`. Use `fp32` to preserve small updates. With `dtype="fp32"`, `param_dtype="fp32"` is required. FSDP gradient reduction uses `reduce_dtype` separately. |
| `attn_backend` | required | Kimi-VL, Gemma4 and DeepSeek V4 require `flex`. Qwen2.5 can also use `varlen` with `cp=1`. Earlier Qwen2.5 factories built FlexAttention even for `varlen`. [Check the archived execution](training-settings.md#read-an-old-manifest) before resuming. |
| `attn_mask_type` | required | Choose `block_causal` for packed documents and `causal` for one document per row. Grain checks the selected profile. With `full_preload`, Qwen3 and Kimi-VL reset positions at document boundaries. Selecting `causal` keeps those documents isolated. |
| `ac_mode` | required | `none` keeps activations, `selective` uses the model policy or [named regions](#activation-and-compilation-regions) and `full` recomputes complete blocks. |
| `compile` | required | Set `True` to allow a custom list of [local compilation regions](#activation-and-compilation-regions) on supported models. FlexAttention compiles independently. |

For activation recomputation on TorchTitan 0.5.0 choose `selective` or `full`.
The current backend has no memory-budget partitioner. `ModelConfig` rejects
`ac_mode="memory_budget"` with `ValidationError` even with `compile=True`.

Start with the model section of the SFT script. The next example uses
the same `hf` path and imports. Point `hf` at a trusted checkpoint that
includes Kimi's tokenizer code, vocabulary and weight index.

```python
from titaninfra import Trainer
from titaninfra.config import (
    CheckpointSchedule, LoggingConfig, MetricsConfig, ModelConfig,
    PackStrategy, StreamConfig, TrainConfig,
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
```

**Precision.** `dtype="bf16"` selects mixed-precision computation.
`param_dtype="fp32"` keeps the weights that receive optimizer updates in
FP32 so small changes survive rounding. AdamW's `optimizer.state_dtype="fp32"`
uses the parameter dtype for its first and second moments, so keep FP32
parameters for FP32 moments. Requesting BF16 moments selects fused AdamW
and requires FP32 master weights. Set gradient reduction separately with
`reduce_dtype`.

On supported models, `dtype="mxfp8"` transforms eligible linear layers
and keeps a BF16 compute base. The pinned transform needs CUDA capability
10.0 or later (SM100+) and a compatible `torchao` build with 32×32 swizzled
cast kernels. For fused QKV, `head_dim` must be divisible by the weight block size.
Missing kernels stop initialization. Keep `dtype="bf16"` on Hopper GPUs.

### Parallelism and memory

| Field | Default | Meaning |
|---|---|---|
| `dp_shard` | `-1` | Set a positive FSDP shard count or `-1` to derive it from the device mesh. |
| `dp_replicate` | `1` | Positive HSDP/DDP replica count. `dp_replicate × dp_shard` is the DP world size. |
| `tp` | `1` | Tensor parallel degree. Grain and RL require `tp=1`. Use `tp>1` only for ordinary `full_preload` training on supported models. |
| `pp` | `1` | Pipeline stages split layers. Keep one for this Kimi profile and scheduled whole-model probes. |
| `cp` | `1` | Context Parallel degree for long sequences. |
| `ep` | `1` | Positive expert parallel degree. Dense models require `ep=1`. |
| `ep_backend` | `"standard"` | Use `"standard"` (NCCL all-to-all) at `ep=1` and for GPT-OSS and Gemma4. `deepep` and `hybridep` require `ep>1` and compatible hardware, libraries and shapes. |
| `fsdp_reshard_after_forward` | `"default"` | FSDP reshard policy; `always` favors memory and `never` favors communication. |
| `fsdp_defer_gradient_reduction` | `False` | Defer FSDP reduction until the last accumulation group. This can reduce collective calls but holds unsharded gradients longer. Incompatible with `accelerator_graph="per_group"`. |
| `fsdp_symm_mem_scope` | `None` | Use ordinary collectives by default. `"all"` enables symmetric memory for all FSDP units. `"dense"` skips units with a direct TorchTitan MoE child, including attention in those units. Separately wrapped experts can still use symmetric memory. Gemma4 uses a custom MoE and accepts only `None` or `"all"`. Requires compatible CUDA communication and SM90+ on NVIDIA. Each worker checks its assigned GPU. With one visible GPU, the device index is 0 even for a nonzero `LOCAL_RANK`. |
| `fsdp_unshard_in_current_stream` | `False` | Run FSDP all-gathers on the compute stream with ordered decoder prefetch. Excludes multimodal encoders and MTP. Keep it off for Kimi-VL. Check gather overlap and peak memory. |
| `reduce_dtype` | `"fp32"` | FSDP gradient reduction precision. `"bf16"` reduces transfer size and increases rounding. Check gradients and loss before adopting it. |
| `enable_sequence_parallel` | `True` | With TP, shard supported activations along the sequence dimension. Check token alignment below. |
| `num_pp_microbatches` | `1` | Positive number of microbatches per pipeline schedule call. More can fill pipeline bubbles but raise the minimum batch. |
| `pipeline_parallel_schedule` | `"1F1B"` | Select the stage layout and forward/backward order below. |
| `pipeline_parallel_layers_per_stage` | `None` | Infer the split from decoder depth and schedule, or give a positive layer count before adjusting the edge stages. |
| `pipeline_parallel_first_stage_less_layers`, `pipeline_parallel_last_stage_less_layers` | `1` each | Nonnegative layer counts reserved at the first and last stages to make room for embeddings and the output head. |
| `context_parallel_load_balancer` | `"ptrr"` | With `cp>1`, `ptrr` balances FlexAttention work, `headtail` pairs early and late positions, and `None` disables balancing. Keep this setting fixed for replay. |
| `ac_offload_block_input` | `False` | Move saved block inputs to pinned host memory. Requires CUDA Grain training on Mini with `ac_mode="full"` and `compile=False`. |
| `cpu_offload` | `False` | Move FSDP parameters, gradients and optimizer state to the host. CPU initialization requires `tp=cp=1` and seeds by pipeline stage and DP shard. |
| [`kernels`](#kernelconfig) | `KernelConfig()` | Keep the original components or explicitly replace the supported activation. |
| `kernel_impls` | `[]` | Keep the native operators by default. In ordinary CUDA training, list each replacement once, without surrounding spaces. DeepSeek V4 supports `hc_pre`, `hc_post` and `hc_head` on SM80+. The `kimi_vl` family supports `moonvit_patch_merge` on SM70+ and `moonvit_rope` with Helion on SM90+. |

With `cpu_offload=True`, keep `ac_offload_block_input=False` and
`adamw_moment_cpu_offload_fraction=0.0`. For K3 DistMuon, also set
`max_nccl_ctas_for_comms=0`. [Mini DistMuon](#mini-distmuon) requires
`cpu_offload=False` even with uncapped communication. Budget host memory
and transfer time for any offload.

Block input offload requires `torch_remat.current_saved_tensor_info`.
Inputs without gradients and tensors that share storage with stage inputs
stay on the device. RL rejects both block input and AdamW moment offload.

Leave `kernel_impls=[]` for RL, NPU training and other model families,
including `kimi_k2_7` and K3. DeepSeek V4 selects `csa_gather` through
the model flavor. An explicit request fails if a dependency, device
capability or active forward target is missing. A saved request alone
cannot prove which implementation ran on an older version.

**Read the [five dimensions](kimi-vl-5d.md).** The dense mesh has four
ranks. EP shares these ranks. Each rank owns 16 of the 64 routed experts
per MoE layer. Keep TP, PP and CP at one in this example.

```text
dp_world_size = dp_replicate × dp_shard
world_size = dp_world_size × cp × tp × pp
rows_per_group = local_batch_size × dp_world_size × num_pp_microbatches
accumulation_groups = global_batch_size / rows_per_group
input_positions_per_step = global_batch_size × seq_len
```

Use the allocated training ranks as `world_size`. For RL this is
`resources.trainer_gpus`, independent of the driver, generators and environment actors.
When `dp_shard=-1`, the engine divides this count by `dp_replicate × cp × tp × pp`.
The result must be a positive integer. An explicit `dp_shard` must match
it exactly. For routed experts, `ep` must divide both `dp_shard × cp × tp`
and the expert count. With eight trainers, two replicas and CP=TP=PP=1,
each replica has four shards. EP4 fits. EP8 cannot borrow ranks from the
other replica. In a [four-plus-four RL layout](kimi-vl-5d.md#rl-gpu-layouts),
four trainers with two replicas have just two shards per replica.

For ordinary `full_preload` training, use a positive integer number of groups.
With four DP ranks, one local row and one microbatch per group, eight rows
give two groups. `global_batch_size=-1` uses one group. Grain budgets valid
inputs and RL counts rollout slots separately.

**Check the physical width.** Each microbatch has `local_batch_size × seq_len`
positions including padding. For a standard dense model, this count must be
divisible by `cp × tp` with sequence parallelism, or by `cp` with it off.
For example, consider a dense model in ordinary `full_preload` training with
`cp=2`, `tp=4` and `context_parallel_load_balancer=None`. A microbatch of
16 positions passes both checks. One with 18 positions passes only when
sequence parallelism is off.
Standard TorchTitan MoE routing with `ep>1` still splits tokens
across TP ranks, so `cp × tp` must divide the count even with
`enable_sequence_parallel=False`. Keep `tp=1` for Gemma4 and GPT-OSS.

**Check the decoder before increasing `cp`.** For the standard CP path, set
`attn_backend="flex"`. TitanInfra's CP adapter cannot convert full or sliding
`varlen` attention, including the inner backend of MLA. With `cp>1`,
`kimi_k3`, `qwen3_6` and `qwen3_8` also need
`context_parallel_load_balancer="headtail"` or explicit `None` because their
linear layers cannot use `"ptrr"`. For `"headtail"`, the microbatch position
count must also divide evenly into `2 × cp` chunks. At `cp=2`, 18 positions
fail this check, while two rows of 18 pass it.

Keep `cp=1` for `qwen3_5` (local GDN kernel), `qwen3_8_flash_next` and
`kimi_k3_1`. DeepSeek V4 flavors with CSA/HCA also require `cp=1`. These
include `16B-csa`, `debugmodel-p3` and its `-32k` and `-gather` variants,
even with the `_titaninfra` suffix. Sliding-window-only flavors such as
`deepseek_v4/16B` can use the Flex CP transform. Changing the balancer
cannot add a missing kernel mapping. `reduce_dtype` controls FSDP gradient
reductions independently of CP. Custom decoders can have their own CP requirements.

**Split layers only for eligible ordinary `full_preload` runs.** Grain emits
one microbatch per group. RL publication requires a complete set of policy
layers on each trainer rank. Both require `pp=1`, as do Inkling loop and
decoders with tied input and output weights or MTP layers. At `pp=1`, leave
all pipeline options at their defaults. For `pp>1`, start with automatic
partitioning. With `tp>1` and sequence parallelism, Kimi K3 needs layer 0
on the first stage. Let `M = num_pp_microbatches`.

| Schedule | Layout and checks |
|---|---|
| `1F1B`, `GPipe` | One stage per pipeline rank. `1F1B` needs `M >= pp`. |
| `Interleaved1F1B`, `InterleavedZeroBubble`, `LoopedBFS` | Multiple stages per rank. For the interleaved schedules use `M` divisible by `max(1, M // pp)`. |
| `ZBVZeroBubble`, `DualPipeV` | Two stages per rank. Kimi K3 excludes both. `DualPipeV` also needs `M >= 2 × pp`, `ep>1` and `ac_mode="none"`. |

Only tune these limits for `pp>1` with **multiple stages per rank**.

| Field | Default | Trade-off |
|---|---|---|
| `pipeline_parallel_max_outstanding_sends` | `None` | Leave pending sends uncapped or set a positive limit per rank. A small queue can stall the pipeline. |
| `pp_max_unsharded_active_stages` | `None` | Keep all local stages available or set a positive limit. A lower limit saves parameter memory but may repeat all-gathers. `DualPipeV` needs both stages resident. |
| `pp_num_unshard_lookahead_factor` | `"auto"` | Start all-gathers ahead of use. For zero-based pipeline rank `r` and local stage limit `L`, `"auto"` uses `min(r + 2, L)` and `"full"` uses `L`. A tuple supplies one positive value per pipeline rank, each at most `L`. |

### Activation and compilation regions

The four `ModelConfig` options below default to `None`, preserving the model's
policy. For an override, pass a nonempty tuple of distinct, exact names.
For example, `ac_save_regions=("attention.inner_attention",)` saves the
attention result on eligible models. Keep the defaults for Kimi-VL.

| Field | Effect and limits |
|---|---|
| `ac_save_regions` | With `ac_mode="selective"`, retain just these configurable regions. Saving more consumes memory and avoids recomputation. |
| `ac_recompute_regions` | With `ac_mode="selective"`, remove these regions from the default save list. Choose this or `ac_save_regions`. |
| `ac_offload_regions` | Offload eligible activations saved by `"selective"` to pinned host memory. Requires ordinary CUDA Grain training with dense `qwen3` or `qwen2_5` and `torch_remat.current_saved_tensor_info`. Shared storage may stay on device. |
| `local_compile_regions` | With `compile=True`, replace the list of optional regions with a nonempty selection from the table below. An empty list raises a validation error. |

| Model | Activation regions | Local compilation regions |
|---|---|---|
| Dense `qwen3`, `qwen2_5`, `llama3` | `attention.inner_attention`, `attention.wo.linear`, `attention.qkv_linear.wqkv.linear`, `feed_forward.w13.linear`, `feed_forward.w2.linear` | `rope`, `fused_binary_activation` |
| `inkling2_loop/Mini` | `attention.inner_attention`, `attention.wo.linear` | `inkling2_block_mix`, `fused_binary_activation` |

If you omit `local_compile_regions`, each model keeps its defaults with one
exception. On `inkling2_loop/Mini`, `compile=False` clears the optional list.
FlexAttention and other helpers that always compile operate independently of
both settings. Measure startup and steady-state time separately.

Inspect `plan.explain(model=model, train=train).compilation` on CPU.
When `local_compile_regions.resolved` is `None`, the worker's model factory
chooses the defaults. An empty tuple means optional regions are disabled.
Pass `tuple(model_spec.local_compile.regions)` from the built model as
`RuntimeReceipt.local_compile_regions` to check an explicit selection.
A mismatch raises an error. Where defaults are unknown, `observed` shows
the worker list and the comparison remains `pending`. A bound region
may run only on some layers or objectives.

For Mini or `llama3`, explicit regions require `data_loading="full_preload"`.
Mini Grain uses `ac_mode="full"` and `compile=False`. Leave all four options
unset there. Each chosen name must still match the model after transforms.
Check loss, peak memory and throughput on your target hardware before
adopting an override. Speedups remain unverified.

### MoE model options

**Choosing an expert backend.** The [Mini recipes](../../recipes/inkling2_mini/README.md)
default to `ep_backend="standard"`. Keep this setting for [DistMuon GRPO](rl-settings.md#mini-distmuon).
To try DeepEP v2 with the default optimizer, change just that
argument to `ep_backend="deepep"` in `ModelConfig`. Use `ep>1` dividing
both the local shard group and 128 experts. Workers need SM90 or newer,
compatible CUDA, DeepEP v2 and NCCL GIN. Mini sends 2,304 features per
token, a multiple of 256. The 1,152-wide intermediate stays in each expert.

For GRPO keep ordered expert replay enabled. Keep `inkling2_pre_w2=False`
with DeepEP. It already applies the router score before the output
projection. The separate pre-W2 option uses standard all-to-all metadata.
The two backends can round differently. Verify loss, gradients and
same-backend recovery on your workload before adopting the change.
When monitoring output is enabled, check each worker's
`deepep_execution` record for `GroupUniformDeepEPTokenDispatcher`.
Compare warm steps on the same GPUs with the same
EP degree, batches and checkpoint cadence. Count tokens that contribute
to the loss per GPU-second and record peak memory. Exclude compilation
and initialization from warm timings.

For ordinary training, `ep_backend="hybridep"` requires a separate
[HybridEP build](https://github.com/deepseek-ai/DeepEP/tree/hybrid-ep)
that provides `HybridEPBuffer` with `enable_custom_allgather` and the
`indices_to_map` kernel. A worker with only `ElasticBuffer` should use
`"deepep"` or `"standard"`. Mini GRPO does not support HybridEP.

| Field | Default | Meaning |
|---|---|---|
| `freeze_router` | `False` | Inkling-2 only. Fix router parameters independently of expert-bias updates. |
| `freeze_expert_bias` | `False` | Keep the expert selection bias in routing and stop its updates. Qwen3, Qwen3.5, GPT-OSS and Gemma4 have no such bias and reject `True`. |
| `moe_load_balance_coeff` | `None` | Set a positive step size for updating the expert selection bias. |
| `moe_aux_loss_coeff` | `None` | Enable DeepSeek V3/V4’s per-document balancing loss with a positive weight. Check [full DCP compatibility](training-settings.md#full-dcp-compatibility) before changing it. |
| `moe_top_k` | `None` | Positive number of experts selected per token, up to the layer's expert count. Gemma4 applies the value to both the router and the token dispatcher. Older factories ignored this override. [Verify the original routing](training-settings.md#read-an-old-manifest) before resuming. |

Dense models reject MoE overrides and `freeze_expert_bias=True`. Omit either
coefficient or set it to `None` to keep the model's own behavior. An explicit
`0` counts as an override. Remove unsupported coefficients from older
recipes, including Qwen3 MoE recipes, or `ModelConfig` will reject them.

| Built-in family | Expert bias step size | Auxiliary loss weight |
|---|---|---|
| `deepseek_v3`, `deepseek_v4` | Positive, defaults to `1e-3`. | Off by default. A positive weight enables the per-document objective in ordinary `full_preload` training. |
| `inkling2_loop` | Positive, defaults to `1e-3`. | Leave unset. |
| Other MoE families, including Qwen3, Qwen3.5, GPT-OSS, Gemma4 and Kimi | Leave unset. | Leave unset. |

To keep the loaded bias fixed in DeepSeek or Inkling-2, omit
`moe_load_balance_coeff` and set `freeze_expert_bias=True`. Replace
`moe_load_balance_coeff=0` in older recipes even if you already freeze updates.
The model needs a positive step size to create the bias buffer.
Kimi-VL inherits an expert bias from its DeepSeek decoder. You can freeze
it while leaving both coefficients unset.

For a DeepSeek recipe, omit `moe_aux_loss_coeff` to preserve the old
objective. Older runs could record a positive value without applying it.
Explicit zero also disables the loss in pretraining and SFT. In RL, omit
the field or leave it at `None`. Any numeric value, including zero, is invalid.

To enable the extra loss, set a positive weight such as
`moe_aux_loss_coeff=1e-4` with `train.data_loading="full_preload"`,
`pp=tp=cp=1` and no MTP. A router with its own auxiliary loss rejects this
additional objective. The loss averages over documents and routed layers
within each microbatch, then over accumulation groups and DP ranks.
Padding is excluded. A document split across rows contributes a separate
fragment in each row. Packing can therefore change the loss even when
the token count stays the same.

The trainer keeps gate logits and selected expert IDs to compute routing
probabilities outside activation recomputation. This uses extra memory.
Grouping tokens by document can synchronize the host and device.
Use `accelerator_graph="off"` or `"auto"`, which selects eager execution
for this objective. Explicit capture modes are rejected.

### LoRA

On supported paths, start from base weights with `initial_load_model_only=True`.
Keep the base available when restoring an adapter checkpoint. Frozen base
weights are excluded from step checkpoints. Keep the adapter layout and
targets fixed. The Kimi tutorial trains full weights.

| Field | Default | How to choose |
|---|---|---|
| `lora_rank` | `None` | `None` disables LoRA and requires all other LoRA settings to keep their defaults. To enable it, use a positive integer, a multiple of eight for GroupedLinear. |
| `lora_alpha` | `16.0` | Positive finite scale. The update is multiplied by alpha divided by rank. |
| `lora_target_modules` | `None` | `None` selects all supported projections. Otherwise list at least one qualified name suffix without glob syntax. `[]` is invalid. |
| `lora_trainable_modules` | `[]` | Config paths kept fully trainable. In both LoRA lists use unique, nonempty names without surrounding spaces. |
| `lora_expert_adapter_layout` | `"per_expert"` | Independent pairs per expert. MoE models can use `shared_outer` to replicate model-side factors (W13 A and W2 B) across EP. |

## TrainConfig

### Required fields

| Field | Default | How to choose |
|---|---|---|
| `local_batch_size` | required | Rows per DP rank per microbatch. In RL this sets packing capacity in tokens per rank when multiplied by `seq_len`. |
| `global_batch_size` | `-1` | Ordinary training uses a positive row count or `-1` for [one group](#parallelism-and-memory). Grain restores the saved token budget. In RL omit this field to derive nominal slots from the [sampling settings](rl-settings.md#1-recipe). |
| `seq_len` | required | Row width. Increasing it also increases the Grain budget and changes packing. The model factory checks the flavor's context limit. GPT-OSS accepts up to 131,072 tokens. Kimi K3 accepts 16,384 for `debugmodel` and 262,144 for `Kimi-K3`. |
| `optimizer` | required | Choose an [optimizer](#optimizer-and-lr-scheduling) and supply its AdamW group settings. |
| `scheduler` | required | Choose a [learning rate schedule](#optimizer-and-lr-scheduling) and specify warmup explicitly. |
| `max_grad_norm` | required | Clip the global gradient norm before the update. Zero clips nonzero gradients to zero. |
| `optimizer.lr` | required | Finite positive number for the peak AdamW rate before group multipliers and scheduling. |
| `optimizer.beta1` | required | First-moment decay in `[0, 1)`. Higher values smooth more past gradients. |
| `optimizer.beta2` | required | Second-moment decay in `[0, 1)`. Larger values adapt more slowly to gradient scale changes. |
| `optimizer.eps` | required | Positive denominator stabilizer for small second moments. |
| `optimizer.weight_decay` | required | Nonnegative AdamW decoupled decay. Set Muon decay separately. |

Also supply `optimizer.state_dtype`, `scheduler.min_lr_ratio` and one warmup input.
Use `scheduler.warmup_steps=0` to skip warmup, or supply `scheduler.warmup_ratio`
and omit `warmup_steps`. Recheck warmup when shortening the run.

This excerpt from [train_sft.py](../assets/kimi_vl/train_sft.py) uses
one message stream with `proportion=1.0`. See [the training guide](training.md)
for the stream definition and launch command.

```python
from titaninfra.config import (
    AdamWConfig, CheckpointSchedule, CosineSchedulerConfig, LoggingConfig, MetricsConfig, TrainConfig,
)

hf = "/models/Kimi-VL-A3B-Thinking"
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
    data_loading="full_preload",  # Materialize packed rows in host RAM on each rank.
    num_workers=0,  # Packing runs in this process.
    shuffle_seed=42,  # Fix the draw order for reproducible replay.
    # One local row per rank gives four rows per optimizer update.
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
```

### Graph capture and preprocessing

`TrainConfig.accelerator_graph` controls forward and backward capture independently
of `ModelConfig.compile`. Capture uses memory and startup time to reduce repeated
launches. Start with the default and check the resolved mode and reason.

| Mode | When to use it |
|---|---|
| `"auto"` | Default. Capture `"all_groups"` when the layout and device allow it. Otherwise run eagerly. |
| `"off"` | Run eagerly for a baseline or for changing input shapes. |
| `"all_groups"` | Capture all groups in a single graph. Keep the group count and shapes fixed. |
| `"per_group"` | Replay one graph for each group. The number of groups can vary. Keep their structure, tensor metadata and gradient-bearing parameters identical. Set `fsdp_defer_gradient_reduction=False`. Reducing every group can change HSDP communication time and rounding. |

For explicit capture, ordinary training checks device support after loading
the accelerator plugin and before opening the run directory. Explicit
capture fails on unsupported devices, Grain, `ep>1`, models with a
multimodal encoder, ordinary `varlen` attention or a positive
[`moe_aux_loss_coeff`](#moe-model-options). Kimi-VL checks for image
placeholders even in text batches, so `"auto"` runs it eagerly. Check the additional
[RL restrictions](rl-settings.md#trainer-graphs). Set
`preprocess_microbatch_groups_lazily=True` (default `False`) to transfer inputs
and build masks one group at a time. This requires `"off"` or `"auto"` and
leaves host-side packing and image decoding unchanged.

**Compare preprocessing for two groups per update.** The [four-GPU CPT recipe](../assets/kimi_vl/train_cpt.py)
uses EP=4, so keep `accelerator_graph="off"` in both runs.

1. Set the model and data paths and choose a fresh `dump_folder`. Keep `preprocess_microbatch_groups_lazily=False` to prepare both groups up front. Run the command below from the repository root.
2. In the same `TrainConfig`, set `preprocess_microbatch_groups_lazily=True` and use a new `dump_folder` such as `"/outputs/kimi-cpt-lazy"`. Leave all other settings unchanged and repeat the command.

```bash
torchrun --standalone --nproc-per-node=4 docs/assets/kimi_vl/train_cpt.py
```

Keep input order, masks, mesh and update count fixed. Check loss, gradients
and restart first. Then compare useful tokens/s, peak memory and step time
after startup. A speedup on your hardware remains unverified.

### TorchTitan runtime and overrides

For prerequisites and a runnable example, see the [Ascend NPU platform deployment guide](ascend.md).

`use_torchtitan_npu` defaults to `False`. Enable it to load a compatible
TorchTitan-NPU plugin before training. Independently, `torchtitan_overrides`
accepts a list of trusted `module.function` paths to registered TorchTitan
override factories. The default is an empty list.

These settings apply to the TorchTitan Trainer used by pretraining and SFT.
RL constructs its training engine directly. Leave `use_torchtitan_npu=False`
and `torchtitan_overrides=[]` in an RL recipe. `RLConfig` rejects an enabled
plugin or a nonempty override list, including when loading a manifest.

For the separate Kimi debug recipe on Ascend NPU, pass these arguments to `TrainConfig`:

```python
use_torchtitan_npu=True,
torchtitan_overrides=["torchtitan_npu.override.common.rope.workaround"],
```

TorchTitan imports the listed modules and applies each factory to matching
components. Enabling the plugin alone does not select a RoPE override.

### Optimizer and LR scheduling

`train.optimizer` supports three optimizers. For general training, `AdamWConfig` uses the fused implementation by default (`implementation="fused"`).
Use `MuonAdamWConfig` for hybrid recipes that select Muon parameters by tensor size.
For new distributed Muon runs on supported Kimi K3 and [Mini layouts](#mini-distmuon), prefer **`DistMuonConfig`**.
FlexShard assigns computation by whole logical matrix.

To switch from MuonAdamW to DistMuon, start a new run from model weights and initialize fresh optimizer and scheduler state.
Review parameter groups, `muon_lr` and `muon_scale_factor`. For a full DistMuon restart, keep the saved optimizer, layout and backend.

Import the concrete types below from `titaninfra.config`. Supply one optimizer and one
scheduler to `TrainConfig` for both ordinary training and RL. Python constructors supply
their own `name`. When passing dictionaries to `model_validate`, include `name` in
each nested dictionary. See [required fields](#required-fields) for a complete example.

| Type | `name` | Use and constraints |
|---|---|---|
| `AdamWConfig` | `"AdamW"` | AdamW for all trainable parameters. Choose this for partial host offload of moments. Omit all Muon fields. |
| `MuonAdamWConfig` | `"MuonAdamW"` | Muon for eligible matrices and native AdamW for other parameters. Supply [ten matrix settings](#muonadamw) and `state_dtype="fp32"`. |
| `DistMuonConfig` | `"DistMuon"` | FlexShard reconstructs whole matrices for Kimi K3 and supported [Mini layouts](#mini-distmuon). Specify the compile option for Mini and omit it for K3. |
| `CosineSchedulerConfig` | `"cosine"` | Use cosine decay after warmup. |
| `LinearSchedulerConfig` | `"linear"` | Reduce the learning rate linearly during decay. |
| `SqrtSchedulerConfig` | `"sqrt"` | Use a square-root decay curve. |
| `ConstantSchedulerConfig` | `"constant"` | Hold the group base rate after warmup. Supply `min_lr_ratio` even though the effective floor is `1.0`. |

The paths below start at `train`. `TrainConfig` owns `steps`, `max_grad_norm`,
input loading and loss settings. `train.scheduler` adjusts the learning rate for all
groups. `train.logging.checkpoint` controls when to save. Keep group order when
[editing recipes and reading old manifests](training-settings.md#edit-a-recipe).

| Field | Default | Meaning |
|---|---|---|
| `steps` | `100` | Set explicitly for `proportion`, no quota or `full_preload` with `choose`. Omit for `repeat` or `streaming` with finite `choose`. |
| `optimizer.implementation` | `"fused"` | Use `fused` for either moment setting. `foreach` and `for-loop` require `optimizer.state_dtype="fp32"`. `fused_opt_states_bf16` requires `"bf16"`. |
| `optimizer.state_dtype` | required | `"fp32"` lets AdamW moments follow the parameter dtype. For BF16 moments with FP32 master weights, use `"bf16"` and `param_dtype="fp32"` with TorchTitan AdamW or the AdamW groups of DistMuon. `MuonAdamW` requires `"fp32"`. `muon_ns_dtype` controls a separate computation. |
| `optimizer.adamw_moment_cpu_offload_fraction` | `0.0` | Fraction of local moment bytes in pinned host memory (0–1), rounded up to whole parameters. Positive values require Grain, `AdamWConfig`, `model.cpu_offload=False`, a fused implementation and contiguous CUDA parameters. Start with the smallest fraction that fits. |
| `optimizer.layer_lr_overrides` | `None` | [Parameter groups](#parameter-groups) take the first matching regex multiplier in declaration order. Use a nonnegative value. Zero gives a zero learning rate. |
| `scheduler.warmup_steps` | explicit choice | Nonnegative count. Although the field declares `200`, omitting it requires `warmup_ratio`. Both inputs or neither fail validation. |
| `scheduler.warmup_ratio` | `None` | Fraction in `(0, 1]`. Omit `warmup_steps` when using a ratio. |
| `scheduler.min_lr_ratio` | required | Decay floor as a fraction of the base LR in `[0, 1]`. The constant schedule holds `1.0`. |
| `scheduler.decay_ratio` | `None` | Fraction of the horizon reserved for decay in `[0, 1]`. Omit to decay after warmup. Use `0.2` to decay only over the final 20% of steps. |
| `chunked_loss` | `False` | Chunked cross-entropy is optional for [dense Qwen3 Flex with world DP](training.md#grain-chunked-ce) and required for Mini Grain. |
| `loss_num_chunks` | `1` | Counts above one require `chunked_loss=True`. With chunking enabled, one still uses the wrapper. For Grain, the count must divide `local_batch_size * seq_len`. Keep it fixed on resume. |
| `neftune_noise_alpha` | `None` | Add noise to embeddings in ordinary training. Typical SFT values are 5–15. RL requires `None`. |

For RL, keep `train.chunked_loss=False` and `train.loss_num_chunks=1`.
Set [`algorithm.num_loss_chunks`](rl-settings.md#3-objectives) for the policy loss.

NEFTune uses `Embedding(input) + Uniform(-1, 1) × α / √(L × d)`, where `L` is
sequence length and `d` is hidden size.

### MuonAdamW

With `AdamWConfig`, omit all Muon settings, even values equal to
the defaults. For `MuonAdamWConfig`, set all ten fields from `muon_lr` through
`muon_gather_mode` in the table below. Use [the manifest readers](training-settings.md#read-an-old-manifest)
to reload older AdamW runs that recorded the inactive settings.

MuonAdamW skips frozen parameters. For a trainable tensor with at least
`muon_min_ndim_size` elements, Muon eligibility depends on its shape and name.

- **2D** — The name must exclude `tok_embeddings`, `embed_tokens`, `output`,
  `lm_head` and, by default, `gate`.
- **3D** — The name must contain `experts.w1`, `experts.w2` or `experts.w3`.
- **4D** — Packed W13 must have shape `[experts, 2, m, n]` and a name ending
  in `routed_experts.w13.weight`.

AdamW updates all other trainable parameters. Muon runs batched Newton–Schulz
on local expert matrices, treating each expert's W13 gate and up projections
separately. With `muon_gather_mode=True`, Muon gathers only 2D matrices.
In this mode the Muon constructor allows sharding 3D and 4D tensors across
experts but rejects splitting a matrix along either of its last two axes.

All fields below belong to `train.optimizer`. The first ten require explicit inputs for MuonAdamW and Mini DistMuon. The values shown are field declarations. Check the Mini constraints in the last column.

| Field | Default | Meaning |
|---|---|---|
| `muon_lr` | `0.02` | Finite positive learning rate for Muon matrix groups. |
| `muon_momentum` | `0.95` | Momentum EMA factor in `[0, 1)`. |
| `muon_nesterov` | `True` | Apply Nesterov momentum before Newton–Schulz orthogonalization. |
| `muon_ns_steps` | `5` | Newton–Schulz iterations, from 1 to 20. |
| `muon_weight_decay` | `0.0` | Muon decoupled weight decay. |
| `muon_min_ndim_size` | `4096` | MuonAdamW checks the total element count of the entire 2D, 3D or 4D tensor. |
| `muon_include_router` | `False`, K3 DistMuon `True` | For MuonAdamW, `True` removes only the 2D `gate` name exclusion. The size threshold still applies. Mini DistMuon requires `False`. |
| `muon_ns_dtype` | `"bf16"` | Newton–Schulz precision. K3 DistMuon requires BF16. See the Mini layouts below for FP32 support. |
| `muon_scale_factor` | `1.0`, K3 DistMuon `0.2` | Scale the update. Both DistMuon paths require `0.2`. |
| `muon_gather_mode` | `False` | For MuonAdamW, `False` applies the BlockMuon approximation to each 2D shard and requires the same DP and shard degrees on a full Grain resume. `True` gathers 2D weights for full-matrix Newton–Schulz and permits resizing if the other checks pass. Mini DistMuon requires `True`. |
| `dist_muon_compile_ns` | `None` | For Mini DistMuon in text SFT or GRPO, set `False` for eager Newton–Schulz. Only EP4 with the TitanInfra optimizer supports `True` for compiled execution. Omit for Kimi K3. |
| `dist_muon_ns_backend` | `None` | Mini defaults to TitanInfra quintic NS (`titaninfra`). The `torchtitan` reference requires eager BF16. Keep backend fixed across restarts. |
| `max_nccl_ctas_for_comms` | `None` | DistMuon only. Cap NCCL thread blocks for matrix transfers. Omit to keep Kimi K3 at 8 and Mini uncapped. Use `0` to remove the cap. Positive integers up to `2147483647` require CUDA/NCCL and GPU-resident parameters. Lower caps may leave more room for compute. |
| `muon_ns_inductor_deterministic` | `None` | Pin Inductor determinism to true or false for MuonAdamW or compiled Mini DistMuon. Omit for native reference and eager Mini. Match replay. |
| `muon_qk_clip_tau` | `None` | MuonAdamW only. A finite positive threshold enables an extra post-step [QK-Clip hook](research.md#qk-clip-thresholds). |

For each head, the hook multiplies the Frobenius norms of the Q and K weights,
divides by `sqrt(head_width)` and compares the result with `train.optimizer.muon_qk_clip_tau`.
This proxy uses only NoPE components for MLA and does not measure attention
logits. When GQA shares keys, the hook scales only Q. It leaves gate rows, V
and frozen weights unchanged.

Keep `None` for `deepseek_v4` (unsupported shared `wkv`) and `kimi_k2_7`
(native FlexAttention QK-Clip at 100). Both reject an extra hook. `None`
leaves native clipping active. With pipeline parallelism, at least one stage
must own a supported trainable pair. Stages with only an output head or
normalization skip the hook. Registration fails if no pair exists across
the model, only one side is frozen, the optimizer lacks either weight or
the fused QKV layout is unknown. For distributed weights, use ordinary
row or column sharding or replication. Partial and strided placements
are unsupported.

Kimi K3 DistMuon requires `data_loading="full_preload"` and `tp=1`.
FlexShard manages the layout. Omit `muon_gather_mode` and `muon_min_ndim_size`.
DistMuon selects matrices by name, including router gates. Keep these matrices
out of `layer_lr_overrides` and `freeze_params`.
Leave the scale, router selection and precision at their fixed values above.
Use `TrainConfig.from_manifest` to read older exports that recorded the
generic Muon defaults for K3.

For `MuonAdamW`, choose an independent Muon rate (`muon_lr=0.02`,
`muon_scale_factor=1.0`) or a shared rate (`muon_lr == lr`,
`muon_scale_factor=0.2`). Start with `optimizer.state_dtype="fp32"`
and `param_dtype="fp32"` unless the model profile requires another precision.

For Inkling 2 Mini with Grain, both AdamW and DistMuon require `dtype="bf16"`
and `param_dtype="fp32"` in `ModelConfig` and `state_dtype="bf16"`
on the optimizer.
The [complete Mini DistMuon recipe](training.md#distmuon-for-text-sft)
uses a shared rate and shows the matching mesh and checkpoint settings.

### Mini DistMuon

Keep `model.cpu_offload=False` for both text SFT and GRPO. EP4 and EP8
require the local matrix shards to stay on the GPU.

Pass `DistMuonConfig(...)` as `train.optimizer`. As with `MuonAdamW`, explicitly supply
all ten fields from `muon_lr` through `muon_gather_mode` above, even when
using the displayed defaults. Mini DistMuon applies Newton–Schulz to each complete logical
matrix, handling the gate and up projections in W13 separately. Set
`muon_gather_mode=True`, `muon_scale_factor=0.2`, `muon_min_ndim_size=4096`,
and `muon_include_router=False`. Keep `muon_momentum` below one. AdamW handles
trainable routers. Set `freeze_params=["vision_encoder"]`. Omit
`muon_qk_clip_tau` and `vision_training`.

- **Text SFT** uses Grain. Set `model.freeze_expert_bias=True`. In `TrainConfig`,
  set `grain_budget_policy="cumulative"`, `grain_end_policy="infinite"`,
  `deterministic_training=True`, `shuffle=False` and `num_workers=0`.
  Supply a `seed` and an explicit step count. Use `chunked_loss=True`, `loss_num_chunks=8`,
  `local_batch_size=1`, `global_batch_size=8` and `seq_len=512` or `1024`.
  Start with `ep_backend="standard"`. Changing the [expert backend](#moe-model-options)
  preserves the full-matrix requirement.
- **[Text GRPO](rl-settings.md#mini-distmuon)** receives rollout
  batches. Omit `train.data_loading` and use `ep_backend="standard"`. Keep
  `train.chunked_loss=False` and `train.loss_num_chunks=1`. Configure
  policy loss chunks with `algorithm.num_loss_chunks`.

Use `tp=cp=pp=1` and eight **trainer** ranks. Set `dist_muon_compile_ns`
explicitly. Keep the optimizer, layout and Newton–Schulz backend fixed on resume.

| `ep` | `dp_replicate × dp_shard` | Newton–Schulz execution |
|---|---|---|
| 8 | 1 × 8 | Set `dist_muon_compile_ns=False` and `muon_ns_dtype="bf16"`. Leave `muon_ns_inductor_deterministic` unset. |
| 4 | 2 × 4 | TitanInfra supports eager or compiled execution. Only the compiled path accepts `muon_ns_inductor_deterministic`. The TorchTitan reference always requires eager BF16. |

### Parameter groups

**Kimi-VL with AdamW and `full_preload`.** Match registered parameter names
in declaration order. The first match claims a parameter. The leading
`^` anchors each pattern at the start of the name, so the text-layer
rule skips `vision_encoder.layers.*`.

| Parameter | Multiplier | Peak LR | Cosine floor at `min_lr_ratio=0.1` |
|---|---:|---:|---:|
| Text layers 0–3 | 0.5 | `5e-6` | `5e-7` |
| Token embeddings | 0.1 | `1e-6` | `1e-7` |
| Other trainable parameters | 1 | `1e-5` | `1e-6` |

Changing `train.optimizer.lr` scales all three groups. To change only one group, edit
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
Only Inkling 2 Mini supports `layer_lr_overrides` with `MuonAdamW`.

For `full_preload` AdamW and RL, write each name rule as a Python regular
expression. For example, `freeze_params=["attention_norm|ffn_norm"]`
searches for either substring. Use `r"^output\.weight$"` to match only
the top-level weight. RL checks each rule before changing gradient flags.
The built-in vision module names are alternatives across model families.
If you used alternation in an older RL run, verify which parameters were
frozen before reusing its optimizer state.

**Standard Grain.** For Qwen3, Qwen2.5 and GPT-OSS text decoders, omit
`freeze_params` or pass `[]`. Preflight rejects nonempty freeze rules
because these decoders have no vision encoder. Omit `layer_lr_overrides`
on the standard Grain path.

For a supported model whose only multimodal encoder is `vision_encoder`,
use `freeze_params=["vision_encoder"]` with AdamW, `pp=tp=cp=ep=1`
and text streams without media or validation data. Grain freezes the
whole module before constructing the optimizer and excludes its parameters
from the groups. FULL checkpoints retain its weights. Keep the same freeze
layout on resume and check the [model and layout restrictions](training.md#grain-dcp).
Mini message SFT has [separate rules](training.md#inkling-2-mini).

| Field | Default | How to choose |
|---|---|---|
| `layer_lr_overrides` | `None` | Ordered regular expressions with finite, nonnegative LR multipliers. Use the first matching group. |
| `freeze_params` | `None` | Freeze rules depend on the training path above. Recheck group membership after a rename. |
| `vision_training` | `None` | For ordinary training use Mini message SFT with `data_loading="streaming"` and AdamW. Clear `freeze_params` first. |

In `VisionTrainingConfig`, set at least one of `backbone` (vision tower
excluding the connector) and `connector` (merger or projector). Both default
to `None` and inherit the stage. In each `VisionGroupTrainingConfig` supply
`freeze`, `lr_multiplier` or both. Each defaults to `None`. Set `freeze=True`
to remove the group from updates. For a trainable group, a positive finite
multiplier scales its scheduled base rate. A frozen group has no rate.

Omit this field for `full_preload` and text decoders such as Qwen3.
An active vision group needs an image-enabled message stream. With RL,
omit `data_loading`. Supported vision models accept only explicit freezes
(`freeze=True`) and require `pp=1`.

### MoE bias scheduling

| Field | Default | Meaning |
|---|---|---|
| `moe_bias_schedule` | `None` | `MoEBiasSchedule(calibration_steps=..., calibration_multiplier=..., freeze_after=...)`. |

The [Mini recipe](training.md#inkling-2-mini) uses the family default `bias_gamma=0.001` without a schedule or auxiliary balancing loss. For Mini, keep `moe_load_balance_coeff=None` to inherit the default or supply a positive override. Zero is rejected; use `freeze_expert_bias=True` to stop updates.

`MoEBiasSchedule` inherits the family's base bias step size unless `ModelConfig.moe_load_balance_coeff` overrides it. Before forward/backward, the engine uses the 1-based step `num_completed_steps + 1`. Resuming after step 20 therefore uses step 21.

- `calibration_steps=N` (default `0`) adds N steps with parameter learning rate zero. On steps 1 through N, `calibration_multiplier` (default `50.0`) scales the base bias step size. The base rate applies afterward.
- `freeze_after=K` (default `None`) sets the bias step size to zero from step K+1, even during calibration.
- With `freeze_expert_bias=True`, use `calibration_steps` alone for a zero-LR phase. Omit `freeze_after` and leave `calibration_multiplier` at its default. A different multiplier requires both positive `calibration_steps` and active bias updates.

RL requires `train.moe_bias_schedule=None`. For ordinary training without
expert bias, set only `calibration_steps` if you need a zero-LR phase.
There is no bias update to multiply or freeze. The default multiplier
has no effect on that phase.

### Validation, data loading, and checkpoint

Choose the loader before setting worker counts. Grain can load in worker
processes. `full_preload` packs in the current process and RL receives batches
from rollout. For those two paths omit the pool size, CPU allocation and
prefetch controls. An explicit `num_workers` must be zero.
If omitted, `num_workers` follows the loading mode even after a recipe round trip.
An explicit zero keeps loading in the current process when switching back to Grain.
Only Grain uses `grain_max_bytes`, `grain_max_pixels`, `grain_device_memory_budget`
and `grain_checkpoint_hash_workers`. For RL checkpoints with a bound task pair,
independent MTP or DistMuon with `dist_muon_compile_ns` explicitly set,
`resources.checkpoint_hash_workers` controls the number of shard readers and
`resources.checkpoint_prefetch_depth` controls prefetch within each shard
(default 0, range 0–4). See [RL checkpoint timing and memory](training-settings.md#diagnose-slow-rl-checkpoint-saves).

Remove `persistent_workers`, `pin_memory`, `image_decode_workers`,
`image_decode_prefetch`, `skip_corrupted_samples` and `max_consecutive_errors`
from Python recipes. Neither training loader consumed them. The `full_preload`
reader skips rejected records, propagates unexpected errors and fails if a
stream yields no usable rows. Use `TrainConfig.from_manifest` or
`RLConfig.from_manifest` for a verified older export.

| Field | Default | Meaning |
|---|---|---|
| `data_loading` | `"streaming"` | Ordinary training reads indexed data through Grain. Choose `"full_preload"` for Kimi-VL. Omit this field for RL. Resume with the same input path. |
| `grain_budget_policy` | `"exact"` | `exact` targets each step. `cumulative` chooses the nearest whole-row prefix across steps for full-sample messages. Use `strict` or `infinite`. Each planner requires zero internal calibration steps. [Two-phase Qwen3 SFT](training.md#two-phase-grain-sft-cp1) runs its 100 calibration updates as a separate phase. |
| `grain_end_policy` | `"strict"` | Require alignment, discard a short tail (`drop_last`), continue across passes (`infinite`) or cycle individual text streams (`cycle` requires explicit steps, exact hard truncation and no media or quotas). |
| `grain_trim_alignment` | `None` | Mini SFT only. Drop shared right padding after rounding the longest DP row up to a multiple of this value. Use multiples of 128 dividing `seq_len` and divisible by `loss_num_chunks`. Requires local batch one, AdamW, chunked CE and block-causal Flex. Shapes may affect rounding. |
| `grain_planner_window` | `16` | Grain only. Probe 1–1,024 source rows globally per planning round. A larger window can reduce coordination while reading more rows at once. Check the byte and pixel caps, especially with images. This leaves the token target and `prefetch_depth` unchanged. Omit it for `full_preload` and RL. |
| `grain_max_bytes` | `None` | Raw input cap per window. `None` or zero selects 1 GiB text or 32 GiB multimodal. More concurrent windows can increase RAM even with a fixed cap. |
| `grain_max_pixels` | `None` | Decoded pixels per window. `None` or zero selects 64 Mi pixels for text and 1 Gi pixels with media. |
| `grain_device_memory_budget` | `268435456` | 256 MiB per rank for device input tensors including visual patches. Account for model and activation memory separately. |
| `val_streams` | `None` | Validation streams using the same `StreamConfig` type. |
| `eval_freq` | `500` | Validation interval in optimizer steps. |
| `eval_steps` | `-1` | Steps per evaluation. `-1` removes the step limit. Set a positive count when using `val_streams`. Use `eval_freq` to change how often evaluation runs. |
| `tokenizer_path` | `None` | Tokenizer path, usually the model asset directory. |
| `num_workers` | Grain `1`, otherwise `0` | Worker processes per rank. Grain also accepts `0` to load inline. |
| `prefetch_factor` | `None` | Grain alias for `prefetch_depth`. Increase after checking worker RAM and data wait. |
| `prefetch_depth` | `2` | Grain worker depth in `[1, 64]`. Omit it to use `prefetch_factor` if supplied. When set together they must agree. |
| `multimodal_worker_cpu_ratio` | `1.0` | Ratio of bound cores for multimodal image-decode tasks versus tokenization tasks. Scheduling is by CPU task kind, not by stream: tokenization work enters the tokenization pool and image/video decoding enters the multimodal pool; mixed ranks split their domain by this ratio and merge per-sample results in order. Unsplit multimodal paths (structured interleaved, `kimi_vl` `_kimi_chat`) keep the legacy whole-job multimodal pool behavior. |
| `worker_cpu_cores` | `None` | Explicit per-rank (per-GPU) worker core count override; `None` derives it from usable CPUs ÷ local DP ranks/GPUs. |
| `shuffle` | `False` | Shuffle records within each stream before packing. |
| `shuffle_seed` | `9176` | Controls stream draws even when `shuffle=False`. Separate from model `seed`. |
| `logging.save_weights` | `True` | Set to `False` for logs-only runs. This skips all checkpoint writes, including the last one. Leave `last_save_model_only` and `last_save_in_hf` off. |
| `logging.checkpoint` | `None` | Optional `CheckpointSchedule` with `enabled`, `interval`, `save_first`, `save_last` and `keep_latest_k`. Set each control once. Conflicting legacy values are rejected. |
| `ckpt_subdir` | `"checkpoints"` | Checkpoint directory under the run output. Use a fresh destination when starting a new stage. |
| `grain_checkpoint_hash_workers` | `4` | Use 1–8 readers to hash Grain shards, capped by the shard count. Reduce this if other jobs stall on shared storage. All shards are still checked. |
| `initial_load_path` | `None` | Initialize from an HF directory or DCP root or step. This overrides the trainer’s HF argument. A completed training step in the destination takes precedence over initialization. Use an empty destination for a new stage. |
| `initial_load_in_hf` | `False` | Set to `True` for an explicit HF safetensors directory. Leave it off for DCP. |
| `initial_load_model_only` | `None` | HF loads weights only by default. An ordinary training DCP restores full state. Set to `True` for LoRA base weights or to start a supported new stage with a fresh optimizer, scheduler and data cursor. |
| `ckpt_interval` | `500` | Checkpoint interval in optimizer updates. For [RL](rl.md#checkpoint-and-verification-costs), empty draws do not advance it. |
| `keep_latest_k` | `3` | Keep the latest k checkpoints; `0` keeps all, `1` is not supported. |
| `resume_from` | `None` | Grain resumes the latest complete step in the source directory. Passing `step-N` also searches its parent. A completed destination must match that step or descend from it, and takes precedence. |
| `exclude_from_loading` | `[]` | Where supported, skip `optimizer`, `lr_scheduler`, `dataloader` or `train_state`. Skipping `optimizer` also requires skipping `lr_scheduler`. [Full DCP checks](training-settings.md#full-dcp-compatibility) still apply. |
| `async_checkpoint` | `"disabled"` | `disabled`, `async`, or `async_with_pinned_mem`. |
| `last_save_model_only` | `False` | Save only model weights at the end. |
| `last_save_in_hf` | `False` | Also export final HF safetensors; requires `last_save_model_only=True`. |
| `export_dtype` | `"float32"` | HF export precision: `float16`, `bfloat16`, or `float32`. |
| `enable_first_step_checkpoint` | `False` | Save once at step 1 to validate checkpoint storage early. |

### Logging

Use `LoggingConfig` on `TrainConfig.logging` for pretraining, CPT, SFT and RL. `Schedule` combines effective `metrics`, `diagnostics`, `profiling`, `rl`, `tensorboard`, `wandb`, `trackio` and `checkpoint` settings. Its `due(step, final=False)` method checks a positive optimizer update number. `RLConfig.schedule` separately orders rollout, training and publication.

`LoggingConfig(enabled=False)` disables optional monitoring and keeps checkpoints and required run records. See [training settings](training-settings.md) for defaults, individual switches, archive paths and recovery.

**Set independent intervals.** To add diagnostics to the SFT example,
replace its `logging = LoggingConfig(...)` block before building `TrainConfig`.
Keep the imports above and add the following ones.

```python
from titaninfra.config import MoEHealthConfig, PeriodicDiagnosticsConfig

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
| `deterministic_training` | `False` | Requires `seed`. Grain seeds Python and NumPy in each trainer process from its effective Torch seed, using the low 32 bits for NumPy. A full restart restores saved random states. Compare runs with the same device mesh, data order and kernels. |
| `seed` | `None` | Optional global training RNG seed. |
| `log_interval` | `10` | Metric/log interval in steps. |
| `dump_folder` | `./outputs` | Output root. |
| `task_name` | `None` | Optional suffix for output and checkpoint directories. |
| `comm_init_timeout_seconds` | `3600` | Process-group initialization timeout. |
| `comm_train_timeout_seconds` | `3600` | Collective-communication timeout during training. |
| `enable_wandb` | `False` | Enable Weights & Biases logging. |
| `wandb_project`, `wandb_entity`, `wandb_run_name`, `wandb_run_id` | `None` | WandB project, team, display name, and resume ID. |
| `wandb_tags`, `wandb_notes` | `None` | Optional comma-separated tags and notes. |
| `wandb_mode` | `"offline"` | `offline`, `dryrun`, or `online`. |

## ProfilingConfig

Choose one of these examples for `TrainConfig.logging`. The first records block metrics and a trace during Grain training. The second records block counts and rollout data during RL.

```python
from titaninfra.config import (
    BlockMetricsConfig, LoggingConfig, PeriodicDiagnosticsConfig,
    ProfilingConfig, ResourceMonitorConfig, RLDiagnosticsConfig,
)

grain_logging = LoggingConfig(
    diagnostics=PeriodicDiagnosticsConfig(
        resources=ResourceMonitorConfig(enabled=True),
        block_metrics=BlockMetricsConfig(enabled=True, loss=True, token_counts=True),
    ),
    profiling=ProfilingConfig(kineto=True, profile_freq=100),
)
rl_logging = LoggingConfig(
    rl=RLDiagnosticsConfig(block_metrics=True, rollout_parquet=True),
)
```

- **Resource sampling** uses `logging.diagnostics.resources`. It defaults off. When enabled it runs every five seconds. Enable it before selecting `training_memory` or `vllm_scrape`. `RLConfig.resources` controls GPU placement separately.
- **Grain block metrics** require at least one of loss or token counts. Check [block metrics](training.md#grain-block-metrics) for supported workloads.
- **RL records** use `logging.rl`. Set `block_metrics` to a boolean. Options such as `record_rollouts`, `rollout_parquet`, `logprob_ulp` and `record_gae_evidence` may add synchronization and disk writes. See [RL diagnostics](rl.md#diagnostics-boundaries).
- **Train and rollout agreement** can be observed with `train.logging.rl.logprob_ulp=True`. Compare [valid action tokens across ranks](rl.md#train-and-rollout-precision) at the same policy version. Leave `parity.mode="off"` for observation alone. The [pre-optimizer checks](rl.md#pre-optimizer-parity) are opt-in.
- **DSpark request metrics** use `train.logging.rl.spec_decode_metrics` (default `False`). With logging enabled, select a [DSpark mode](rl-settings.md#choose-the-draft-used-for-generation) and enable JSONL or Parquet rollout export.
- **Profiling** uses `logging.profiling`. Capture Kineto and Nsight Systems in separate ordinary training runs. Set `profile_freq` at least as high as the sum of warmup and active updates. Disabling `logging.enabled` also suppresses launcher requests for capture. Leave profiling off for production.

| Field | Default | Meaning |
|---|---|---|
| `kineto` | `False` | Collect torch.profiler traces. |
| `profile_freq` | `100` | Trace cycle frequency. |
| `profile_active` | `2` | Active steps per cycle. |
| `profile_warmup` | `3` | Warmup steps before active profiling. |
| `profile_skip_first` | `5` | Steps skipped before the first cycle. |
| `profile_export_dir` | `"profile_traces"` | Fallback trace output directory; managed runs place traces under the run's `profiles/traces` directory. |
| `memory_snapshot` | `False` | Enable memory snapshots for OOM diagnosis. |
| `profile_with_stack` | `False` | Record Python stacks; significant overhead. |
| `profile_with_flops` | `True` | Collect FLOPs estimates for MFU analysis. |
| `nsys_range` | `None` | Grain capture window. `"20:24"` includes updates 20 through 24. Absolute step numbers start at one and continue across restarts. |
| `nsys_moe` | `False` | Add MoE markers during Grain Nsight Systems capture. |

## StreamConfig

### Source and tokenization

| Field | Default | Meaning |
|---|---|---|
| `local` | required | Use a filesystem path. With `remote`, point it at a separate writable cache directory. |
| `remote` | `None` | Parquet or Lance source. Omit credentials, queries, fragments and `..` components. For JSONL, use `local` alone. |
| `split` | `None` | One child name under the source directory, without path separators. |
| `cache_limit` | `None` | Requires `remote`. Use a positive integer byte count as a string or a size such as `"1 GiB"`. Each remote stream defaults to 1 GiB excluding output metadata. |
| `tokenizer_name` | `None` | For Kimi-VL use `kimi_vl`. Load assets from `TrainConfig.tokenizer_path`. |
| `data_type` | `"text"` | `text` or `messages`. |
| `text_key` | `"text"` | Source text field for `text`. |
| `messages_key` | `"messages"` | Source conversation field for `messages`. |
| `family` | `None` | Use `kimi_vl` for Kimi messages. Grain resolves its encoder from the model. |
| `image_budget` | `None` | Only Inkling messages with `resolution_policy` and `FULL_SAMPLE`. Keep `validate_template_alignment=False`. |
| `resolution_policy` | `None` | Requires `FULL_SAMPLE`, selected automatically when packing is omitted. Store media in Parquet or Lance binary columns (`images` or `media.media_bytes`). JSONL is text-only. |
| `add_bos_eos` | `True` | Text-only BOS/EOS insertion; do not explicitly set it to `True` for messages. |
| `validate_template_alignment` | `False` | Compare early samples with HF tokenization as a diagnostic. |

Text and message streams share conversion, scheduling, packing, and resume.
Message tokenization uses native family encoders, not a Jinja training fallback.
Document boundaries come from `positions == 0`, not from BOS/EOS markers.

### Packing, mixing, and history

| Field | Default | Meaning |
|---|---|---|
| `pack_strategy` | `HARD_TRUNCATE` | Text defaults to `HARD_TRUNCATE`. Check reader support for `SENTENCE_BOUNDARY`. Messages allow only `FULL_SAMPLE` (default) or `NO_PACK`. Setting `resolution_policy` requires `FULL_SAMPLE`. |
| `sentence_end_tokens` | `[]` | Only for text with `SENTENCE_BOUNDARY`. That mode requires one or more nonempty terminators. |
| `proportion` | `None` | Packed-row weight in `[0, 1]`. Set `steps` explicitly. At least one weight must be positive when using this mode. |
| `repeat` | `None` | Omit `steps`. Scale the admitted record count for `streaming` or packed-row budget for `full_preload`. |
| `choose` | `None` | Positive integer. With `streaming`, set the admitted record quota and omit `steps`. With `full_preload`, weight the packed-row draws and set `steps` explicitly. |
| `stream_id` | `None` | Unique within each group; match the bundle ID when provided. |
| `message_mask` | `None` | Selects manual supervision on messages. Omit `thinking_scale` and explicit `sft_mask_mode="auto"`. |
| `sft_mask_mode` | `"auto"` | Binary assistant targets with explicit zero respected. `manual` preserves message weights. Use binary masks with `full_preload`. |
| `thinking_scale` | `None` | Per-stream thinking loss scale in `[0, 1]`. Overrides the per-sample setting. |
| `thinking_mode` | `None` | Stream-level `on`/`off` override for the reasoning branch. |
| `max_turns` | `None` | Keep system messages and the last N user queries with all associated tool calls, observations and replies. `user_query=False` does not start a turn. |
| `history_policy` | `None` | Use `keep_last_n` with per-type `keep` or `drop`, or set `insert_summary=True` for a supported encoder. |

Use one mixing mode per run. Each stream can set at most one of `proportion`,
`repeat` and `choose`. Keep message-specific settings such as `messages_key`,
`sft_mask_mode`, `thinking_scale`, `max_turns` and `history_policy` at their
defaults on text streams.

With `insert_summary=True`, supply a `HistorySummaryBlock` and omit
`keep_last_n` and `per_type`. Other history policies require `keep_last_n ≥ 1`
and a nonempty `per_type` mapping. Current-turn blocks remain unchanged.

Omit `history_policy` to use the encoder default. An empty dictionary is
invalid. When you export a window policy, the full record includes
`insert_summary=False`. For a supplied summary, it includes
`keep_last_n=None` and `per_type={}`. See the [history examples and encoder
limits](message-system.md#6-history-policy) and [RecordV1 import and export](api.md#grain-cli-and-recordv1-api).

### Nested stream controls

- `MessageMaskConfig.history_scope` defaults to `all_assistant`. Narrow it to `last_user_turn` or `last_assistant`. `type_overrides` defaults to `{}` and sets nonnegative block multipliers. External images, tool results and summaries require zero. `supervise_only` defaults to `None`. A nonempty allowlist selects from `action`, `text`, `thinking` and `tool_use`. The allowlist and action overrides require Inkling or Qwen3 messages. Keep the Kimi training mask binary.
- For example, `history_policy={"keep_last_n": 1, "per_type": {"thinking": {"action": "drop"}}}` removes reasoning from earlier turns. Unlisted block types are kept. The parser accepts `summarize` with an optional nonblank `summary_template`, but no built-in encoder supports per-block summarization. For supplied summaries, use `insert_summary=True` with DeepSeek V4 or Kimi-VL.
- `ResolutionPolicy.min_pixels` and `max_pixels` default to 65,536 and 16,777,216. Keep the lower bound positive and no greater than the upper one. Resizing depends on the encoder. Mini uses a padded 40-pixel grid.
- Supply all four `ImageBudgetConfig` limits. For Mini, `Inkling2ImageBudgetConfig` defaults to `min_side=40`, `max_side=4096`, `max_tokens_per_image=1024` and `max_tokens_total=2048`. Keep `40 ≤ min_side ≤ max_side ≤ 4096` pixels for Mini. Both `max_tokens_per_image` and `max_tokens_total` must admit the minimum grid. The group must also fit the available prompt space. Omit both image settings in the Kimi text tutorial.
