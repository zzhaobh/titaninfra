# Native RL (GRPO and PPO)

[简体中文](../zh-CN/rl.md) · [README](../../README.md) · [API reference](api.md) · [Training](training.md) · [RL settings](rl-settings.md)

Use `OfflineTrainer` for pretraining, SFT and CPT. Choose `RLTrainer` when the
policy must generate the replies used for learning. Both APIs share
`ModelConfig` and `TrainConfig`. Import configuration types from `titaninfra.config`. Use `from titaninfra import OfflineTrainer, RLTrainer` and call `.run()` to start the selected trainer.

## Follow one Kimi-VL rollout

Start with the [complete GRPO example](../../README.md#grpo) for the 16B
Kimi-VL MoE. These three sections of its `RLConfig` determine where a
question comes from, who produces the answers and how the group is scored.

```python
from examples.rl import math_env
from titaninfra.config import ExpertReplayConfig, FunctionEnvConfig, FunctionRubricConfig, GRPOConfig

environment = FunctionEnvConfig(
    dataset="titaninfra.config:GSM8KDatasetConfig",  # Import the trusted task builder.
    dataset_kwargs={
        "split": "train",  # Keep evaluation questions separate.
        "seed": 0,  # Fix the subset independently of the generator seed.
        "max_samples": 4,  # Increase this for more draws, including empty draws.
        "max_prompt_chars": 4096,  # Filter source text before tokenization.
    },
    dataset_mode="stream",  # Consume the next question on each draw.
    rollout_fn=math_env.rollout,  # Calls ctx.generate(sample.messages).
    max_turns=1,  # Function environments allow one turn.
    timeout_seconds=None,  # The rollout token budget still limits generation.
)
rubric = FunctionRubricConfig(fn=math_env.reward)  # Score the sampled answer.
algorithm = GRPOConfig(
    num_prompts_per_step=1,  # Number of questions per draw.
    group_size=2,  # Sample two replies per question.
    clip_epsilon=0.2, kl_coef=0.0,  # Use the supported zero-KL objective.
    normalize_advantage=True, advantage_epsilon=1e-6,  # Normalize within each group.
    loss_reduction="token_mean",  # Average over eligible action tokens.
    expert_replay=ExpertReplayConfig(enabled=True),  # Preserve the sampled MoE routes.
)
```

1. **Read one task.** The [dataset builder](../../titaninfra/rl/datasets/gsm8k.py)
   selects a seeded subset of a pinned GSM8K training split. A `Sample`
   contains messages, an ID and metadata including the reference answer.
2. **Generate two replies.** The [rollout function](../../examples/rl/math_env.py)
   sends the messages to vLLM for each sibling. Each completion carries
   its own sampled token IDs, behavior log probabilities and policy version.
   The reference answer stays in metadata for scoring.
3. **Build the update.** GRPO compares eligible rewards
   within the group. With two completed answers and binary
   scores, one correct and one incorrect gives a learning signal. Two equal
   rewards yield an empty draw. The stream advances without an optimizer
   update. The trainer packs admitted trajectories and masks prompt tokens.

**For RL rollouts, exclude the entire trajectory if generation is cut
short in any turn.** Apply this before computing group statistics or
pooling across ranks during training, rollout preflight, online RL
evaluation and comparisons of generated RL trajectories. Exclude every
turn from both the numerator and denominator for rewards, success rates,
variance, advantages, loss and token-level precision. Preserve genuine
zero rewards on completed answers. Never score a cutoff as incorrect.

Report the eligible count for each metric. For paired comparisons, keep
only pairs eligible on both sides. Skip empty groups. If no eligible
observations remain, report the metric as unavailable. Keep raw records
for audit. Report attempts, truncations and the truncation rate
(truncations divided by attempts). Include every attempt in elapsed time
and GPU cost.

Independent benchmarks keep every question in the fixed denominator,
including those with a response that hit the length limit. Follow the
benchmark's scoring protocol. The RL rule does not change how SFT or
pretraining handles data truncation, padding, packing or loss masks.

**Omit `train.data_loading` for RL.** Any explicit value, including
the default `"streaming"`, fails validation. `RLConfig` leaves the shared
`TrainConfig` unchanged. The trainer receives rollout batches directly without
starting Grain workers. Omit loader prefetch settings.
Export and reload the entire `RLConfig` to keep the field absent.

`dataset_mode="stream"` controls prompt traversal. The
[controller](../../titaninfra/rl/trainer.py) reads
`environment.dataset` and applies `dataset_kwargs` when constructing the
task iterator. A path like `/data/math.jsonl` belongs in the task reader's
arguments. The dataset field itself takes a trusted `module:attribute` path.

The default `"stream"` mode skips the restored data cursor on resume. If
the source runs out before the next complete draw, training stops with an
error. With `"fixed_batch"`, the controller reuses the first
`num_prompts_per_step` distinct prompts and generates fresh replies.
Omit `train.global_batch_size` and tune rollout concurrency independently.
See [batch sizing](rl-settings.md#1-recipe) for the packing and update rules.

<a id="debug-rl"></a>

### Trace one update from the recipe

Run this check from the repository root. Importing the [Mini GRPO recipe](../../recipes/inkling2_mini/grpo.py) uses the preview allocation and starts no workers. Rebuild the plan after editing the recipe.

```python
from recipes.inkling2_mini.grpo import cluster, config
from titaninfra.config import preflight

plan = preflight(rl=config, cluster=cluster)
trace = plan.explain(rl=config)
assert trace.data_loading.requested is None
assert trace.data_loading.resolved == "rollout" and not trace.grain_pools
print(trace.data_loading, trace.dp, trace.ep)
print(config.train.optimizer.lr, trace.learning_rates)
print(config.environment.rollout_fn, config.rubric.fn)
```

The plan reports `"rollout"` as the resolved input. Leave `train.data_loading`
unset in the recipe. When inspecting the bound trainer directly, check
`config.train.receives_rollouts`. The field `config.train.data_loading` still
shows its ordinary training default, `"streaming"`.

1. Follow `math_env.rollout` and [`boxed_math_reward`](../../titaninfra/rl/rubrics/math.py) from the recipe. Check the completion, finish reason and reward. The config stores their portable paths. See [function references](rl-settings.md#functionrubricconfig).
2. During a launch, step through `_validated_recipe`, `_bind_allocation`, `_build_runtime` and `_verify_runtime` in [`RLTrainer.run`](../../titaninfra/rl/trainer.py). Only trainer GPUs count toward DP. Rollouts arrive directly with zero ordinary loader workers.
3. Check each group's learning rate in the [training service](../../titaninfra/rl/services/trainer.py) before the update. Pass a matching `observed` receipt to `plan.explain` to verify the observed values. If equal rewards skip an update, follow the next eligible group. After publication, check the policy version used by the first new request.

## RecordV1 RL

The task reader uses Grain file-reading utilities. Install their dependencies and check one record on CPU. Pass the example’s `dataset` and `dataset_kwargs` to the `FunctionEnvConfig` above, replacing the temporary path with persistent local JSONL, Parquet, Lance or a complete [RecordV1](data.md#recordv1) directory. Select `math_reward` in the recipe. Optional `reward_type` must be `math`. Original fields travel as metadata; decimal `ground_truth` supplies `expected` and `answer`. Instead of `prompt`, use text `messages` with only `role` and `content`, ending with a user message.

Required `max_samples` bounds the ordered prefix. Defaults are 32 rows and 256 MiB per window (`batch_size`, `max_bytes`). Opening still verifies the snapshot. Use consistent, unique `sample_id`, `task_id` or `id`; missing IDs use source identity and ordinal. Duplicate IDs fail when encountered. Supply enough tasks for complete batches; `fixed_batch` reuses the first batch. The controller manages policy versions and commits.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from titaninfra.rl.datasets.records import tasks
from titaninfra.rl.rubrics.math import math_reward

with TemporaryDirectory() as tmp:
    # This one-row source exists only during the local check.
    path = Path(tmp) / "math.jsonl"
    # Keep the reference in metadata so the model sees only the question.
    row = dict(id="q1", prompt="1+1?", ground_truth="2", reward_type="math")
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    # The controller imports this function and passes the reader arguments below.
    dataset = "titaninfra.rl.datasets.records:tasks"
    dataset_kwargs = dict(path=str(path), max_samples=1)
    # Score a known answer without starting a model.
    sample = next(tasks(**dataset_kwargs))
    assert sample.sample_id == "q1" and math_reward(sample, "2").reward == 1
```

For converted tasks, point `path` at the complete bundle directory so the reader can decode the rows and preserve generated IDs after a rename. Omit `stream_id` and `split` from `dataset_kwargs` to inherit both from the manifest. Explicit values must match it.

## Quick Start

Run the complete [Kimi-VL GRPO](../../README.md#grpo) or [PPO](../../README.md#ppo) example from the repository root. Prepare a trusted local HF snapshot with its tokenizer, the task data and a fresh output directory. Make `examples.rl` importable on each worker. Start one controller with `python`. Monarch assigns GPUs from `resources`. The GRPO example uses two trainers and one generator. PPO uses two trainers and two generators. See the [mesh tutorial](kimi-vl-5d.md) for device assignments.

| Recipe | What it demonstrates |
|---|---|
| [examples/rl/inkling2_mini_grpo.py](../../examples/rl/inkling2_mini_grpo.py) | Default RL debugging recipe. Eight GPUs run synchronous OpenMath GRPO with looped Transformer layers, MoE and colocated sleep and weight publication. |
| [examples/rl/kimi_math.py](../../examples/rl/kimi_math.py) | Single-turn GRPO over GSM8K training questions. Two replies per prompt, strict native consistency, no preflight by default. |
| [examples/rl/kimi_openmath16.py](../../examples/rl/kimi_openmath16.py) | Wider single-turn GRPO: larger sibling groups and concurrent rollout groups, chunked lm_head+loss, preflight and periodic frozen-policy evaluation, and opt-in diagnostics. |
| [examples/rl/kimi_math16.py](../../examples/rl/kimi_math16.py) | Sixteen siblings per prompt over two single-GPU vLLM replicas (four-GPU topology). |
| [examples/rl/kimi_qa.py](../../examples/rl/kimi_qa.py) | Single-turn extractive QA: pinned-revision SQuAD train rows with deterministic EM/F1 rewards. |
| [examples/rl/kimi_tool_math.py](../../examples/rl/kimi_tool_math.py) | Bounded two-turn message environment: a strict-JSON calculator tool, per-sibling second turns, and one continuous training sample per rollout. |
| [examples/rl/kimi_gsm8k_tool.py](../../examples/rl/kimi_gsm8k_tool.py) | The same two-turn tool contract over pinned GSM8K calculator-annotation tasks. |
| [examples/rl/kimi_search_qa.py](../../examples/rl/kimi_search_qa.py) | Two-turn local lexical retrieval over pinned SQuAD answerable rows with deterministic QA rewards. |
| [examples/rl/kimi_rl_gym.py](../../examples/rl/kimi_rl_gym.py) | The project-owned deterministic task gym (arithmetic, local search, decimal arithmetic, leg counting, word sorting) behind one typed config. |
| [examples/rl/kimi_ppo.py](../../examples/rl/kimi_ppo.py) | Critic-free PPO (`advantage_estimator="batch_mean"`): the tool-math recipe with only the algorithm arm swapped. |
| [examples/rl/kimi_if.py](../../examples/rl/kimi_if.py) | Instruction-following PPO over the IF gym: single-turn or three-turn conversations with cumulative per-turn constraint scoring. |

Build `RLConfig` on CPU to check the parameters. Calling `RLTrainer(config, hf_ckpt_path=hf).run()` starts the runtime. The returned `RLResult.steps` counts optimizer updates committed during this invocation. Check `manifest.json` for draw counts, failures, policy versions and the latest durable checkpoint. In logs-only mode, `ckpt_dir` is `None`.

### Fixed Kimi math for throughput checks

[The fixed recipe](../../examples/rl/kimi_fixed_math.py) takes the longest rendered
prompt across both splits as `max_prompt_tokens`. Every draw requests fresh
answers to the same ordered questions. The default is 16 questions × 16
answers, a 32,768-token window and temperature 0.8. The experimental
DeepEP and DistMuon combination uses Kimi-VL-A3B, two EP2 trainer replicas
and a frozen vision encoder. Select `optimizer="AdamW", ep_backend="standard"`
for the control. Set `dispatch="early", groups_per_batch=2` to overlap
backward calls with generation. Only a complete draw can advance the policy.

For synchronous early dispatch, `ready_window` bounds how far a completed
group can move ahead of the oldest unfinished question. Omit it to keep
the original order. A window of 16 on a 16-question panel allows any
ready group to run. All siblings still finish. Exclude length stops before
computing group advantages. Flat groups consume rollout time and contribute
no loss. An empty draw moves the data cursor without updating the policy.

To reduce work on padding, set `packed_trim_alignment=8192` for a 32K
window. Each packed row keeps every real token and its ordered expert
routes. The longest occupied prefix across DP ranks determines the
aligned width. This setting also works with Kimi-VL ordered R3 in async
group mode. The response budget stays the same.

For a separate throughput experiment, use `AsyncConfig(group_mode=True,
max_policy_age=1, stale_policy="drop")`, stream input, PPO clipping and
no online evaluation. Each update needs the requested number of eligible
groups, so it can consume more questions than the fixed panel. Compare
committed loss tokens per second from first admission through final
verified publication. Include empty draws and time spent draining
in-flight requests. Report startup and final checkpoint costs separately.

### Geometry3K with Kimi-VL

Use [the Geometry3K recipe](../../examples/rl/kimi_geometry3k.py) with a local
[snapshot](https://huggingface.co/datasets/hiyouga/geometry3k/tree/fd21e533e1e50d0662a2bf7b223e60511bd5f8b7/data).
Pass its parent directory containing `data/*.parquet` as `path` and install the
`eval` extra for Math-Verify. The adapter checks all three files, excludes duplicate
training problems and keeps validation separate. The development smoke uses one
question and two siblings. The full recipe uses four questions with four siblings
each and a frozen 300-question validation snapshot.

For the Kimi image regression, start the trainer and generators from the same
[Kimi-VL-A3B-Instruct snapshot](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct/tree/398eede0903cd983a2bfa0cc634e9ac1d843f375).
The Thinking variant can repeatedly check a solution until it runs out of
tokens. Check stop reasons and reward variation among complete siblings when
the policy version stalls. Start a fresh run after switching weights.

Pass `context_tokens=16384` to `make_kimi_geometry3k_config` for a single-turn
window with up to 1,024 expanded input tokens and 15,360 generated tokens.
Omitting this option preserves the original 8,192-token window and 3,584-token
response limit. Multi-turn inputs still reserve room for a previous response.

A `length` finish on any turn excludes that whole trajectory before group ranking,
advantage estimation and loss. The raw slot stays in diagnostics. GRPO skips groups
with fewer than two complete answers or equal rewards. Only the final answer's
last complete `\boxed{...}` is scored. The response budget covers the entire
generation without forcing a thinking terminator.

The optional `rollout.repetition_detection` mapping accepts `min_pattern_size`,
`max_pattern_size`, `min_count` and a finite negative `reward`. The generator
receives the first three fields. Only the matching vLLM response
`finish_reason="repetition"` and `stop_reason="repetition_detected"` triggers
that reward. Omit the mapping to disable detection. A request timeout or a
malformed reply remains an execution error.

A packed DP column may contain only padding. With logprob parity enabled,
each nonempty column must meet the configured thresholds. The sum of observed
token counts must match the packed loss denominator before the optimizer can
step. A globally empty mask fails this check.

## GPU placement

The [OpenMath16 example](../../examples/rl/kimi_openmath16.py) normally
assigns two GPUs to training and two to generation. To keep EP2 and put
a generation replica on all four GPUs, set only `resources` in the builder.

```python
from examples.rl.kimi_openmath16 import make_kimi_openmath16_config
from titaninfra.config import ColocatedGPUConfig

config = make_kimi_openmath16_config(
    dump_folder="/outputs/kimi-shared",
    ckpt_subdir="ckpt",
    resources=ColocatedGPUConfig(gpus=4, trainer_gpus=2),
)
assert config.resources.allocated_gpu_count == 4
assert config.resources.trainer_gpus == config.model.ep == 2
assert config.resources.generator_gpus == 4
print(config.physical_schedule)
for i in range(config.resources.generator_gpus):
    server = config.generator_for_replica(i)
    print(i, server.gpu_memory_utilization, server.enable_sleep_mode)
```

Replicas 0 and 1 share trainer GPUs and target 40% memory each. Replicas
2 and 3 have dedicated GPUs and target 85%. All four sleep before training
and wake to receive the new weights. For four trainers with EP4 on the
same allocation, pass `ColocatedGPUConfig(gpus=4)`. The builder adjusts EP.
For the separate layout pass `DisjointGPUConfig(trainer_gpus=2, generator_gpus=2)`.
See [placement settings](rl-settings.md#5-placement) for field defaults
and [training mesh examples](kimi-vl-5d.md#rl-gpu-layouts) for sharding.

## Configuration shape

Use [RL settings](rl-settings.md) to check every public constructor, its defaults and cross-field restrictions. For CISPO, IcePop and DPPO see the [objective comparison](rl-settings.md#3-objectives).

`RLConfig` combines training, sampling and scoring settings. Inspect the assembled recipe, including `config.algorithm.expert_replay.enabled`, to check model-dependent defaults.

| Section | Purpose |
|---|---|
| `algorithm` | GRPO compares siblings. PPO uses a batch baseline or a shared critic. Set the group shape, clipping, reduction and optional TIS for the selected objective. |
| `environment` (typed union) | `FunctionEnvConfig` (trusted dataset/rollout import paths, single-turn), `MessageEnvironmentConfig` (bounded N-turn message environment), `RLGymEnvironmentConfig` (project task gym), `IFEnvironmentConfig` (instruction-following gym), or `ActorEnvironmentConfig` (any message environment on a standalone CPU env actor). |
| `rubric` (`FunctionRubricConfig` \| `CompositeRubricConfig`) | A trusted reward function or import path, or a composed rubric with weighted per-sibling terms and an optional group scorer. |
| `rollout` (`RolloutConfig`) | Sampling point, prompt/response token budgets, logprob mode, seed. |
| `resources` (`ColocatedGPUConfig` or `DisjointGPUConfig`) | Device order, trainer and generator counts, memory fractions, frozen weights, rollout workers and request concurrency. |
| `generator` (`RLGeneratorConfig`) | Server URL, sampling, context and prefix caching. Inspect `config.generator_for_replica(index)` for the resolved `VLLMConfig`. |
| `weights` (`VLLMWeightConfig`) | `"nccl"` sends full BF16 weights by default. `"sparse_nccl"` sends local BF16 deltas. Inkling-2 Mini with dense NCCL can set `match_inkling2_hf_export_dtypes=true` to preserve HF export FP32 parameters and buffers. The option accepts a boolean and defaults to `false`. |
| `schedule` (`SyncConfig` \| `PipelinedConfig` \| `AsyncConfig`) | Strictly synchronous steps, the on-policy DCP-save overlap (age 0), the bounded age-one lookahead, or bounded FIFO asynchronous rollout with `wait`/`drop`/`correct` stale-policy handling. |
| `stability` (`StabilityConfig`) | Consistency-gate mode and thresholds (recipe must state them explicitly). |
| `rollout_test` / `evaluation` | Optional frozen-policy preflight and periodic fixed-sample evaluation; `None` by default. |
| `train.logging.rl` ([RLDiagnosticsConfig](rl-settings.md#rldiagnosticsconfig)) | Optional block counts, rollout exports and precision checks. Sample identity and step records remain available. |

`num_prompts_per_step × group_size = train.global_batch_size` holds for every
recipe. `train.steps` is the total optimizer-update target across runs;
`RLResult.steps` counts updates committed by this invocation.

## Algorithms: GRPO, DAPO, critic-free PPO, and actor-critic PPO

Both `GRPOConfig` and `PPOConfig` default to `loss_reduction="sequence_mean"` when constructed alone. Explicitly set `loss_reduction="token_mean"` for `RLConfig`. GRPO computes advantages within each prompt group and requires `group_size >= 2` and `kl_coef=0`. Setting
`normalize_advantage=False` centers rewards within each group without dividing
by the group standard deviation (the Dr. GRPO de-normalization ablation).

`DAPOConfig(name="dapo", num_prompts_per_step=1, group_size=2, ratio_clip_low=0.20, ratio_clip_high=0.28)` is the
Clip-Higher arm: it shares GRPO's per-group advantages and token-mean reduction
while delegating to upstream TorchTitan `DAPOLoss` with an asymmetric PPO clip
band (`0 < ratio_clip_low <= ratio_clip_high < 1`), giving positive-advantage
low-probability tokens more room to increase. It composes with TIS (including
R3) and TIS expert replay on the same schedules as GRPO.

`PPOConfig(..., advantage_estimator="batch_mean")` is the second typed
algorithm arm. It is explicitly **critic-free**: one population mean/std
baseline over the whole pre-DP train batch (ddof=0, scale
`max(std, advantage_epsilon)`), no value model, no GAE, no value loss, and no
KL reference fields. Untrainable groups are excluded before estimation so
infrastructure failures never pollute the global baseline, and group-locally
flat batches stay admissible when the batch has variance. The loss is the same
shared upstream ratio + symmetric PPO clip used by GRPO; `PPOConfig` admits
`group_size >= 1`.

`PPOConfig(..., advantage_estimator="gae", critic=CriticConfig(...))` is the
actor-critic arm. A small shared-backbone value head (one bias-carrying
linear projection over the same decoder hidden states the policy loss
consumes, zero-initialized) is trained together with the policy: a no-grad
value pre-pass computes the behavior values over the exact training inputs,
token-level GAE turns them plus the episode reward into per-token
advantages/returns (`CriticConfig.gae_gamma`/`gae_lambda`; the normalization
switch and epsilon stay on the `PPOConfig`), and one backward + one optimizer
step updates the policy and the value head together under one combined
grad-norm clip. The value loss is a masked, optionally clipped token-mean
(`value_coef`, `value_clip_eps`), and the value head is never published to
the inference side. The arm is synchronous-only and runs at TP=1, PP=CP=1,
no MTP; pipelined schedules, PP/CP/TP > 1 and MTP model configs are loud
configuration errors. Reward variance is not an admission requirement (the
token-level GAE supplies the signal), so a globally flat reward batch still
commits a real update. The `CriticConfig` is model-neutral — no model names,
layer counts, or architecture switches.

Both `GRPOConfig` and `PPOConfig` (critic-free) accept `tis=TISConfig(...)` for
**decoupled truncated importance sampling** between the behavior policy `b`
(rollout) and the frozen old policy `o` (current trainer weights before the
update). A `@torch.no_grad()` pre-pass reuses the exact `ChunkedLossWrapper`
`lm_head` + `compute_logprobs` path to score `o`, then multiplies advantages by
`sg[min(exp(o - b), cap)]`. With `replace_denominator=True` (default), `o` also
replaces the PPO ratio denominator; `sequence_mask="geometric"` or `"upper_only"`
additionally filters trajectories whose mean `o - b` leaves `[seq_low, seq_high]`,
recomputing the global loss-token denominator with one DP `SUM` all-reduce (no
extra collective when `sequence_mask="none"`). Tokens whose behavior logprob is
non-finite stay excluded from both loss and denominator. R3 expert replay
composes with TIS: the frozen old-policy pre-pass replays the exact captured
routes through the shared `replay_microbatch` context, so `o` and the training
forward see identical expert paths. Setting paired `mask_low` / `mask_high`
(e.g. `mask_low=0.5, mask_high=2.0`, IcePop-style double-sided masking) zeros
out tokens whose uncapped ratio `exp(o - b)` leaves `[mask_low, mask_high]`,
removes them from the loss denominator with one DP `SUM` recount (failing
loudly if zero global tokens survive), and reports
`correction/tis_masked_fraction`; leaving both `None` keeps cap-only behavior.
Actor-critic GAE, MTP, TP/PP/CP > 1, and constrained training decoding are
rejected with TIS; policy ages above 1 require `AsyncConfig(stale_policy="correct")`.

### Dr.GRPO and GSPO

The [Dr.GRPO recipe](../../examples/rl/kimi_dr_grpo.py) uses `DrGRPOConfig` to center rewards without dividing by group standard deviation and fixes `token_normalizer` to the response budget. `GSPOConfig` clips one geometric-mean likelihood ratio per complete response (`clip_epsilon=3e-4`, `loss_reduction="sequence_mean"` by default). It requires `pp=tp=cp=1`, `num_loss_chunks=1` and no MTP. Both require `SyncConfig`, zero KL, and no expert replay, TIS or off-policy correction.

## Environments: function, message, gyms, and the environment actor

- **Function environment** (`FunctionEnvConfig`): trusted dataset and rollout
  import paths produce single-turn completions. `max_turns` must be `1`.
- **Message environment** (`MessageEnvironmentConfig`): a trusted per-sibling
  environment factory drives a bounded N-turn loop. `max_turns` is a strict
  integer in `[1, 8]` (default 2; bool/float/string/out-of-range values are
  validation errors). Later turns extend the same rollout through the
  renderer's token bridge: one rollout is one continuous training sample in
  which every assistant span keeps its original tokens, behavior logprobs and
  loss mask, and environment/user deltas are masked. The validated public
  recipes are the pinned two-turn calculator/GSM8K/local-search tools and the
  IF gym's fixed one/three-turn conversations; arbitrary multi-turn or
  tool-agent workflows are outside this release's validated support.
  Optional `compaction=CompactionConfig(trigger_tokens=..., max_compactions=...)`
  prunes the oldest complete interactions once the rendered prompt exceeds
  `trigger_tokens`, records an exact `CompactionEvent` token receipt, and starts
  a `FULL_RENDER` segment with an independent training document and a distinct
  per-segment `cache_salt` so stale prefix KV is never reused. Compaction
  currently requires synchronous GRPO without R3, TIS, or MTP.
  `partial_rollout=PartialRolloutConfig(mixed_version_policy="reject")` (default)
  rejects any trajectory whose verified per-token weight-version spans cross a
  policy version before scoring or training; `"audit"` logs per-version sampled
  token counts while still rejecting mixed-version batches from the optimizer.
- **RLGym** (`RLGymEnvironmentConfig`): a project-owned deterministic task gym
  with five typed per-task configs (`arithmetic`, `search`,
  `decimal_arithmetic`, `leg_counting`, `word_sorting`). Tasks are generated
  programmatically from a seed — no external registry, download, or LLM judge.
  `gym.size` must equal `algorithm.num_prompts_per_step`. These invariants
  follow the pinned gym dataset/factory paths onto every environment arm
  (typed, plain message, or actor), so a hand-written payload cannot bypass
  them through union fallback.
- **Tool sandbox** (`titaninfra.rl.environments.SubprocessToolSandbox`): wraps
  any picklable tool callable or `"module:attr"` path in a per-call POSIX worker
  with wall-clock timeout, `RLIMIT_CPU`/`RLIMIT_AS`/`RLIMIT_NPROC`/`RLIMIT_FSIZE`
  limits, process-group kill on expiry/cancellation, and idempotent `close()`.
  `ToolCallError` still surfaces as model `ERROR_PARSE`; timeout, resource-limit,
  protocol, or internal tool crashes raise `SandboxExecutionError` (an
  infrastructure failure, never a model-negative reward). It isolates CPU/memory
  and process lifetime only — it does not sandbox filesystem or network access.
- **LLM judge rubric** (`titaninfra.rl.rubrics.llm_judge.LLMJudgeReward`): scores
  open-ended QA or agent answers through any OpenAI-compatible
  `/v1/chat/completions` endpoint ([`LLMJudgeConfig`](rl-settings.md#llmjudgeconfig)), composable as a weighted
  `ComposedRewardFn` term. Credentials are read only from the environment
  variable named by `api_key_env`; redirects are disabled. Timeouts, HTTP errors,
  malformed verdicts, or out-of-range scores raise `LLMJudgeError` rather than
  fabricating a zero reward.
- **IF gym** (`IFEnvironmentConfig`): deterministic instruction-following
  tasks; see the dedicated section below.
- **Environment actor** (`ActorEnvironmentConfig`): an explicit opt-in
  (`workers >= 1`) that schedules message-environment sessions on a standalone
  CPU actor mesh instead of inline in the rollout worker. Environment
  lifecycle, timeouts, cancellation, and idempotent close are managed per
  session; the trainer GPUs are never consumed. The default remains inline
  with zero env mesh. The pinned RLGym paths are admitted on this arm under
  the same root invariants as the typed arm, so the gym's `MessageEnv` runs
  behind the environment actor with one fresh environment per sibling. The
  model-agnostic construction (no model-specific names):

  ```python
  from titaninfra.config import ActorEnvironmentConfig, RLGymConfig

  gym = RLGymConfig(size=8)  # Match algorithm.num_prompts_per_step.
  environment = ActorEnvironmentConfig(
      dataset="titaninfra.rl.gym:rl_gym_dataset",  # Load the task prompts.
      factory="titaninfra.rl.gym:make_rl_gym_environment",  # Construct a stateful environment.
      dataset_mode="fixed_batch",  # Reuse prompts and resample replies.
      dataset_kwargs=gym.model_dump(mode="json"),  # Pass JSON-compatible settings.
      max_context_tokens=1024,  # Budget for the whole interaction.
      workers=2,  # Run two environment workers.
  )
  ```

  This combination is validated on a real GPU dev node run (2026-12-06): a mixed
  `arithmetic` (two-turn calculator tool) + `word_sorting` (single-turn
  direct) gym on two environment workers passed two real updates — every
  environment session stayed pinned to one worker PID, all 32 sessions
  started/stepped/closed with a zero-remaining teardown on both workers,
  generator leases joined across both replicas, and each sample carried its
  own family evidence (tool loop / direct completion) at both committed
  versions. Engineering closure only; no convergence claim.

### Long-horizon messages and recovery

The [invoice chain](../../examples/rl/kimi_long_horizon_agent.py) accepts an optional three-level curriculum. The shared [message layer](message-system.md) gates history styles. Kimi-VL supports pruning and zero-loss `system_prefix` summaries. Set `compaction.policy.enabled=True` to generate summaries with the current policy. `train_summary_tokens=True` adds separate auxiliary documents. For partial rollouts, `mixed_version_policy="latest_only"` requires current behavior tokens in the last response and explicit PPO clipping or TIS; stale tokens contribute context only.

- Set `MessageEnvironmentConfig.factory="titaninfra.rl.environments.openenv_adapter:make_openenv"` and supply `TITANINFRA_OPENENV_URL` on rollout workers. `OpenEnvMessageEnv` maps remote reset/step/state to message sessions. Separately, `LocalToolEnv(max_parallel_tools=4)` bounds native parallel calls and returns results in call order.
- `MessageEnvironmentConfig.turn_ledger` defaults to `None`. A shared SQLite path enables `TurnLedger` checkpoint identity checks and completed-result reuse. Continuing a saved boundary requires `resume_turn`; interrupted in-flight calls are excluded to prevent side-effect replay.

### Single-turn VLM GRPO

The [image QA recipe](../../examples/rl/kimi_vlm_grpo.py) sets `generator.image_inputs=True` (default `False`) for Kimi-VL message GRPO with `max_turns=1`, `cp=1` and expert replay off. User `ImageBlock` inputs follow the same image grids through vLLM and training. Two GPU updates passed with frozen vision encoder and projector; strict native VLM parity remains open.

## Schedules: sync, age-0 DCP-save overlap, age-1 lookahead

Select [placement](#gpu-placement) first. Device assignments remain fixed.
`model.pp` controls model stages and stays at 1 in RL. The [schedule](rl-settings.md#6-scheduling)
determines what can overlap.

- `SyncConfig()` works with either layout. Each update pauses rollout,
  publishes weights over NCCL and verifies every replica. The controller
  waits for a DCP write only when the [save schedule](#checkpoint-and-verification-costs) requires one.
- `PipelinedConfig(max_policy_age=0, overlap="dcp_save")` also allows either
  layout. The next rollout overlaps only the previous checkpoint save.
  Training waits for that save. Rollouts use published policies.
- `PipelinedConfig(max_policy_age=1, overlap="train")` requires separate
  GPUs and no fixed evaluation. One lookahead rollout runs during training.
  Set `off_policy_correction="ppo_clip"` on the algorithm to admit these
  batches using its existing ratio clipping. At consumption the controller
  rejects stale, future and mixed-version batches.

- `AsyncConfig(window_size=..., max_policy_age=..., stale_policy=...)`:
  bounded FIFO asynchronous scheduling over disjoint trainer/generator GPUs.
  Best suited to rollout-dominated workloads (long responses, slow external
  environments, or larger batches); when small batches and frequent DCP saves
  make checkpoint/verification dominate step time, synchronous or age-0
  DCP-save overlap avoids prefetch/TIS overhead and small-batch staleness
  drift. Always pair aged rollouts with truncation monitoring and rollout
  preflight rather than relying on token-level ESS alone.
  Multiple rollout batches overlap the current optimizer step; all in-flight
  generation is drained before the inherited pause/publish weight transaction,
  so no request ever crosses a weight swap. `wait` applies predictive admission
  backpressure (`effective_window = min(window_size, max_policy_age + 1)`),
  `drop` excludes stale batches whole without blocking the window, and
  `correct` admits aged batches only with an explicit algorithm correction
  (`off_policy_correction` or `tis`). Each commit persists an `async_state`
  snapshot (committed serial plus in-flight batch identities); on resume,
  interrupted batches are recorded in the manifest and re-sampled from the
  durable data cursor. This requires separate GPUs and PP=1. Partial
  rollout and async weight transfer remain out of scope.

The age-0 schedule is validated on real hardware for GRPO and PPO; the age-1
schedule is validated on real hardware for PPO only (GRPO age-1 remains an
offline contract). `AsyncConfig` currently carries CPU contract coverage. The
public examples use `SyncConfig`; pipeline and async modes are selected through
the typed schedule config.

## Message, token, and logprob path

RL is message-centric end to end. Prompts are rich TitanInfra messages; the
`renderer` records the native family template (`kimi_vl`) and shares the native
SFT prompt-rendering contract. Completion token IDs and behavior logprobs
remain the original generated values: the training-sample bridge never
reconstructs them from decoded text. In multi-turn rollouts each later turn is
bridged through the renderer's EXTEND action, so historical assistant tokens
occur exactly once and every turn carries one policy version. Token budgets are
enforced on both the training path (`train.seq_len` covers
`max_prompt_tokens + max_response_tokens`) and the server path (the vLLM server
context must cover the same budget).

For GRPO set `top_p=1`, `top_k=0` and a finite `rollout.temperature` in
[0.01, 2] (default 0.5). `RolloutConfig.apply_to_generator` supplies the same
settings to vLLM. A conflicting generator setting fails validation. Both
vLLM's processed behavior logprobs and the trainer's scores use logits
divided by that temperature. The lower bound avoids implicit clamping by
vLLM. Greedy sampling and masked nucleus sampling are unsupported.
Token provenance is retained explicitly. The optional ULP observer
measures the differences between both sets of scores (floored at
`ulp_reference_floor=1e-3` to avoid fp32 subnormal blowup near `log p = 0`, and
reported alongside `abs_diff`, importance-ratio tails, k3 KL, Kish ESS, and
geometric-mask shadow fractions). The loss is computed from
training-side logits over the original tokens, with behavior logprobs,
advantages, and loss masks aligned per token.

## Runtime: Monarch, vLLM, NCCL weights, and DCP transactions

The runtime has two sides on the same NCCL world:

- **Trainer side.** The model trains under FSDP with expert parallelism; the
  supported topology is TP=PP=CP=1 with EP=2 (two ranks) or EP=4 (four ranks).
  Each committed optimizer update closes a synchronous transaction: rollouts
  quiesce, the trainer publishes the updated weights to every vLLM replica over
  NCCL (`weights.backend="nccl"`, bfloat16 transfer), each replica verifies the
  published version, and a born-fresh probe rollouts against the served weights
  before any behavior rollout is admitted at the new policy version. With
  `weights.backend="sparse_nccl"`, the first publish (fresh or resumed) sends a
  full sparse seed and snapshots local BF16 shards on pinned CPU; steady-state
  steps bitwise-diff local shards (`int16` view), gather only changed
  coordinates/values to rank 0, and apply sparse chunks through vLLM's
  `sparse_nccl` engine.
- **Generator side.** One single-GPU vLLM replica per generator GPU serves
  rollouts through a native generate-server interface. Multi-turn sessions are
  sticky: the first request of a session acquires a replica and later turns
  reuse it. With `resources.rollout_workers > 1`, deterministic group routing
  assigns each rollout group to one worker. Worker errors stop the run.
  The [placement type](#gpu-placement) determines whether replicas sleep for training.
- **Checkpoints.** Every update publishes weights, verifies checksums and probes
  the new version with fresh requests before commit. `train.ckpt_interval >= 1`
  counts policy versions independently of evaluation. Keep `train.async_checkpoint`
  set to `"disabled"`. With writes enabled, at multiples of the interval,
  at step 1 if `enable_first_step_checkpoint` is enabled, and by default
  on the final committed update,
  the trainer saves a full DCP (model, optimizer, scheduler, RNG and mirrored
  joint state), then writes `step-N/rl_state.json` atomically. Other updates
  stay in memory without creating a directory. Empty steps advance the cursor
  and step serial, rewriting only the sidecar if that version is already durable.
  Resume loads the latest complete DCP and sidecar, restores counters and
  republishes weights before new rollouts. It replays later updates from the
  saved cursor. Two-rank to four-rank optimizer resharding is unsupported.
- **Paired evaluation.** `EvaluationConfig.seed` defaults to `None` (unpaired).
  Setting a nonnegative integer requires a non-null `generator.seed`. Fix both
  seeds to share common random numbers (CRN) per prompt, sibling and turn across
  versions for checkpoint reevaluation and paired comparisons. Evaluation manifest
  records include `seed`, `num_prompts`, `siblings_per_prompt` and `total_rollouts`
  (for example, 16 × 4 = 64 attempts). For reward deltas, use
  `comparison.num_reward_samples`. It counts prompts with eligible scores
  on both sides. Each side averages its remaining scored replies per prompt.

## Instruction-following gym (IFEval/MultiIF compatible)

`titaninfra.rl.gym` provides deterministic, project-owned
instruction-following tasks plus pinned adapters for the public IFEval and
Multi-IF datasets:

- **25 verifiable instruction IDs.** The checker registry covers every active
  ID in the official IFEval registry (`keywords:*`, `language:*`,
  `length_constraints:*`, `detectable_content:*`, `detectable_format:*`,
  `combination:*`, `startend:*`, `change_case:*`, `punctuation:*`). Kwargs are
  strictly validated; unknown IDs, malformed kwargs, verifier exceptions and
  non-finite rewards fail loudly — they never become model-negative rewards.
  The `language:response_language` check uses the lightweight `langdetect`
  package with a fixed seed (install the `data` extra or `langdetect>=0.1.9`).
- **Data sources.** Original builtin fixtures (single-turn and three-turn) ship
  with the repository. The IFEval adapter pins revision
  `966cd89545d6b6acfd7638bc708b98261ca58e84` (541 rows, Apache-2.0); the
  Multi-IF adapter pins revision `0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa`
  (4,501 rows, **CC-BY-NC-2.0**). External rows are validated, never silently
  filtered; train/held-out splits are deterministic by normalized-content
  digest and never overlap. Multi-IF data is **not vendored** into this
  repository — the adapter downloads the pinned revision at run time and its
  non-commercial license applies to your use.
- **Cumulative per-turn scoring.** Every assistant turn is scored against that
  turn's own cumulative constraint list; the rollout scalar is the fraction of
  satisfied constraint instances across attempted plus missing turns, with
  per-turn pass fractions reported separately. The service excludes truncated
  trajectories before scoring. For remaining candidates, missing turns
  count as failed. Infrastructure failures receive no reward.
- **Turn budget.** `IFGymConfig.source` selects the conversation shape:
  `builtin_single`/`ifeval` run single-turn, `builtin_multi`/`multi_if` run
  three-turn conversations under the bounded message environment.

## Support matrix

This table is the supported scope of the 1.4.0 RL release, not a promise about
other combinations:

| Dimension | Supported in this release |
|---|---|
| Model | `kimi_k2_7/Kimi-VL-A3B` in the 1.4.0 release. The development branch also uses `inkling2_loop/Mini` for text GRPO debugging as described below. See the separate [Qwen3-0.6B chat GRPO requirements](rl-settings.md#qwen3-chat-grpo) for that model's narrower scope. |
| Parallelism | RL requires TP=PP=1. These Kimi examples use CP=1 and EP2 or EP4. Mini requires CP=1 and EP dividing its shard size and 128 experts. |
| Topology | `DisjointGPUConfig` for separate devices or `ColocatedGPUConfig` for full or partial sharing. Both layouts support synchronous steps. |
| Algorithms | DAPO, CISPO, IcePop, DPPO, Dr.GRPO; GSPO; GRPO; critic-free PPO (`batch_mean`); actor-critic PPO (`gae` + `CriticConfig`, shared value head, token-level GAE, synchronous-only); optional decoupled `tis=TISConfig(...)` on GRPO and critic-free PPO (real-machine validated on GRPO with synchronous fresh + DCP resume) |
| Environments | Single-turn function env; bounded N-turn message env (`max_turns` 1–8) with the pinned two-turn tool recipes and IF-gym conversations; RLGym; IF gym; opt-in CPU environment actor; opt-in `SubprocessToolSandbox` (process/CPU/memory isolation only) |
| Rubrics | Deterministic function/composed/group rubrics; opt-in `LLMJudgeReward` against an OpenAI-compatible `/v1/chat/completions` endpoint (CPU contract coverage) |
| Schedules | `SyncConfig()` and age-0 `PipelinedConfig` with `dcp_save` allow either layout. Age-1 `train` requires separate GPUs with `off_policy_correction="ppo_clip"` (real-machine validated for PPO; GRPO age-1 is an offline contract only). `AsyncConfig` requires separate GPUs for bounded FIFO rollout with `wait`/`drop`/`correct` (`correct` with `tis` on GRPO real-machine validated for `policy_age` 0–1, honest empty-step skip and DCP resume. `wait`/`drop` have CPU contract coverage) |
| Weight transfer | `nccl` full BF16 single-gather fan-out (default, GPU validated); `sparse_nccl` sharded local BF16 delta with multi-replica chunk fan-out (`pp=cp=1`, GPU validated) |
| Optimizer | AdamW with fp32 master weights and fp32 optimizer state |
| Loss | `kl_coef=0`, `loss_reduction="token_mean"` |
| Sampling | `top_p=1`, `top_k=0`, `0.01 ≤ temperature ≤ 2` (shared default 0.5, the generator derives from the rollout); `generator.structured_outputs` is evaluation/client-only and rejected for RL training |
| Consistency | `stability.mode="strict_native"` only |
| Checkpoints | `ckpt_interval >= 1`, `async_checkpoint="disabled"`. By default the last update is saved. Restore requires a complete DCP and sidecar. |

Anything else — prefill/decode (PD) disaggregation, partial rollouts,
overlapping weight transfer with training, worker or generator failover,
cross-node routing, arbitrary multi-turn/tool-agent workflows beyond
the pinned recipes, other models, and other optimizers — is **outside this
release's validated support**. Do not infer support from a successfully
constructed config. We also do not promise any convergence speed or
performance level; the public recipes are bounded configurations for
exercising the contract.

## Expert replay (experimental)

R3 replays vLLM's expert IDs in their original top-k order at every layer
visit. The trainer computes fresh router scores at those IDs. A standalone
`ExpertReplayConfig()` starts with `enabled=False`. When you omit `enabled`,
`RLConfig` turns replay on for `kimi_k2_7/Kimi-VL-A3B` and `inkling2_loop/Mini`.
It also enables `generator.enable_prefix_caching` if omitted. Setting that
field to `False` conflicts with R3. Leave `record_artifacts=False` to replay
routes without saving the full route payload in the rollout log.

For a single-turn evaluation, set `evaluation.seed` and
`algorithm.expert_replay.record_artifacts=True` to inspect each answer
in `manifest.json` under `evaluations[].validation_slots`. The entry
includes the request ID, actual sampling seed, policy version, generated
token count, finish reason, reward and digests of tokens and logprobs.
Missing answers keep their slot with zero generated tokens. Seeded
Geometry3K evaluation also records these entries with artifact logging off.
The evaluator keeps only identities, rewards and completion tokens in
memory for paired comparisons. Training rollout logs have their own settings.

Set `expert_replay=ExpertReplayConfig(enabled=False)` on the algorithm for
Kimi image GRPO or objectives such as GSPO that reject replay.
[Mini GRPO](#mini-grpo) requires ordered R3 with DeepEP.
Use `model.ep_backend="standard"` for a Mini comparison without R3.

Kimi multi-turn replay joins each turn's routes along the EXTEND stream.
Synchronous, age-0/age-1 pipelined and asynchronous schedules admit R3 subject
to their correction requirements. Actor-critic PPO requires synchronous
training, TP=CP=PP=1 and no MTP. Its value pre-pass and training forward
replay the same routes and report observations separately.

## Rollout Parquet

Pass `logging=logging` to `TrainConfig`, then pass that training configuration to `RLConfig`.
Parquet defaults off. `record_rollouts` independently controls `run_dir/rollouts.jsonl`.

```python
from titaninfra.config import LoggingConfig, RLDiagnosticsConfig

logging = LoggingConfig(
    rl=RLDiagnosticsConfig(
        rollout_parquet=True,
        rollout_parquet_prompt_mode="delta",
        rollout_parquet_queue_size=8,
    ),
)
```

Use the default `"full"` for independent rows: `prompt_token_ids` stores the
complete prompt. For long multi-turn trajectories, `"delta"` adds
`prompt_format="delta-v1"` and `prompt_delta_ids`. The first turn and each
re-rendered segment start store a full prompt. For an uncompacted `EXTEND`,
`prompt_prefix_len` must match the length of the previous prompt plus its
sampled completion, and those IDs must match the new prefix exactly. The writer
stores only the suffix in `prompt_delta_ids` and leaves `prompt_token_ids` null.
It rejects compacted `EXTEND`. Direct writers use `RolloutParquetWriter(run_dir,
capacity=8, prompt_mode="delta")`.

After shutdown, set `RUN_DIR` to the attempt root containing `manifest.json`.
Check `rollout-delivery-*.json` against draw numbers. Empty draws with recorded groups count even when the policy version stays unchanged. If `step_serial=40` at resume and the next 20 draws all produce groups, expect 41 through 60.

```bash
python - "$RUN_DIR" <<'PY'
import sys
from pathlib import Path
from titaninfra.rl.diagnostics.parquet import iter_rollout_records

root = Path(sys.argv[1])
for row in iter_rollout_records(root, expected_steps=range(41, 61)):
    print(row["step"], row["turn_index"], len(row["prompt_token_ids"]), row["finish_reason"])
PY
```

`iter_rollout_records` calls `verified_rollout_parts`, which returns `rollouts/part-*.parquet` paths in step order after checking
SHA-256, row counts and the `step` column. It rejects legacy exports without an
index, pending or aborted deliveries, skipped or failed steps, unindexed files
and duplicate steps even when contents match. Without `expected_steps`, it checks
continuity only between observed endpoints, so missing leading or trailing steps
can escape detection. Keep the original rollout for SFT verification.

The training loop submits without waiting for disk. The queue holds 8 pending
steps by default (minimum 1). A full queue skips the incoming step and logs a
warning. The writer logs write errors and continues. Closing drains queued work,
joins the worker and raises `RuntimeError` for failed writes. Inspect `manifest.json` → `rollout_parquet` (`written`, `skipped`, `failed`).
Counts alone cannot prove that each expected step appears exactly once.

Each row covers one turn (`step`, `group_id`, `sample_id`, `rollout_index`,
`rollout_id`, `request_id`, `turn_index`); zero-turn rollouts have one placeholder
with null `turn_index`. Inspect `status`, `reward`, `provenance`, `policy_version`,
`completion_policy_version`, `weight_version_spans`, `prompt_token_ids`,
`completion_token_ids`, `behavior_logprobs` and `finish_reason`.

The iterator accepts indexed full and delta files, restores `prompt_token_ids`
in turn order from the previous prompt, sampled completion and suffix, and
removes both delta columns. It decodes all five JSON columns: `message`,
`message_mask`, `reward_breakdown`, `environment_score` and `stop_reason`.
A string stop reason stays a Python string. Use `json.loads` only for non-null
raw JSON columns read directly with PyArrow.

Configured
supervision includes `token_scales`; these precede the message weight and RL
loss mask. For SFT, retain the trusted rollout and full messages and call
`verified_sft_record` below. A single completion message and `image_sha256`
cannot reconstruct the conversation or media.

## Diagnostics boundaries

Omit `train.logging.metrics` to report ordinary rollout scalars for every executed batch and training scalars for every committed optimizer update. `metrics.interval` controls only these two streams. Both counters continue across restarts.

| Axis | When to report | Example with `MetricsConfig(interval=3)` |
|---|---|---|
| `rl/step_serial` | Count batches from zero, including empty and failed batches. Report when `(serial + 1) % interval == 0`. | Serials 2, 5, 8 |
| `trainer/step` | Count committed optimizer updates from one. Report when `committed_version % interval == 0`. | Policy versions 3, 6, 9 |

`LoggingConfig(metrics=MetricsConfig(enabled=False))` skips ordinary and evaluation scalar exports. Evaluation still follows `EvaluationConfig`. When scalar reporting is on, successful evaluations report on `eval/policy_version` as they finish, independently of `metrics.interval`. The attempt's `metrics.jsonl` retains `rl_step` and `rl_evaluation` events. The `evaluations` array in `manifest.json` retains evaluation records, including failures.

`RLDiagnosticsConfig` on `train.logging.rl` controls separate probes. Enable `block_metrics` or `logprob_ulp`, or set `parity.mode` to a value other than `"off"`. Enabled destinations receive the corresponding metrics as observations become available, independently of `metrics.enabled` and `metrics.interval`. Only committed updates produce training points. `LoggingConfig(enabled=False)` also disables these probes and raw rollout exports. Required run records, sample identity and weight checks remain active.

- `record_rollouts` persists the complete raw rollout JSONL (full text, token
  ids, behavior logprobs). It is off by default and the file is never created
  unless requested.
- Weight ULP evidence against the served weights is sampled per tensor with a
  bounded sample size; it is evidence about the transfer, not a bitwise parity
  certificate.
- `logprob_ulp` saves vLLM behavior logprobs before TIS replaces the loss
  denominator and aligns them with existing training logits chunk by chunk.
  Chunked losses also report shadow geometric sequence masks without changing
  training. `train/kl_k3_mean`, `train/logprob_abs_diff_mean` and `train/ratio_mean`
  compare the current trainer policy with behavior. Use `train/ulp_ratio_mean`
  when the objective owns `train/ratio_mean`. The pooled raw ratio ESS fraction
  is `train/logprob_ess_fraction`. The legacy `train/ess_mean` averages local
  ESS and cannot be divided by global tokens. `train/seq_geometric_reject_fraction`
  is the fraction of sequences the shadow mask would reject. At policy age 1,
  the behavior policy generated the batch at version `v-1`, while the frozen
  old policy is the trainer's pre-update weights `theta_pre = v`: `o - b`
  measures that `v` vs `v-1` gap (capped per token), and neither TIS nor the
  pre-update observer sees the upcoming `theta_post = v+1` update. Interpret
  ULP/KL metrics per `policy_age` because they mix cross-engine and cross-version
  gaps. Monitor response length and truncation and keep rollout preflight
  checks enabled.
- `record_gae_evidence` (actor-critic arm only) persists one compressed
  `step-{N}-rank-{R}.npz` per committed update under `{ckpt_root}/gae_evidence/`
  carrying the span identities, pre-update behavior values and written-back GAE
  targets — O(tokens) per admitted sample per update, so long-run recipes must
  budget the disk growth. It is off by default (an ordinary actor-critic run
  writes no `gae_evidence/` records; the scalar `critic/explained_variance` and
  `value_loss/*` metrics follow scalar reporting). Acceptance harnesses that
  independently recompute GAE enable it explicitly. Critic-free arms never
  produce these records regardless of the switch.
- Chunked lm_head+loss (`num_loss_chunks > 1`) bounds activation memory while
  preserving global token-mean normalization; chunking is not a bitwise parity
  claim.
- Periodic frozen-policy evaluation reports rewards with a bootstrap interval
  on a fixed sample snapshot. It is train-fit evidence under the current
  policy, not held-out generalization, and it never advances the training data
  cursor.

### Train and rollout precision

At the same policy version, pair committed action tokens under the same
temperature and sampling support. Let d be the trainer log probability minus
the processed behavior log probability and r = exp(d). Compute MAE and
mean(expm1(d) - d) over valid actions. The latter estimates rollout-to-trainer
KL under matching support. Compute Kish ESS/N as sum(r)^2 / (N * sum(r^2))
across all active ranks. Empty ranks contribute no actions. Missing evidence
is unavailable, never a perfect score.

For routine comparisons, use `train/logprob_abs_diff_mean` (MAE) ≤ 0.1
as a guide. Check that most actions are within 0.1, the remaining errors
are small and training stays stable. Inspect loss, gradients, updates and
clipping over comparable work. A single peak alone does not warrant a rerun.
These scalars pool all valid actions in the step. They do not filter by
policy age. For a mixed-version step, use per-action evidence to isolate
the current version, or compare a step containing only fresh actions.

| Question | Pooled metric |
|---|---|
| How many valid actions have an absolute gap above 0.1? | `train/logprob_over_0_1_count` out of `train/ulp_tokens` |
| What percentage is that? | 100 × `train/logprob_over_0_1_fraction` |
| By how much do those actions exceed 0.1? | `train/logprob_over_0_1_excess_mean` and `train/logprob_over_0_1_excess_max` |

Only actions above 0.1 enter the excess mean. For example, one gap of
0.114415 and three gaps within 0.1 give
1/4 (25%) and a mean and maximum excess of 0.014415. With valid actions
and zero exceedances, both excess metrics report zero. If a historical
record gives only the mean and maximum absolute gap, a maximum at or below
0.1 rules out exceedances. Above 0.1, report the fraction as unknown.
The exporter omits the fraction when an active rank lacks the count. Inspect
`train/logprob_abs_diff_max` and `train/logprob_abs_diff_p99_max` (the
largest rank p99) for concentration. The [optional strict checks](#pre-optimizer-parity)
apply their own per-rank limits.

Simulated TIS metrics use `train/tis_shadow_*`. Applied correction
uses `train/tis_clip_fraction` and `train/tis_mean_weight`.

For token-level GRPO and DAPO, `train/ratio_clipped_frac` counts valid
actions where the ratio differs from its clamped value by more than
`1e-6`, divided by the global loss-token count. To tell whether clipping
changed the objective, also check the sign of the advantage `A`. The
surrogate uses `min(r * A, clamp(r) * A)`. With `r = 1.3` and an upper
limit of `1.2`, both actions below count toward the metric.

| Advantage | Original term | Term used for training | Did clipping change it? |
|---|---:|---:|---|
| +1 | 1.3 | 1.2 | Yes |
| −1 | −1.3 | −1.3 | No |

Below the lower limit, clipping changes the term for negative advantages.
Check gradient-norm clipping separately.

### Pre-optimizer parity

`train.logging.rl.parity.mode` defaults to `off`. `native` checks finite selected FP32 logprobs per rank across the packed step: default maximum floored ULP 2³⁰, mean absolute gap ≤ 0.05 and at most 10% of gaps above 0.1. `bitwise` requires identical FP32 bits, including signed zero. A failing rank stops the update before the optimizer.

Use `report` for a token-weighted comparison across ranks. It records each rank’s exceeded native limits in `native_limit_failures`. Nonfinite selected logprobs, invalid packed masks and disagreement about the global token count still stop the update. Pool raw counts and excess absolute differences before taking averages. Keep any strict per-rank failures in the report.

### Earlier Kimi-VL serving results

With Kimi-VL-A3B-Instruct, vLLM `0.34.0` matched all 128 greedy token IDs
from `0.33.1.dev0` and passed two single-tensor NCCL transfers. A separate
`0.34.0` run completed two full-model NCCL publications and two synchronous
GRPO updates. A new process restored step 1, sampled again and committed
version 2.

Both arms of the prefill/decode comparison used `0.33.1.dev0` on two GPUs
with no trainer. Each arm served 16 requests at concurrency 4, with 2,048
input and 64 output tokens per request. Two regular TP1 replicas delivered
105.76 output tokens/s in aggregate. One prefill and one decode worker
delivered 91.75, down 13.25%. Regular replicas remain the default. Measure
the current release and end-to-end RL throughput separately.

## Runtime environment

The [root Dockerfile](../../Dockerfile) pins TorchTitan `cfd0d6e12a137fd36175b5fa3a69d240705894da`
and builds vLLM `0.35.0+titaninfra.cu132.fi078` with FlashInfer 0.7.8.
Install torchmonarch and the GPU dependencies for your recipe. The
server's `/version` must match the worker's installed vLLM version,
including the local build label. The [legacy full image](../../docker/titaninfra-full.Dockerfile)
defaults to `0.33.0`, which fails the [managed server check](../../titaninfra/rl/backends/vllm/identity.py)
for the [required release](../../titaninfra/_vllm_version.py).

Check the versions listed in a precompiled kernel warning. The root
image installs `flashinfer-python` and `flashinfer-cubin` together.
If both show 0.7.8 and only the optional `flashinfer-jit-cache` is
missing, some kernels can still compile on first use. Record that
time separately from generation throughput. Setting
[`enable_flashinfer_autotune=False`](rl-settings.md) skips tuning in
managed servers. It does not disable compilation.

See the [API reference](api.md) for the shared `ModelConfig`/`TrainConfig`
fields and the [training guide](training.md) for the common checkpoint/export
workflow.

If a job reports a mesh shutdown failure, check the driver's `RL teardown timings`
line. `resources.shutdown_timeout_seconds` covers the entire shutdown.
`mesh_budget_s` shows how much of that time remained when mesh cleanup
started. `proc_stop_max_idle_s` is Monarch's limit on time without progress
while stopping processes. A slow shutdown can still finish within both
limits. `unavailable` means the driver could not read the idle limit.
If `mesh_failures` is positive, look for `mesh stop failed (isolated)`
to identify the role. `origin=driver_deadline` means the shared deadline
expired. `origin=mesh` means the mesh returned an error.
Verify process exit separately before reusing the GPUs.

## Checkpoint and verification costs

For a short run that needs logs but no new recovery point, pass
`logging=LoggingConfig(save_weights=False)` to `TrainConfig`. Import
`LoggingConfig` and `CheckpointSchedule` from `titaninfra.config`.
This skips the first, periodic and final writes. Weight publication,
verification and metric reporting continue. `async_checkpoint="disabled"`
selects synchronous I/O. It leaves the write policy unchanged.

To keep periodic saves, use `LoggingConfig(checkpoint=CheckpointSchedule(interval=10, save_first=False, save_last=True))`.
A 12-update run saves versions 10 and 12. Setting `save_last=False`
removes only the extra final save. Version 10 remains due even if the run
ends there. Avoid conflicting [checkpoint settings](config.md#validation-data-loading-and-checkpoint).

Read `manifest.json` after shutdown to distinguish progress from recovery.

| Field | Last confirmed event |
|---|---|
| `trained_version` | The trainer reported a successful optimizer update. |
| `published_version` | The serving replicas verified the expected version. |
| `final_policy_version` | The controller committed the update. |
| `last_durable_checkpoint` | The runtime confirmed a recoverable checkpoint or restored one at startup. |

If version 12 trained but publication failed after version 11 committed,
and the last complete checkpoint is 10, the four values are 12, 11, 11
and 10. Resume from 10. A fresh run with no checkpoint reports `null` for
`last_durable_checkpoint`. In `metrics.jsonl`, `checkpoint_saved=false`
means the step skipped a write. A missing field means there was no storage
receipt. A failed step can retain training metrics without a `trainer/step` point.

The Geometry3K, generated image grid, GSM8K calculator and SQuAD search recipes
record `task_pair.json` in the attempt directory. Use the pinned local
safetensors snapshot. At startup each actor checks its dataset order, recipe,
software versions and model asset hashes against the driver digest. Each saved
step binds that digest to the mirrored trainer state and `rl_state.json`.
The sidecar also lists the sizes and SHA-256 hashes of the DCP shards and
metadata. Saving and restoring each require a full verification read. Giving
a checkpoint root selects its highest step and stops startup if that step is
incomplete, pruned or damaged. To recover an older retained step, set
`train.resume_from` to its explicit `step-N` directory and choose a fresh
checkpoint root. With writes enabled the driver copies and verifies the
selected files before starting trainers. A logs-only resume verifies and
reads the source in place. Bound resumes require the task binding and the full
training state. Leave `train.exclude_from_loading` empty.

All RL runs must restore `train_state` with the policy version and data cursor.
An older checkpoint that selected a subset of prompts refers to a different
sample order. Resume it with its original revision. To start a new run on the
full stream, use a fresh checkpoint directory.

For bound tasks, keep the warmup ratio and its resolved step count, the active
Muon settings and the order of `train.optimizer.layer_lr_overrides` unchanged. The first
matching rule wins. Changing `train.steps` can change the warmup length even
with the same ratio. If an older checkpoint used ratio warmup, Muon or multiple
rules before the digest covered them, resume with the original revision.
To start over, choose a new checkpoint root and omit `train.resume_from`.

An empty batch advances the input cursor and preserves the last publication
receipt. Restore compares that receipt with the DCP mirror. Full verification
compares a digest of every generator's checksum map across replicas. Before
new rollouts, `restored_policy.json` records each fresh replica's readback
and the previous inventory digest when the checkpoint supplies one.

For native dense NCCL transfer, the launcher checks the server build against
the worker and loads a vLLM worker extension in both verification modes. The
rank-zero trainer records worker process IDs, GPU UUIDs and communicator
coordinates in `run.json` after publication. Sampled checks additionally use
the checksum middleware described below.

On a 16B MoE, each synchronous DCP save wrote about 125 GB and each full CPU SHA-256 check took about 34 s including device copies. For production, try `train.ckpt_interval=10`, `train.keep_latest_k=2` (1 is invalid). A crash can lose updates since the last save. Keep per-update saves for strict recovery tests.

`weights.verification_mode="full"` is the default. When `"sampled"` is selected, the TitanInfra launcher automatically loads the bundled worker/middleware extension (`titaninfra.rl.backends.vllm.digest_extension`) via vLLM's `--worker-extension-cls` and `--middleware`, so full responses advertise `supports_tensor_names: true` and `tensor_names` are filtered on the worker before CPU hashing. An external server without that capability fails loudly on the first sampled request. Startup, recovery, every `weights.full_verify_interval` versions (default 20) and the final update use full checks. Other versions compare 16 rotating tensors across replicas; unsampled drift may go undetected. With Kimi-VL-A3B on a two-trainer/two-generator GPU split, combining `ckpt_interval=10` with sampled checks improved 12-update throughput from 18.52 to **46.60 updates/hour (2.52x)**, cutting normal-step median time to 32.96 s and checksum RPC from ~33 s to 0.03–1.73 s. Changed counts compare against each tensor’s last observation.

### Kimi-VL image sessions

`image_inputs=True` supports 1–8 message turns with Kimi-VL-A3B GRPO, `cp=1`, expert replay off and no compaction. Each request carries all images in order. EXTEND checks sampled tokens and prior image identity; only sampled assistant tokens train. An optional async `score_session(session_id, policy_version)` returns a private `SessionScore` before close. `require_session_score=True` excludes missing receipts. Invalid identity, turn count or non-finite scores exclude the rollout.

## Inkling 2 Mini (experimental)

### Mini Base image GRPO

The [Mini recipe](../../recipes/inkling2_mini/grpo.py) includes an experimental
`geometry3k_config` for an ordered list of 4–80 screened training IDs in groups
of four. Supply the local Geometry3K root, IDs and a fresh output directory.
`run_geometry3k` requires a verified floating-point Base SFT export, its receipt
SHA-256, the matching raw configuration and a private staging directory.
This path uses one image turn, four replies per question, Base EOS 199999,
eight colocated GPUs, DP8/EP8, frozen vision, DistMuon and ordered R3.
Leave `fixed_actions` unset for online training. A diagnostic capture only
supports one fresh draw. Its checkpoint cannot resume an online run.
Image updates, publication and recovery still need joint hardware verification.

### Mini GRPO

Start with [the GRPO recipe](../../recipes/inkling2_mini/grpo.py). Edit
`raw` for vLLM's original snapshot, `hf` for the [converted floating-point
weights](training.md#inkling-2-mini) and `output` for a fresh run. Prepare
[OpenMath](../../recipes/inkling2_mini/README.md#weights-and-inputs) first.
Launch one controller on a single host with an even number of visible GPUs (at least two).

```bash
bash scripts/tools/launch_multinode.sh --controller recipes/inkling2_mini/grpo.py
```

The recipe uses synchronous text GRPO, `tp=cp=pp=1`, a frozen vision encoder
and projector, and **standard EP with ordered expert replay**. To try DeepEP v2
on eligible workers, change only `ep_backend="standard"` to `ep_backend="deepep"`
in `ModelConfig`. Keep `weights.backend="nccl"` for policy publication.
The script takes its settings from Python and rejects trailing arguments.

For an assembled [example configuration](../../examples/rl/inkling2_mini_grpo.py),
use a nested update. This checks the resolved settings without starting workers.

```python
from examples.rl.inkling2_mini_grpo import build_config
from titaninfra.config import RLConfig

base = build_config(gpus=8, root="/outputs/mini-deepep")
config = base.model_copy(update={"model": {"ep_backend": "deepep"}})
routes = config.algorithm.expert_replay
assert base.model.ep_backend == "standard"
assert routes.enabled and (routes.num_route_layers, routes.top_k) == (48, 8)
assert config.generator.enable_prefix_caching
assert RLConfig.model_validate_json(config.model_dump_json()).model.ep_backend == "deepep"
```

Each token has eight expert IDs for each of 48 visits to 24 physical layers.
Keep their order, including repeated visits. For a comparison without replay,
use `build_config(expert_replay=False)` with the standard backend. See
[Mini GRPO settings](rl-settings.md#mini-grpo) for mesh, cache, MTP,
trimming and pre-W2 constraints. Configuration checks alone cannot establish
GPU compatibility, update parity or throughput.

For a custom controller, point `TITANINFRA_INKLING2_RAW` at the original
snapshot and set `hf` to the converted directory. Start the controller with `RLTrainer(config, hf_ckpt_path=hf).run()`.
Set `TITANINFRA_INKLING2_VLLM` only to override the vLLM executable.
Sampling stops at token `200006`. The marker `<|end_message|>` separates blocks.

### Image budgets

`StreamConfig.image_budget` enables sizing in Grain SFT. Controlled single-turn
probes can set `RendererConfig(family="inkling2_loop", image_budget=...)` and call
`titaninfra.rl.environments.renderer.build_configured_renderer` with the tokenizer
and positive prompt, response and context token limits. The shared constructor
uses the smaller of the prompt cap and the context minus the reserved response.
The renderer budgets image cells after counting the native text and wrappers.
Its receipt includes the applied sizes, grids, counts and image digests.

`RLConfig` rejects an Inkling renderer budget. Inkling image inputs require
the [Mini Base image recipe](#mini-base-image-grpo). Kimi-VL keeps its existing image
behavior and has no new sizing adapter. Budgeted renderers reject prefix reuse,
and verified RL-to-SFT replay requires the original image evidence. The direct
`MessageCenter` API also clamps its image prompt limit to the generation
context minus requested response tokens. See the Mini budget ranges in the
[training section](training.md#inkling-2-mini).

### Token budgets and prompts

| Entry point | Training and vLLM window | Prompt cap | Response cap including reasoning |
|---|---:|---:|---:|
| `recipes/inkling2_mini/grpo.py` | 8,192 | 1,024 | 4,096 |
| `examples.rl.inkling2_mini_grpo.build_config()` | 32,768 | 1,024 | 16,384 |

In the script, keep `train.seq_len` and `generator.max_model_len` aligned.
In `build_config()`, set `context_tokens`, `max_prompt_tokens` and
`max_response_tokens`. If you omit the response cap, the helper uses
`min(16384, context_tokens - max_prompt_tokens)`. To match the script's
budget, pass `context_tokens=8192, max_response_tokens=4096`.

The OpenMath examples keep the original system message and boxed-answer
instruction. Pass `concise_system_prompt` to `build_config()` to add an instruction.

The optional `algorithm.length_penalty` is a `LengthPenaltyConfig` and applies
only to GRPO training advantages for binary rewards. Its defaults are
`free_tokens=256`, `min_delta_tokens=64`, `ramp_tokens=2048`, and
`max_penalty=0.2`; lengths count generated tokens across turns, including
reasoning and sampled terminators. For a correct sibling, the reference length
is the larger of `free_tokens` and the shortest correct sibling. A gap below
`min_delta_tokens` is ignored; otherwise the deduction grows linearly to
`max_penalty` over `ramp_tokens`. Incorrect siblings remain at reward zero.
An all-correct group is centered without division by its standard deviation,
so a bounded length preference remains bounded. Omit the field (the default)
to preserve the original scoring and config payload. Raw rubric rewards
and evaluation are unchanged. The rollout metrics expose
`reward/length_penalty/{eligible_groups,eligible_responses,length_only_groups,penalized_responses,raw_reward_mean,training_reward_mean,penalty_mean}`;
`reward/zero_variance_groups` counts groups whose eligible rubric scores
have zero variance before length shaping. Compare it with `admission/accepted`
and the length-penalty fields. In controller reports,
`reward/accepted_trajectories` counts actual admissions.

For example, two completed answers score 1 each and a third is truncated.
The two eligible scores have mean 1 and variance 0. Without shaping,
GRPO admits no trajectories from this group. Report truncation as
1 of 3 attempts. Frozen evaluation reports eligibility without
updating the model. Checkpoint resume binds the configured penalty to
the committed sidecar.

Both entries use `rollout.effort=0.0` (`"none"`) by default. The model can
still generate thinking tokens. In `build_config()`, set `reasoning_effort`
to change it. Use `legacy_reasoning_effort=True` only to reproduce the older
renderer-only value of `0.1`.

The following eight-GPU OpenMath diagnostic pins a 12,288-token window and
the named `minimal` effort of `0.1`. With the default prompt cap, it allows
up to 11,264 response tokens.

```python
from examples.rl.inkling2_mini_grpo import build_config

cfg = build_config(
    gpus=8,  # Select the eight-GPU layout.
    context_tokens=12288,  # Share the window between prompt and completion.
    reasoning_effort="minimal",  # Request effort 0.1 for Mini.
    temperature=0.5,  # Hold this fixed when comparing effort levels.
)
```

`rollout.max_prompt_tokens` and `rollout.max_response_tokens` are positive integers whose sum must fit both training and serving windows. Inkling accepts a finite `rollout.effort` in [0, 0.99] or a name below. If the legacy `renderer.reasoning_effort` is also set, the values must agree. Effort is a prompt instruction. Zero can still produce a thinking block. Omit this field for Kimi-VL. Exclude entire length-stopped responses before checking for mixed rewards.

| Name | none | minimal | low | medium | high | xhigh | max |
|---|---|---|---|---|---|---|---|
| Effort | 0 | 0.1 | 0.2 | 0.7 | 0.9 | 0.99 | 0.99 |

### Placement

The script and the example builder share all GPUs with
`ColocatedGPUConfig(gpus=gpus, shared_gpu_memory_utilization=0.45)`.
They set a 45% vLLM target, use level-1 sleep and retain `visual.*`.
The script uses one shard group across all visible GPUs and sets
`model.ep` to the greatest common divisor of the GPU count and 128.
Six GPUs give EP2 and three expert data shards per partition.

The builder defaults to eight GPUs and EP8 with 16 experts per rank per layer.
Use `build_config(gpus=8, ep=4)` for two HSDP replicas or
`build_config(gpus=4)` for one four-GPU group. Keep `balance_packed_rows=False`
with one replica.

The regular eight-GPU layout draws four answers per question for four questions
per step. Four GPUs draw two questions. The default `max_num_documents=1`
limits each local microbatch to one document. `build_config(saturated=True)`
uses eight GPUs, 32 questions and a shared rollout pool. It drops the document
cap unless you set one explicitly. Both layouts use eight loss chunks and
`MuonAdamW` with `muon_lr=1e-4`.

Keep the holdout examples, seeds, policy and token limits fixed when comparing
evaluation or performance. Short diagnostic runs and fixed holdout results
only describe their recorded settings. The larger defaults do not establish
32K throughput, generation quality or training stability.

In the original 1,024-token pilot, GSM8K at effort 0.1 yielded 64/72 correct responses and zero within-group variance. The smoke uses the pinned OpenMathInstruct-2 `train_1M` split with strict boxed scoring. Eight seed-0 training questions scored 2–6 of eight siblings at temperature 1, effort 0.1 and a 1024-token response budget. Stream mode draws two fresh questions per attempt. Three attempts committed versions 1 and 2, with one empty batch, 12 accepted, 12 excluded and zero pending. All four replicas agreed at both versions and the vision digest stayed fixed.

## Rollout supervision

In the [README GRPO example](../../README.md#grpo), set
`expert_replay=ExpertReplayConfig(enabled=False)` in `GRPOConfig`. Replace the
original `rollout = RolloutConfig(...)` with the block below **before** building
`RLGeneratorConfig`. Keep `RLConfig(rollout=rollout, ...)` so both use the same
temperature, seed and response limit. The prompt and response together need
2,560 tokens in both the training and serving windows.

```python
from titaninfra.config import RolloutConfig

rollout = RolloutConfig(
    temperature=1.0,  # Keep the original logit scale.
    top_p=1.0,  # Keep the full probability mass.
    top_k=0,  # Disable top-k filtering.
    seed=42,  # Fix the sampling seed.
    max_prompt_tokens=2048,  # Check both caps against the model window.
    max_response_tokens=512,  # Include reasoning in the response budget.
    logprobs_mode="processed_logprobs",  # Use probabilities after sampling transforms.
    message_mask={
        "history_scope": "last_user_turn",  # Select replies after the last user query.
        "type_overrides": {"thinking": 0.25, "text": 1.0, "tool_use": 2.0},  # Scale block losses.
    },
)
print(rollout.model_dump_json())  # Inspect the resolved settings.
```

Set `rollout.message_mask` on GRPO or PPO `batch_mean` recipes. Omit it for legacy behavior. `all_assistant` (default) keeps eligible sampled actions; `last_assistant` keeps the final response; `last_user_turn` keeps actions after the last user query, including tool calls. Set `EnvStep(user_query=False)` for observations represented as user messages. Prompts, tool results and environment input stay masked.

Set `EnvStep.user_query=True` for a new query and `False` for a tool observation, even with role `user`. With `None`, a user message without a `tool_result` block starts a query. At sampling time `Turn.query_start` records the zero-based index of the first sampled turn for that query. `last_user_turn` uses the last sampled boundary. Terminal feedback has no subsequent sample and cannot change supervision retroactively. End the replay row at the final sampled assistant.

For configured supervision, each boundary must carry forward or start at the current turn. `apply_message_mask` rejects partial evidence and conflicting explicit `user_start`. For legacy multi-turn `last_user_turn` with all boundaries missing, supply a trusted in-range `user_start` when applying the mask before replay. Strict replay cannot infer it from roles.

The trainer multiplies message weight by explicit block weight or the type override. Sampled stops inherit message weight. Zero excludes a target; positive targets count once in the denominator. An empty supervised batch raises before optimizer update. Non-default type weights require complete sampled token spans; explicit blocks must correspond one-to-one in order. GAE, expert replay, ledger replay and compaction are unsupported with configured supervision. Turn records include `message_mask` and `token_scales`.

## Verify RL samples for SFT

Keep the trusted in-memory rollout and full original messages including the final assistant. Use the target SFT `StreamConfig` and tokenizer.

For `kimi_vl` text, the verifier rejects completions carrying expert routes. Set `algorithm.expert_replay.enabled=False` before sampling for strict SFT replay and retain the complete trajectory.

```python
from titaninfra.rl.sft_replay import verified_sft_record

def verify_for_sft(rollout, messages, stream, tokenizer, *, seq_len=8192):
    # Pair the original sampled trajectory with its complete conversation.
    row = {"sample_id": rollout.sample_id, stream.messages_key: messages}
    # Use the target StreamConfig, the original tokenizer and the SFT length limit.
    return verified_sft_record(rollout, row, stream, tokenizer, seq_len=seq_len)
```

JSONL and Parquet rollout diagnostics expose `query_start`, `bridge_action` and `prompt_prefix_len` when available. For `verified_sft_record`, keep the original `Turn.prompt_token_ids` and behavior `Completion.token_ids`. Require `finish_reason="stop"` and a single family stop ID at the end; a supplied `stop_reason` must match that ID. Exclude `length` even if rendering the visible text would append a stop.

Write the returned row to JSONL. Recheck it against the trusted rollout after reading it back. Each `rl_replay` entry preserves the sampled IDs, identity, version, provenance, stop information and completion-aligned `loss_weights`. Only positive weights earn supervision. Grain must match the unshifted RL training IDs, labels and weights at every position.

For continuous `kimi_vl` text use `sft_mask_mode="manual"` and pass the same `MessageMaskConfig` to RL and the Grain stream. Grain applies `all_assistant`, `last_user_turn` or `last_assistant` once. Omitting the stream mask folds scope into message weights. After an optional system message, prior user/assistant pairs require explicit assistant `weight=0` and must match the first sampled prompt. Each sampled turn requires a plain user/assistant pair with a retained stop and exact `EXTEND` after the first. `verified_sft_record` checks saved `query_start` when present. Replay excludes structured tool blocks, media and compaction. Thinking-2506 replay is single-turn.

For `last_user_turn`, check the result against the trusted rollout. Suppose each of three replies has two eligible targets including its stop. With `query_start=[0,1,1]`, the third prompt carries a user-role observation (`user_query=False`): keep four targets across replies 2 and 3. With `[0,1,2]`, identical tokens represent a new query: keep only the two targets in reply 3. For a continuing query, `verified_sft_record` writes `user_query=False` on the user message. Replay rejects a conflicting flag or a missing observation flag in a saved row. Recheck saved rows with `verified_sft_record` for matching token IDs, labels and effective weights at every position.

**Qwen3 offline replay.** This check covers saved trajectories.
For live training, follow the separate [Qwen3-0.6B chat GRPO requirements](rl-settings.md#qwen3-chat-grpo).

For Qwen3, `verified_sft_record` supports a single user → assistant tool call → paired tool result → optional `Observation:` → assistant text (optionally explicit thinking). Use manual SFT and the same `MessageMaskConfig` on both sides; only `tool_use` may override the multiplier. For the five-message LocalToolEnv form, both turns require `query_start=0` and the exact EXTEND prompt. The saved user observation requires `user_query=false` and stays masked. Grain re-encodes either form, masks the separator after the first stop, excludes the final separator and omits the injected empty thinking envelope for plain replies. Keep both turns of `rl_replay` and the original messages together.

## Block monitoring

Set `logging=LoggingConfig(rl=RLDiagnosticsConfig(block_metrics=True))` on `TrainConfig` (default off). The [independent block probe](#diagnostics-boundaries) reports observed tool use per batch and token counts per committed update.

On `rl/step_serial`, `tools/calls_per_rollout` divides actual executions by `tools/observed_rollouts` (instrumented LocalToolEnv). `tools/execution_success_rate` and `tools/execution_failure_rate` divide by `tools/executions`; `tools/parse_error_rate` and `tools/schema_error_rate` divide by `tools/attempts` (executions plus rejected attempts). `agent/task_success_rate` uses explicit boolean `RubricOutput.breakdown["task_success"]` over `agent/scored_rollouts`. Undefined rates are omitted.

On committed `trainer/step`, `rl_block_tokens/{text,thinking,tool_use,stop,unclassified}` counts finite, loss-enabled sampled positions after correction, once per DP column. Unknown or unsupported span paths contribute to unclassified. A plain JSON call in a text-only protocol retains its text classification.
