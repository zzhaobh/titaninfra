# Native RL (GRPO and PPO)

[简体中文](../zh-CN/rl.md) · [README](../../README.md) · [API reference](api.md) · [Training](training.md) · [RL settings](rl-settings.md)

Use `Trainer` for pretraining, SFT and CPT. Choose `RLTrainer` when the
policy must generate the replies used for learning. Both APIs share
`ModelConfig` and `TrainConfig`. Import RL types from `titaninfra.rl`.

## Follow one Kimi-VL rollout

Start with the [complete GRPO example](../../README.md#grpo) for the 16B
Kimi-VL MoE. These three sections of its `RLConfig` determine where a
question comes from, who produces the answers and how the group is scored.

```python
from titaninfra.rl import FunctionEnvConfig, FunctionRubricConfig, GRPOConfig, ExpertReplayConfig

environment = FunctionEnvConfig(
    dataset="titaninfra.rl.datasets.gsm8k:GSM8KDataset.Config",  # Import the trusted task builder.
    dataset_kwargs={
        "split": "train",  # Keep evaluation questions separate.
        "seed": 0,  # Fix the subset independently of the generator seed.
        "max_samples": 4,  # Increase this for more draws, including empty draws.
        "max_prompt_chars": 4096,  # Filter source text before tokenization.
    },
    dataset_mode="stream",  # Consume the next question on each draw.
    rollout_fn="examples.rl.math_env:rollout",  # Calls ctx.generate(sample.messages).
    max_turns=1,  # Function environments allow one turn.
    timeout_seconds=None,  # The rollout token budget still limits generation.
)
rubric = FunctionRubricConfig(fn="examples.rl.math_env:reward")  # Score the sampled answer.
algorithm = GRPOConfig(
    num_prompts_per_step=1,  # Number of questions per draw.
    group_size=2,  # Sample two replies per question. Set train.global_batch_size to 1 × 2.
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
3. **Build the update.** The rubric scores each completion. GRPO compares
   eligible rewards within the group. With two completed answers and binary
   scores, one correct and one incorrect gives a learning signal. Two equal
   rewards yield an empty draw. The stream advances without an optimizer
   update. The trainer packs admitted trajectories and masks prompt tokens.

Omit `train.data_backend` for RL. `RLConfig` normalizes the shared training
settings internally. The [controller](../../titaninfra/rl/trainer.py) reads
`environment.dataset` and applies `dataset_kwargs` when constructing the
task iterator. A path like `/data/math.jsonl` belongs in the task reader's
arguments. The dataset field itself takes a trusted `module:attribute` path.

The default `"stream"` mode skips the restored data cursor on resume. If
the source runs out before the next complete draw, training stops with an
error. With `"fixed_batch"`, the controller reuses the first
`num_prompts_per_step` distinct prompts and generates fresh replies. When
changing either group dimension, update `train.global_batch_size` to their
product and check rollout concurrency. A fixed set of questions does not
freeze the policy or its responses.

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

## Configuration shape

Use [RL settings](rl-settings.md) to check every public constructor, its defaults and cross-field restrictions. For CISPO, IcePop and DPPO see the [objective comparison](rl-settings.md#3-objectives).

`RLConfig` combines training, sampling and scoring settings. Inspect the assembled recipe, including `config.algorithm.expert_replay.enabled`, to check model-dependent defaults.

| Section | Purpose |
|---|---|
| `algorithm` | GRPO compares siblings. PPO uses a batch baseline or a shared critic. Set the group shape, clipping, reduction and optional TIS for the selected objective. |
| `environment` (typed union) | `FunctionEnvConfig` (trusted dataset/rollout import paths, single-turn), `MessageEnvironmentConfig` (bounded N-turn message environment), `RLGymEnvironmentConfig` (project task gym), `IFEnvironmentConfig` (instruction-following gym), or `ActorEnvironmentConfig` (any message environment on a standalone CPU env actor). |
| `rubric` (`FunctionRubricConfig` \| `CompositeRubricConfig`) | A trusted reward function import path, or a composed rubric with weighted per-sibling terms and an optional group scorer. |
| `rollout` (`RolloutConfig`) | Sampling point, prompt/response token budgets, logprob mode, seed. |
| `resources` (`MonarchConfig`) | Trainer/generator GPU counts, rollout workers, concurrency, device ids, optional co-location. |
| `generator` (`VLLMConfig`) | The native vLLM generate server: URL, sampling mirror, server context, prefix caching. |
| `weights` (`VLLMWeightConfig`) | `"nccl"` sends full BF16 weights by default. `"sparse_nccl"` sends local BF16 deltas. Inkling-2 Mini with dense NCCL can set `match_inkling2_hf_export_dtypes=true` to preserve HF export FP32 parameters and buffers. The option accepts a boolean and defaults to `false`. |
| `schedule` (`SyncConfig` \| `PipelinedConfig` \| `AsyncConfig`) | Strictly synchronous steps, the on-policy DCP-save overlap (age 0), the bounded age-one lookahead, or bounded FIFO asynchronous rollout with `wait`/`drop`/`correct` stale-policy handling. |
| `stability` (`StabilityConfig`) | Consistency-gate mode and thresholds (recipe must state them explicitly). |
| `prompt_filter` (`PromptFilterConfig`) | Optional training-prompt selection with independent inference resources. Disabled by default. |
| `rollout_test` / `evaluation` | Optional frozen-policy preflight and periodic fixed-sample evaluation; `None` by default. |
| `diagnostics` ([DiagnosticsConfig](config.md#diagnosticsconfig)) | Optional heavy artifacts; scalar metrics and sample identity are always recorded. |

`num_prompts_per_step × group_size = train.global_batch_size` holds for every
recipe. `train.steps` is the total optimizer-update target across runs;
`RLResult.steps` counts updates committed by this invocation.

### Screen prompts before the first GRPO update

Pass `prompt_filter` to `RLConfig` for synchronous GRPO with a single-turn
function or message stream, a seeded generator and a binary function rubric.
Keep `rollout_test` unset. Fixed evaluation stays separate. For example, a
two-update run with four prompts per step and four siblings can use this
training-stream prefix.

When adapting the opening GSM8K task, raise `dataset_kwargs["max_samples"]` to at least 128 and check that 128 candidates survive input filtering. Set `train.global_batch_size` to 4 × 4 = 16. Screening samples eight answers per prompt. Training draws four fresh ones.

```python
from titaninfra.rl import PromptFilterConfig, PromptFilterResourcesConfig

prompt_filter = PromptFilterConfig(
    enabled=True,  # Screen prompts before synchronous GRPO.
    sample_count=128,  # Cover at least steps × num_prompts_per_step candidates.
    prompts_per_batch=64,  # Screen this many questions together.
    samples_per_prompt=8,  # Use a multiple of the training group size.
    min_pass_rate=0.0,  # Exclude all-wrong prompts.
    max_pass_rate=1.0,  # Exclude all-correct prompts.
    min_valid_responses=2,  # Require enough valid replies to compare.
    max_truncation_rate=1.0,  # Allow any truncation rate subject to the valid count.
    seed=1729,  # Fix the screening seed.
    resources=PromptFilterResourcesConfig(  # Tune the screening replicas independently.
        gpu_memory_utilization=0.85,  # Reserve headroom for other GPU allocations.
        max_num_seqs=16,  # Cap simultaneous sequences per replica.
        max_num_batched_tokens=4096,  # Limit scheduled tokens per engine iteration.
    ),
)
```

The frozen v0 policy first uses the union of the job's GPUs for vLLM.
One rollout worker shares requests across replicas and calls the rubric.
Use `prompt_filter.resources.max_concurrent_rollouts` to cap in-flight
requests. The default is the number of distinct GPUs times `max_num_seqs`.
Group concurrency defaults to the screening width and can be lowered with
`max_concurrent_rollout_groups`. The ordinary trainer, optimizer, PPO value
head and online draft learner stay uninitialized. DSpark uses the static
factory head if enabled. Screening closes its workers before training starts.

Use complete screening batches and a multiple of the GRPO group size per
prompt. A pass rate must fall strictly inside the configured interval after
removing length stops. The defaults require both outcomes. A failed score
or too few selected prompts stops the run. Training draws fresh responses
in the original prompt order. Checkpoints bind the selection and cursor,
so a restart skips screening. Inspect the attempt manifest's
`prompt_filter` entry for distributions, timing and the handoff.
Include screening time in the cost per effective update. Use unfiltered
validation data when comparing policies.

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
  `/v1/chat/completions` endpoint (`LLMJudgeConfig`), composable as a weighted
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
  from titaninfra.rl import ActorEnvironmentConfig
  from titaninfra.rl.gym import (
      RL_GYM_DATASET_PATH,
      RL_GYM_FACTORY_PATH,
      RLGymConfig,
  )

  gym = RLGymConfig(size=8)  # Match algorithm.num_prompts_per_step.
  environment = ActorEnvironmentConfig(
      dataset=RL_GYM_DATASET_PATH,  # Load the task prompts.
      factory=RL_GYM_FACTORY_PATH,  # Construct a stateful environment.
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

- `SyncConfig` (default): the strictly synchronous 1.2.0 transaction — every
  committed optimizer update quiesces rollouts, publishes weights over NCCL,
  verifies every replica, and closes a DCP checkpoint barrier.
- `PipelinedConfig(max_policy_age=0, overlap="dcp_save")`: the on-policy
  pipeline. The next batch's rollout overlaps only the previous commit's DCP
  checkpoint save; training never overlaps a save and nothing is generated
  under an unpublished policy.
- `PipelinedConfig(max_policy_age=1, overlap="train")`: the bounded age-one
  schedule. One committing batch plus exactly one lookahead rollout run in the
  current train window; the aged batch is admitted only with the algorithm
  arm's explicit `off_policy_correction="ppo_clip"` declaration, which states
  that the already-validated PPO ratio/clip corrects aged batches — never a
  new loss term. Per-rollout ages are verified at consumption; stale, future
  or mixed-version batches fail loudly.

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
  durable data cursor. Co-located sleep and PP > 1 are rejected; partial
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
  assigns each rollout group to one worker; worker errors never fail over. In
  the default static schedule, trainer and generator GPUs are disjoint sets.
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
  (for example, 16 × 4 = 64).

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
  per-turn pass fractions reported separately. Unattempted turns of partial
  rollouts count as failed; infrastructure failures never receive rewards.
- **Turn budget.** `IFGymConfig.source` selects the conversation shape:
  `builtin_single`/`ifeval` run single-turn, `builtin_multi`/`multi_if` run
  three-turn conversations under the bounded message environment.

## Support matrix

This table is the supported scope of the 1.4.0 RL release, not a promise about
other combinations:

| Dimension | Supported in this release |
|---|---|
| Model | `kimi_k2_7/Kimi-VL-A3B` in the 1.4.0 release. The development branch also uses `inkling2_loop/Mini` for text GRPO debugging as described below |
| Parallelism | TP=PP=CP=1; EP=2 or EP=4 over FSDP |
| Topology | Static disjoint trainer/generator GPUs by default; 4-trainer + 4-generator co-location is **opt-in** (`resources.colocate_generators=True`) |
| Algorithms | DAPO, CISPO, IcePop, DPPO, Dr.GRPO; GSPO; GRPO; critic-free PPO (`batch_mean`); actor-critic PPO (`gae` + `CriticConfig`, shared value head, token-level GAE, synchronous-only); optional decoupled `tis=TISConfig(...)` on GRPO and critic-free PPO (real-machine validated on GRPO with synchronous fresh + DCP resume) |
| Environments | Single-turn function env; bounded N-turn message env (`max_turns` 1–8) with the pinned two-turn tool recipes and IF-gym conversations; RLGym; IF gym; opt-in CPU environment actor; opt-in `SubprocessToolSandbox` (process/CPU/memory isolation only) |
| Rubrics | Deterministic function/composed/group rubrics; opt-in `LLMJudgeReward` against an OpenAI-compatible `/v1/chat/completions` endpoint (CPU contract coverage) |
| Schedules | `SyncConfig`; `PipelinedConfig` age 0 `dcp_save`; age 1 `train` with `off_policy_correction="ppo_clip"` (real-machine validated for PPO; GRPO age-1 is an offline contract only); `AsyncConfig` bounded FIFO async with `wait`/`drop`/`correct` (`correct` with `tis` on GRPO real-machine validated for `policy_age` 0–1, honest empty-step skip and DCP resume; `wait`/`drop` CPU contract coverage; no co-located sleep or PP>1) |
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

R3 lets the training forward reuse the experts selected by vLLM for each token.
A standalone `ExpertReplayConfig()` has `enabled=False`. When you omit
`enabled`, `RLConfig` enables R3 for `kimi_k2_7/Kimi-VL-A3B` and
`inkling2_loop/Mini`. It also enables generator prefix caching when
unspecified. Explicitly disabling the cache conflicts with R3.
For Kimi image GRPO or objectives that reject R3 such as GSPO, set
`expert_replay=ExpertReplayConfig(enabled=False)` on the algorithm.
Check the other restrictions of the selected task separately.

Real-machine validation covers
single-turn synchronous GRPO, and PPO + R3 in synchronous multi-turn message
environments (every turn's capture is stitched into one continuous routing
array over the EXTEND-bridged stream) including the combined actor-critic arm,
where the value pre-pass replays the identical routed experts as the training
forward and the two phases' replay observations are reported separately;
single-turn PPO + R3 and TIS + R3 route-replayed pre-pass are not separately
live-validated yet. Enabling it requires prefix caching on the generator.
Synchronous, age-0/age-1 pipelined, and async schedules (with
`off_policy_correction="ppo_clip"` or TIS) admit R3; the actor-critic arm
remains synchronous-only and additionally requires TP=1, PP=CP=1 and no MTP.
Other combinations are unvalidated rather than supported. Do not build
production workflows on it.

## Rollout Parquet

Pass this as `diagnostics` when constructing `RLConfig`. Parquet defaults to off;
`record_rollouts` independently controls `run_dir/rollouts.jsonl`.

```python
from titaninfra import DiagnosticsConfig

diagnostics = DiagnosticsConfig(
    rollout_parquet=True,  # Export resolved groups for inspection.
    rollout_parquet_prompt_mode="delta",  # Avoid repeating shared prompt prefixes.
    rollout_parquet_queue_size=8,  # Bound outstanding export work.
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

Training scalar metrics and sample identity are always recorded and cannot be
switched off. Everything heavier is opt-in through `DiagnosticsConfig`:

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
  `value_loss/*` metrics stay always-on). Acceptance harnesses that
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

Inspect `train/logprob_over_0_1_fraction`, `train/logprob_abs_diff_max` and
`train/logprob_abs_diff_p99_max` (largest rank p99). Diagnose isolated tails
on identical inputs. Compare loss, gradients and updates before changing
thresholds. Simulated TIS metrics use `train/tis_shadow_*`. Applied correction
uses `train/tis_clip_fraction` and `train/tis_mean_weight`. An initial ratio
excursion is distinct from clipping that changes the signed objective.

### Pre-optimizer parity

`diagnostics.parity.mode` defaults to `off`. `native` checks finite selected FP32 logprobs per rank across the packed step: default maximum floored ULP 2³⁰, mean absolute gap ≤ 0.05 and at most 10% of gaps above 0.1. `bitwise` requires identical FP32 bits, including signed zero. A failing rank stops the update before the optimizer.

### 2026-12 vLLM 0.34 & PD evaluation

An isolated generator matched 128/128 greedy tokens against 0.33.1 and passed two single-tensor NCCL publishes. Full-model publish and training still gate the upgrade. On two GPUs with 16 requests (concurrency 4, 2048 prefill / 64 decode), regular replicas delivered 105.76 output tok/s versus 91.75 with 1P+1D. PD was 13.25% slower; regular non-PD replicas remain the default.

## Runtime environment

The [root Dockerfile](../../Dockerfile) pins TorchTitan `cfd0d6e12a137fd36175b5fa3a69d240705894da`
and vLLM `0.35.0` for the current RL target. Provision torchmonarch and
the GPU dependencies for the selected recipe. Verify the running server,
trainer and worker builds before launch. The [legacy full image definition](../../docker/titaninfra-full.Dockerfile)
contains older vLLM settings and needs a separate compatibility check.

See the [API reference](api.md) for the shared `ModelConfig`/`TrainConfig`
fields and the [training guide](training.md) for the common checkpoint/export
workflow.

## Checkpoint and verification costs

For a short run that needs logs but no new recovery point, pass
`logging=LoggingConfig(save_weights=False)` to `TrainConfig`. Import
`LoggingConfig` and `CheckpointSchedule` from `titaninfra.monitoring.config`.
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

Prepare the original serving snapshot, the converted training snapshot and OpenMath data. Use a fresh output directory.

```python
import os
from examples.rl.inkling2_mini_grpo import build_config
from titaninfra.rl import RLTrainer

# Point vLLM at the original serving snapshot.
os.environ["TITANINFRA_INKLING2_RAW"] = "/models/Inkling-2-Mini-raw"
config = build_config(root="/outputs/inkling-debug")
if __name__ == "__main__":
    # Give the trainer its converted snapshot and launch only one controller.
    trainer = RLTrainer(config=config, hf_ckpt_path="/models/Inkling-2-Mini-hf")
    result = trainer.run()
```

The [recipe](../../examples/rl/inkling2_mini_grpo.py) requires the [converted floating-point checkpoint](training.md#inkling-2-mini), `inkling2_loop/Mini`, the `inkling2_loop` renderer, synchronous GRPO, `tp=cp=pp=1`, standard EP, frozen vision and projector, NCCL and, by default, no expert replay. Loop-aware replay has a separate check. Sampling ends at `200006`; `<|end_message|>` separates blocks. The tested nightly expands marker `200005` into the marker and one `200054` per grid cell. Only cells are training placeholders. The optional BF16 plugin passed partial dense and expert NCCL updates. Image GRPO remains gated.

`StreamConfig.image_budget` enables sizing in Grain SFT. Controlled single-turn
probes can set `RendererConfig(family="inkling2_loop", image_budget=...)` and call
`titaninfra.rl.environments.renderer.build_configured_renderer` with the tokenizer
and positive prompt, response and context token limits. The shared constructor
uses the smaller of the prompt cap and the context minus the reserved response.
The renderer budgets image cells after counting the native text and wrappers.
Its receipt includes the applied sizes, grids, counts and image digests.

Public `RLConfig` still rejects a configured renderer budget and
`generator.image_inputs` for Inkling. Kimi-VL keeps its existing image
behavior and has no new sizing adapter. Budgeted renderers reject prefix reuse,
and verified RL-to-SFT replay requires the original image evidence. The direct
`MessageCenter` API also clamps its image prompt limit to the generation
context minus requested response tokens. See the Mini budget ranges in the
[training section](training.md#inkling-2-mini).

The maintained Mini GRPO and DSpark recipes default to a 32,768-token
training sequence and vLLM context, a 1,024-token prompt cap and a 16,384-token
response cap including reasoning. Native prompt filtering inherits these
rollout token limits. Set `context_tokens`, `max_prompt_tokens` or
`max_response_tokens` to override the recipe. When no response cap is supplied,
the recipe uses `min(16384, context_tokens - max_prompt_tokens)`. Reproduce the
historical 8K context and 4K response cap with
`context_tokens=8192, max_prompt_tokens=1024, max_response_tokens=4096`.

Mini OpenMath GRPO, DSpark and native prompt screening preserve the original
dataset prompt, including its system message and boxed-answer instruction.
Pass `--concise-system-prompt` to add the standard brevity text, or
`--concise-system-prompt "Your instruction"` to append custom text.
`--no-concise-system-prompt` explicitly selects the original prompt.
In Python, set `concise_system_prompt` to the desired text. A sealed debug
pool reuses its recorded prompt. The visual screening launcher exposes
`--screen-concise-system-prompt [TEXT]` and `--no-screen-concise-system-prompt`
with the same opt-in behavior.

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
to preserve the original scoring and config payload. Raw rubric rewards,
prompt screening and evaluation are unchanged. The rollout metrics expose
`reward/length_penalty/{eligible_groups,eligible_responses,length_only_groups,penalized_responses,raw_reward_mean,training_reward_mean,penalty_mean}`;
`reward/zero_variance_groups` still counts raw-reward variance, so read it next
to `admission/accepted` and the length-penalty fields. Checkpoint resume binds
the configured penalty to the committed sidecar.

Fresh Mini text GRPO, DSpark and native prompt screening use numeric
reasoning effort `0.0` (`none`). This is the minimum setting. The model can
still emit thinking tokens. Override it with `reasoning_effort` in Python or
`--effort` in the live and calibration launchers. Use
`legacy_reasoning_effort=True` in Python or `--legacy-reasoning-effort` in the
live launcher to reproduce an older renderer-only `0.1` configuration.
A sealed signal pool inherits its recorded effort and rejects a conflicting
override.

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

Set `TITANINFRA_INKLING2_RAW` to the original packed snapshot. The launcher exposes the BF16 plugin to the server. Set `TITANINFRA_INKLING2_VLLM` only to override the vLLM executable. Pass the converted directory to the trainer. The default uses one eight-rank shard group with EP8. Each rank owns 16 complete experts per layer. All eight colocated TP1 generators draw requests from the same global pool. Leave `balance_packed_rows` off for this layout. Use `build_config(gpus=8, ep=4)` to reproduce the historical two-group HSDP layout. Each step samples 16 responses from four questions concurrently. A one-document cap per rank per microbatch distributes short siblings across ranks. Generators use level-1 sleep and a 45% device memory budget. Use `build_config(gpus=4)` for one four-GPU group and two questions per step. Training uses eight loss chunks and `MuonAdamW` (`muon_lr=1e-4`). At publication, W13 gate and up rows are interleaved for native SwiGLU.

Keep the holdout examples, seeds, policy and token limits fixed when comparing
evaluation or performance. Short diagnostic runs and fixed holdout results
only describe their recorded settings. The larger defaults do not establish
32K throughput, generation quality or training stability.

In the original 1,024-token screening run, GSM8K at effort 0.1 yielded 64/72 correct responses and zero within-group variance. The smoke uses the pinned OpenMathInstruct-2 `train_1M` split with strict boxed scoring. Eight seed-0 training questions scored 2–6 of eight siblings at temperature 1, effort 0.1 and a 1024-token response budget. Stream mode draws two fresh questions per attempt. Three attempts committed versions 1 and 2, with one empty batch, 12 accepted, 12 excluded and zero pending. All four replicas agreed at both versions and the vision digest stayed fixed.

## Rollout supervision

For the opening Kimi example, set `expert_replay=ExpertReplayConfig(enabled=False)` on the algorithm before passing `rollout_config` as `RLConfig(rollout=..., ...)`. Check both training and serving windows against the new combined budget of 2,560 tokens.

```python
from titaninfra.rl.config import RolloutConfig

rollout_config = RolloutConfig(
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
print(rollout_config.model_dump_json())  # Inspect the resolved settings.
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

Qwen3 strict replay: `verified_sft_record` supports a single user → assistant tool call → paired tool result → optional `Observation:` → assistant text (optionally explicit thinking). Use manual SFT and the same `MessageMaskConfig` on both sides; only `tool_use` may override the multiplier. For the five-message LocalToolEnv form, both turns require `query_start=0` and the exact EXTEND prompt. The saved user observation requires `user_query=false` and stays masked. Grain re-encodes either form, masks the separator after the first stop, excludes the final separator and omits the injected empty thinking envelope for plain replies. Keep both turns of `rl_replay` and the original messages together.

## Block monitoring

Set `diagnostics=DiagnosticsConfig(block_metrics=True)` in `RLConfig` (default off). Existing JSONL, TensorBoard and W&B exports share their usual cadence. On `rl/step_serial`, `tools/calls_per_rollout` divides actual executions by `tools/observed_rollouts` (instrumented LocalToolEnv). `tools/execution_success_rate` and `tools/execution_failure_rate` divide by `tools/executions`; `tools/parse_error_rate` and `tools/schema_error_rate` divide by `tools/attempts` (executions plus rejected attempts). `agent/task_success_rate` uses explicit boolean `RubricOutput.breakdown["task_success"]` over `agent/scored_rollouts`. Undefined rates are omitted.

On committed `trainer/step`, `rl_block_tokens/{text,thinking,tool_use,stop,unclassified}` counts finite, loss-enabled sampled positions after correction, once per DP column. Unknown or unsupported span paths contribute to unclassified. A plain JSON call in a text-only protocol retains its text classification.
