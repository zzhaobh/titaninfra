# Native RL (GRPO and PPO)

[简体中文](../zh-CN/rl.md) · [README](../../README.md) · [API reference](api.md) · [Training](training.md)

**New in 1.4.0.** The RL module adds actor-critic PPO (a shared value head
with token-level GAE) and synchronous multi-turn expert replay, including
their combination — see the algorithm and expert-replay sections below.

**New in 1.3.0.** The native RL module under `titaninfra.rl` grows from the
1.2.0 strictly synchronous single-turn GRPO trainer into a message-centric RL
stack with bounded multi-turn environments, critic-free PPO, on-policy and
overlap pipeline schedules, an instruction-following gym, a project-owned task
gym, and an opt-in standalone CPU environment actor. It remains a standalone
public API: it reuses the same `ModelConfig` and `TrainConfig` as
Pretrain/SFT/CPT, the root `titaninfra` package does not re-export RL names,
and there is no separate pip extra.

```python
from titaninfra.rl import RLConfig, RLTrainer, RLResult, GRPOConfig, PPOConfig
```

This release is intentionally narrow. Dedicated guards reject invalid
combinations, but a successfully constructed recipe is not evidence that an
undocumented feature is supported — the validated matrix is stated explicitly
below.

## RecordV1 RL

Run in the Grain environment. Pass `dataset` and `dataset_kwargs` below to your math recipe’s `environment`, replacing the temporary path with persistent local JSONL, Parquet, Lance or a complete [RecordV1](data.md#recordv1) directory. Select `math_reward` in the recipe. Optional `reward_type` must be `math`. Original fields travel as metadata; decimal `ground_truth` supplies `expected` and `answer`. Instead of `prompt`, use text `messages` with only `role` and `content`, ending with a user message.

Required `max_samples` bounds the ordered prefix. Defaults are 32 rows and 256 MiB per window (`batch_size`, `max_bytes`). Opening still verifies the snapshot. Use consistent, unique `sample_id`, `task_id` or `id`; missing IDs use source identity and ordinal. Duplicate IDs fail when encountered. Supply enough tasks for complete batches; `fixed_batch` reuses the first batch. The controller manages policy versions and commits.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from titaninfra.rl.datasets.records import tasks
from titaninfra.rl.rubrics.math import math_reward

with TemporaryDirectory() as tmp:
    path = Path(tmp) / "math.jsonl"
    row = dict(id="q1", prompt="1+1?", ground_truth="2", reward_type="math")
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    dataset = "titaninfra.rl.datasets.records:tasks"
    dataset_kwargs = dict(path=str(path), max_samples=1)
    sample = next(tasks(**dataset_kwargs))
    assert sample.sample_id == "q1" and math_reward(sample, "2").reward == 1
```

For converted tasks, point `path` at the complete bundle directory so the reader can decode the rows and preserve generated IDs after a rename. Omit `stream_id` and `split` from `dataset_kwargs` to inherit both from the manifest. Explicit values must match it.

## Quick Start

Complete recipes live in the repository. All of them are import-safe: importing
a recipe module or calling its factory performs no I/O, starts no servers, and
touches no GPU; it only constructs and validates the frozen `RLConfig`. This is
the supported CPU path — real training requires GPUs (see the support matrix
and the runtime environment below).

| Recipe | What it demonstrates |
|---|---|
| [examples/rl/kimi_math.py](../../examples/rl/kimi_math.py) | Minimal single-turn GRPO: small groups from GSM8K-style math prompts, a frozen-policy preflight, and the full strict-native consistency configuration. |
| [examples/rl/kimi_openmath16.py](../../examples/rl/kimi_openmath16.py) | Wider single-turn GRPO: larger sibling groups and concurrent rollout groups, chunked lm_head+loss, preflight and periodic frozen-policy evaluation, and opt-in diagnostics. |
| [examples/rl/kimi_math16.py](../../examples/rl/kimi_math16.py) | Sixteen siblings per prompt over two single-GPU vLLM replicas (four-GPU topology). |
| [examples/rl/kimi_qa.py](../../examples/rl/kimi_qa.py) | Single-turn extractive QA: pinned-revision SQuAD train rows with deterministic EM/F1 rewards. |
| [examples/rl/kimi_tool_math.py](../../examples/rl/kimi_tool_math.py) | Bounded two-turn message environment: a strict-JSON calculator tool, per-sibling second turns, and one continuous training sample per rollout. |
| [examples/rl/kimi_gsm8k_tool.py](../../examples/rl/kimi_gsm8k_tool.py) | The same two-turn tool contract over pinned GSM8K calculator-annotation tasks. |
| [examples/rl/kimi_search_qa.py](../../examples/rl/kimi_search_qa.py) | Two-turn local lexical retrieval over pinned SQuAD answerable rows with deterministic QA rewards. |
| [examples/rl/kimi_rl_gym.py](../../examples/rl/kimi_rl_gym.py) | The project-owned deterministic task gym (arithmetic, local search, decimal arithmetic, leg counting, word sorting) behind one typed config. |
| [examples/rl/kimi_ppo.py](../../examples/rl/kimi_ppo.py) | Critic-free PPO (`advantage_estimator="batch_mean"`): the tool-math recipe with only the algorithm arm swapped. |
| [examples/rl/kimi_if.py](../../examples/rl/kimi_if.py) | Instruction-following PPO over the IF gym: single-turn or three-turn conversations with cumulative per-turn constraint scoring. |

```python
from examples.rl.kimi_math import build_config
from titaninfra.rl import RLTrainer

config = build_config()  # or make_kimi_*_config(dump_folder=..., ckpt_subdir=...)
trainer = RLTrainer(config=config, hf_ckpt_path="/models/Kimi-VL-A3B")
result = trainer.run()
```

Constructing `RLTrainer` has no side effects; `run()` validates the recipe,
provisions the Monarch runtime, runs the configured schedule, and returns an
`RLResult` with `stage="rl"`, the checkpoint/run directories, the manifest
path, the number of committed optimizer updates, and the final policy version.
Each run also writes a resolved-config record and a manifest with per-step
accepted/excluded/pending closure and failure accounting into the run
directory.

## Configuration shape

`RLConfig` is the single root recipe. `RLConfig.model` and `RLConfig.train`
are the exact same `ModelConfig`/`TrainConfig` classes used by Pretrain, SFT,
and CPT — there are no RL-specific copies and no field translation. The
remaining sections are small frozen Pydantic models (`extra="forbid"`), so a
misspelled or unsupported field fails at construction time:

| Section | Purpose |
|---|---|
| `algorithm` (`GRPOConfig` \| `PPOConfig`) | A typed union: group-relative GRPO or critic-free batch-mean PPO. Group size, prompts per update, clipping, `kl_coef`, advantage normalization, loss reduction, and optional decoupled `tis=TISConfig(...)`. |
| `environment` (typed union) | `FunctionEnvConfig` (trusted dataset/rollout import paths, single-turn), `MessageEnvironmentConfig` (bounded N-turn message environment), `RLGymEnvironmentConfig` (project task gym), `IFEnvironmentConfig` (instruction-following gym), or `ActorEnvironmentConfig` (any message environment on a standalone CPU env actor). |
| `rubric` (`FunctionRubricConfig` \| `CompositeRubricConfig`) | A trusted reward function import path, or a composed rubric with weighted per-sibling terms and an optional group scorer. |
| `rollout` (`RolloutConfig`) | Sampling point, prompt/response token budgets, logprob mode, seed. |
| `resources` (`MonarchConfig`) | Trainer/generator GPU counts, rollout workers, concurrency, device ids, optional co-location. |
| `generator` (`VLLMConfig`) | The native vLLM generate server: URL, sampling mirror, server context, prefix caching. |
| `weights` (`VLLMWeightConfig`) | Weight-transfer backend (`"nccl"` full BF16 or `"sparse_nccl"` sharded local BF16 delta) and dtype between trainer and generator. |
| `schedule` (`SyncConfig` \| `PipelinedConfig` \| `AsyncConfig`) | Strictly synchronous steps, the on-policy DCP-save overlap (age 0), the bounded age-one lookahead, or bounded FIFO asynchronous rollout with `wait`/`drop`/`correct` stale-policy handling. |
| `stability` (`StabilityConfig`) | Consistency-gate mode and thresholds (recipe must state them explicitly). |
| `rollout_test` / `evaluation` | Optional frozen-policy preflight and periodic fixed-sample evaluation; `None` by default. |
| `diagnostics` ([DiagnosticsConfig](config.md#diagnosticsconfig)) | Optional heavy artifacts; scalar metrics and sample identity are always recorded. |

`num_prompts_per_step × group_size = train.global_batch_size` holds for every
recipe. `train.steps` is the total optimizer-update target across runs;
`RLResult.steps` counts updates committed by this invocation.

## Algorithms: GRPO, DAPO, critic-free PPO, and actor-critic PPO

`GRPOConfig` keeps the 1.2.0 semantics: group-relative advantages with
`group_size >= 2`, `kl_coef=0`, and `loss_reduction="token_mean"`. Setting
`normalize_advantage=False` centers rewards within each group without dividing
by the group standard deviation (the Dr. GRPO de-normalization ablation).

`DAPOConfig(name="dapo", ratio_clip_low=0.20, ratio_clip_high=0.28)` is the
Clip-Higher arm: it shares GRPO's per-group advantages and token-mean reduction
while delegating to upstream TorchTitan `DAPOLoss` with an asymmetric PPO clip
band (`0 < ratio_clip_low <= ratio_clip_high < 1`), giving positive-advantage
low-probability tokens more room to increase. It composes with TIS (including
R3) and TIS expert replay on the same schedules as GRPO.

`PPOConfig(name="ppo", advantage_estimator="batch_mean")` is the second typed
algorithm arm. It is explicitly **critic-free**: one population mean/std
baseline over the whole pre-DP train batch (ddof=0, scale
`max(std, advantage_epsilon)`), no value model, no GAE, no value loss, and no
KL reference fields. Untrainable groups are excluded before estimation so
infrastructure failures never pollute the global baseline, and group-locally
flat batches stay admissible when the batch has variance. The loss is the same
shared upstream ratio + symmetric PPO clip used by GRPO; `PPOConfig` admits
`group_size >= 1`.

`PPOConfig(advantage_estimator="gae", critic=CriticConfig(...))` is the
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

  gym = RLGymConfig(size=8)  # size must equal algorithm.num_prompts_per_step
  environment = ActorEnvironmentConfig(
      dataset=RL_GYM_DATASET_PATH,
      factory=RL_GYM_FACTORY_PATH,
      dataset_mode="fixed_batch",  # reuse the fixed gym samples every update
      dataset_kwargs=gym.model_dump(mode="json"),
      max_context_tokens=1024,
      workers=2,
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

The only supported sampling point is `temperature=1, top_p=1, top_k=0` with
processed logprobs, enforced identically on the rollout config and the vLLM
server config. Token provenance is retained explicitly, and processed behavior
logprobs are not assumed to be bitwise-identical to trainer-recomputed values;
the optional ULP observer measures that difference (floored at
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
  set to `"disabled"`. At multiples of the interval, at step 1 if
  `enable_first_step_checkpoint` is enabled, and on the final committed update,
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
| Model | `kimi_k2_7/Kimi-VL-A3B` (pinned upstream configuration; the Kimi recipes are examples — the core APIs are model-agnostic, but no other model has a validated renderer/weight adapter) |
| Parallelism | TP=PP=CP=1; EP=2 or EP=4 over FSDP |
| Topology | Static disjoint trainer/generator GPUs by default; 4-trainer + 4-generator co-location is **opt-in** (`resources.colocate_generators=True`) |
| Algorithms | Dr.GRPO; GSPO; GRPO; critic-free PPO (`batch_mean`); actor-critic PPO (`gae` + `CriticConfig`, shared value head, token-level GAE, synchronous-only); optional decoupled `tis=TISConfig(...)` on GRPO and critic-free PPO (real-machine validated on GRPO with synchronous fresh + DCP resume) |
| Environments | Single-turn function env; bounded N-turn message env (`max_turns` 1–8) with the pinned two-turn tool recipes and IF-gym conversations; RLGym; IF gym; opt-in CPU environment actor; opt-in `SubprocessToolSandbox` (process/CPU/memory isolation only) |
| Rubrics | Deterministic function/composed/group rubrics; opt-in `LLMJudgeReward` against an OpenAI-compatible `/v1/chat/completions` endpoint (CPU contract coverage) |
| Schedules | `SyncConfig`; `PipelinedConfig` age 0 `dcp_save`; age 1 `train` with `off_policy_correction="ppo_clip"` (real-machine validated for PPO; GRPO age-1 is an offline contract only); `AsyncConfig` bounded FIFO async with `wait`/`drop`/`correct` (`correct` with `tis` on GRPO real-machine validated for `policy_age` 0–1, honest empty-step skip and DCP resume; `wait`/`drop` CPU contract coverage; no co-located sleep or PP>1) |
| Weight transfer | `nccl` full BF16 single-gather fan-out (default, GPU validated); `sparse_nccl` sharded local BF16 delta with multi-replica chunk fan-out (`pp=cp=1`, GPU validated) |
| Optimizer | AdamW with fp32 master weights and fp32 optimizer state |
| Loss | `kl_coef=0`, `loss_reduction="token_mean"` |
| Sampling | `temperature=1`, `top_p=1`, `top_k=0`; `generator.structured_outputs` is evaluation/client-only and rejected for RL training |
| Consistency | `stability.mode="strict_native"` only |
| Checkpoints | `ckpt_interval >= 1`, `async_checkpoint="disabled"`; forced final save, resume from the latest complete DCP and sidecar |

Anything else — prefill/decode (PD) disaggregation, partial rollouts,
overlapping weight transfer with training, worker or generator failover,
cross-node routing, arbitrary multi-turn/tool-agent workflows beyond
the pinned recipes, other models, and other optimizers — is **outside this
release's validated support**. Do not infer support from a successfully
constructed config. We also do not promise any convergence speed or
performance level; the public recipes are bounded configurations for
exercising the contract.

## Expert replay (experimental)

`GRPOConfig.expert_replay` (also on `PPOConfig`) captures and replays the
MoE routed-expert decisions vLLM returns, pinned to the
`kimi_k2_7/Kimi-VL-A3B` architecture. `ExpertReplayConfig.enabled` defaults to
`False` on the core config, while the Kimi MoE recipe factories
(`make_kimi_openmath16_config`, `make_kimi_math16_config`,
`make_kimi_tool_math_config`) enable it by default via `expert_replay=True`
(pass `expert_replay=False` to opt out). Real-machine validation covers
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
    rollout_parquet=True,
    rollout_parquet_prompt_mode="delta",
    rollout_parquet_queue_size=8,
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
Check `rollout-delivery-*.json` against independently known steps. For example,
a run resumed at 40 and ending at 60 expects steps 41 through 60:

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
  compare the current trainer policy with behavior. `train/ess_mean / train/ulp_tokens`
  is the token-weighted effective sample size fraction; `train/seq_geometric_reject_fraction`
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

### Pre-optimizer parity

`diagnostics.parity.mode` defaults to `off`. `native` checks finite selected FP32 logprobs per rank across the packed step: default maximum floored ULP 2³⁰, mean absolute gap ≤ 0.05 and at most 10% of gaps above 0.1. `bitwise` requires identical FP32 bits, including signed zero. A failing rank stops the update before the optimizer.

### 2026-12 vLLM 0.34 & PD evaluation

An isolated generator matched 128/128 greedy tokens against 0.33.1 and passed two single-tensor NCCL publishes. Full-model publish and training still gate the upgrade. On two GPUs with 16 requests (concurrency 4, 2048 prefill / 64 decode), regular replicas delivered 105.76 output tok/s versus 91.75 with 1P+1D. PD was 13.25% slower; regular non-PD replicas remain the default.

## Runtime environment

RL runs need the full GPU dependency stack:

- The public [Dockerfile](../../Dockerfile) provides the verified base runtime:
  CUDA 13.2 + cuDNN on Ubuntu 24.04, Python 3.12, and the pinned TorchTitan
  revision `3f967b109edc0c3653fd5a7c82152636a0cb6cdd` (verified to include the
  upstream `torchtitan.rl` package and native LoRA checkpoint type mapping).
- [docker/titaninfra-full.Dockerfile](../../docker/titaninfra-full.Dockerfile)
  defines the full GPU environment, including vLLM, torchmonarch, DeepEP and FlashMLA. Building it and verifying it on
  your own GPUs is the operator's responsibility — the repository does not
  publish a prebuilt or pre-verified image.
- There is no RL pip extra. Provision vLLM and torchmonarch from the full Dockerfile definitions.

See the [API reference](api.md) for the shared `ModelConfig`/`TrainConfig`
fields and the [training guide](training.md) for the common checkpoint/export
workflow.

## Checkpoint and verification costs

On a 16B MoE, each synchronous DCP save wrote about 125 GB and each full CPU SHA-256 check took about 34 s including device copies. For production, try `train.ckpt_interval=10`, `train.keep_latest_k=2` (1 is invalid). A crash can lose updates since the last save; the final update forces a save. Keep per-update saves for strict recovery tests.

`weights.verification_mode="full"` is the default. When `"sampled"` is selected, the TitanInfra launcher automatically loads the bundled worker/middleware extension (`titaninfra.rl.backends.vllm.digest_extension`) via vLLM's `--worker-extension-cls` and `--middleware`, so full responses advertise `supports_tensor_names: true` and `tensor_names` are filtered on the worker before CPU hashing. An external server without that capability fails loudly on the first sampled request. Startup, recovery, every `weights.full_verify_interval` versions (default 20) and the final update use full checks. Other versions compare 16 rotating tensors across replicas; unsampled drift may go undetected. With Kimi-VL-A3B on a two-trainer/two-generator GPU split, combining `ckpt_interval=10` with sampled checks improved 12-update throughput from 18.52 to **46.60 updates/hour (2.52x)**, cutting normal-step median time to 32.96 s and checksum RPC from ~33 s to 0.03–1.73 s. Changed counts compare against each tensor’s last observation.

### Kimi-VL image sessions

`image_inputs=True` supports 1–8 message turns with Kimi-VL-A3B GRPO, `cp=1`, expert replay off and no compaction. Each request carries all images in order. EXTEND checks sampled tokens and prior image identity; only sampled assistant tokens train. An optional async `score_session(session_id, policy_version)` returns a private `SessionScore` before close. `require_session_score=True` excludes missing receipts. Invalid identity, turn count or non-finite scores exclude the rollout.

## Inkling 2 Mini (experimental)

The [recipe](../../examples/rl/inkling2_mini_grpo.py) requires the [converted floating-point checkpoint](training.md#inkling-2-mini), `inkling2_loop/Mini`, the `inkling2_loop` renderer, synchronous GRPO, `tp=cp=pp=1`, standard EP, frozen vision and projector, NCCL and no expert replay. Sampling ends at `200006`; `<|end_message|>` separates blocks. The tested nightly expands marker `200005` into the marker and one `200054` per grid cell. Only cells are training placeholders. The optional BF16 plugin passed partial dense and expert NCCL updates. Image GRPO remains gated.

Set `TITANINFRA_INKLING2_RAW` to the original packed snapshot and `TITANINFRA_INKLING2_VLLM` to the isolated vLLM executable with the BF16 plugin installed. Pass the converted directory to the trainer. The four-device recipe colocates four TP1 replicas with EP4 trainer ranks, sleep level 1, a 0.40 generator memory fraction, eight loss chunks and `MuonAdamW` (`muon_lr=1e-4`). At publication, W13 gate and up rows are interleaved for native SwiGLU.

GSM8K at effort 0.1 yielded 64/72 correct responses and zero within-group variance. The smoke uses the pinned OpenMathInstruct-2 `train_1M` split with strict boxed scoring. Eight seed-0 training questions scored 2–6 of eight siblings at temperature 1, effort 0.1 and a 1024-token response budget. Stream mode draws two fresh questions per attempt. Three attempts committed versions 1 and 2, with one empty batch, 12 accepted, 12 excluded and zero pending. All four replicas agreed at both versions and the vision digest stayed fixed.

## Rollout supervision

```python
from titaninfra.rl.config import RolloutConfig

rollout = RolloutConfig(
    temperature=1.0, top_p=1.0, top_k=0, seed=42,
    max_prompt_tokens=2048, max_response_tokens=512,
    logprobs_mode="processed_logprobs",
    message_mask={"history_scope": "last_user_turn",
                  "type_overrides": {"thinking": 0.25, "text": 1.0, "tool_use": 2.0}},
)
print(rollout.model_dump_json())
```

Set `rollout.message_mask` on GRPO or PPO `batch_mean` recipes. Omit it for legacy behavior. `all_assistant` (default) keeps eligible sampled actions; `last_assistant` keeps the final response; `last_user_turn` keeps actions after the last user query, including tool calls. Set `EnvStep(user_query=False)` for observations represented as user messages. Prompts, tool results and environment input stay masked.

Set `EnvStep.user_query=True` for a new query and `False` for a tool observation, even with role `user`. With `None`, a user message without a `tool_result` block starts a query. At sampling time `Turn.query_start` records the zero-based index of the first sampled turn for that query. `last_user_turn` uses the last sampled boundary. Terminal feedback has no subsequent sample and cannot change supervision retroactively. End the replay row at the final sampled assistant.

For configured supervision, each boundary must carry forward or start at the current turn. `apply_message_mask` rejects partial evidence and conflicting explicit `user_start`. For legacy multi-turn `last_user_turn` with all boundaries missing, supply a trusted in-range `user_start` when applying the mask before replay. Strict replay cannot infer it from roles.

The trainer multiplies message weight by explicit block weight or the type override. Sampled stops inherit message weight. Zero excludes a target; positive targets count once in the denominator. An empty supervised batch raises before optimizer update. Non-default type weights require complete sampled token spans; explicit blocks must correspond one-to-one in order. GAE, expert replay, ledger replay and compaction are unsupported with configured supervision. Turn records include `message_mask` and `token_scales`.

## Verify RL samples for SFT

Keep the trusted in-memory rollout and full original messages including the final assistant. Use the target SFT `StreamConfig` and tokenizer:

```python
from titaninfra.rl.sft_replay import verified_sft_record

row = {"sample_id": rollout.sample_id, "messages": messages}
record = verified_sft_record(rollout, row, config, tokenizer, seq_len=8192)
```

JSONL and Parquet rollout diagnostics expose `query_start`, `bridge_action` and `prompt_prefix_len` when available. For `verified_sft_record`, keep the original `Turn.prompt_token_ids` and behavior `Completion.token_ids`. Require `finish_reason="stop"` and a single family stop ID at the end; a supplied `stop_reason` must match that ID. Exclude `length` even if rendering the visible text would append a stop.

Write the returned row to JSONL. Recheck it against the trusted rollout after reading it back. Each `rl_replay` entry preserves the sampled IDs, identity, version, provenance, stop information and completion-aligned `loss_weights`. Only positive weights earn supervision. Grain must match the unshifted RL training IDs, labels and weights at every position.

For continuous `kimi_vl` text use `sft_mask_mode="manual"` and pass the same `MessageMaskConfig` to RL and the Grain stream. Grain applies `all_assistant`, `last_user_turn` or `last_assistant` once. Omitting the stream mask folds scope into message weights. After an optional system message, prior user/assistant pairs require explicit assistant `weight=0` and must match the first sampled prompt. Each sampled turn requires a plain user/assistant pair with a retained stop and exact `EXTEND` after the first. `verified_sft_record` checks saved `query_start` when present. Replay excludes structured tool blocks, media and compaction. Thinking-2506 replay is single-turn.

For `last_user_turn`, check the result against the trusted rollout. Suppose each of three replies has two eligible targets including its stop. With `query_start=[0,1,1]`, the third prompt carries a user-role observation (`user_query=False`): keep four targets across replies 2 and 3. With `[0,1,2]`, identical tokens represent a new query: keep only the two targets in reply 3. For a continuing query, `verified_sft_record` writes `user_query=False` on the user message. Replay rejects a conflicting flag or a missing observation flag in a saved row. Recheck saved rows with `verified_sft_record` for matching token IDs, labels and effective weights at every position.

## Block monitoring

Set `diagnostics=DiagnosticsConfig(block_metrics=True)` in `RLConfig` (default off). Existing JSONL, TensorBoard and W&B exports share their usual cadence. On `rl/step_serial`, `tools/calls_per_rollout` divides actual executions by `tools/observed_rollouts` (instrumented LocalToolEnv). `tools/execution_success_rate` and `tools/execution_failure_rate` divide by `tools/executions`; `tools/parse_error_rate` and `tools/schema_error_rate` divide by `tools/attempts` (executions plus rejected attempts). `agent/task_success_rate` uses explicit boolean `RubricOutput.breakdown["task_success"]` over `agent/scored_rollouts`. Undefined rates are omitted.

On committed `trainer/step`, `rl_block_tokens/{text,thinking,tool_use,stop,unclassified}` counts finite, loss-enabled sampled positions after correction, once per DP column. Unknown or unsupported span paths contribute to unclassified. A plain JSON call in a text-only protocol retains its text classification.

Qwen3 strict replay: `verified_sft_record` supports a single user → assistant tool call → paired tool result → optional `Observation:` → assistant text (optionally explicit thinking). Use manual SFT and the same `MessageMaskConfig` on both sides; only `tool_use` may override the multiplier. For the five-message LocalToolEnv form, both turns require `query_start=0` and the exact EXTEND prompt. The saved user observation requires `user_query=false` and stays masked. Grain re-encodes either form, masks the separator after the first stop, excludes the final separator and omits the injected empty thinking envelope for plain replies. Keep both turns of `rl_replay` and the original messages together.
