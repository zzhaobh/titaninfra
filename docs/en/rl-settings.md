# Native RL settings for TorchTitan 0.5.0

[简体中文](../zh-CN/rl-settings.md) · [RL walkthrough](rl.md) · [Training settings](config.md) · [GRPO recipe](../../README.md#grpo) · [PPO recipe](../../README.md#ppo)

Start with the [Kimi-VL 16B MoE controller](../assets/kimi_vl/train_grpo.py). Use one Python process. Run two trainer ranks and one vLLM replica for GRPO, or two plus two for the PPO example. Import the configuration classes below from `titaninfra.config` and `RLTrainer` from `titaninfra`. `!` marks required constructor arguments. Defaults describe an individual object. The assembled recipe can infer values or reject combinations.

[1. Recipe](#1-recipe) · [2. Tasks](#2-tasks) · [3. Objectives](#3-objectives) · [4. Sampling](#4-sampling) · [5. Placement](#5-placement) · [6. Scheduling](#6-scheduling) · [7. Checks](#7-checks) · [8. Recovery](#8-recovery)

## 1. Recipe

`RLConfig` is frozen. Use `config.model_copy(update=...)` to change related
sections together. Omit `train.global_batch_size` or pass `-1`. The root derives
nominal rollout slots from `algorithm.num_prompts_per_step × algorithm.group_size`.
An explicit positive value must match. To resize an old recipe or a fully
resolved manifest, reset that value to `-1` in the same edit.

`plan.explain(rl=config).rl_batch` shows four quantities independently.

| Quantity | How to read it |
|---|---|
| Sampling | `prompt_groups × group_size` gives `rollout_slots`. For example, 16 × 16 gives 256 nominal replies. |
| Packing | `local_batch_size × seq_len` gives `tokens_per_microbatch_per_dp_rank`. Packing determines how many microbatches accumulate. Each document still has to fit its context. |
| Updates | `optimizer_steps` is the total horizon. With `update_target="fixed_draw"`, one draw yields at most one update. `"bounded_refill"` permits one extra draw up to `max_candidate_groups` total attempts. `"eligible_groups"` waits for the requested number of admitted groups. |
| Effective tokens | `effective_loss_tokens` stays `None` until supplied in `RuntimeReceipt` from the global `batch/num_loss_tokens` metric. Token-mean GRPO uses this count across the update. |

Rollout concurrency, async buffer depth and stream `groups_per_batch` control
scheduling. The engine uses `num_tokens_per_train_step=-1`. An empty draw
advances the data cursor without an optimizer step. Recovery follows the
saved cursor and any pending async groups.

Inspect `comp = plan.explain(rl=config).compilation` for physical shapes.
`comp.aligned_widths` lists possible packed widths per DP rank before CP/TP
sharding. With capacity 32768, alignment 8192 and `comp.loss_chunks=16`,
each chunk can hold 512, 1024, 1536 or 2048 positions. The actual widths
depend on the samples. See `comp.trainer_graph.reason` for the trainer
capture decision. With `comp.generator_enforce_eager=False`, vLLM chooses
its execution mode. Confirm actual capture on the worker.

Insert this check after constructing `config` in the linked script. Increasing the number of prompts grows the batch. Increasing the response cap changes memory demand even when batch size stays fixed.

```python
# Inspect the validated recipe before creating workers.
assert "data_loading" not in config.model_dump(mode="json")["train"]
assert config.train.receives_rollouts and not config.train.uses_grain
draw = config.algorithm.num_prompts_per_step * config.algorithm.group_size
assert draw == config.train.global_batch_size  # Count replies before filtering.
window = config.rollout.max_prompt_tokens + config.rollout.max_response_tokens
assert window <= config.train.seq_len  # The trainer must score the full trajectory.
assert window <= (config.generator.max_model_len or 2048)  # Match the vLLM context.
print(config.resources.allocated_gpu_count)  # Count physical GPUs after placement.
print(config.algorithm.expert_replay.enabled)  # Inspect the resolved MoE default.
```

### `RLConfig`

| Settings and defaults | How to choose |
|---|---|
| `model!` · `train!` | Use `ModelConfig` and `TrainConfig` from [configuration](config.md). Keep TP=1. Omit `train.data_loading`. An explicit value raises `ValidationError`. Rollouts deliver batches directly without starting Grain workers. |
| `environment!` · `rubric!` · `renderer=RendererConfig()` · `task_pair=None` | Read questions, score answers and render messages. A bound `ToolTaskPair` verifies dataset, factory, rubric, tool and dataset seed together. Use the trusted task module’s binding. |
| `algorithm!` · `rollout!` · `generator!` | Choose the update rule and response budget. Set vLLM sampling and context in [`RLGeneratorConfig`](#rlgeneratorconfig). Match the trainer distribution. |
| `resources!` · `schedule!` · `weights!` | Choose [shared or separate GPUs](#5-placement), a [schedule](#6-scheduling) and a publication method. All three are required even for synchronous training. |
| `stability!` · `rollout_test=None` · `evaluation=None` | Separate consistency limits, startup sampling and held-out evaluation. |
| `max_num_documents=None` · `packed_trim_alignment=None` · `balance_packed_rows=False` | Cap documents per local row, trim shared right padding or rebalance rows. Balancing requires GRPO without TIS, two explicit HSDP replicas covering all trainer ranks and PP=CP=1. See [trimming constraints](#mini-grpo). |
| `flex_attention_autotune=False` | Keep FlexAttention compiled and skip kernel searches when packed widths change. Set `True` for a long run only after measuring a benefit on recurring shapes. Requires `model.attn_backend="flex"` and `deterministic_training=False`. Independent of `model.compile` and vLLM. For `varlen`, omit this setting and `packed_trim_alignment`. |
| `deterministic_training=False` · `deterministic_flex_dynamic=False` · `inkling2_pre_w2=False` · `speculative=None` | Leave these Mini options off for Kimi. Check the [Mini GRPO combinations](#mini-grpo) before enabling one. |

When adapting an ordinary training recipe, omit `model.moe_aux_loss_coeff`
and `train.moe_bias_schedule`. RL rejects even a zero auxiliary weight.
See [MoE options](config.md#moe-model-options) for family restrictions and
[full DCP compatibility](training-settings.md#full-dcp-compatibility) for restarts.

For full training omit [`model.lora`](config.md#lora). Before using `LoRAConfig` in RL,
check that the selected path can publish the effective weights, serve the new policy
and restore the adapter state.

Configure RL evaluation with `RLConfig.evaluation`. Omit `train.val_streams`,
`train.eval_freq` and `train.eval_steps` when moving a recipe to RL.
Omit `train.shuffle` and `train.shuffle_seed` as well. Choose the sample
order in the environment dataset, using its seed option if available.
With `train.optimizer=MuonAdamWConfig(...)`, leave `algorithm.critic.lr_multiplier`
unset. Use AdamW for a separate value-head learning rate.
`DistMuonConfig` supports GRPO on the [Kimi-VL](config.md#kimi-vl-distmuon) and [Mini](#mini-distmuon) trainer layouts. K3 DistMuon cannot consume RL batches. Keep `train.data_loading` unset for RL.

### Mini GRPO

The [Mini script](../../recipes/inkling2_mini/grpo.py) sets
`model.ep_backend="standard"`. Keep it for [DistMuon](#mini-distmuon).
To try DeepEP v2 in the [MuonAdamW text recipe](../../recipes/inkling2_mini/grpo_muon_adamw.py), set `ep_backend="deepep"` in `ModelConfig`. For a frozen `RLConfig`, use
[`config.model_copy(update=...)`](rl.md#mini-grpo). Keep the `inkling2_loop`
renderer, synchronous GRPO, TP=CP=PP=1 and `weights.backend="nccl"`.
The backend controls expert communication on trainer ranks. Publication and
vLLM sampling have their own settings.

| Choice | What to check |
|---|---|
| `model.ep_backend="deepep"` | Require `model.ep>1` dividing both the 128 experts and the resolved `model.dp_shard`. With `dp_shard=-1`, divide `resources.trainer_gpus` by `model.dp_replicate`. Count only trainer ranks. For eight trainers, two replicas give four ranks per shard group and permit EP4. Mini GRPO rejects `"hybridep"`. |
| Ordered R3 | Keep `algorithm.expert_replay.enabled=True` for DeepEP. Let the recipe resolve the [replay topology](#expertreplayconfig). Leave `model.moe_top_k` unset or use `8`. For a run without R3 use standard EP and disable `generator.inkling2_r3_cache_isolation` if already enabled. |
| `RLConfig.deterministic_training=True` | For synchronous Mini GRPO, set `train.seed` and `model.compile=False`. Leave `train.deterministic_training` off. That nested switch controls ordinary Grain training. |
| `RLConfig.deterministic_flex_dynamic=False` | The default lets the compiler infer dynamic shapes. Set `True` to compile projected FlexAttention with dynamic shapes from the first call. Requires deterministic training, `model.attn_backend="flex"` and `cp=pp=1`. Preserve the setting on resume. |
| `packed_trim_alignment=128` | Standard EP and Mini DeepEP can trim shared right padding. Use block-causal FlexAttention, TP=CP=PP=1, `train.local_batch_size=1` and synchronous token-mean GRPO. Disable TIS, MTP and Muon QK-Clip. The alignment must divide `train.seq_len` and be a multiple of `algorithm.num_loss_chunks`. Training and serving budgets stay fixed. |
| `speculative=DSparkConfig(raw_model_path=...)` | Configure the [detached draft learner](#mtpconfig) independently of backend selection. Leave `packed_trim_alignment=None`. DeepEP still requires ordered replay. |
| `inkling2_pre_w2=True` | This separate profile exchanges scores using standard all-to-all routing metadata. It requires standard EP8 on one eight-rank shard group, deterministic single-turn AdamW training, BF16 with FP32 parameters, full activation checkpointing, FlexAttention, frozen expert bias and a trainable router. Disable R3, TIS and MTP. Keep full checkpoint state. |

These are configuration requirements. Check the DeepEP v2 installation and
device support on the training workers before comparing runs.

The training seed does not fix vLLM request scheduling. Regenerating a
reply can change whether it hits the length limit and enters the loss.
When investigating a difference, record which prompts shared the first
prefill batch. Two concurrent requests can enter separate forward passes.
Compare scores only up to the last identical action before the first split.
To isolate training after a restart, compare the same saved actions,
behavior log probabilities, masks and ordered expert routes. Record
the sequence of packed widths too. A fresh process can compile a
different kernel when the first width changes.

### Mini DistMuon

The [Mini text GRPO recipe](../../recipes/inkling2_mini/grpo.py) uses `DistMuonConfig` with `muon_lr=5e-6` and `lr=1e-6`. From the repository root, inspect its resolved settings before launch.

```python
from recipes.inkling2_mini.grpo import config

assert config.train.optimizer.name == "DistMuon"
assert config.train.optimizer.dist_muon_ns_backend == "titaninfra"
assert config.resources.trainer_gpus == 8
```

Keep `model.ep_backend="standard"`, `train.freeze_params=["vision_encoder"]` and GPU-resident parameters. Disable LoRA. Text GRPO accepts [EP8 on 1 × 8 or EP4 on 2 × 4](config.md#mini-distmuon). The experimental [Base image recipe](rl.md#mini-base-image-grpo) requires EP8, ordered R3 and screened training IDs.

Omit `dist_muon_compile_ns` or set it to `False` for eager execution. Only Mini EP4 with `"titaninfra"` permits `True`. For a separate text reference run, choose `dist_muon_ns_backend="torchtitan"` with eager BF16 in `DistMuonConfig`.

For a complete `m × n` matrix, multiply the scheduled Muon group rate by
`0.2 × √max(m, n)`. For `1152 × 2304`, the factor is `9.6`. At a schedule
factor of one, the example's loop multiplier of `0.5` gives
`5e-6 × 0.5 × 9.6 = 2.4e-5`. Check the actual optimizer group rates
and update norms before choosing a rate for training. An SFT rate alone
does not establish GRPO stability or speed.

Start each optimizer comparison in a separate output directory. Resume
with the same optimizer settings, layout and backend. Retain full optimizer
and scheduler state. Leave `train.exclude_from_loading` empty and keep
`train.last_save_model_only=False` and `train.last_save_in_hf=False`.

### Trainer graphs

RL weight publication requires `model.pp=1` and `model.num_pp_microbatches=1`.
Each training rank must cover every policy layer. `PipelinedConfig` overlaps
sampling and training without splitting model layers.

Apply the [training graph checks](config.md#graph-capture-and-preprocessing)
independently of vLLM's `enforce_eager`. For RL, `train.accelerator_graph="auto"`
can select `"all_groups"` only for single-turn draws with
`num_prompts_per_step × group_size <= DP`. When only the number of groups
varies, `"per_group"` can replay uniform groups. With `varlen`, set
`max_num_documents` to fix the shape of document offsets.

Keep the trainer eager for packed width trimming, MTP, `logprob_ulp`, parity
diagnostics, `num_loss_chunks>1`, TIS, expert replay, a GAE critic,
`image_inputs` or `rollout.message_mask`. Automatic mode disables capture
in these cases. Explicit capture fails validation.

With `"all_groups"` or `"per_group"`, the default RL runtime checks the
installed TorchTitan build and device before creating run output or
starting workers. If the device lacks graph support, choose `"off"` for
eager training or `"auto"` to let the engine select a supported mode.

`preprocess_microbatch_groups_lazily=True` prepares one group at a time for
the training forward and backward passes. The critic value pass and the old
policy pass for TIS still prepare all groups. Include those phases when
measuring peak memory. The critic head uses the selected FSDP communication
settings and has no decoder-block prefetch chain.

## 2. Tasks

A task reader yields questions. The rollout worker asks vLLM for each response. A rubric converts that response and the task metadata to a reward. Changing the reader changes the task distribution. Changing sampling changes the responses to those tasks. Use import paths only from trusted code.

### Dataset builders

Use `dataset="titaninfra.config:GSM8KDatasetConfig"` for the built-in GSM8K reader. The part after `:` names the configuration class. The worker resolves the path and passes `dataset_kwargs` to the constructor. You can check the arguments on CPU before opening a dataset.

```python
from titaninfra.config import GSM8KDatasetConfig

source = GSM8KDatasetConfig(split="train", seed=0, max_samples=4)
print(source.model_dump(mode="json"))
```

Use only trusted `module:attribute` paths. Keep the recorded strings in historical runs intact. The reader accepts previously serialized dataset paths. Runtime functions such as `titaninfra.rl.gym:make_rl_gym_environment` keep their own paths.

| Dataset configuration | Settings and selection |
|---|---|
| `ArithmeticDatasetConfig` | Generate `num_samples=16` distinct expressions with `seed=0`, `max_value=20` and `num_steps=2`. Increase the value range or number of operations if there are too few unique prompts. |
| `GSM8KDatasetConfig` · `SQuADDatasetConfig` | Choose `split!` from `train` and `validation`. Each reader pins a `revision`. Defaults are `seed=0`, `max_samples=None` and `max_prompt_chars=None`. A character cap filters questions before tokenization. |
| `GSM8KToolDatasetConfig` | Uses the GSM8K settings above. `target="final"` requires the annotated calculation to match the final answer. Choose `"annotation"` to target the annotated result. `require_non_integer=False` accepts integer results too. |
| `OpenMathDatasetConfig` | Keep `revision`, `seed=0`, `max_prompt_chars=4096` and `scan_rows=1024` fixed when splitting a shuffled pool. `offset=0` skips no eligible items. The pool must contain at least `offset + max_samples` items after filtering. The default is `max_samples=64`. |
| `SQuADSearchDatasetConfig` | Set `split!` and keep the same SQuAD `revision`. With `seed=0` and `max_samples=None`, the two length filters default to `max_context_chars=1600` and `max_question_chars=512`. |

For two-turn tool tasks, `ToolTaskPair` binds `dataset`, `factory`, `rubric`, `tool` (`calculator` or `search`) and `dataset_seed`. Match all five with the trusted task definition.

Tool checkpoints also bind the source of the task modules. The import changes in
`kimi_gsm8k_tool.py` and `kimi_search_qa.py` change that identity. To resume
an older run, use its original code and environment. Start a new output
directory when switching to the updated recipes.

### `FunctionEnvConfig`

| Settings and defaults | How to choose |
|---|---|
| `dataset=None` · `dataset_kwargs={}` | A recipe requires a dataset. Pass a `module:attribute` builder and JSON-compatible arguments such as `split`, `seed` and `max_samples`. |
| `dataset_mode='stream'` | A stream advances on every draw, including empty ones. `fixed_batch` reuses the first prompt batch and samples new replies. |
| `rollout_fn=None` · `max_turns=1` · `timeout_seconds=None` | Pass an importable single-turn coroutine such as `math_env.rollout`. A wall-clock limit can terminate a slow call independently of its token budget. |

Message environments inherit the dataset, mode, arguments and timeout above. Leave `rollout_fn=None`. Actor, vector and gym variants inherit the message controls below with the listed overrides.

### `MessageEnvironmentConfig`

| Settings and defaults | How to choose |
|---|---|
| `factory!` · `require_session_score=False` | Build one session per response. Enable the score requirement if a missing session score should fail the task. |
| `max_turns=2` · `max_context_tokens!` | Allow 1–8 turns. The context cap must cover the prompt plus one response for multi-turn tasks, or just the prompt for one turn. Reserve `max_context_tokens + max_response_tokens` on both trainer and server. |
| `turn_ledger=None` · `partial_rollout=PartialRolloutConfig()` | Use a run-scoped shared SQLite path for turn evidence. `mixed_version_policy` defaults to `reject`. `audit` records crossings. `latest_only` needs correction or TIS and excludes R3 and GAE. |
| `history_policy=None` | Choose a [history policy](message-system.md#rl-prompt-and-document-boundaries) to rewrite context at a new query. Mark tool observations with `user_query=False` and leave `compaction=None`. |
| `compaction=None` | Enable compaction only for synchronous GRPO with R3, TIS and MTP disabled. Allow at least three turns. |

`MessageRolloutConfig` combines the environment limits with `repetition_detection` and `message_mask` from sampling. A mask requires complete episodes without a turn ledger or compaction.

- `BaseCompactionConfig` sets `trigger_tokens!` within `max_context_tokens`. Set `max_compactions=1` or another positive count up to `max_turns - 2`.
- `CompactionConfig` adds `policy=PolicyCompactionConfig()`. With `enabled=False`, the worker drops the oldest complete interactions. Enable summaries to use `summarizer_policy="current"` and `max_summary_tokens=128`. `train_summary_tokens=False` excludes summaries from training. `on_invalid_summary="drop_oldest"` falls back to pruning. Select `"fail"` to stop instead.

### `ActorEnvironmentConfig`

| Settings and defaults | How to choose |
|---|---|
| `workers!` | Set a positive CPU actor count when session logic competes with sampling workers. |

### `VectorEnvironmentConfig`

Use this experimental `MessageEnvironmentConfig` subclass with `GRPOConfig`,
`SyncConfig()` and dedicated GPUs. The [recipe template](../../recipes/vector_environment/grpo.py)
and [example adapter](../../recipes/vector_environment/simulation.py) show where to
connect your own simulator. The template specifies four GPUs on one host.
With the default device order, GPUs 0–1 train, GPU 2 generates and GPU 3 hosts
one Monarch actor. Each of four replies to the same prompt gets an independent slot.

In the example, the model reads `{"x": 2.0, "steps": 0}` and can reply `[-1]`
to move one unit toward zero. The excerpt uses the template’s `train`, `algorithm` and `rollout`.
Of 2,048 tokens, 64 are reserved for the next reply and 1,984 for context.
`MAX_STEPS` is 8.

```python
from recipes.vector_environment.simulation import MAX_STEPS, build
from titaninfra.config import DisjointGPUConfig, VectorEnvironmentConfig

environment = VectorEnvironmentConfig(
    factory=build,
    dataset="recipes.vector_environment.simulation:scenes",
    dataset_mode="stream",
    num_envs_per_worker=4,
    max_turns=MAX_STEPS,
    max_context_tokens=train.seq_len - rollout.max_response_tokens,
    timeout_seconds=120.0,
    require_session_score=True,
)
resources = DisjointGPUConfig(
    trainer_gpus=2,
    generator_gpus=1,
    environment_gpus=1,
    max_concurrent_rollouts=algorithm.num_prompts_per_step * algorithm.group_size,
    startup_timeout_seconds=1800.0,
    sleep_preserve_parameter_names=DisjointGPUConfig.serving_preserve_parameter_globs("kimi_vl"),
)
```

| Settings and defaults | How to choose |
|---|---|
| `factory!` | Use an importable synchronous function `build(device: str, capacity: int)` or its trusted path. The actor passes two positional arguments after binding its GPU, local `cuda:0` and the slot count. Initialize the simulator inside the factory. |
| `num_envs_per_worker!` | Set a positive integer. Total slots equal `environment_gpus × num_envs_per_worker`. This limits active sessions independently of the GRPO batch size and rollout request limit. Omit `workers`. |
| `batch_wait_seconds=0.002` | Set a finite, nonnegative wait. Zero disables waiting. Dispatch compatible requests when the queue fills or the first request reaches its deadline. |
| `require_session_score=True` | Keep this enabled. Provide `FunctionRubricConfig` in `RLConfig.rubric`. The validated session score supplies the reward. A missing or invalid score is an infrastructure error. |

**Adapter contract.** Implement [`VectorEnv`](../../titaninfra/rl/environments/vector.py)
with `supports_partial_steps=True`. Return rows in the requested slot order.
Never advance an omitted slot, including its clock and random state.

- `reset(ResetBatch)` initializes each slot from `sample.sample_id` and the
  nonnegative integer `scene_seed` in `sample.metadata` (default 0). Return
  nonblank text observations and separate private state digests in `ObservationBatch`.
  Each digest must contain 64 lowercase hexadecimal characters.
- `step(ActionBatch)` consumes one action per reply. Ask the model for a
  nonempty, flat JSON array of finite numbers. The adapter receives
  shape `[batch, 1, action_dim]`. Return `TransitionBatch` with one executed
  step per slot, observations, digests, finite per-step rewards and separate
  `terminated` and `truncated` flags. The simulator score includes the last
  executed step. A truncation excludes the entire trajectory from reward
  statistics and training. Observations provide context only. For a fixed action width, declare a positive integer
  `action_dim` on the adapter. A malformed response or a width mismatch
  ends the session before dispatch and excludes the group from training.
  Failures inside the simulator are infrastructure errors.
- `close()` drains work and releases resources. Repeated calls must be safe.

Keep `max_turns` between 1 and 8 (default 2), `generator.image_inputs=False`
and `partial_rollout.mixed_version_policy="reject"`. Leave `compaction`,
`turn_ledger`, `task_pair`, `rollout.repetition_detection` and
`algorithm.length_penalty` unset. GPU execution, a published policy update
and restart at a committed group boundary remain unverified.
Do not rely on a checkpoint to restore a live simulator session.

### `RLGymEnvironmentConfig`

| Settings and defaults | How to choose |
|---|---|
| `dataset='titaninfra.rl.gym:rl_gym_dataset'` · `factory='titaninfra.rl.gym:make_rl_gym_environment'` · `dataset_mode='fixed_batch'` · `gym=RLGymConfig()` | Paths resolve in `titaninfra.rl.gym`. The gym serializes `dataset_kwargs`. Match `gym.size` to `num_prompts_per_step`. |

### `RLGymConfig`

| Settings and defaults | How to choose |
|---|---|
| `seed=0` · `size=2` · `arithmetic=ArithmeticConfig()` · `search=SearchConfig()` | Pin the question set. Arithmetic and search are enabled initially. |
| `decimal_arithmetic=None` · `leg_counting=None` · `word_sorting=None` · `curriculum=None` | Opt in to additional families or staged difficulty. Recheck per-family scores when changing the mix. |

Choose the task families inside `RLGymConfig`. Each enabled family changes the prompt distribution.

| Task configuration | How to control difficulty |
|---|---|
| `ArithmeticConfig` | `expressions` supplies calculator inputs, initially `("15/60",)`. |
| `SearchConfig` · `SearchTaskConfig` | Put cases in `tasks` and the demonstration in `few_shot`. Each case has a `question`, `context` and accepted `references`. If `query=None` the demonstration searches for the question. |
| `DecimalArithmeticConfig` | `min_num_decimal_places=3` and `max_num_decimal_places=3` fix the decimal places. `min_terms=2` and `max_terms=6` bound problem length. Keep `precision=12` at least two above the maximum decimal places. |
| `LegCountingConfig` | Choose `min_animals=3` through `max_animals=10` species, with `min_instances=1` through `max_instances=15` animals per species. The list has 37 species. |
| `WordSortingConfig` | Choose `min_words=3` through `max_words=10` from `vocabulary`. Limit lengths with `min_word_length=3` and `max_word_length=12`. `transformation="original"` preserves case. Also supported are `lowercase`, `uppercase` and `randomcase`. |
| `CurriculumConfig` | Invoice tasks cycle through `levels=(1, 2, 3)`. `process_weight=0.5` controls the share of the reward for intermediate actions. Keep it strictly between zero and one. |

### `IFEnvironmentConfig`

| Settings and defaults | How to choose |
|---|---|
| `dataset='titaninfra.rl.gym:if_gym_dataset'` · `factory='titaninfra.rl.gym:make_if_environment'` · `dataset_mode='fixed_batch'` · `gym=IFGymConfig()` | The same size and serialization rules apply. The source sets `max_turns` to 1 or 3. |

### `IFGymConfig`

| Settings and defaults | How to choose |
|---|---|
| `source='builtin_single'` · `split='train'` · `size=4` · `seed=0` | Choose `builtin_single`, `builtin_multi`, `ifeval` or `multi_if`. Reserve `heldout` for evaluation. |

Inspect `RLGymConfig.enabled_tasks()` for active families and `IFGymConfig.max_turns` for the derived turn count. Set the batch size before choosing a gym seed so the selected fixture still contains one question per group.

### `FunctionRubricConfig`

| Settings and defaults | How to choose |
|---|---|
| `fn!` | Pass a trusted, importable function such as `math_env.reward`. The worker reads `examples.rl.math_env:reward` from the saved record. |

Import the [example functions](../../examples/rl/math_env.py) with `from examples.rl import math_env`. The `rollout_fn`, `FunctionRubricConfig.fn`, `RewardTermConfig.fn` and `GroupTermConfig.fn` fields accept module-level functions and static methods. Use two positional arguments. An individual reward receives a sample and a completion. A group reward receives a sample and the ordered tuple of eligible rollouts. Avoid lambdas, closures, bound methods and functions defined in `__main__`.

Validation inspects loaded definitions without calling them. Records and workers use `module:qualname`. Existing trusted paths remain valid and resolve on the worker. Make the same module version importable on every node. Keep trusted paths for `dataset` and ordinary message factories. The [vector factory](#vectorenvironmentconfig) also accepts an importable function.

### `LLMJudgeConfig`

Construct the judge inside a trusted reward function. Keep a function or composite rubric in `RLConfig.rubric`. Replace the example URL and model with an approved service. Calling `judge(sample, completion)` sends the conversation, references and candidate answer to that service.

```python
from titaninfra.config import LLMJudgeConfig
from titaninfra.rl.rubrics.llm_judge import LLMJudgeReward

settings = LLMJudgeConfig("https://judge.example/v1", "grader", api_key_env="JUDGE_API_KEY")
judge = LLMJudgeReward(settings)
```

| Settings and defaults | How to choose |
|---|---|
| `base_url!`, `model!`, `api_key_env=None` | Supply an HTTP(S) root with optional `/v1` and a model name. Keep credentials out of the URL. For authentication supply only the environment variable name. |
| `timeout_seconds=15.0`, `max_retries=0` | Use a finite positive timeout per request and 0 to 3 retries. A failed verdict raises `LLMJudgeError`. |
| `max_tokens=512`, `max_response_bytes=1048576`, `max_prompt_chars=32768` | Bound generated tokens, response bytes and prompt characters with positive integers. |
| `rubric_prompt=None` | A nonempty custom prompt replaces the grading criteria. The JSON output format stays fixed. |

### `CompositeRubricConfig`

| Settings and defaults | How to choose |
|---|---|
| `terms=()` · `group=None` · `normalize!` | Select `normalize="weight_sum"`. Provide at least one response term or one group scorer. Use distinct function paths. |

### `RewardTermConfig` · `GroupTermConfig`

| Settings and defaults | How to choose |
|---|---|
| `fn!` · `weight!` | The first scores each sibling, the second compares the group. Positive finite weights are divided by their sum. |

The rollout service passes only eligible siblings to `GroupTermConfig.fn`,
in their original order. Return one score per input, even when fewer than
`group_size` remain. The service skips the call if none remain.

## 3. Objectives

With one question and two replies, GRPO has a signal when eligible scores differ. For more diverse questions raise `num_prompts_per_step`. To compare more answers to each question raise `group_size`. Every objective needs both dimensions. Minimum group size is two except PPO, which allows one.

### `GRPOConfig` · `PPOConfig`

| Settings and defaults | How to choose |
|---|---|
| `group_size!` · `num_prompts_per_step!` · `clip_epsilon!` · `kl_coef!` | Use a positive symmetric ratio clip, e.g. 0.2. Explicitly set KL to zero. |
| `normalize_advantage!` · `advantage_epsilon!` · `loss_reduction='sequence_mean'` | Select `token_mean` explicitly for `RLConfig`. Normalization rescales centered rewards with a positive epsilon floor. |
| `num_loss_chunks=1` | Split the vocabulary projection and loss to reduce peak logits memory. The count must divide `train.seq_len`. GSPO requires one chunk. Measure the cost of extra calls. Keep `train.chunked_loss=False` and `train.loss_num_chunks=1`. Only the archive reader resets older, inactive training fields and preserves the effective algorithm count. |
| `tis=None` · `expert_replay=ExpertReplayConfig()` · `off_policy_correction=None` | TIS recomputes old-policy scores. R3 reuses expert choices. `ppo_clip` declares correction for aged samples. |

### `GRPOConfig`

| Settings and defaults | How to choose |
|---|---|
| `name='grpo'` · `length_penalty=None` | Center within the prompt. Optional length shaping changes training advantages only. |
| `max_candidate_groups=None` | Keep a fixed draw by default. To try one refill, choose an integer above `num_prompts_per_step` and at most twice that target. |

For a single-turn `FunctionEnvConfig` stream with `FunctionRubricConfig`,
`SyncConfig` and no length shaping, try this change to an existing GRPO recipe.

```python
config = config.model_copy(update={
    "algorithm": {"num_prompts_per_step": 4, "max_candidate_groups": 6},
    "train": {"global_batch_size": -1},  # Reset a legacy explicit size.
})
```

Draw four prompts in stream order. If three groups qualify, request one more.
If two or fewer qualify, request at most two. Both waves use the same policy.
The limit leaves worker concurrency and the training batch unchanged. A short
tail can end the refill early. Infrastructure errors stop the step. Resume
from a checkpoint with the same sampling settings. The cursor includes rejected
groups. Compare `candidate_groups`, `refill_groups` and loss tokens per GPU-second
in matched runs before using the extra generation budget.

With four replies per prompt and one rollout worker, the fifth prompt can
arrive in the first refill or in the next fixed draw. Its first reply then
has [request ID](../../titaninfra/rl/services/rollout.py) `g1-4-0-17` or
`g2-0-0-17`. With a recipe seed of 0, the [vLLM client](../../titaninfra/rl/backends/vllm/client.py)
derives seeds 1077701758 and 836532373 respectively. The policy can also
advance between draws. For a restart check, compare each run with its own
uninterrupted control and verify the request IDs, seeds and policy weights.
Even when these match, replies can differ. Compare generated token IDs,
ordered expert routes, rewards and loss masks for every request, including
refills. Check which groups entered the update and compare the loss token
count and published weight digest separately.

For a cost comparison, use a common input or time budget. Charge empty
draws, rejected replies, publication and saving to the completed updates.

The [Mini recipe](../../examples/rl/inkling2_mini_grpo.py) uses 32 prompts
with `saturated=True`. Keep that flag in both arms to read unfiltered OpenMath.
Compare the default with `max_candidate_groups=48` in separate fresh runs.

### `LengthPenaltyConfig`

| Settings and defaults | How to choose |
|---|---|
| `free_tokens=256` · `min_delta_tokens=64` · `ramp_tokens=2048` · `max_penalty=0.2` | Compare correct siblings against the longer of the free allowance and the shortest correct reply. Apply a bounded linear penalty once the gap reaches the minimum. Keep `min_delta_tokens <= ramp_tokens`. |

### `PPOConfig`

| Settings and defaults | How to choose |
|---|---|
| `name='ppo'` · `advantage_estimator='batch_mean'` · `critic=None` | `batch_mean` uses the admitted batch baseline. Switch to `gae` and supply `CriticConfig` together. |

### `CriticConfig`

| Settings and defaults | How to choose |
|---|---|
| `gae_gamma!` · `gae_lambda!` | Gamma discounts future rewards. Lambda controls how far value residuals propagate. Require synchronous TP=PP=CP=1 without TIS or MTP. |
| `value_coef!` · `value_clip_eps=None` · `value_loss_reduction='token_mean'` · `value_head_init='zeros'` · `lr_multiplier=None` | Weight the value term in the shared backward. Optional clipping bounds value changes against the pre-pass. The zero-initialized head can use its own LR multiplier. |

### `DAPOConfig`

| Settings and defaults | How to choose |
|---|---|
| `name!` · `group_size!` · `num_prompts_per_step!` · `ratio_clip_low=0.2` · `ratio_clip_high=0.28` | Set `name="dapo"`. The upper clip gives low-probability, positive-advantage actions more room. Require 0 < low ≤ high < 1. |
| `num_loss_chunks=1` · `normalize_advantage=True` · `advantage_epsilon=1e-06` · `loss_reduction='token_mean'` · `kl_coef=0.0` · `tis=None` · `expert_replay=ExpertReplayConfig()` · `off_policy_correction=None` | Use the GRPO group baseline. DAPO fixes token averaging and accepts the same correction and routing controls. |

The five objectives below run synchronously. They inherit the shared fields listed together. For Kimi explicitly pass `expert_replay=ExpertReplayConfig(enabled=False)` to each. With TorchTitan 0.5.0 the last three objectives use [TitanInfra losses](../../titaninfra/rl/backends/policy_gradient.py) with the official token scorer. Their importance weights are detached during backpropagation.

### `DrGRPOConfig` · `GSPOConfig` · `CISPOConfig` · `IcePopConfig` · `DPPOConfig`

| Settings and defaults | How to choose |
|---|---|
| `group_size!` · `num_prompts_per_step!` · `kl_coef=0.0` · `tis=None` · `expert_replay=ExpertReplayConfig()` · `off_policy_correction=None` · `num_loss_chunks=1` | Keep KL zero, correction and TIS unset, and replay disabled. GSPO requires one loss chunk. |

### `DrGRPOConfig`

| Settings and defaults | How to choose |
|---|---|
| `name='dr_grpo'` · `token_normalizer!` · `clip_epsilon=0.2` · `normalize_advantage=False` · `loss_reduction='constant'` | Center rewards without variance scaling. The constant denominator is the global number of reply slots times `token_normalizer`. Keep it fixed when comparing lengths. |

### `GSPOConfig`

| Settings and defaults | How to choose |
|---|---|
| `name='gspo'` · `clip_epsilon=0.0003` · `normalize_advantage=True` · `advantage_epsilon=1e-06` · `loss_reduction='sequence_mean'` | Clip one geometric ratio per complete answer. Use TP=PP=CP=1 without MTP. Switching to `token_mean` gives long answers more weight. |

### `CISPOConfig` · `IcePopConfig` · `DPPOConfig`

| Settings and defaults | How to choose |
|---|---|
| `normalize_advantage=True` · `advantage_epsilon=1e-06` · `loss_reduction='token_mean'` | Center by prompt, optionally normalize and average over eligible tokens. A zero-weight token still counts in the denominator. |

### `CISPOConfig`

| Settings and defaults | How to choose |
|---|---|
| `name='cispo'` · `max_ratio=2.0` | Cap the current-to-behavior ratio without dropping the gradient. |

### `IcePopConfig`

| Settings and defaults | How to choose |
|---|---|
| `name='icepop'` · `ratio_mask_low=0.5` · `ratio_mask_high=5.0` | Zero the gradient outside the inclusive ratio band. Keep one inside the band. |

### `DPPOConfig`

| Settings and defaults | How to choose |
|---|---|
| `name='dppo'` · `divergence_threshold=0.2` · `max_ratio=5.0` | Drop a token if its probability moves too far in the advantage direction. Cap the ratio for retained tokens. |

### `TISConfig`

| Settings and defaults | How to choose |
|---|---|
| `cap=2.0` · `replace_denominator=True` | Bound the frozen-old to behavior ratio and optionally use frozen-old scores in the PPO denominator. Requires TP=CP=PP=1 without GAE or MTP. |
| `sequence_mask='none'` · `seq_low=0.5` · `seq_high=2.0` · `mask_low=None` · `mask_high=None` | Select `geometric` for a two-sided sequence check or `upper_only` for an upper bound. Set both token bounds together around one. |

### `ExpertReplayConfig`

| Settings and defaults | How to choose |
|---|---|
| `enabled=False` · `record_artifacts=False` | These defaults describe the standalone object. Omit `enabled` in `RLConfig` to enable R3 on Kimi-VL-A3B or Mini. Disable R3 for Kimi image input. `record_artifacts` only controls retention of the full route payload. |
| `num_hidden_layers=27` · `top_k=6` · `num_experts=64` · `loop_start=None` · `loop_end=None` · `loop_passes=None` | Kimi includes the first dense layer. For Mini, omit the topology fields. Layers 6 through 17 run three times, giving 48 visits to 24 physical layers. Each visit records eight ordered IDs from 128 experts. |

`ExpertReplayConfig.resolve_policy(model)` fills omitted routing settings. `from_model_config()` instead takes the resolved architecture with its layer definitions. `num_route_layers` counts layer visits, including repetitions.

`decode_routed_experts(value, *, rows, spec)` validates a base64 `.npy` payload. Set `rows` to prompt length plus sampled length minus one for a single turn. The returned `RoutedExpertsArtifact` holds immutable `data`, `shape` and `dtype`. `to_numpy()` yields a fresh read-only array. Expect `(rows, 27, 6)` for Kimi and `(rows, 48, 8)` for Mini. Keep both visit order and top-k order. Invalid responses raise `VLLMResponseError`.

## 4. Sampling

### `RendererConfig`

| Settings and defaults | How to choose |
|---|---|
| `family='kimi_vl'` · `reasoning_effort=None` · `system_instruction=None` · `image_budget=None` | Use `kimi_vl` with the matching tokenizer. Changing the system instruction changes the prompt. Effort is Mini-only. `image_budget` and `image_prompt_limit()` are reserved for controlled renderer probes. RL training rejects image budgeting. |

### Single-turn text for built-in prediction heads

Choose the exact model family in `RendererConfig`. For example, pass
`renderer=RendererConfig(family="deepseek_v3")` for DeepSeek V3.
Use the same renderer for the control run without `RLConfig.speculative`.
Omit `generator.stop_token_ids` to use the verified tokenizer policy,
or supply the exact ordered IDs.

| Model | `renderer.family` | Stop IDs |
|---|---|---|
| DeepSeek V3 | `"deepseek_v3"` | `(1,)` |
| DeepSeek V4 | `"deepseek_v4"` | `(1,)` |
| Qwen3.5 dense and MoE | `"qwen3_5"` | `(248046, 248044)` |

Use a single-turn `FunctionEnvConfig`. Each prompt contains an optional
system message and one user message, both with nonempty text. Put the
system message in the sample. Leave other renderer options unset and
omit images, tools, chat history and message masks.

Qwen3.5 text RL keeps vision weights out of policy publication. Omit
`train.freeze_params` to resolve it to `["vision_encoder"]` before planning
and optimizer construction. An explicit value must match exactly, including
in the control run without MTP. DeepSeek V3 and V4 have no vision encoder.
Omit vision freeze rules for them.

### Qwen3 chat GRPO

Use the **chat** checkpoint `Qwen/Qwen3-0.6B` with its original tokenizer,
template, generation settings and single BF16 `model.safetensors` file.
The Base checkpoint uses a different stop policy. Set `model.name="qwen3/0.6B"`
and `renderer=RendererConfig(family="qwen3")`. Leave other renderer fields unset.

- Use synchronous text GRPO on two separate GPUs, one per role. Set all parallel degrees to one. Disable expert replay, MTP and streaming training.
- Use only `http://127.0.0.1:PORT` or `http://localhost:PORT` for `generator.base_url`. Replace `PORT` with an available port such as `18090`. The managed server listens on `127.0.0.1`.
- Train all parameters with AdamW, BF16 compute, FP32 parameters, `attn_backend="varlen"`, `attn_mask_type="block_causal"` and `compile=False`. Leave LoRA and CPU offload off.
- Set `generator.stop_token_ids=(151645, 151643)`, `enforce_eager=True`, `enable_prefix_caching=False` and `async_scheduling=False`. Use `processed_logprobs`, `top_p=1.0` and `top_k=0` in `rollout`. Publish BF16 weights over NCCL with `verification_mode="full"` and `full_checksum_mode="stock"`.

By default both override tuples are empty. For the fused check below, set
[`model.kernels`](config.md#kernelconfig) to `KernelConfig(overrides=(FusedSwiGLU(),))`.
Match the preflight plan, trainer `run.json` and generator log to the same
run and attempt. Pass the full `generator_kernel_request` JSON event and
the expected policy version from that run. A `generator_kernel_verified`
snapshot alone lacks the before and after readings.

```python
from titaninfra.planning.resolution import RuntimeReceipt

def inspect_pair(plan, config, trainer_run, event, expected_version):
    observed = RuntimeReceipt(
        rank=0, recipe_sha256=plan.recipe_sha256,
        kernel_overrides=trainer_run["kernel_overrides"],
        generator_replica=0, generator_policy_version=expected_version,
        generator_kernel_overrides=event,
    )
    comp = plan.explain(rl=config, observed=observed).compilation
    return comp.kernel_overrides[0], comp.generator_kernel_overrides[0]
```

Trainer rank 0 (`cuda:0`) and generator replica 0 have independent
statuses. Without evidence each stays `pending`. The trainer verifies
bindings. The generator checks call increases across all 28 layers on
the first completion per version. Check `request_id` for probes.
Concurrent requests can share a readback, so `calls` measures the interval.
After restore, use the new version's event.

### `RolloutConfig`

| Settings and defaults | How to choose |
|---|---|
| `max_prompt_tokens!` · `max_response_tokens!` · `logprobs_mode!` · `seed!` | Set positive caps and `processed_logprobs`. For the Kimi Instruct example, 1,024 + 7,168 = 8,192. Fix the sampling seed separately from the dataset seed. |
| `temperature=0.5` · `top_p=1.0` · `top_k=0` · `effort=None` | Temperature spans 0.01–2. Keep full support (`top_p=1`, `top_k=0`). Omit effort on Kimi. |
| `repetition_detection=None` · `message_mask=None` | `RepetitionDetectionConfig` takes `min_pattern_size` (0 means one token), `max_pattern_size`, `min_count` of at least two and a negative `reward`. Only the detector settings go to vLLM. Use `history_scope`, `type_overrides` or `supervise_only` for selective supervision. See [masking](rl.md#rollout-supervision). |

To shorten responses, patch just `rollout.max_response_tokens`. The remaining
rollout settings are preserved and `generator.max_tokens` is derived again.
Supplying a conflicting `generator.max_tokens` in the same update raises
`ValidationError`.

```python
# Continue with the single-turn GRPO config from the Kimi-VL script.
trial = config.model_copy(update={"rollout": {"max_response_tokens": 4096}})
assert trial.generator.max_tokens == trial.rollout.max_response_tokens == 4096
assert trial.rollout.max_prompt_tokens == config.rollout.max_prompt_tokens
```

`RolloutConfig.apply_to_generator()` copies the sampling settings into a new server config. The root recipe checks explicitly supplied mirrors first. A shorter cap can increase truncation and change which groups train. Compare accepted replies and updates per hour as well as generated tokens per second.

### `RLGeneratorConfig`

| Settings and defaults | How to choose |
|---|---|
| `base_url!` · `request_timeout_seconds=30.0` · `weight_request_timeout_seconds=None` | Use a reachable HTTP root. Reserve one consecutive HTTP port per replica, separate from NCCL. Both ranges must end at or below 65535. A finite HTTP deadline must cover the environment deadline. `None` disables the generation deadline. Give weight checks a separate timeout for full-model reads. |
| `max_model_len=None` · `max_tokens=256` · `temperature=0.5` · `top_p=1.0` · `top_k=0` · `seed=None` · `repetition_detection=None` | An omitted context resolves to 2,048. Set 8,192 explicitly here. Other sampling settings inherit from `rollout` when omitted. Conflicting explicit settings fail. |
| `policy_version=0` · `expected_weight_version=None` · `stop_token_ids=()` | Start at version 0 with explicit server label `"default"`. Match stop IDs to the tokenizer, e.g. `(163586,)` for the linked Instruct recipe. |
| `max_num_seqs=None` · `max_num_batched_tokens=None` | Reserve capacity for the KV cache. At minimum allow one scheduled token per effective sequence. Increase concurrency only while monitoring KV pressure and throughput. |
| `enforce_eager=True` · `async_scheduling=False` · `enable_prefix_caching=False` · `cache_salt=None` | R3 enables prefix caching when omitted. Explicit `False` conflicts with R3. A shared `cache_salt` conflicts with Mini R3 cache isolation. Tune eager execution and vLLM scheduling independently. |
| `enable_flashinfer_autotune=None` | Leave this unset to follow the vLLM optimization level. Set `False` to skip FlashInfer kernel search during managed server startup or `True` to request it on supported hardware. Compare startup time, steady-state tokens per second and action logprobs before changing a recipe. |
| `image_inputs=False` · `structured_outputs=None` | Image GRPO requires CP=1 and no compaction. Kimi disables R3. The experimental [Mini Base recipe](rl.md#mini-base-image-grpo) requires ordered R3 and DistMuon. Training rejects constrained decoding. |
| [`speculative=None`](#choose-the-draft-used-for-generation) | Decode with the target alone by default. On supported Mini workers, select a static or online draft independently. |
| `inkling2_dspark=None` · `inkling2_dspark_verify_cap=None` · `inkling2_joint_verification=False` · `inkling2_warm_target_pair_sha256=None` | Legacy fields. `factory` maps to `source="static"` and `online` to `source="online"`. Omit all four when setting `speculative`. |
| `inkling2_single_decode_split=False` · `inkling2_r3_cache_isolation=False` | Single-turn Mini enables isolation when the recipe infers R3, the isolation switch is omitted and `cache_salt=None`. With explicit `enabled=True`, set isolation explicitly if needed. Isolation requires single-turn Mini replay without compaction. |

For timeouts inspect `control_timeout_seconds` and `abort_timeout_seconds`. Control uses the first configured timeout in request, weight, then 30-second fallback order. With no generation deadline, abort waits at most 30 seconds.

### `VLLMConfig`

For standalone vLLM use `VLLMConfig`. It adds `gpu_memory_utilization=0.85`,
`enable_sleep_mode=False`, `sleep_level=1`, `sleep_preserve_parameter_names=[]` and
`sleep_mode_offload_cudagraph=False` to the settings above. For RL, put the
applicable budgets and retention rules in [resources](#5-placement). Inspect
`config.generator_for_replica(index=0)` to see a complete `VLLMConfig`, including
the derived sleep flag and `factory_sleep_retention`. It keeps the original
`base_url`. The launcher assigns each replica its own endpoint.

### `StructuredOutputConfig`

| Settings and defaults | How to choose |
|---|---|
| `json_schema=None` · `regex=None` · `choice=None` · `grammar=None` | For a standalone client, supply exactly one constraint. Use `to_sampling_param()` to inspect the request. |
| `disable_any_whitespace=False` · `disable_additional_properties=False` | Tighten JSON formatting and allowed properties. A grammar changes sampling support, so leave `generator.structured_outputs=None` for RL training. |

## 5. Placement

Choose exactly one placement for `RLConfig.resources`. Each generator runs
one TP1 replica. The first `trainer_gpus` devices form the [training mesh](kimi-vl-5d.md#rl-gpu-layouts).
Rollout workers and request slots consume no extra GPUs. Each memory fraction
must be strictly between zero and one.

| Placement on eight GPUs | Trainer IDs | Generator IDs | vLLM memory fraction by replica |
|---|---|---|---|
| `ColocatedGPUConfig(gpus=8)` | 0–7 | 0–7 | 0.40 on all |
| `ColocatedGPUConfig(gpus=8, trainer_gpus=4)` | 0–3 | 0–7 | 0.40 on 0–3, 0.85 on 4–7 |
| `DisjointGPUConfig(trainer_gpus=4, generator_gpus=4)` | 0–3 | 4–7 | 0.85 on all |
| `DisjointGPUConfig(trainer_gpus=2, generator_gpus=6)` | 0–1 | 2–7 | 0.85 on all |

To try partial sharing with the [two-trainer GRPO script](../assets/kimi_vl/train_grpo.py),
insert this after constructing `config`. The trainer mesh stays at EP2. Check
four ports each for HTTP and NCCL and the available memory before launching with `shared`.

```python
from titaninfra.config import ColocatedGPUConfig, RLConfig, SyncConfig

resources = ColocatedGPUConfig(
    gpus=4,
    trainer_gpus=2,
    device_ids=("0", "1", "2", "3"),
    sleep_preserve_parameter_names=config.resources.sleep_preserve_parameter_names,
    max_concurrent_rollouts=config.resources.max_concurrent_rollouts,
    startup_timeout_seconds=config.resources.startup_timeout_seconds,
)
shared = config.model_copy(update={"resources": resources, "schedule": SyncConfig()})
assert shared.resources.allocated_gpu_count == 4
assert shared.resources.generator_gpus == 4
assert shared.generator_for_replica(0).gpu_memory_utilization == 0.40
assert shared.generator_for_replica(2).gpu_memory_utilization == 0.85
assert shared.generator_for_replica(2).enable_sleep_mode
restored = RLConfig.model_validate_json(shared.model_dump_json())
assert restored.resources.trainer_gpus == 2 and restored.resources.is_colocated
```

### `ColocatedGPUConfig`

| Settings and defaults | How to choose |
|---|---|
| `placement="colocated"` · `gpus=8` · `trainer_gpus` | Generation uses all `gpus`. Omit the trainer count to follow `gpus` across edits and reloads. An explicit count stays fixed and must be between 1 and `gpus`. |
| `shared_gpu_memory_utilization=0.40` · `dedicated_gpu_memory_utilization` | The shared fraction applies to the first trainer devices. Dedicated generator devices default to 0.85. When all cards are shared, omit the dedicated setting. An unused explicit budget is rejected. These vLLM fractions do not cap peak trainer memory. |
| `sleep_level=1` · `sleep_mode_offload_cudagraph=False` | All replicas sleep before training, including any generator-only remainder. They wake for publication. Graph offload requires `generator.enforce_eager=False`. Level 2 requires Mini factory DSpark, full verification and exactly `["visual.*", "draft.*"]` for retained parameters. |
| `release_trainer_cache_before_generator_start=False` | Optionally return unused allocator blocks before loading vLLM. Live tensors remain allocated. |

### `DisjointGPUConfig`

| Settings and defaults | How to choose |
|---|---|
| `placement="disjoint"` · `trainer_gpus=4` · `generator_gpus=4` | Both counts must be positive. Generators use the devices after the trainer subset. They stay resident. Omit all sleep-level and graph-offload settings. |
| `environment_gpus=0` | For [`VectorEnvironmentConfig`](#vectorenvironmentconfig), set a positive integer. Each environment GPU follows the generators and hosts one actor. Include all three roles if you set `device_ids`. All other environments require zero, omitted on export. |
| `dedicated_gpu_memory_utilization=0.85` · `trainer_post_step_cache_release_free_fraction=None` | All replicas use the dedicated fraction. After a warm update, trainers below the optional free-memory threshold release unused blocks before publication. |

### Shared fields and checks

The [Kimi math example](../../examples/rl/kimi_math.py) and
[grid-counting example](../../examples/rl/kimi_vlm_grpo.py) use logical GPUs
1 and 2 for training and GPU 3 for generation. They use three GPUs and
need four visible devices because numbering starts at 0. For a three-GPU
allocation, use `config = config.model_copy(update={"resources": {"device_ids": None}})`
before planning and launch. The trainer then gets 0 and 1 and the
generator gets 2.

| Settings and defaults | How to choose |
|---|---|
| `device_ids=None` | Use allocation order or provide exactly `allocated_gpu_count` distinct numeric strings. Logical IDs are resolved against the launch allocation, preserving the supplied order. Count shared devices once. |
| `sleep_preserve_parameter_names=[]` | Keep frozen serving parameters across policy publication, including on separate GPUs. Kimi-VL uses `["vision_tower.*", "multi_modal_projector.*"]`. Standard Mini uses `["visual.*"]`. |
| `rollout_workers=1` · `max_concurrent_rollouts=8` · `max_concurrent_rollout_groups=1` · `global_rollout_pool=False` | Two concurrent groups of four replies need eight independent slots. Two generators then get four slots each. A global pool requires one worker and per-replica `max_num_seqs` at least the request cap divided by replicas, rounded up. |
| `trainer_cache_release_free_fraction=None` · `trainer_tail_cache_release_free_fraction=None` | After policy version zero, check free memory before the update or before the last of several microbatches (synchronous GRPO, PP=1). All free-memory thresholds lie strictly between zero and one. Releasing blocks can synchronize the affected rank. |
| `startup_timeout_seconds=600.0` · `shutdown_timeout_seconds=120.0` | Budget time for model load and teardown. |
| `checkpoint_hash_workers=4` · `checkpoint_prefetch_depth=0` | Use 1–16 hash readers with a bound task pair, MTP or DistMuon. Depth is an integer from 0 to 4. Zero uses sequential reads within each shard. Positive depths prefetch 8 MiB blocks per active shard. Other RL recipes must leave both settings at their defaults. |

Inspect `resources.is_colocated`, `resources.allocated_gpu_count` and
`resources.gpu_memory_for_replica(index)` before launching. Replica indices
start at zero. Compare the requested order with actual worker assignments,
the trainer world size and generator budgets. Check sleep and wake events,
then verify the next rollout sees the published policy version.

When switching placement, supply a new typed object. Serialized resource
mappings must include `placement`. Use `RLConfig.from_manifest` only with
verified saved configurations. Retain the original digests. An older run
that kept both roles resident on shared devices cannot resume under the
sleeping layout. Start a fresh run with an explicit placement.

### Check rollout capacity before reordering requests

With a proposed `ClusterConfig` named `cluster`, read
`preflight(rl=config, cluster=cluster).require_valid().inputs.rollout_capacity`
using `preflight` from `titaninfra.config`. Check `serving_replicas` and
`rollout_workers` separately. For one training draw, `ready_groups` is
`min(num_prompts_per_step, max_concurrent_rollout_groups)` and `request_limit`
is `resources.max_concurrent_rollouts`.

Each managed vLLM replica uses its resolved `max_num_seqs` as the upper
bound on HTTP generation workers. Workers start on demand and are reused
after weight updates. Abort and control requests use a separate path.
Raising the worker limit alone cannot increase the number of admitted
requests or the server's token budget.

In a global pool, `credit_backlog_possible` is true when
`ready_groups * group_size > global_credits`. For example, two groups of
four replies can fill six request slots across two replicas
(`credits_per_replica` is 3) and leave two requests waiting. With eight
slots, the pool can admit all eight. Skip reordering unless you observe requests
waiting for a slot. With independent pools, `global_credits`,
`credits_per_replica` and `credit_backlog_possible` are all `None`.

This estimate assumes all requests start new sessions and are ready at
once. It excludes session affinity, tool calls, asynchronous overlap,
actual GPU memory use and server queues. Check each engine's `max_num_seqs`,
`max_num_batched_tokens` (`None` uses the server default) and `max_model_len`
alongside the rollout limits `max_prompt_tokens` and `max_response_tokens`.

For seeded synchronous GRPO with a managed run identity and a single-turn
function environment, the draw number, input position and sibling index
determine the logical request ID on each rollout worker. Keep
`rollout_workers` fixed when comparing seeds or resuming. A different
serving replica can return the same logical request. After cancellation,
the controller can retry only the same ordered inputs once all local work
has drained. If a remote call might still be running, restart from the
last committed checkpoint after shutdown.

### `VLLMWeightConfig`

| Settings and defaults | How to choose |
|---|---|
| `backend='nccl'` · `transfer_dtype='bfloat16'` · `nccl_base_port=29500` · `sparse_cpu_offload=True` | Dense NCCL sends BF16 tensors. Reserve one consecutive port per replica. `sparse_nccl` needs PP=CP=1. Its sparse snapshots can occupy pinned host memory. |
| `verification_mode='full'` · `full_verify_interval=20` | Use a positive integer interval. `full` checks every update. `sampled` rotates samples between complete checks at startup, recovery, interval boundaries and the final update. Publication still runs every update. |
| `full_checksum_mode='stock'` | `stock` uses vLLM's own checksums. `profile` times blocking reads. `pinned` overlaps GPU-to-host copies and hashing. `paired` also lets each worker use one extra CPU thread to hash two distinct keys concurrently. All three alternatives require `verification_mode="full"`. |
| `full_checksum_buffer_mib=None` | Only `pinned` and `paired` accept a size. Use an integer from 1 to 64 MiB **per buffer**. Both use one CUDA copy stream and two pinned host buffers per worker, 16 MiB each by default (32 MiB total). |
| `match_inkling2_hf_export_dtypes=False` | Mixed export dtypes are Mini dense-only. |

To opt in before starting the controller, update the existing recipe.
Keep `stock` for sampled verification.

```python
weights = config.weights.model_copy(update={
    "verification_mode": "full",
    "full_checksum_mode": "paired",
    "full_checksum_buffer_mib": 16,
})
config = config.model_copy(update={"weights": weights})
```

Each full scan checks every target key with SHA-256 in its original byte
order. `paired` hashes unpaired pieces serially. In both buffered modes,
CPU, empty, noncontiguous or otherwise ineligible tensors use blocking
readback. A failed scan raises an error without retrying through `stock`.
Check `paired_batches` and `paired_bytes` in `full_checksum_worker` logs to
see how much work actually ran in pairs.

## 6. Scheduling

Choose the schedule after placement. `config.physical_schedule` reports the
controller phase plan derived from resources, either `ScheduleMode.COLOCATED_SLEEP`
or `ScheduleMode.STATIC_DISJOINT`. RL overlap is independent of model pipeline
parallelism (`model.pp`). Start with `SyncConfig()`. Mini requires synchronous
GRPO and dense NCCL. Other model and objective limits still apply.

| Schedule | Shared or partially shared | Separate | What can overlap |
|---|---|---|---|
| `SyncConfig()` | Yes | Yes | Alternate rollout and training |
| `PipelinedConfig(max_policy_age=0, overlap="dcp_save")` | Yes | Yes | Rollout with the preceding checkpoint save only |
| `PipelinedConfig(max_policy_age=1, overlap="train")` | No | Yes | One lookahead batch during training |
| `AsyncConfig()` | No | Yes | Bounded FIFO rollout. Drain in-flight requests before synchronous publication |

### GRPO scheduling and packing

For ordinary single-turn GRPO, start with the recipe's prompt count,
replies per prompt and context length. Use `SyncConfig()` and leave
`max_candidate_groups=None`. **A completed draw with training signal
produces one update even when the last packed row has space left.**

Suppose four prompts each have four replies, giving 16 rollout slots.
Within each of the first three groups all rewards are identical. The last
group has one truncated reply and three replies with rewards 1, 0 and 1.
With length penalties off, exclude the truncated reply before computing
group advantages. Only those three remaining replies train in this draw.
For `token_mean`, the denominator counts all eligible action tokens in
those replies. Prompts and images use input capacity. Padding and dummy
rows contribute no loss.

| Observation | What to check first |
|---|---|
| Few usable replies | Compare attempted prompts, eligible groups, truncation and rewards by source. For a single-turn function environment that meets the [refill requirements](#grpoconfig), try one bounded refill and charge the extra generation time. |
| Short replies and excessive padding | On supported block-causal FlexAttention recipes, `max_num_documents=None` allows trajectories to share a row and `1` isolates each one. Replay the same actions to test packing and [right trimming](#mini-grpo) independently. `packed_trim_alignment` defaults to `None`. Try `128` where supported. Trimming disables fixed trainer graphs. |
| A few slow prompts delay training | On compatible text recipes with separate GPUs, compare [async group scheduling](#asyncconfig) and [stream training](#streamtrainingconfig). The former can limit how far newer groups bypass a slow one. The latter can accumulate gradients on ready groups early. Track policy age and discarded work. |

The current Geometry3K image message recipe excludes refill, async group
mode and stream training. Compare layouts on the same actions within each
update. Test rollout concurrency separately with the same prompt order
and sampling budget. For online throughput divide committed eligible
action tokens by wall time including generation, empty draws, rejected
work and publication. Compare GPU-seconds per effective update and
accuracy on the same validation set.

Before starting workers, inspect `plan.explain(rl=config)`.
`rl_batch.update_target` gives the update rule, `rl_execution.denominator`
gives the loss normalization and `compilation.aligned_widths` lists
possible widths. Read actual widths and eligible token counts from the run.

### `SyncConfig`

| Settings and defaults | How to choose |
|---|---|
| `max_consecutive_empty_steps=8` · `zero_variance_warning_threshold=4` | Treat a variance warning as a reason to inspect scoring and truncation. Bound repeated draws that produce no update. |

With streaming input, a committed empty draw consumes prompts and advances
`step_serial` and `data_cursor`. The policy version stays fixed. If that
version already has a checkpoint, later draws can advance `rl_state.json`
beyond the cursor inside the model checkpoint. Keep both records together.
On a synchronous restart, their validated `step_serial` difference counts
the consecutive empty draws since the last update, including when refill
is disabled. Restarting preserves this count. With a limit of 8, a ninth
consecutive empty draw stops the run. A successful update resets the count.

For example, draw four prompts per round with refill disabled. Draw 1
saves policy v1 at cursor 4. If draws 2–4 are empty, the latest committed
cursor is 16 and the empty count is 3. On restart the next draw uses v1,
starts at prompt 17 and has manifest `index=4`. Its first group is
`g5-0`. Use the draw index to find records and `policy_version` to check
which weights generated them.

Check the rollout status counts before increasing the empty-step limit.
Repeated `error_infra` entries call for inspecting the generator logs.
If the generator actor observes that its managed vLLM process exited
during generation, it stops the draw before commit, even for exit code 0.
A connection error alone does not establish that the process exited.

### `PipelinedConfig`

| Settings and defaults | How to choose |
|---|---|
| `mode=ScheduleMode.PIPELINED` · `max_policy_age=0` · `overlap='dcp_save'` | Age 0 pairs with `dcp_save`. Age 1 pairs with `train` and requires `off_policy_correction="ppo_clip"`, disjoint GPUs and no fixed evaluation. |
| `max_consecutive_empty_steps=8` · `zero_variance_warning_threshold=4` | Use the same empty-draw and warning limits as synchronous runs for comparisons. |

### `AsyncConfig`

| Settings and defaults | How to choose |
|---|---|
| `window_size=2` · `max_policy_age=1` · `stale_policy='wait'` · `max_consecutive_empty_steps=8` | Use disjoint GPUs and PP=1. `wait` limits `effective_window` to the smaller of the requested window and age + 1. `drop` discards stale work. `correct` needs explicit correction or TIS. Count wasted generations. |

Set `group_mode=True` (default `False`) to count eligible GRPO groups toward
an update. Use `stale_policy="drop"` and `max_policy_age` of 0 or 1.
The [stream training restrictions](#streamtrainingconfig) on model, data
and algorithm apply even if you train the selected groups in one batch.

| Group mode settings | What they control |
|---|---|
| `windowed_fifo_batches=1` | Select ready groups within one prompt batch starting at the oldest pending group. Use a larger positive count to widen the range or `None` to consider all ready groups in the buffer. |
| `max_lookahead_groups=None` | Before publication, allow the full buffer. Set a nonnegative limit on extra groups beyond one update to reduce work that could expire. Rejected groups free their slots immediately. |
| `checkpoint_prefetch_groups=0` | With weight saving enabled, reserve up to this many prompts for the next update at a non-final save. After verified publication, sampling can overlap the save. Training waits for the checkpoint to finish. |

For example, with 16 prompts per update and `window_size=2`, the buffer
holds 32 groups. Setting `max_lookahead_groups=4` limits ordinary launches
to 20 groups. Checkpoint prefetch has a separate limit of one update or
the spare buffer capacity, whichever is smaller (16 groups here).

### `StreamTrainingConfig`

Set `RLConfig.stream_training` to accumulate gradients from groups of
admitted rollouts at a frozen trainer policy. Omit it for one whole-batch
training call. Stream training uses a single optimizer update and the global
loss-token denominator across all groups in that update.

| Settings and defaults | How to choose |
|---|---|
| `dispatch="serial"` | After selection finishes, process the groups in batches of `groups_per_batch`. |
| `dispatch="early"` | Start each full batch of ready groups before selection finishes. |
| `dispatch="adaptive"` | With enough ready groups and an idle trainer, use observed arrival and training times to choose whether to start a batch or wait. |
| `groups_per_batch=1` | Batch size for `serial` and `early`. For `adaptive`, this is the minimum number of ready groups considered for early dispatch. Use a positive integer no larger than `algorithm.num_prompts_per_step`. |
| `ready_window=None` | For synchronous `early` or `adaptive`, omit for strict prompt order. A positive value allows completed groups within that many positions, counting from the first unresolved prompt, to run ahead. The value cannot exceed the number of prompts per step. |

Use disjoint GPUs, text inputs, token-mean GRPO and TP=PP=CP=1. The
supported environments are single-turn function environments and
non-compacting multi-turn message environments. Leave TIS, MTP, message
masks and candidate refill off. For stream training, also set
`train.logging.rl.parity.mode="off"`, `logprob_ulp=False` and
`block_metrics=False` in the RL diagnostics.

For a compatible synchronous recipe, add the stream settings to the
existing configuration.

```python
from titaninfra.config import StreamTrainingConfig

config = config.model_copy(
    update={"stream_training": StreamTrainingConfig(dispatch="adaptive", groups_per_batch=2)}
)
```

The [Kimi fixed math recipe](../../examples/rl/kimi_fixed_math.py)
accepts `dispatch="adaptive"`, `groups_per_batch=2` and an optional
`ready_window`. Its synchronous `fixed_batch` workload draws fresh
responses to the same prompts each step. With [async group mode](#asyncconfig),
use `dataset_mode="stream"`, omit periodic evaluation and leave
`ready_window=None`. Set `algorithm.off_policy_correction="ppo_clip"`
when allowing older behavior policies. Sync measures progress in resolved
prompts. Async group mode measures groups selected after FIFO and policy age
checks.

In Kimi benchmark profiles, select `"dispatch": "adaptive"` for the fixed
workload or `"mode": "async-adaptive"` for the async workload. Both profiles
accept `groups_per_batch`. Keep `ready_window` in the fixed profile only.

Adaptive dispatch learns its training estimate from streamed updates that
successfully commit. It uses the slowest rank's forward and backward time and
estimates split cost from RPC overhead and packing padding. It estimates
remaining wait from progress in the current draw. Until two progress events
arrive, it can use the last streamed commit's mean interval between groups
(`stream/progress_interval_s`). Before both estimates are
available, it starts a batch of `groups_per_batch` ready groups when there is
still work to wait for. Once warm, it starts the entire ready prefix when the
estimated overlap exceeds the split cost. It reconsiders when groups arrive
or an in-progress backward call returns.

On each effective update, read `stream/adaptive_decisions`.

| Action | What ran |
|---|---|
| `cold_start` | Started a batch using the fixed ready-group threshold. |
| `dispatch` | Started the ready prefix based on the cost estimate. |
| `wait` | Held the ready groups for a later decision. |
| `flush` | Sent the remaining groups after selection finished and early accumulation had already started. |
| `whole` | Trained the final selection in one call because early accumulation had yet to start. |

For streamed updates, check `stream/early_group_ids`,
`stream/early_backward_intervals` and per-rank `stream/dispatches` against
the final selection. Use actual overlap, committed loss tokens per second
and GPU-seconds per effective update to compare matched runs. The predicted
savings field is a scheduling estimate.

## 7. Checks

### `StabilityConfig`

| Settings and defaults | How to choose |
|---|---|
| `mode='strict_native'` · `max_abs_logprob_diff!` · `max_k3_kl!` | Provide finite nonnegative limits for maximum absolute log-probability difference and K3 KL. `RLTrainer` accepts only `strict_native`. The separate [drift checker](../../titaninfra/rl/diagnostics/stability.py) consumes measured values. Setting thresholds alone supplies no measurements. |

### `RolloutTestConfig`

| Settings and defaults | How to choose |
|---|---|
| `sample_count=16` · `max_accuracy=0.99` · `max_truncation_rate=None` | Opt in to a frozen preflight. Reject accuracy or truncation at or above its threshold. Use a multiple of the prompt batch, exactly one batch for `fixed_batch`. |

For RL preflight and online evaluation, exclude a trajectory if any turn ends
with `finish_reason="length"` or the trajectory has status
`truncated_max_length`, `truncated_max_turns` or `truncated_prompt_too_long`.
An oversized first prompt (`first_prompt_too_long`) is a separate rejection.
Use eligible answers with known outcomes for accuracy and all attempts
for the truncation rate. A reward alone cannot establish task success.
If every trajectory is truncated, accuracy and mean reward are unavailable.
An entirely truncated preflight window stops training before the first
update. `EvaluationConfig` fixes the questions and generates fresh RL
rollouts. The record retains all prompt IDs even if scores are unavailable.
An independent benchmark keeps every question in its scoring denominator.

### `EvaluationConfig`

| Settings and defaults | How to choose |
|---|---|
| `dataset!` · `dataset_kwargs={}` · `seed=None` · `sample_count=16` | Freeze a separate question set. For paired seeds set the generator seed too. Outside a global pool use complete prompt batches. |
| `interval=8` · `before_training=True` · `bootstrap_samples=10000` | Evaluate the initial policy if requested, committed version boundaries and the final version. More bootstrap resamples reduce simulation noise at extra CPU cost. |

### `RLDiagnosticsConfig`

On `TrainConfig.logging` use `LoggingConfig(rl=RLDiagnosticsConfig(...))`. `LoggingConfig(enabled=False)` skips the optional monitoring below and keeps step and sample records, stability checks and weight verification. RL reports scalars every committed update unless you specify `metrics`.

| Settings and defaults | How to choose |
|---|---|
| `block_metrics=False` · `metric_queue=None` | Enable block token counts on the RL recipe. A `MetricQueueConfig` queue moves scalar exports off the controller thread while the local journal stays synchronous. Configure `max_items=64`, `max_bytes=1048576`, `timeout_seconds=10.0` per sink when enabled. |
| `record_rollouts=False` · `rollout_parquet=False` · `rollout_parquet_prompt_mode='full'` · `rollout_parquet_queue_size=8` | Raw JSONL and Parquet are independent. `delta` stores prompt differences. Bound pending batches and verify delivery after shutdown. Treat prompts and completions as sensitive data. |
| `rollout_lance=False` · `rollout_lance_queue_size=8` | Save draws, images and actual training masks independently of JSONL and Parquet. Expert replay (R3) is incompatible. Allow at least one pending draw. A full queue records a gap and training continues. |
| `spec_decode_metrics=False` | Request draft acceptance counters for each recorded DSpark completion. With logging enabled, requires DSpark through `generator.speculative` and either `record_rollouts` or `rollout_parquet`. |
| `parity=RolloutParityConfig()` · `logprob_ulp=False` · `weight_ulp_sample_size=1024` · `record_gae_evidence=False` | Distinguish a blocking token parity check, log-probability diagnostics and sampled served weights. GAE evidence writes per-rank value targets only on the critic path. |
| `packed_extent_shadow=False` | Observe potential padding savings on GRPO without TIS, TP=CP=PP=1. Shadow observation alone does not shorten training rows. |
| `inkling2_forward_probe=False` · `inkling2_router_probe=False` · `inkling2_mix_probe=False` | Deterministic Mini MTP with R3 only. Enable forward, then router, then mix. Device copies and synchronization distort timing. |
| `inkling2_mtp_loss_probe=False` · `inkling2_muon_runtime_probe=False` · `inkling2_muon_expert_probe=False` | Mini acceptance probes. MTP recomputes CE. The runtime probe requires DP8/EP8 and nondeterministic Muon NS compilation settings. The expert probe requires the forward probe. |

Restrict access to the attempt's `rollout-lance/` directory, which contains
raw inputs and images. Training can commit even if recording fails. After
shutdown, check `complete`, `lost_steps` and `errors` under `rollout_lance`
in `manifest.json`. Replay only complete archives.

`needs_rollout_groups` is true when any of the three rollout exports is enabled. Under `logging.diagnostics.resources`, `enabled=False` leaves sampling off. If enabled, start with `interval_seconds=5.0`, `queue_capacity=32`, `training_memory=False` and `vllm_scrape=False`. Bound optional scrapes with `scrape_timeout_seconds=0.5` and `scrape_max_bytes=262144`.

With `resources.global_rollout_pool=True`, enabling any rollout export or
`vllm_scrape` also records when each request reaches the pool, is admitted
and returns. The worker uses a single monotonic clock. The wait excludes
environment setup and group scheduling. `train.logging.enabled=False`
suppresses these events and session logs while preserving capacity limits
and session routing.

Use `ResourceMonitorConfig` for observation and `RLConfig.resources` for GPU allocation. Reserve MoE load, singular values, weight norms, Grain block metrics and [ProfilingConfig](config.md#profilingconfig) capture for ordinary training.

For long saves, [compare checkpoint phases](training-settings.md#diagnose-slow-rl-checkpoint-saves)
before changing `resources.checkpoint_hash_workers`, `resources.checkpoint_prefetch_depth` or the save interval.

### `RolloutParityConfig`

| Settings and defaults | How to choose |
|---|---|
| `mode='off'` · `max_ulp=1073741824.0` · `max_mean_abs_diff=0.05` | `native` checks maximum ULP distance and mean absolute gap before the optimizer step. `bitwise` rejects any mismatch. Compare at equal policy versions first. Use `report` to record these limits while still rejecting invalid masks, counts and nonfinite values. |
| `abs_tolerance=0.1` · `max_exceed_fraction=0.1` | In native mode, also cap the fraction of tokens whose absolute difference exceeds the tolerance. Check observed token counts against the packed denominator. |

### `MTPConfig`

In RL, set the top-level `RLConfig.speculative` for auxiliary training.
Omit it or pass `None` to disable that training. Leave the nested
`TrainConfig.speculative` and legacy `TrainConfig.mtp` unset. Choose the
[generation draft](#choose-the-draft-used-for-generation) separately.
Older recipes can still use `RLConfig.mtp` and
`MTPConfig(raw_model_path=...)` for a detached draft. Keep the original
spelling on resume. Setting both `mtp` and `speculative` on one object
is rejected even when one is `None`.

To try a [built-in head](config.md#multi-token-prediction), set
`speculative=MTPConfig()` and `algorithm.expert_replay=ExpertReplayConfig(enabled=False)`.
The auxiliary loss shares the policy's backward pass and optimizer.
Choose the [matching text renderer](#single-turn-text-for-built-in-prediction-heads).
Use a finite positive loss scale (default `mtp_scale=0.3`). The checkpoint
digest binds that value, the model, renderer, local snapshot files and
function recipe. It does not scan the input stream. Keep the dataset and
function implementations fixed on resume.
Serving and weight transfer need separate verification.

Both paths require synchronous single-turn token-mean GRPO, TP=CP=PP=1
and `model.compile=False`. Omit TIS, message weighting and packed trimming.

For a separate Inkling-2-Mini draft, set
`speculative=DSparkConfig(raw_model_path="/models/mini")`. The absolute
directory must contain the original `config.json` and `mtp.safetensors`
on every trainer. The draft uses detached target features, so its loss
updates only the draft. The policy still trains. Keep `draft_only=False`.
RL rejects `draft_only=True`. Only offline Grain training can freeze the entire target.
Use BF16, `train.local_batch_size=1`, `train.async_checkpoint="disabled"`
and standard EP or DeepEP with ordered R3. The table below covers Mini.

The detached draft follows the main optimizer family. With DistMuon, the
replicated draft synchronizes gradients once and updates complete matrices
locally. AdamW handles auxiliary parameters. Both groups start from
`speculative.lr` before native scaling. Empty global supervision leaves the draft
step unchanged. Resume keeps the stored optimizer, including older AdamW
drafts. To change optimizers, warm-start from verified decoder weights
with a fresh state. See [training settings](config.md#multi-token-prediction).

For Mini Base image GRPO the current training path accepts a separate
draft with target-only generation. Keep `generator.speculative=None`
and `packed_trim_alignment=None`. The raw Base snapshot has no factory
draft. Supply the verified draft directory separately and keep Base
weights, image inputs and EOS 199999 on the policy side. The image
path has CPU fixture coverage. Live training and serving remain unverified.

| Settings and defaults | How to choose |
|---|---|
| `raw_model_path` · `draft_only=False` · `warm_start_path=None` · `warm_start_manifest_sha256=None` | `DSparkConfig` requires the original draft directory. For a warm start, supply the absolute `export/draft` path and the trusted 64-character lowercase hex digest of its manifest together. |
| `mtp_scale=0.3` · `lr=1e-05` · `beta1=0.9` · `beta2=0.999` · `eps=1e-08` · `weight_decay=0.0` · `max_grad_norm=1.0` | The scale weights the draft objective. These optimizer and clipping controls affect the draft only. |
| `anchors_per_microbatch=4` · `anchors_per_document=None` · `anchor_chunk_size=1` | Bound selected positions and memory per chunk. Each document cap and chunk size must fit the microbatch cap. Check the document budget against `max_num_documents`. |

#### Choose the draft used for generation

Import `SpeculativeDecodingConfig` from `titaninfra.config` and pass it
to `generator.speculative`. This choice is separate from draft training.

- **Target only.** Omit the request or set `generator.speculative=None`.
  Mini Base image GRPO requires this default.
- **Static draft.** `SpeculativeDecodingConfig(method="dspark", source="static")`
  uses the verified factory BF16 draft. Training a draft is optional.
  If you train one separately, generation still uses the original draft.
- **Online draft.** `SpeculativeDecodingConfig(method="dspark", source="online")`
  requires `DSparkConfig` on the top-level `RLConfig.speculative` and
  `weights.verification_mode="full"`. Each commit publishes the updated
  draft together with the target.

`SpeculativeDecodingConfig()` enables a static draft. Omitting `method`
selects only the verified Mini DSpark path. The generator rejects
`method="mtp"`. Leave `verify_cap=None` to verify up to seven draft tokens
per request, or set `verify_cap` to 1 through 7. The seven training
depths and the target's standard rejection sampler stay unchanged.

Both modes require Mini, TP=1, synchronous GRPO, ordered expert replay (R3),
colocated sleep and NCCL weight transfer. Use `generator.enforce_eager=True`,
`generator.async_scheduling=False`, `generator.enable_prefix_caching=True`
and `resources.sleep_level=1`. The framework enables sleep on each replica.
Only a static draft can use `resources.sleep_level=2` with full verification
and `resources.sleep_preserve_parameter_names=["visual.*", "draft.*"]`.

For an online SFT warm start, also set
`generator.speculative.warm_target_pair_sha256` to the digest pairing the
converted HF target snapshot with the full worker weight inventory at
startup. The training field `warm_start_manifest_sha256` verifies the draft
manifest. Omit the target pair digest for a cold start or a static draft.

Older recipes can keep `inkling2_dspark` set to `factory` or `online`.
The other three legacy fields map to `verify_cap`, `joint_verification`
and `warm_target_pair_sha256` in table order. Setting any of the four
alongside `generator.speculative` is rejected even for matching values or `None`.

For online DSpark, [`weights.full_checksum_mode`](#vllmweightconfig) applies
to ordinary full target scans. By default, draft installation and rechecks
use a separate `stock` target scan even with `paired`. Set
`generator.speculative.joint_verification=True` to run one target scan in the
selected mode on each paused worker before installing the draft at SFT warm
start or online publication. A scan failure stops the draft write. Both paths
still verify the resident draft and every replica's receipt.

For request-level acceptance, set `train.logging.rl.spec_decode_metrics=True`
and enable [rollout recording](training-settings.md#rl-recording-and-comparison).
The setting applies to both DSpark modes and respects `train.logging.enabled`.

For replica-level acceptance, set `train.logging.diagnostics.resources` to
`ResourceMonitorConfig(enabled=True, vllm_scrape=True)` with logging
enabled. Use two fresh samples from the same replica and engine within
one policy version. Exclude warmup and publication probes. Discard
intervals that cross a counter reset.

- In `series`, group by `position`. Divide the increase in
  `spec_decode_num_accepted_tokens_per_pos_total` by the increase in
  `spec_decode_num_verified_tokens_per_pos_total`. Sum the counts across
  replicas before dividing. A zero denominator means no observation.
- For accepted tokens per draft, divide the increase in
  `spec_decode_num_accepted_tokens_total` by the increase in
  `spec_decode_num_drafts_total`. This excludes the bonus token.
- For training efficiency, count actions that enter the loss and include
  empty draws in elapsed time. An update trained on v0 replies first
  affects ordinary generation after v1 is published.

## 8. Recovery

For a bound task pair, MTP or DistMuon, an explicit `train.resume_from`
ending in `step-2` selects that step even if `step-10` exists beside it.
Keep `train.logging.run_id` and `train.wandb_run_id` unset to inherit the IDs
from the selected checkpoint. With no explicit path, these recipes look for the
latest step in the configured checkpoint root. Use an empty root for a fresh run.

Call `RLTrainer(config, hf_ckpt_path=hf).run()` once from the controller. The optional keyword-only `runtime_factory` injects a runtime taking `(config, hf_ckpt_path)` for controlled tests. A successful `RLResult` reports `stage="rl"`, `model_name`, `run_dir`, `manifest_path` and `ckpt_dir` (`None` with `train.logging.save_weights=False`). `steps` counts updates in this invocation. `final_policy_version` is the cumulative committed version.

For example, resume version 10 with `train.steps=12`. Two commits complete the run even if three draws were needed. Expect `steps=2` and `final_policy_version=12`. To continue training, set `train.resume_from` to a complete `step-N` directory, keep `train.async_checkpoint="disabled"` and use a fresh output root. Confirm the restored question cursor, schedule state and task binding before interpreting post-resume scores.

| Symptom | First check |
|---|---|
| No optimizer step | Inspect `admission/accepted`, truncation and reward variance. Confirm the stream still has complete groups. |
| Generation timeout | Compare the environment deadline with HTTP timeout and long-tail reply lengths. A checksum timeout has its own budget. |
| Weight publication fails | Compare `trained_version`, `published_version` and `final_policy_version` in `manifest.json`. Only `last_durable_checkpoint` identifies confirmed recovery progress. |
| Missing samples or diagnostics | Compare draw serials with policy steps. Verify Parquet delivery receipts and queue errors before treating missing evidence as zero. |

See the [RL walkthrough](rl.md) for transactional details and the [configuration guide](config.md) for logging, optimizer and checkpoint schedules.
