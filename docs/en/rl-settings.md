# Native RL settings for TorchTitan 0.5.0

[简体中文](../zh-CN/rl-settings.md) · [RL walkthrough](rl.md) · [Training settings](config.md) · [GRPO recipe](../../README.md#grpo) · [PPO recipe](../../README.md#ppo)

Start with the [Kimi-VL 16B MoE controller](../assets/kimi_vl/train_grpo.py). Use one Python process. Run two trainer ranks and one vLLM replica for GRPO, or two plus two for the PPO example. The tables cover the public `titaninfra.rl` namespace. `!` marks required constructor arguments. Defaults describe an individual object. The assembled recipe can infer values or reject combinations.

[1. Recipe](#1-recipe) · [2. Tasks](#2-tasks) · [3. Objectives](#3-objectives) · [4. Sampling](#4-sampling) · [5. Placement](#5-placement) · [6. Scheduling](#6-scheduling) · [7. Checks](#7-checks) · [8. Recovery](#8-recovery)

## 1. Recipe

Insert this check after constructing `config` in the linked script. Increasing the number of prompts grows the batch. Increasing the response cap changes memory demand even when batch size stays fixed.

```python
# Inspect the validated recipe before creating workers.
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
| `model!` · `train!` | Use `ModelConfig` and `TrainConfig` from [configuration](config.md). Keep TP=1. Omit `train.data_backend`. RL normalizes shared settings to `in_memory` and feeds generated trajectories directly. |
| `environment!` · `rubric!` · `renderer=RendererConfig()` · `task_pair=None` | Read questions, score answers and render messages. A bound `ToolTaskPair` verifies dataset, factory, rubric, tool and dataset seed together. Use the trusted task module’s binding. |
| `algorithm!` · `rollout!` · `generator!` | Choose the update rule and per-response budget. vLLM must sample the distribution scored by the trainer. |
| `resources!` · `schedule!` · `weights!` | Place workers, order transactions and publish the policy. These sections are required even for synchronous training. |
| `stability!` · `rollout_test=None` · `prompt_filter=None` · `evaluation=None` · `diagnostics=DiagnosticsConfig()` | Separate consistency limits, initial screening, candidate selection, held-out evaluation and evidence collection. |
| `max_num_documents=None` · `packed_trim_alignment=None` · `balance_packed_rows=False` | Cap packed documents per row. Trimming needs block-causal FlexAttention, standard EP, TP=CP=PP=1, local batch size 1 and synchronous token-mean GRPO without TIS, MTP or Muon QK-Clip. Alignment must divide `seq_len` and be divisible by `num_loss_chunks`. Row balancing requires GRPO without TIS, two explicit HSDP replicas and PP=CP=1. |
| `deterministic_training=False` · `deterministic_flex_dynamic=False` · `inkling2_pre_w2=False` · `mtp=None` | Leave these Mini-only paths off for Kimi. Determinism needs synchronous Mini GRPO, explicit `train.seed`, standard EP and no model compile. Dynamic Flex also requires CP=PP=1. Pre-W2 is a restricted EP8 experiment. |

## 2. Tasks

A task reader yields questions. The rollout worker asks vLLM for each response. A rubric converts that response and the task metadata to a reward. Changing the reader changes the task distribution. Changing sampling changes the responses to those tasks. Use import paths only from trusted code.

### `FunctionEnvConfig`

| Settings and defaults | How to choose |
|---|---|
| `dataset=None` · `dataset_kwargs={}` | A recipe requires a dataset. Pass a `module:attribute` builder and JSON-compatible arguments such as `split`, `seed` and `max_samples`. |
| `dataset_mode='stream'` | A stream advances on every draw, including empty ones. `fixed_batch` reuses the first prompt batch and samples new replies. |
| `rollout_fn=None` · `max_turns=1` · `timeout_seconds=None` | Supply the single-turn coroutine, e.g. `examples.rl.math_env:rollout`. A wall-clock limit can terminate a slow call independently of its token budget. |

Message environments inherit the dataset, mode, arguments and timeout above. Leave `rollout_fn=None`. Actor and gym variants inherit all message controls below except the listed overrides.

### `MessageEnvironmentConfig`

| Settings and defaults | How to choose |
|---|---|
| `factory!` · `require_session_score=False` | Build one session per response. Enable the score requirement if a missing session score should fail the task. |
| `max_turns=2` · `max_context_tokens!` | Allow 1–8 turns. The context cap must cover the prompt plus one response for multi-turn tasks, or just the prompt for one turn. Reserve `max_context_tokens + max_response_tokens` on both trainer and server. |
| `turn_ledger=None` · `partial_rollout=PartialRolloutConfig()` | Use a run-scoped shared SQLite path for turn evidence. `mixed_version_policy` defaults to `reject`. `audit` records crossings. `latest_only` needs correction or TIS and excludes R3 and GAE. |
| `compaction=None` | For synchronous GRPO without R3, TIS or MTP, set `trigger_tokens` within context and `max_compactions` (1) at most turns minus two. Optional policy summaries default off, 128 tokens, no summary training, current policy and oldest-first fallback. |

### `ActorEnvironmentConfig`

| Settings and defaults | How to choose |
|---|---|
| `workers!` | Set a positive CPU actor count when session logic competes with sampling workers. |

### `RLGymEnvironmentConfig`

| Settings and defaults | How to choose |
|---|---|
| `dataset='titaninfra.rl.gym:rl_gym_dataset'` · `factory='titaninfra.rl.gym:make_rl_gym_environment'` · `dataset_mode='fixed_batch'` · `gym=RLGymConfig()` | Paths resolve in `titaninfra.rl.gym`. The gym serializes `dataset_kwargs`. Match `gym.size` to `num_prompts_per_step`. |

### `RLGymConfig`

| Settings and defaults | How to choose |
|---|---|
| `seed=0` · `size=2` · `arithmetic=ArithmeticConfig()` · `search=SearchConfig()` | Pin the question set. Arithmetic and search are enabled initially. |
| `decimal_arithmetic=None` · `leg_counting=None` · `word_sorting=None` · `curriculum=None` | Opt in to additional families or staged difficulty. Recheck per-family scores when changing the mix. |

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
| `fn!` | A trusted scoring path, e.g. `examples.rl.math_env:reward`. |

### `CompositeRubricConfig`

| Settings and defaults | How to choose |
|---|---|
| `terms=()` · `group=None` · `normalize!` | Select `normalize="weight_sum"`. Provide at least one response term or one group scorer. Use distinct function paths. |

### `RewardTermConfig` · `GroupTermConfig`

| Settings and defaults | How to choose |
|---|---|
| `fn!` · `weight!` | The first scores each sibling, the second compares the group. Positive finite weights are divided by their sum. |

## 3. Objectives

With one question and two replies, GRPO has a signal when eligible scores differ. For more diverse questions raise `num_prompts_per_step`. To compare more answers to each question raise `group_size`. Recompute `train.global_batch_size` after either change. Every objective needs both dimensions. Minimum group size is two except PPO, which allows one.

### `GRPOConfig` · `PPOConfig`

| Settings and defaults | How to choose |
|---|---|
| `group_size!` · `num_prompts_per_step!` · `clip_epsilon!` · `kl_coef!` | Use a positive symmetric ratio clip, e.g. 0.2. Explicitly set KL to zero. |
| `normalize_advantage!` · `advantage_epsilon!` · `loss_reduction='sequence_mean'` | Select `token_mean` explicitly for `RLConfig`. Normalization rescales centered rewards with a positive epsilon floor. |
| `num_loss_chunks=1` | Split the vocabulary projection and loss to reduce peak logits memory. The count must divide `train.seq_len`. Measure the cost of extra calls. |
| `tis=None` · `expert_replay=ExpertReplayConfig()` · `off_policy_correction=None` | TIS recomputes old-policy scores. R3 reuses expert choices. `ppo_clip` declares correction for aged samples. |

### `GRPOConfig`

| Settings and defaults | How to choose |
|---|---|
| `name='grpo'` · `length_penalty=None` | Center within the prompt. Optional length shaping changes training advantages only. |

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

The five objectives below run synchronously. They inherit the shared fields listed together. For Kimi explicitly pass `expert_replay=ExpertReplayConfig(enabled=False)` to each. With TorchTitan 0.5.0 the last three objectives use [TitanInfra losses](../../titaninfra/rl/algorithms/policy_gradient.py) with the official token scorer. Their importance weights are detached during backpropagation.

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
| `enabled=False` · `record_artifacts=False` | Omitting `enabled` activates R3 on Kimi and Mini when assembling `RLConfig`. It requires prefix caching. Explicitly disable it for Kimi image input. Only persist raw routes when needed. |
| `num_hidden_layers=27` · `top_k=6` · `num_experts=64` · `loop_start=None` · `loop_end=None` · `loop_passes=None` | The Kimi wire format includes the first dense layer. Keep the three topology values and leave loop bounds unset. Mini resolves its own repeated layers. |

`ExpertReplayConfig.resolve_policy(model)` fills omitted routing settings. `from_model_config()` instead takes the resolved architecture with its layer definitions. `num_route_layers` counts layer visits, including repetitions.

`decode_routed_experts(value, *, rows, spec)` validates a base64 `.npy` payload. Set `rows` to prompt length plus sampled length minus one for a single turn. The returned `RoutedExpertsArtifact` holds immutable `data`, `shape` and `dtype`. `to_numpy()` yields a fresh read-only array. For Kimi check `(rows, 27, 6)` with expert IDs below 64. Invalid responses raise `VLLMResponseError`.

## 4. Sampling

### `RendererConfig`

| Settings and defaults | How to choose |
|---|---|
| `family='kimi_vl'` · `reasoning_effort=None` · `system_instruction=None` · `image_budget=None` | Use `kimi_vl` with the matching tokenizer. Changing the system instruction changes the prompt. Effort is Mini-only. `image_budget` and `image_prompt_limit()` are reserved for controlled renderer probes. RL training rejects image budgeting. |

### `RolloutConfig`

| Settings and defaults | How to choose |
|---|---|
| `max_prompt_tokens!` · `max_response_tokens!` · `logprobs_mode!` · `seed!` | Set positive caps and `processed_logprobs`. For the Kimi Instruct example, 1,024 + 7,168 = 8,192. Fix the sampling seed separately from the dataset seed. |
| `temperature=0.5` · `top_p=1.0` · `top_k=0` · `effort=None` | Temperature spans 0.01–2. Keep full support (`top_p=1`, `top_k=0`). Omit effort on Kimi. |
| `repetition_detection=None` · `message_mask=None` | For repetition detection set `min_pattern_size`, `max_pattern_size`, `min_count` and a negative `reward`. Use `history_scope`, `type_overrides` or `supervise_only` for selective supervision. See [masking](rl.md#rollout-supervision). |

To change the answer budget on a validated recipe, update `rollout` once. `model_copy(update=...)` rebuilds the generator mirrors for this change. Rebuild `RLConfig` explicitly for unrelated edits such as a schedule switch, since a generic Pydantic copy can skip validation.

```python
# Continue with the single-turn GRPO config from the Kimi-VL script.
sampling = config.rollout.model_dump()  # Keep the prompt cap and seed fixed.
sampling["max_response_tokens"] = 4096  # Shorten the generation budget.
trial = config.model_copy(update={"rollout": sampling})  # Revalidate the paired settings.
assert trial.generator.max_tokens == trial.rollout.sampling_params()["max_tokens"]
print(trial.generator.control_timeout_seconds)  # Check the management RPC deadline.
```

`RolloutConfig.apply_to_generator()` copies the sampling settings into a new server config. The root recipe checks explicitly supplied mirrors first. A shorter cap can increase truncation and change which groups train. Compare accepted replies and updates per hour as well as generated tokens per second.

### `VLLMConfig`

| Settings and defaults | How to choose |
|---|---|
| `base_url!` · `request_timeout_seconds=30.0` · `weight_request_timeout_seconds=None` | Use a reachable HTTP root and free ports. A finite HTTP deadline must cover the environment deadline. `None` disables the generation deadline. Give weight checks a separate timeout for full-model reads. |
| `max_model_len=None` · `max_tokens=256` · `temperature=0.5` · `top_p=1.0` · `top_k=0` · `seed=None` · `repetition_detection=None` | An omitted context resolves to 2,048. Set 8,192 explicitly here. Other sampling settings inherit from `rollout` when omitted. Conflicting explicit settings fail. |
| `policy_version=0` · `expected_weight_version=None` · `stop_token_ids=()` | Start at version 0 with explicit server label `"default"`. Match stop IDs to the tokenizer, e.g. `(163586,)` for the linked Instruct recipe. |
| `gpu_memory_utilization=0.85` · `max_num_seqs=None` · `max_num_batched_tokens=None` | Reserve capacity for the KV cache. At minimum allow one scheduled token per effective sequence. Increase concurrency only while monitoring KV pressure and throughput. |
| `enforce_eager=True` · `async_scheduling=False` · `enable_prefix_caching=False` · `cache_salt=None` | Benchmark eager execution against graph capture and vLLM scheduling independently. R3 enables prefix caching unless explicitly disabled, which conflicts. Salt partitions prefix reuse. |
| `enable_sleep_mode=False` · `sleep_level=1` · `sleep_preserve_parameter_names=[]` · `sleep_mode_offload_cudagraph=False` | Co-located Kimi uses level 1 sleep. Preserve frozen vision parameters as in the script. Measure wake-up and graph offload costs separately. |
| `image_inputs=False` · `structured_outputs=None` | Image training requires Kimi message GRPO with CP=1, no compaction or R3. Training rejects constrained decoding. |
| `inkling2_dspark=None` · `inkling2_dspark_verify_cap=None` · `inkling2_joint_verification=False` · `inkling2_warm_target_pair_sha256=None` | Mini-only draft controls. `factory` uses a fixed draft. `online` requires MTP and full verification. Joint verification and warm target pairing are online options. |
| `inkling2_single_decode_split=False` · `inkling2_r3_cache_isolation=False` | Mini-only decode and cache controls. Single-turn Mini can enable R3 cache isolation during recipe resolution. |

For timeouts inspect `control_timeout_seconds` and `abort_timeout_seconds`. Control uses the first configured timeout in request, weight, then 30-second fallback order. With no generation deadline, abort waits at most 30 seconds. The `factory_sleep_retention` flag recognizes only Mini factory DSpark at sleep level 2 preserving `["visual.*", "draft.*"]`.

### `StructuredOutputConfig`

| Settings and defaults | How to choose |
|---|---|
| `json_schema=None` · `regex=None` · `choice=None` · `grammar=None` | For a standalone client, supply exactly one constraint. Use `to_sampling_param()` to inspect the request. |
| `disable_any_whitespace=False` · `disable_additional_properties=False` | Tighten JSON formatting and allowed properties. A grammar changes sampling support, so leave `generator.structured_outputs=None` for RL training. |

## 5. Placement

Suppose two prompts run concurrently with four siblings each. Reserve eight request slots. With two generator replicas the derived per-replica limit is four. If decode throughput stalls, compare active requests and KV cache use before adding workers. Waiting on the last answer of each group can dominate even when average decode is fast.

### `MonarchConfig`

| Settings and defaults | How to choose |
|---|---|
| `trainer_gpus!` · `generator_gpus!` · `device_ids=None` | List distinct numeric strings in trainer-first order. Automatic selection uses available devices. `allocated_gpu_count` is the sum for disjoint jobs and the maximum for sharing. |
| `rollout_workers!` · `max_concurrent_rollouts!` · `max_concurrent_rollout_groups=1` · `global_rollout_pool=False` | For independent concurrent groups reserve siblings × groups slots. The global pool requires one worker and per-replica `max_num_seqs` at least the request limit divided by replicas, rounded up. |
| `colocate_generators=False` · `colocated_gpu_memory_utilization=0.40` · `release_trainer_cache_before_generator_start=False` | Sharing uses a separate vLLM memory fraction. Ensure generator count covers all trainer devices. Optionally free unused allocator blocks before loading vLLM. |
| `trainer_cache_release_free_fraction=None` · `trainer_tail_cache_release_free_fraction=None` · `trainer_post_step_cache_release_free_fraction=None` | Optional free-memory thresholds in (0,1) apply after version zero before an update, before the last of several microbatches (sync GRPO, PP=1), or after the update (disjoint only). Cache release can synchronize a rank. |
| `startup_timeout_seconds=600.0` · `shutdown_timeout_seconds=120.0` · `checkpoint_hash_workers=4` | Budget time for model load and teardown. Change hash concurrency only with a bound task pair or independent MTP. |

### `VLLMWeightConfig`

| Settings and defaults | How to choose |
|---|---|
| `backend='nccl'` · `transfer_dtype='bfloat16'` · `nccl_base_port=29500` · `sparse_cpu_offload=True` | Dense NCCL sends BF16 tensors. Reserve one consecutive port per replica. `sparse_nccl` needs PP=CP=1. Its sparse snapshots can occupy pinned host memory. |
| `verification_mode='full'` · `full_verify_interval=20` | `full` reads every update. `sampled` rotates samples between complete checks at startup, recovery, interval boundaries and the final update. Publication still runs every update. |
| `full_checksum_mode='stock'` · `full_checksum_buffer_mib=None` · `match_inkling2_hf_export_dtypes=False` | `profile` times blocking reads. `pinned` overlaps copies and hashing with two buffers per worker, 16 MiB each by default, 1–64 MiB configurable. Both require full verification. Mixed export dtypes are Mini dense-only. |

## 6. Scheduling

Start synchronously. First overlap checkpoint I/O if it dominates. Only overlap training and sampling when you can account for stale data. `ScheduleMode` identifies `STATIC_DISJOINT`, `COLOCATED_SLEEP` and `PIPELINED`. Select a schedule by constructing its configuration. Inspect `config.physical_schedule` to check whether generators sleep for updates.

### `SyncConfig`

| Settings and defaults | How to choose |
|---|---|
| `mode=ScheduleMode.STATIC_DISJOINT` | The default separates devices. For shared Kimi devices set `mode="colocated_sleep"`, `colocate_generators=True`, `enable_sleep_mode=True` and `sleep_level=1`. |
| `max_consecutive_empty_steps=8` · `zero_variance_warning_threshold=4` | Treat a variance warning as a reason to inspect scoring and truncation. Bound repeated draws that produce no update. |

### `PipelinedConfig`

| Settings and defaults | How to choose |
|---|---|
| `mode=ScheduleMode.PIPELINED` · `max_policy_age=0` · `overlap='dcp_save'` | Age 0 pairs with `dcp_save`. Age 1 pairs with `train` and requires `off_policy_correction="ppo_clip"`, disjoint GPUs and no fixed evaluation. |
| `max_consecutive_empty_steps=8` · `zero_variance_warning_threshold=4` | Use the same empty-draw and warning limits as synchronous runs for comparisons. |

### `AsyncConfig`

| Settings and defaults | How to choose |
|---|---|
| `window_size=2` · `max_policy_age=1` · `stale_policy='wait'` · `max_consecutive_empty_steps=8` | Use disjoint GPUs and PP=1. `wait` limits `effective_window` to the smaller of the requested window and age + 1. `drop` discards stale work. `correct` needs explicit correction or TIS. Count wasted generations. |

## 7. Checks

### `StabilityConfig`

| Settings and defaults | How to choose |
|---|---|
| `mode='strict_native'` · `max_abs_logprob_diff!` · `max_k3_kl!` | Provide finite nonnegative limits for maximum absolute log-probability difference and K3 KL. `RLTrainer` accepts only `strict_native`. The separate [drift checker](../../titaninfra/rl/diagnostics/stability.py) consumes measured values. Setting thresholds alone supplies no measurements. |

### `RolloutTestConfig`

| Settings and defaults | How to choose |
|---|---|
| `sample_count=16` · `max_accuracy=0.99` · `max_truncation_rate=None` | Opt in to a frozen preflight. Reject accuracy or truncation at or above its threshold. Use a multiple of the prompt batch, exactly one batch for `fixed_batch`. |

### `PromptFilterConfig`

| Settings and defaults | How to choose |
|---|---|
| `enabled=False` · `sample_count=None` · `resources=PromptFilterResourcesConfig()` · `seed=1729` | Use instead of preflight for synchronous single-turn streaming GRPO with a binary function rubric and seeded generation. Screen at least `steps × num_prompts_per_step` candidates and allow extra for rejections. |
| `prompts_per_batch=None` · `samples_per_prompt=None` · `streaming=False` · `streaming_window_batches=1` | Automatic width aims for four waves of requests. Sampling defaults to group size and must be a multiple of it. A window above one requires streaming. |
| `min_pass_rate=0.0` · `max_pass_rate=1.0` · `min_valid_responses=2` · `max_truncation_rate=1.0` | Exclude length stops before computing pass rate. The rate must be strictly inside the bounds. Reject if truncation exceeds its cap or valid responses are insufficient. |

### `PromptFilterResourcesConfig`

| Settings and defaults | How to choose |
|---|---|
| `gpu_memory_utilization=0.85` · `max_num_seqs=16` · `max_num_batched_tokens=4096` · `max_concurrent_rollouts=None` · `max_concurrent_rollout_groups=None` | Screening uses the authorized GPU union. Token capacity must cover sequence capacity. Default request cap is GPUs × sequences, default group cap is screening width. Training has its own limits. |

Use `resolve_max_concurrent_rollouts()` to calculate credits from the authorized GPU count. `resolve_prompts_per_batch()` uses those credits and the training group size. `resolve_max_concurrent_rollout_groups()` checks group concurrency against this screening width.

### `EvaluationConfig`

| Settings and defaults | How to choose |
|---|---|
| `dataset!` · `dataset_kwargs={}` · `seed=None` · `sample_count=16` | Freeze a separate question set. For paired seeds set the generator seed too. Outside a global pool use complete prompt batches. |
| `interval=8` · `before_training=True` · `bootstrap_samples=10000` | Evaluate the initial policy if requested, committed version boundaries and the final version. More bootstrap resamples reduce simulation noise at extra CPU cost. |

### `DiagnosticsConfig`

| Settings and defaults | How to choose |
|---|---|
| `block_metrics=False` · `resources=ResourceMonitorConfig()` · `metric_queue=None` | Enable block token counts on the RL recipe. Resource sampling defaults off. A queue moves scalar exports off the controller thread while the local journal stays synchronous. Configure `max_items=64`, `max_bytes=1048576`, `timeout_seconds=10.0` per sink when enabled. |
| `record_rollouts=False` · `rollout_parquet=False` · `rollout_parquet_prompt_mode='full'` · `rollout_parquet_queue_size=8` | Raw JSONL and Parquet are independent. `delta` stores prompt differences. Bound pending batches and verify delivery after shutdown. Treat prompts and completions as sensitive data. |
| `parity=RolloutParityConfig()` · `logprob_ulp=False` · `weight_ulp_sample_size=1024` · `record_gae_evidence=False` | Distinguish a blocking token parity check, log-probability diagnostics and sampled served weights. GAE evidence writes per-rank value targets only on the critic path. |
| `packed_extent_shadow=False` | Observe potential padding savings on GRPO without TIS, TP=CP=PP=1. Shadow observation alone does not shorten training rows. |
| `inkling2_forward_probe=False` · `inkling2_router_probe=False` · `inkling2_mix_probe=False` | Deterministic Mini MTP with R3 only. Enable forward, then router, then mix. Device copies and synchronization distort timing. |
| `inkling2_mtp_loss_probe=False` · `inkling2_muon_runtime_probe=False` · `inkling2_muon_expert_probe=False` | Mini acceptance probes. MTP recomputes CE. The runtime probe requires DP8/EP8 and nondeterministic Muon NS compilation settings. The expert probe requires the forward probe. |
| `enable_sv_entropy_monitor=False` · `sv_entropy_interval=100` · `sv_entropy_max_layers=4` · `enable_moe_health_monitor=False` · `moe_health_ep_reduce_interval=0` | Ordinary-training controls shared by this class. Changing these defaults in RL raises a validation error. |
| `enable_profiling=False` · `profile_freq=100` · `profile_active=2` · `profile_warmup=3` · `profile_skip_first=5` · `profile_export_dir='profile_traces'` · `profile_memory=False` · `profile_with_stack=False` · `profile_with_flops=True` | Also reserved for ordinary training. Leave every listed profiling field at its default in RL. |

`needs_rollout_groups` is true when either raw export is enabled. Under `diagnostics.resources`, `enabled=False` leaves sampling off. If enabled, start with `interval_seconds=5.0`, `queue_capacity=32`, `training_memory=False` and `vllm_scrape=False`. Bound optional scrapes with `scrape_timeout_seconds=0.5` and `scrape_max_bytes=262144`.

### `RolloutParityConfig`

| Settings and defaults | How to choose |
|---|---|
| `mode='off'` · `max_ulp=1073741824.0` · `max_mean_abs_diff=0.05` | `native` checks maximum ULP distance and mean absolute gap before the optimizer step. `bitwise` rejects any mismatch. Compare at equal policy versions first. |
| `abs_tolerance=0.1` · `max_exceed_fraction=0.1` | In native mode, also cap the fraction of tokens whose absolute difference exceeds the tolerance. Check observed token counts against the packed denominator. |

For Kimi leave `mtp=None`. The following fields describe the optional detached Mini learner. It requires BF16, standard EP, one local row, TP=CP=PP=1, synchronous single-turn token-mean GRPO and synchronous checkpointing. Disable compilation, embedded MTP, TIS, message weighting and trimming.

### `Inkling2MTPConfig`

| Settings and defaults | How to choose |
|---|---|
| `raw_model_path!` · `warm_start_path=None` · `warm_start_manifest_sha256=None` | Supply the raw snapshot. Set both warm-start inputs together and verify the digest. |
| `mtp_scale=0.3` · `lr=1e-05` · `beta1=0.9` · `beta2=0.999` · `eps=1e-08` · `weight_decay=0.0` · `max_grad_norm=1.0` | The scale weights the draft objective. These optimizer and clipping controls affect the draft only. |
| `anchors_per_microbatch=4` · `anchors_per_document=None` · `anchor_chunk_size=1` | Bound selected positions and memory per chunk. Each document cap and chunk size must fit the microbatch cap. Check the document budget against `max_num_documents`. |

## 8. Recovery

Call `RLTrainer(config, hf_ckpt_path=hf).run()` once from the controller. The optional keyword-only `runtime_factory` injects a runtime taking `(config, hf_ckpt_path)` for controlled tests. A successful `RLResult` reports `stage="rl"`, `model_name`, `run_dir`, `manifest_path` and `ckpt_dir` (`None` with `train.logging.save_weights=False`). `steps` counts updates in this invocation. `final_policy_version` is the cumulative committed version.

For example, resume version 10 with `train.steps=12`. Two commits complete the run even if three draws were needed. Expect `steps=2` and `final_policy_version=12`. To continue training, set `train.resume_from` to a complete `step-N` directory, keep `train.async_checkpoint="disabled"` and use a fresh output root. Confirm the restored question cursor, schedule state and task binding before interpreting post-resume scores.

| Symptom | First check |
|---|---|
| No optimizer step | Inspect `admission/accepted`, truncation and reward variance. Confirm the stream still has complete groups. |
| Generation timeout | Compare the environment deadline with HTTP timeout and long-tail reply lengths. A checksum timeout has its own budget. |
| Weight publication fails | Compare `trained_version`, `published_version` and `final_policy_version` in `manifest.json`. Only `last_durable_checkpoint` identifies confirmed recovery progress. |
| Missing samples or diagnostics | Compare draw serials with policy steps. Verify Parquet delivery receipts and queue errors before treating missing evidence as zero. |

See the [RL walkthrough](rl.md) for transactional details and the [configuration guide](config.md) for logging, optimizer and checkpoint schedules.
