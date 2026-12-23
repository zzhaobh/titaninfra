# TitanInfra

[简体中文](README.zh-CN.md) · **English** · [BSD 3-Clause](LICENSE) · Install: Python 3.12 / PyTorch 2.16.0

<div align="center">
  <img src="docs/assets/titaninfra-logo.svg" alt="TitanInfra — Full-Stack LM Development" width="440"/>
</div>

**A full-stack LM development framework built around elastic data streams.**

TitanInfra uses TorchTitan to train language models on text, conversations and
rollouts. The examples below show where to set the data mix, which tokens
contribute to loss, how many GPUs train or generate, and what gets saved.

[Pretrain](#pretrain) · [SFT](#sft) · [CPT](#cpt) · [GRPO](#grpo) · [PPO](#ppo) · [Recipes](#complete-recipes) · [Models](#model-families) · [Repository](#repository-map) · [Installation](#installation) · [Data conversion](#recordv1-and-message-conversion) · [API](#public-api)

## Project goal

TitanInfra brings from-scratch pretraining, supervised fine-tuning, continued pretraining and reinforcement learning into the same distributed runtime.

| Goal area | What we provide |
|---|---|
| **Distributed data scheduling** | DP-aware sharding, token-aware epoch/step sizing, `proportion`/`repeat`/`choose` mixing, packing, and deterministic resume. |
| **Data policies** | Local Grain streams, input-token budgets, packing, history policies, optimizer and LR scheduling, and precision control. |
| **Post-training Message system** | Native family encoders, rich message blocks, loss masks, thinking/effort, tools, history, and mixed Pretrain+SFT streams. |
| **MoE and parameter visibility** | Expert utilization, imbalance/dead-expert detection, expert-bias lifecycle, and MoE health metrics. |
| **Model parameter and compute statistics** | Parameter/FLOP estimation, singular-value entropy to observe changes in parameter distributions, MFU/profiling, and operator attribution. |

## One model, one runtime: the full Pretrain → SFT → RL lifecycle

Keep the model family and tokenizer compatible when passing weights between stages. Each stage can use its own parallel layout, optimizer and input schedule.

```text
              one ModelConfig · one distributed runtime · one DCP checkpoint format
┌──────────────┐   DCP    ┌──────────────┐   DCP→HF   ┌──────────────┐
│ 1. PRETRAIN  │─────────▶│ 2. SFT       │───────────▶│ 3. RL        │
│ text streams │          │ rich messages│            │ GRPO / PPO   │
│ Grain packing│          │ loss masks   │            │ vLLM rollout │
└──────────────┘          └──────────────┘            └──────────────┘
      └──── unified run logging · metrics export · monitoring · resume ────┘
```

For a new stage, use matching model weights and a fresh output directory. To continue an interrupted run, restore its own committed checkpoint. The Qwen3 examples and the Kimi RL examples use different checkpoints.

## One API for Pretrain, SFT, and CPT, extended to RL

**Pretrain, SFT and CPT** use `Trainer`. Each example follows the same sequence.
From the repository root, **prepare data, define streams, run the same API**.
The three examples start from local Qwen3-8B weights and a fast tokenizer with
EOS. For conversations, the tokenizer also needs a chat template. **RL** uses
`RLTrainer` to coordinate training with vLLM and a reward function.

| Stage | What one batch contains | What determines the run length |
|---|---|---|
| [Pretrain](#pretrain) | General text and code, mixed 70/30 by packed row | 100,000 updates |
| [SFT](#sft) | Whole conversations with assistant labels | Three passes over the data |
| [CPT](#cpt) | Text and conversations, mixed 70/30 by packed row | 1,000 updates |
| [GRPO](#grpo) | One math prompt with two completions | Two updates on three GPUs |
| [PPO](#ppo) | Two calculator prompts with eight completions each | Two updates on four GPUs |

Save each training example in its own Python file. Set the paths and device IDs for that job.
Importing a training file builds its configuration on CPU. Running it enters
`__main__` and starts training. The `torchrun` commands use the repository scripts.
For a saved copy, run `torchrun --standalone --nproc-per-node=4 my_train.py`
with the paths set inside the file. The trainer appends `_{task_name}` to
`dump_folder`. Use a short output prefix to avoid repeating the task name.
For RL, prepare the [runtime environment](docs/en/rl.md#runtime-environment)
and launch one controller with `python`.

### Pretrain

[Qwen3 text pretraining](examples/pretrain.py) draws packed rows from two
sources. `HARD_TRUNCATE` can cut a long document across rows. The tokenizer
adds EOS once per document and BOS only when defined. The Flex block-causal
mask keeps different documents in one row from attending to each other.

```python
from titaninfra import ModelConfig, PackStrategy, StreamConfig, TrainConfig, Trainer
from titaninfra.monitoring.config import CheckpointSchedule, LoggingConfig, MetricsConfig

hf = "/models/Qwen3-8B"
model = ModelConfig(
    name="qwen3/8B",
    dp_shard=-1, dp_replicate=1, tp=1, pp=1, cp=1, ep=1,
    dtype="bf16", param_dtype="fp32",
    attn_backend="flex", attn_mask_type="block_causal",
    ac_mode="selective", compile=False,
)
streams = [
    StreamConfig(
        local="/data/general.jsonl", stream_id="general-text", data_type="text",
        proportion=0.7, pack_strategy=PackStrategy.HARD_TRUNCATE, add_bos_eos=True,
    ),
    StreamConfig(
        local="/data/code.parquet", stream_id="code-text", data_type="text",
        proportion=0.3, pack_strategy=PackStrategy.HARD_TRUNCATE, add_bos_eos=True,
    ),
]
logging = LoggingConfig(
    metrics=MetricsConfig(interval=10),
    checkpoint=CheckpointSchedule(interval=1_000, keep_latest_k=3, save_last=True),
)
train = TrainConfig(
    tokenizer_path=hf, data_backend="grain",
    grain_budget_policy="exact", grain_end_policy="strict",
    local_batch_size=1, global_batch_size=-1, seq_len=16_384,
    steps=100_000,
    optimizer_name="AdamW", optimizer_state_dtype="fp32",
    lr=3e-4, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1,
    warmup_steps=2_000, lr_decay_type="cosine", min_lr_ratio=0.1,
    max_grad_norm=1.0, seed=42,
    dump_folder="/outputs/pretrain-qwen3-8b", task_name="pretrain-qwen3-8b",
    logging=logging,
)

if __name__ == "__main__":
    result = Trainer(model=model, train=train, streams=streams, hf_ckpt_path=hf)
    print(result)
```

`dp_shard=-1` derives the shard count from the allocation. With one row per
rank and `global_batch_size=-1`, the initial data-parallel group sets the batch size. Full resume keeps the saved input budget. To train from a RecordV1 bundle, set `local` to its directory and omit
`stream_id` and `split` so the manifest supplies both. See the [training guide](docs/en/training.md).

```bash
torchrun --standalone --nproc-per-node=4 examples/pretrain.py \
  --data-a /data/general.jsonl --data-b /data/code.parquet \
  --model-dir /models/Qwen3-8B --output /outputs/pretrain-qwen3-8b
```

### SFT

[Supervised fine-tuning](examples/sft.py) keeps each conversation together.
`repeat=3.0` sets the quota, so omit `steps` from `TrainConfig`. The message
encoder creates the assistant labels. With `exact` and `strict`, the packed
data must meet each update budget and the final batch must fit. Check the
[budget options](docs/en/data.md#choose-a-budget-for-your-data) for short conversations.

```python
from titaninfra import ModelConfig, PackStrategy, StreamConfig, TrainConfig, Trainer
from titaninfra.monitoring.config import CheckpointSchedule, LoggingConfig, MetricsConfig

hf = "/models/Qwen3-8B"
model = ModelConfig(
    name="qwen3/8B",
    dp_shard=-1, dp_replicate=1, tp=1, pp=1, cp=1, ep=1,
    dtype="bf16", param_dtype="fp32",
    attn_backend="flex", attn_mask_type="block_causal",
    ac_mode="selective", compile=False,
)
streams = [
    StreamConfig(
        local="/data/sft.jsonl", stream_id="instruction-messages",
        data_type="messages", repeat=3.0, pack_strategy=PackStrategy.FULL_SAMPLE,
    ),
]
logging = LoggingConfig(
    metrics=MetricsConfig(interval=10),
    checkpoint=CheckpointSchedule(interval=500, keep_latest_k=3, save_last=True),
)
train = TrainConfig(
    tokenizer_path=hf, data_backend="grain",
    grain_budget_policy="exact", grain_end_policy="strict",
    local_batch_size=1, global_batch_size=-1, seq_len=8_192,
    optimizer_name="AdamW", optimizer_state_dtype="fp32",
    lr=1e-5, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1,
    warmup_steps=200, lr_decay_type="cosine", min_lr_ratio=0.1,
    max_grad_norm=1.0, seed=42,
    dump_folder="/outputs/sft-qwen3-8b", task_name="sft-qwen3-8b",
    logging=logging,
)

if __name__ == "__main__":
    result = Trainer(model=model, train=train, streams=streams, hf_ckpt_path=hf)
    print(result)
```

```bash
torchrun --standalone --nproc-per-node=4 examples/sft.py \
  --data /data/sft.jsonl --model-dir /models/Qwen3-8B --output /outputs/sft-qwen3-8b
```

### CPT

[Continued pretraining](examples/api_tour.py) mixes text with supervised
conversations. Text can split at row boundaries. Conversations stay intact.
The 70/30 split controls row selection, so the share of supervised tokens can
differ. Each update needs `8 × 4,096 = 32,768` real input tokens after shifting.
Check row boundaries on the full split before launching.

```python
from titaninfra import ModelConfig, PackStrategy, StreamConfig, TrainConfig, Trainer
from titaninfra.monitoring.config import CheckpointSchedule, LoggingConfig, MetricsConfig

hf = "/models/Qwen3-8B"
model = ModelConfig(
    name="qwen3/8B",
    dp_shard=-1, dp_replicate=1, tp=1, pp=1, cp=1, ep=1,
    dtype="bf16", param_dtype="fp32",
    attn_backend="flex", attn_mask_type="block_causal",
    ac_mode="none", compile=False,
)
streams = [
    StreamConfig(
        local="/data/raw/pretrain.jsonl", stream_id="text", data_type="text",
        proportion=0.7, pack_strategy=PackStrategy.HARD_TRUNCATE, add_bos_eos=True,
    ),
    StreamConfig(
        local="/data/raw/sft.parquet", stream_id="messages", data_type="messages",
        proportion=0.3, pack_strategy=PackStrategy.FULL_SAMPLE,
    ),
]
logging = LoggingConfig(
    metrics=MetricsConfig(interval=10),
    checkpoint=CheckpointSchedule(interval=500, keep_latest_k=3, save_last=True),
)
train = TrainConfig(
    tokenizer_path=hf, data_backend="grain",
    grain_budget_policy="exact", grain_end_policy="strict",
    local_batch_size=1, global_batch_size=8, seq_len=4_096,
    steps=1_000,
    optimizer_name="AdamW", optimizer_state_dtype="fp32",
    lr=3e-4, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1,
    warmup_steps=100, lr_decay_type="cosine", min_lr_ratio=0.1,
    max_grad_norm=1.0,
    dump_folder="/outputs/cpt-qwen3-8b", task_name="api-tour-cpt",
    logging=logging,
)

if __name__ == "__main__":
    result = Trainer(model=model, train=train, streams=streams, hf_ckpt_path=hf)
    print(result)
```

For a CPU preview, run `python examples/api_tour.py`. The repository script requires `--train` to start CPT.

```bash
torchrun --standalone --nproc-per-node=4 examples/api_tour.py --train \
  --text /data/raw/pretrain.jsonl --messages /data/raw/sft.parquet \
  --model-dir /models/Qwen3-8B --output /outputs/cpt-qwen3-8b
```

### GRPO

The [Kimi math example](examples/rl/kimi_math.py) samples two answers to one
GSM8K training question. The [rollout and reward functions](examples/rl/math_env.py)
generate a reply and score its answer. GRPO compares rewards within the group.
The 1,024-token prompt and 7,168-token reply fit the 8,192-token context.

Run **one controller** from the repository root. The workers must be able to
import `examples.rl.math_env`. Here Monarch assigns devices 1 and 2 to training
and device 3 to vLLM. Change the IDs for your allocation. Expert replay records
the selected MoE routes during generation and reuses them in training.

```python
import titaninfra.rl as rl
from titaninfra import ModelConfig, TrainConfig
from titaninfra.monitoring.config import CheckpointSchedule, LoggingConfig, MetricsConfig

hf = "/models/Kimi-VL-A3B"
model = ModelConfig(
    name="kimi_k2_7/Kimi-VL-A3B",
    dp_shard=-1, dp_replicate=1, ep=2, tp=1, pp=1, cp=1,
    dtype="bf16", param_dtype="fp32",
    attn_backend="flex", attn_mask_type="block_causal",
    ac_mode="selective", compile=False,
)
algorithm = rl.GRPOConfig(
    num_prompts_per_step=1, group_size=2,
    clip_epsilon=0.2, kl_coef=0.0, loss_reduction="token_mean",
    normalize_advantage=True, advantage_epsilon=1e-6,
    expert_replay=rl.ExpertReplayConfig(enabled=True),
)
environment = rl.FunctionEnvConfig(
    dataset="titaninfra.rl.datasets.gsm8k:GSM8KDataset.Config",
    dataset_mode="stream",
    dataset_kwargs={"split": "train", "seed": 0, "max_samples": 4, "max_prompt_chars": 4096},
    rollout_fn="examples.rl.math_env:rollout",
    max_turns=1, timeout_seconds=None,
)
rubric = rl.FunctionRubricConfig(fn="examples.rl.math_env:reward")
rollout = rl.RolloutConfig(
    max_prompt_tokens=1_024, max_response_tokens=7_168,
    temperature=0.5, top_p=1, top_k=0, seed=0,
    logprobs_mode="processed_logprobs",
)

logging = LoggingConfig(
    metrics=MetricsConfig(interval=1),
    checkpoint=CheckpointSchedule(interval=1, keep_latest_k=3),
)
train = TrainConfig(
    data_backend="torchtitan",
    local_batch_size=1, global_batch_size=algorithm.num_prompts_per_step * algorithm.group_size,
    seq_len=8_192, steps=2,
    freeze_params=["vision_tower", "vision_encoder", "projector"],
    optimizer_name="AdamW", optimizer_state_dtype="fp32",
    lr=1e-6, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1,
    warmup_steps=0, lr_decay_type="cosine", min_lr_ratio=0.1, max_grad_norm=1.0,
    dump_folder="/outputs/kimi-grpo", ckpt_subdir="ckpt", logging=logging,
)
resources = rl.MonarchConfig(
    trainer_gpus=2, generator_gpus=1, device_ids=("1", "2", "3"),
    rollout_workers=1, max_concurrent_rollouts=train.global_batch_size,
    startup_timeout_seconds=1800.0,
)
generator = rl.VLLMConfig(
    base_url="http://127.0.0.1:18091",
    max_model_len=train.seq_len, max_tokens=rollout.max_response_tokens,
    temperature=rollout.temperature, top_p=rollout.top_p, top_k=rollout.top_k, seed=rollout.seed,
    stop_token_ids=(163586,), enable_prefix_caching=True,
    policy_version=0, expected_weight_version="default",
    request_timeout_seconds=None, weight_request_timeout_seconds=resources.startup_timeout_seconds,
    sleep_preserve_parameter_names=["vision_tower.*", "multi_modal_projector.*"],
)
config = rl.RLConfig(
    model=model, train=train, algorithm=algorithm,
    environment=environment, rubric=rubric, rollout=rollout,
    resources=resources, generator=generator,
    weights=rl.VLLMWeightConfig(backend="nccl", transfer_dtype="bfloat16", nccl_base_port=29500),
    schedule=rl.SyncConfig(),
    stability=rl.StabilityConfig(
        mode="strict_native", max_abs_logprob_diff=0.1, max_k3_kl=0.01,
    ),
)

if __name__ == "__main__":
    result = rl.RLTrainer(config, hf_ckpt_path=hf).run()
    print(result.steps)
```

Save this example as `train_grpo.py` and run `python train_grpo.py`. The trainer
freezes the vision encoder and projector. During each NCCL update, vLLM keeps
its original copies of those parameters. The two lists use different names
because the training and serving models register different module paths.

### PPO

The [PPO example](examples/rl/kimi_ppo.py) uses a [two-turn calculator task](examples/rl/kimi_tool_math.py).
The first reply calls the calculator and the second answers using its result.
Two prompts with eight completions each give a global batch of 16.
Two GPUs train and two serve. The 256-token reply limit applies **per turn**.
`batch_mean` uses the batch reward baseline and needs no value head.

```python
import titaninfra.rl as rl
from titaninfra import ModelConfig, TrainConfig
from titaninfra.monitoring.config import CheckpointSchedule, LoggingConfig, MetricsConfig

hf = "/models/Kimi-VL-A3B"
model = ModelConfig(
    name="kimi_k2_7/Kimi-VL-A3B",
    dp_shard=-1, dp_replicate=1, ep=2, tp=1, pp=1, cp=1,
    dtype="bf16", param_dtype="fp32",
    attn_backend="flex", attn_mask_type="block_causal",
    ac_mode="selective", compile=False,
)
algorithm = rl.PPOConfig(
    advantage_estimator="batch_mean",
    num_prompts_per_step=2, group_size=8,
    clip_epsilon=0.2, kl_coef=0.0, loss_reduction="token_mean",
    normalize_advantage=True, advantage_epsilon=1e-6,
    expert_replay=rl.ExpertReplayConfig(enabled=True),
)
environment = rl.MessageEnvironmentConfig(
    dataset="examples.rl.kimi_tool_math:tool_math_dataset",
    dataset_mode="fixed_batch",
    factory="examples.rl.kimi_tool_math:make_environment",
    timeout_seconds=60.0, max_context_tokens=1_024,
)
rubric = rl.FunctionRubricConfig(fn="examples.rl.math_env:reward")
rollout = rl.RolloutConfig(
    max_prompt_tokens=512, max_response_tokens=256,
    temperature=0.5, top_p=1, top_k=0, seed=0,
    logprobs_mode="processed_logprobs",
)

logging = LoggingConfig(
    metrics=MetricsConfig(interval=1),
    checkpoint=CheckpointSchedule(interval=1, keep_latest_k=3),
)
train = TrainConfig(
    data_backend="torchtitan",
    local_batch_size=1, global_batch_size=algorithm.num_prompts_per_step * algorithm.group_size,
    seq_len=8_192, steps=2,
    freeze_params=["vision_tower", "vision_encoder", "projector"],
    optimizer_name="AdamW", optimizer_state_dtype="fp32",
    lr=1e-6, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1,
    warmup_steps=0, lr_decay_type="cosine", min_lr_ratio=0.1, max_grad_norm=1.0,
    dump_folder="/outputs/kimi-ppo", ckpt_subdir="ckpt", logging=logging,
)
resources = rl.MonarchConfig(
    trainer_gpus=2, generator_gpus=2, device_ids=("0", "1", "2", "3"),
    rollout_workers=1, max_concurrent_rollouts=train.global_batch_size,
    startup_timeout_seconds=1800.0,
)
generator = rl.VLLMConfig(
    base_url="http://127.0.0.1:18091",
    max_model_len=2_048, max_tokens=rollout.max_response_tokens,
    temperature=rollout.temperature, top_p=rollout.top_p, top_k=rollout.top_k, seed=rollout.seed,
    stop_token_ids=(163586,), enable_prefix_caching=True,
    policy_version=0, expected_weight_version="default",
    request_timeout_seconds=120.0, weight_request_timeout_seconds=resources.startup_timeout_seconds,
    sleep_preserve_parameter_names=["vision_tower.*", "multi_modal_projector.*"],
)
config = rl.RLConfig(
    model=model, train=train, algorithm=algorithm,
    environment=environment, rubric=rubric, rollout=rollout,
    resources=resources, generator=generator,
    weights=rl.VLLMWeightConfig(backend="nccl", transfer_dtype="bfloat16", nccl_base_port=29500),
    schedule=rl.SyncConfig(max_consecutive_empty_steps=32),
    diagnostics=rl.DiagnosticsConfig(record_rollouts=True, weight_ulp_sample_size=1024),
    stability=rl.StabilityConfig(
        mode="strict_native", max_abs_logprob_diff=0.1, max_k3_kl=0.01,
    ),
)

if __name__ == "__main__":
    result = rl.RLTrainer(config, hf_ckpt_path=hf).run()
    print(result.steps)
```

Save as `train_ppo.py` and run `python train_ppo.py`. To use [actor-critic PPO](examples/rl/kimi_ppo_critic.py),
replace only the `algorithm` assignment above with the following one and choose
a fresh output directory. The shared backbone now trains a value head. GAE
computes a separate advantage for each token. This setup requires synchronous
updates and keeps the value head on the trainer.

```python
import titaninfra.rl as rl

algorithm = rl.PPOConfig(
    advantage_estimator="gae",
    critic=rl.CriticConfig(gae_gamma=0.99, gae_lambda=0.95, value_coef=0.5),
    num_prompts_per_step=2, group_size=8,
    clip_epsilon=0.2, kl_coef=0.0, loss_reduction="token_mean",
    normalize_advantage=True, advantage_epsilon=1e-6,
    expert_replay=rl.ExpertReplayConfig(enabled=True),
)
```

## Native RL: GRPO and PPO on the same runtime

The environment sends messages to vLLM. The trainer scores the sampled actions, updates the policy and publishes the new weights. Use a matching renderer and tokenizer on both sides. Version 1.3.0 introduced bounded multi-turn environments, critic-free PPO, overlapping schedules and an optional CPU actor for the environment.

| Capability | What you get |
|---|---|
| **Algorithms** | GRPO and critic-free PPO use sampled rewards. Version 1.4.0 adds actor-critic PPO with token-level GAE and synchronous multi-turn expert replay. |
| **Rollout & weight sync** | vLLM rollout backend with NCCL weight broadcast, born-fresh checksum verification on every replica, and ULP-level train/inference consistency metrics. |
| **Scheduling** | Synchronous static-disjoint placement, pipelined age-0/age-1 overlap, and **co-located sleep mode**: vLLM level-1 sleep plus trainer memory release time-multiplexes training and rollout on the *same* GPUs — a 16B MoE recipe that OOMs a 4-GPU static split completes two committed updates on the same 4 cards. |
| **Environments & rubrics** | Slime-style function environments, bounded multi-turn tool loops, `rl_gym` (math and IFEval/MultiIF-compatible instruction following), composable rubrics with full reward breakdowns. |
| **Reliability** | DCP checkpoints with committed-barrier resume — a fresh process restores model/optimizer/scheduler/RNG/policy version/data cursor, replays weights to every replica, passes a born-fresh probe, and continues training with closed accepted/excluded/pending counts. Fixed held-out evaluation tracks reward without touching training data. |
| **Observability** | Unified run logging across pretrain/SFT/CPT/RL, metrics export to JSONL, TensorBoard, offline W&B and optional local Trackio, opt-in resource health (GPU/allocator/vLLM serving), and checkpoint progress heartbeats. |

A **separate four-GPU Kimi-VL-A3B (16B MoE) run** recorded a mean reward of 0.227 before training and 0.391 after two GRPO updates on a fixed held-out set. A fresh process restored the step-2 checkpoint, replayed weights, verified the replicas and committed one more update (`RESUME_AND_HELDOUT_PASS`). This short check covers recovery. See the [RL guide](docs/en/rl.md) and [examples](examples/rl).

## Elastic data pipeline

Set `StreamConfig.local` to local JSONL, Parquet, Lance or a complete RecordV1 bundle and omit `remote`. Grain reads `text` and `messages` directly. With `add_bos_eos=True`, Qwen3 text streams prepend BOS if defined and append the required EOS once per document. Internal cuts add no markers. Set `False` to omit both.

Use `proportion` with explicit steps, or select finite data with `repeat` or `choose`. Grain’s `grain_budget_policy` requires exact real inputs per update by default (`exact`). For message SFT with fixed steps or finite quotas, see the [cumulative budget examples](docs/en/data.md#choose-a-budget-for-your-data). For fixed-step text pretraining, [`grain_end_policy="cycle"`](docs/en/data.md#cycle-text-streams) fills short rows from the same stream’s next pass. Check actual tokenization and packing on the full split. These data budgets apply to Grain streams. The RL examples draw prompts from their environments.

**Elastic Grain (experimental).** The planner packs raw records from local JSONL, Parquet or Lance by stream, then assigns whole rows to GPUs. Check the [input budget and GPU placement](docs/en/data.md#elastic-grain-input-budgets) and [how to handle the final batch](docs/en/data.md#elastic-grain-final-batches) before choosing a recipe.

See the [data pipeline guide](docs/en/data.md) for schemas, conversion APIs, packing constraints, and scheduling combinations.

## Repository map

We organize the repository around data streams. Use this map to find the right
entry point instead of reading the whole tree first.

| Area | What it does | Main entry points |
|---|---|---|
| **Configuration** | Pydantic model, training, and stream configs with explicit algorithm fields. | `titaninfra/config/`, [Configuration reference](docs/en/config.md) |
| **Data conversion** | Lossless RecordV1 export, format conversion and source verification across JSONL, Parquet and Lance. | `titaninfra/data/grain_records.py`, `titaninfra/data/grain_cli.py`, [Data guide](docs/en/data.md#recordv1) |
| **Runtime data pipeline** | Grain local reads, elastic token budgets, packing and DP/CP scheduling with FULL checkpoint recovery. | `grain_loader.py`, `elastic_plan.py`, `titaninfra/engine/grain.py` |
| **Message system** | Training-native rich blocks, loss masks, history policy, thinking/effort, tools, and HF/IR conversion. | `data/schema.py`, `sft/dispatch.py`, `sft/message_converter.py`, [Message specification](docs/en/message-system.md) |
| **Multimodal data** | Lance/image decoding, patch/token estimation, image decode pooling, and multimodal collation. | `titaninfra/data/multimodal/` |
| **Training engine** | One engine for Pretrain, SFT, and CPT with shared model, optimizer, checkpoint, and data-loader setup. | `titaninfra/trainer.py`, `engine/pretrain.py`, `engine/train_step.py` |
| **RL training** | Native message-centric GRPO and critic-free PPO: typed recipe, function/message environments with bounded multi-turn rollouts, instruction-following and task gyms, Monarch + vLLM rollout, NCCL weight publishing, committed-barrier DCP resume, and on-policy DCP-save / age-one pipeline schedules. | `titaninfra/rl/`, [RL guide](docs/en/rl.md) |
| **Model registry** | Family configs, attention/model implementations, sharding, and HF/DCP adapters. | `titaninfra/models/`, `engine/pretrain.py::_load_model_spec` |
| **Distributed runtime** | FSDP2/HSDP, TP/CP/EP declarations, compilation, and upstream compatibility. | `titaninfra/distributed/` |
| **Custom kernels** | Opt-in GPU kernels with registration, wiring, parity checks, and fallback paths. | `titaninfra/kernels/` |
| **Optimizers** | Muon, mixed Muon+AdamW, parameter groups, and QK-Clip. | `titaninfra/optimizers/` |
| **Monitoring** | MoE health, auxiliary load balancing, and singular-value entropy. | `titaninfra/monitoring/` |
| **Profiling** | torch.profiler integration, trace analysis, and operator efficiency attribution. | `titaninfra/profiling/` |
| **Checkpoint conversion** | DCP ↔ Hugging Face safetensors using model-specific state-dict adapters. | `titaninfra/convert.py` |
| **Tools** | Asset download, HF diagnosis, loss comparison, and training checks. | `titaninfra/tools/` |
| **Utilities** | Resume setup, WandB, metric plugins, and NEFTune. | `titaninfra/utils/` |
| **Examples and scripts** | Complete API tour, Pretrain/SFT recipes, conversion, inspection, and launch helpers. | `examples/`, `scripts/` |
| **Tests and fixtures** | CPU/GPU regressions, native encoder oracles, scheduling, and release checks. | `tests/`, [Development guide](docs/en/development.md) |

### Model families

Use a debug model to inspect a family’s configuration. Check the supported
parallel layouts and kernels for the exact model before training.

| Family | Example `ModelConfig.name` | Architecture and typical use |
|---|---|---|
| **Qwen3** | `qwen3/debugmodel` | Dense and MoE GQA models with native Qwen3 messages and thinking/history support. |
| **Qwen2.5** | `qwen2_5/debugmodel_titaninfra` | Dense GQA with QKV biases, FSDP2, and native messages. |
| **Llama3** | `llama3/debugmodel` | Dense GQA, position-aware document masks, and native messages. |
| **DeepSeek V3** | `deepseek_v3/debugmodel` | MLA + MoE, group-limited routing, shared experts, and Kimi/Moonlight variants. |
| **DeepSeek V4** | `deepseek_v4/debugmodel` | CSA/HCA compressed attention, MoE, MTP/hyper-connections, and custom gather kernels. |
| **GPT-OSS** | `gpt_oss/debugmodel` | Attention-sink and MoE variants, Harmony/native messages, and reasoning effort. |
| **Gemma4** | `gemma4/debugmodel` | Sliding/full hybrid attention, parallel MLP+MoE, GELU experts, and weight tying. |
| **Qwen3.5** | `qwen3_5/debugmodel` | GatedDeltaNet/full-attention hybrid decoder, vision encoder, MRoPE, and multimodal training. |
| **Kimi-VL** | `kimi_k2_7/Kimi-VL-A3B` | MoonViT vision tower + projector + DeepSeek-V3 language tower. |
| **[Inkling 2 Mini](docs/en/training.md#inkling-2-mini)** | `inkling2_loop/Mini` | `inkling2_loop/Mini`: three shared-core passes, 128 experts with top-8 routing, text pretraining and text/image SFT. |
| **TorchTitan fallback** | Upstream registry | Additional families such as Llama4 and Kimi K2.7/Kimi-VL through upstream registries. |

## Custom GPU kernels

We also maintain custom GPU kernels for selected compressed-attention, vision,
and MoE operations. These paths are designed to improve performance on supported
GPUs while preserving the standard implementations for other backends. See
`titaninfra/kernels/` and the model-specific configuration before enabling an
optimized path.

## Complete recipes

The [Inkling 2 Mini recipes](recipes/README.md) show how to launch [text pretraining](recipes/inkling2_mini/pretrain.py), [text and image SFT](recipes/inkling2_mini/sft.py) and [co-located GRPO](recipes/inkling2_mini/grpo.py).
The table shows which data, batch and objective each example selects. For Kimi
jobs, save the matching controller above and launch it once with the HF path.
The linked Kimi files describe each task. The worker loads its dataset and reward function from the import paths in the configuration.

| Example | Input and batch | Training or scoring rule |
|---|---|---|
| [Pretrain](examples/pretrain.py) | General JSONL and code Parquet, 70/30 by row | 16,384 tokens per row, AdamW at `3e-4`. [Tokenizer requirements](docs/en/training.md#2-complete-pretrain-recipe) |
| [SFT](examples/sft.py) | Conversations, three passes | Whole samples, AdamW at `1e-5`. [Check the strict budget](docs/en/training.md#3-complete-sft-recipe) |
| [CPT](examples/api_tour.py) | Text and messages, 70/30 by row | Batch 8, length 4,096, 100 warmup steps |
| [Math GRPO](examples/rl/kimi_math.py) | GSM8K train, 1 × 2 | Compare rewards within each group and average loss over eligible tokens |
| [OpenMath GRPO](examples/rl/kimi_openmath16.py) | Fixed batch of 16 × 16 or a stream of 2 × 16 | Score boxed answers, train for 32 updates with `lr=1e-5`, split loss into 8 chunks |
| [PPO](examples/rl/kimi_ppo.py) / [actor-critic PPO](examples/rl/kimi_ppo_critic.py) | Two calculator tasks × 8 | Batch reward baseline or token-level GAE with a shared value head |
| [GSM8K calculator](examples/rl/kimi_gsm8k_tool.py) | Two annotated calculations × 8, two turns | The rubric checks the value of the annotated intermediate expression. Other tasks use [local arithmetic](examples/rl/kimi_tool_math.py) or [search](examples/rl/kimi_search_qa.py) |
| [Instruction following](examples/rl/kimi_if.py) | Four built-in prompts × 8 by default | PPO combines per-turn instruction checks. IFEval uses one turn and Multi-IF allows up to three |
| [Task gym](examples/rl/kimi_rl_gym.py) | Two deterministic calculator/search tasks × 8 | GRPO uses the task’s exact verifier |

**OpenMath evaluation.** With `dataset_mode="fixed_batch"`, the training set
uses the same 16 questions at every update. Set `num_prompts_per_step=16`,
`group_size=16` and `global_batch_size=256`. For a separate evaluation set, use the same
seed and scan window and start evaluation after the 16 training records.
The [RL guide](docs/en/rl.md) covers static and co-located GPU placement.
The following blocks show the task-specific fields of `RLConfig`.

```python
import titaninfra.rl as rl

environment = rl.FunctionEnvConfig(
    dataset="titaninfra.rl.datasets.openmath:OpenMathDataset.Config",
    dataset_mode="fixed_batch",
    dataset_kwargs={"seed": 0, "max_samples": 16, "scan_rows": 1024, "max_prompt_chars": 4096},
    rollout_fn="examples.rl.math_env:rollout",
    max_turns=1, timeout_seconds=None,
)
rubric = rl.FunctionRubricConfig(fn="titaninfra.rl.rubrics.math:boxed_math_reward")
evaluation = rl.EvaluationConfig(
    dataset=environment.dataset,
    dataset_kwargs={"seed": 0, "offset": 16, "max_samples": 16, "scan_rows": 1024, "max_prompt_chars": 4096},
    sample_count=16, interval=8, before_training=True,
)
```

**GSM8K with a calculator.** The worker opens a fresh calculator session for each response. The task ends when the model returns the value of the annotated expression. Pass `task_pair` to `RLConfig` to bind those choices together.

```python
import titaninfra.rl as rl
from titaninfra.rl.task_pair import ToolTaskPair

environment = rl.MessageEnvironmentConfig(
    dataset="examples.rl.kimi_gsm8k_tool:gsm8k_tool_dataset",
    dataset_mode="fixed_batch",
    factory="examples.rl.kimi_tool_math:make_environment",
    timeout_seconds=60.0, max_context_tokens=1_024,
)
rubric = rl.FunctionRubricConfig(fn="examples.rl.math_env:reward")
task_pair = ToolTaskPair(
    dataset=environment.dataset, factory=environment.factory,
    rubric=rubric.fn, tool="calculator", dataset_seed=0,
)
```

**Instruction following.** Set `num_prompts_per_step=4` to match `gym.size`. With eight completions per prompt, `global_batch_size=32`. The source sets the turn limit.

```python
import titaninfra.rl as rl

environment = rl.IFEnvironmentConfig(
    gym=rl.IFGymConfig(source="builtin_single", split="train", size=4, seed=0),
    timeout_seconds=90.0, max_context_tokens=1_536,
)
rubric = rl.CompositeRubricConfig(
    terms=(),
    group=rl.GroupTermConfig(fn="titaninfra.rl.gym:if_turn_rewards", weight=1.0),
    normalize="weight_sum",
)
```

**Deterministic tasks.** The default pair of arithmetic and search tasks uses a seed of zero. The verifier can reproduce the expected answer from the task.

```python
import titaninfra.rl as rl

environment = rl.RLGymEnvironmentConfig(
    gym=rl.RLGymConfig(size=2, seed=0),
    timeout_seconds=60.0, max_context_tokens=1_024,
)
rubric = rl.FunctionRubricConfig(fn="titaninfra.rl.gym:rl_gym_reward")
```

## Installation

### Elastic Grain

For `data_backend="grain"`, see [RecordV1](docs/en/data.md#recordv1), [local image references](docs/en/data.md#recordv1-image-references) and [static RL tasks](docs/en/rl.md#recordv1-rl).

**Kimi-VL-A3B-Thinking-2506 CPU data check.** From the repository root in a Grain test environment, point this command at a trusted local directory containing `tiktoken.model`, `tokenizer_config.json` and `tokenization_moonshot.py` (loaded as Python code). It checks JSONL, Parquet and Lance conversion, text-only messages and lower-level GrainLoader resume for text and interleaved PNG pretraining (`image_refs` bundles). Grain accepts one user turn with inline Base64 PNG images and a text assistant reply. The standalone Kimi encoder remains text-only. Official pixel preprocessing parity and Kimi model training require separate validation.

[Thinking-2506](https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking-2506/tree/aa1730989e7558695b44ee493623e03bd325a994) For single-turn Grain data checks use `family="kimi_vl_thinking_2506"` and `full_sample`. Manual masking and an empty `message_mask` are the defaults. Use `message_mask={"type_overrides": {"thinking": 0.25}}` for optional thinking before text. Legacy `thinking_scale` is an alternative. Explicit `auto` or combining the two settings is rejected.

```bash
KIMI_VL_TOKENIZER_DIR=/path/to/Kimi-VL-A3B-Thinking-2506 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_grain_kimi_pipeline.py
```

`data_backend="grain"` is the default for text and conversation training. The standard Grain path uses dense Qwen3 or Qwen2.5 with Flex and world DP. See [Grain training layouts and validation scope](docs/en/training.md#grain-cp-sft) for two-rank Qwen3-30B-A3B text pretraining and four experimental CP SFT configurations. Start in the repository root with a separate environment (Python ≥3.11, recommended 3.12, PyTorch 2.16.0). Upstream pins Grain 0.2.18. The script checks the commit and dependency hashes, changes only that pin to 0.2.19 and marks the version `0.2.2+titaninfra.grain019` in a temporary archive. Keep old engine paths off `PYTHONPATH`. Installation needs network access for Git dependencies.

On Debian/Ubuntu, install the matching `python3.12-venv` package before creating the virtual environment so `ensurepip` is available.

```bash
python3.12 -m venv .venv-grain
source .venv-grain/bin/activate
python -m pip install --upgrade pip
# Linux CUDA 13.2 only: if your mirror lacks this version, uncomment the next line to install from the official PyTorch index first.
# python -m pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.16.0
work=$(mktemp -d)
git init "$work/engine"
git -C "$work/engine" fetch --depth 1 https://github.com/pytorch/torchtitan.git 3f967b109edc0c3653fd5a7c82152636a0cb6cdd
git -C "$work/engine" checkout --detach FETCH_HEAD
bash scripts/build_grain_engine.sh "$work/engine" "$work/wheels"
python -m pip install "$work"/wheels/torchtitan-*.whl -e '.[train]'
python -m pip check
bash scripts/verify_install.sh --quick
(cd "$work" && python -c "from importlib.metadata import version; from titaninfra.engine.pretrain import check_grain_runtime; check_grain_runtime(); import grain, lance, pyarrow, torchtitan.trainer, titaninfra.engine.grain, titaninfra.data.grain_loader; assert grain.__version__ == '0.2.19' and version('torchtitan') == '0.2.2+titaninfra.grain019'; print(grain.__file__, torchtitan.__file__, titaninfra.engine.grain.__file__, titaninfra.data.grain_loader.__file__)")
python tests/fixtures/tokenizers/download_all.py qwen3
```

With the adapted engine installed, `--quick` checks core and `train` requirements from the installed distribution metadata. `pip check` alone can miss optional dependency conflicts.

Continue with [four-GPU SFT and text pretraining](docs/en/data.md#elastic-grain-input-budgets) and [recovery](docs/en/training.md#grain-dcp).

### Data bundles and environment

Prepare training inputs from JSONL, Parquet or Lance records with `python -m titaninfra.data.grain_cli convert SOURCE BUNDLE --dst-format parquet --stream-id NAME`. For the Ascend NPU platform, follow the [experimental deployment guide](docs/en/ascend.md).
It covers the required compatibility patches and a two-step training check on two NPUs with synthetic data.

Earlier GPU training and resume tests used PyTorch 2.15.0+cu132 and Transformers 5.20.2. Current installs pin PyTorch 2.16.0 and Transformers 5.25.1. Training and resume on these versions require separate validation. For reproducible runs, record the exact TitanInfra and TorchTitan commits. Use the README, recipes and API reference from the same checkout.

Root Dockerfile target: CUDA 13.2.2 / PyTorch 2.16.0+cu132 / Transformers 5.25.1 / vLLM 0.35.0 (vLLM built from source against the installed PyTorch).

```bash
git clone https://github.com/zzhaobh/titaninfra.git
cd titaninfra
git rev-parse HEAD

# Follow the Elastic Grain steps above from this directory.
```

For development, install `python -m pip install -e '.[dev]'` in the [Grain environment](#elastic-grain). See the [development guide](docs/en/development.md).

## Standard Docker runtime

We provide one public [Dockerfile](Dockerfile) based on **NVIDIA CUDA 13.2 +
cuDNN on Ubuntu 24.04**, with Python 3.12, the pinned TorchTitan revision, and
the complete data dependencies. Build and verify the environment with:

```bash
docker build -t titaninfra:rolling .
docker run --rm -it titaninfra:rolling \
  python -c "from titaninfra import Trainer, ModelConfig; print('OK')"
```

For GPU training, install NVIDIA Container Toolkit on the host and run:

```bash
docker run --rm --gpus all -it \
  -v /data:/data -v /models:/models -v /outputs:/outputs \
  titaninfra:rolling
```

The container uses `/workspace` for the source tree and `/opt/torchtitan` for the
pinned build source. The runtime uses the Grain-compatible engine wheel. Mount your own datasets, model assets, and output directories;
they are not copied into the image. On Apple Silicon, add
`--platform=linux/amd64` to `docker build` and `docker run` because NVIDIA's
CUDA/cuDNN images target amd64.

### Full upstream GPU environment

For the complete upstream dependency stack, use
[docker/titaninfra-full.Dockerfile](docker/titaninfra-full.Dockerfile). It keeps
the full CUDA 13.2.1/cuDNN environment: PyTorch 2.16 (experimental), DeepEP, FlashMLA, vLLM,
Grain, multimodal libraries, profiling tools, and runtime checks.
The root `Dockerfile` remains the smaller standard environment.

```bash
docker build -f docker/titaninfra-full.Dockerfile -t titaninfra:full .
docker run --rm --gpus all -it \
  -v "$PWD:/workspace" -v /data:/data -v /models:/models -v /outputs:/outputs \
  titaninfra:full
```

Mount the source checkout and model/data assets at runtime; they are not copied
into the image. No prebuilt image is published by this repository.

## RecordV1 and Message conversion

From the repository root with Grain dependencies installed, compare three new bundles against the same local fixture. Check `same_content` and `same_identity` in each report. See the [CLI](docs/en/data.md#recordv1-cli).

```bash
set -e
src=tests/fixtures/datasets/math_tools_multiturn.jsonl
out=$(mktemp -d)
for fmt in jsonl parquet lance; do
  python -m titaninfra.data.grain_cli convert "$src" "$out/chat.$fmt" --stream-id chat
  python -m titaninfra.data.grain_cli inspect "$out/chat.$fmt" --baseline "$src" --baseline-stream-id chat --stats
done
```

For a bundle, point `local` at the whole directory and match its stream ID. This example constructs a native message stream for the Lance output.

```bash
python - "$out/chat.lance" <<'PYTHON'
import sys
from titaninfra import PackStrategy, StreamConfig

stream = StreamConfig(local=sys.argv[1], stream_id="chat", data_type="messages",
                      repeat=1.0, pack_strategy=PackStrategy.FULL_SAMPLE)
print(stream.local)
PYTHON
```

### RecordV1 in Python

For the two raw CPT inputs, create `/exports` first and choose **new**
destinations. `write` exports the records you read. `convert` reads and
writes in one call. Both outputs are bundle directories, even with file-like
suffixes. Check both content and identity before switching the training paths.

```python
from pathlib import Path
from titaninfra.data.grain_records import convert, inspect, read, write

out = Path("/exports")
text = read("/data/raw/pretrain.jsonl", stream_id="text")
chat = read("/data/raw/sft.parquet", stream_id="messages")

write(text, out / "text.parquet")
convert("/data/raw/sft.parquet", out / "messages.jsonl", stream_id="messages")

text_report = inspect(out / "text.parquet", baseline=text, stream_id="text")
chat_report = inspect(out / "messages.jsonl", baseline=chat, stream_id="messages")
assert text_report.same_content and text_report.same_identity
assert chat_report.same_content and chat_report.same_identity
```

### Message structure conversion

Validate a sample, then convert the conversation to Hugging Face dictionaries.
The system prompt takes the first slot. The returned weights belong to the
system, user and assistant respectively. Keep custom weights separately when
converting back to blocks. This text conversion skips images.

```python
import json
from titaninfra.data.schema import decode_sample
from titaninfra.data.sft.message_converter import normalize_to_hf_messages, to_ir_messages

sample = {
    "system": "Be helpful.",
    "messages": [
        {"role": "user", "blocks": [{"type": "text", "text": "Solve 2+2."}]},
        {"role": "assistant", "blocks": [
            {"type": "thinking", "text": "Add the numbers."},
            {"type": "text", "text": "4"},
        ]},
    ],
}
decode_sample(json.dumps(sample))
hf_messages, weights = normalize_to_hf_messages(sample["messages"], system=sample["system"])
assert weights == [0.0, 0.0, 1.0]
restored = to_ir_messages(hf_messages[1:])
assert [block["type"] for block in restored[-1]["blocks"]] == ["thinking", "text"]
```

To inspect the training labels, continue with the same `sample` and a local
Qwen3 tokenizer. At each position you can now compare the input token, its
label and its position within the document.

```python
from transformers import AutoTokenizer
from titaninfra.data.sft.dispatch import tokenize_sample

tokenizer = AutoTokenizer.from_pretrained("/models/Qwen3-8B", local_files_only=True)
encoded = tokenize_sample(sample, tokenizer=tokenizer, family="qwen3")
print(encoded.input_ids, encoded.labels, encoded.positions)
```

See the complete [RecordV1/message API reference](docs/en/api.md#grain-cli-and-recordv1-api)
and [Message system guide](docs/en/data.md#message-system-schema) for schemas,
loss weights, history policy, tools, images, validation, and end-to-end usage.

## Public API

### Checkpoint conversion

The CPT example appends `_api-tour-cpt` to its output path. Use a completed
step directory for export. The two calls below are independent. Run the one
you need, with a fresh destination. Use the original distributed checkpoint
(DCP) to resume optimizer state and the Grain cursor.

```python
from titaninfra import from_hf, to_hf

to_hf(
    dcp_path="/outputs/cpt-qwen3-8b_api-tour-cpt/checkpoints/step-1000",
    output_path="/exports/qwen3-8b-cpt",
    model_name="qwen3/8B",
    hf_assets_path="/models/Qwen3-8B",
    export_dtype="bfloat16",
)

from_hf(
    hf_path="/models/Qwen3-8B",
    output_path="/exports/qwen3-8b-dcp",
    model_name="qwen3/8B",
)
```

### Tokenizers, model checks and loss curves

The download only fetches tokenizer assets. Point the diagnostic at a full
local model directory and the loss comparison at two existing runs.

```python
from titaninfra import compare_losses, diagnose_hf_checkpoint, download_hf_assets

tokenizer_dir = download_hf_assets("Qwen/Qwen3-8B", asset_types="tokenizer")
report = diagnose_hf_checkpoint("/models/Qwen3-8B", model_name="Qwen3-8B", verbose=True)
curves = compare_losses(["/outputs/run-a", "/outputs/run-b"], metric="loss", show=False)
```

### Templates and MoE monitoring

The registry stores templates by name. An empty `model_parts` list lets you
inspect the monitor on CPU. To observe actual routing, the monitor needs the
model partitions that contain the experts.

```python
from titaninfra import MoEBiasSchedule, MoEHealthPlugin, get_template, list_templates, register_template

template = get_template("qwen3")
register_template(template)
print(list_templates())

health = MoEHealthPlugin(model_parts=[])
bias_schedule = MoEBiasSchedule(calibration_steps=100)
print(health.has_moe, bias_schedule.calibration_steps)
```

### Imports

```python
from titaninfra import (
    ModelConfig, TrainConfig, StreamConfig, PackStrategy,
    Trainer, TrainResult,
    to_hf, from_hf,
    download_hf_assets, compare_losses, diagnose_hf_checkpoint,
    get_template, list_templates, register_template,
    MoEHealthPlugin, MoEBiasSchedule,
)
from titaninfra.rl import GRPOConfig, PPOConfig, RLConfig, RLResult, RLTrainer
```

`ModelConfig`, `TrainConfig`, and `StreamConfig` deliberately make algorithm-defining fields explicit. This prevents a recipe from silently depending on hidden optimizer, precision, attention, or warmup defaults. See the [API reference](docs/en/api.md).

## Current scope and future direction

- **Training** supports text, conversations and mixed streams with Grain, checkpoint recovery, monitoring, and supported combinations of FSDP2, TP, CP and EP. See the [model families](#model-families) for the available architectures.
- **RL** includes GRPO, critic-free PPO and synchronous actor-critic PPO. Synchronous multi-turn expert replay can be combined with the value head. The [RL guide](docs/en/rl.md) lists supported models, optimizers and schedules.
- **Limits.** This release excludes pipeline parallelism, disaggregated prefill and decode, and policy lag beyond one update in the pipelined schedule.

## Documentation

- [Architecture guide](docs/en/architecture.md)
- [Research and design rationale](docs/en/research.md)
- [API reference](docs/en/api.md)
- [Configuration reference](docs/en/config.md)
- [Message system specification](docs/en/message-system.md)
- [Data pipeline and formats](docs/en/data.md)
- [Training and complete recipes](docs/en/training.md)
- [Offline checkpoint evaluation](docs/en/eval.md)
- [Native RL (GRPO/PPO) guide](docs/en/rl.md) · [Export rollouts asynchronously to Parquet](docs/en/rl.md#rollout-parquet)
- [Development and testing](docs/en/development.md)
- [Contribution guide](CONTRIBUTING.md)
- [Third-party notices](THIRD_PARTY_NOTICES.md)

## Citation

If TitanInfra contributes to your research or production work, please cite it:

```bibtex
@software{titaninfra2026,
  title  = {TitanInfra: Elastic Data Pipelines and Training Recipes},
  author = {TitanInfra Contributors},
  year   = {2026},
  url    = {https://github.com/zzhaobh/titaninfra},
  license = {BSD-3-Clause}
}
```

## License

TitanInfra is released under the [BSD 3-Clause License](LICENSE), matching TorchTitan. Derived third-party code retains its original notices; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
