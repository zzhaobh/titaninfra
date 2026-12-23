# TitanInfra

[简体中文](README.zh-CN.md) · **English** · [BSD 3-Clause](LICENSE) · Install: Python 3.12 / PyTorch 2.16.0

<div align="center">
  <img src="docs/assets/titaninfra-logo.svg" alt="TitanInfra — Full-Stack LM Development" width="440"/>
</div>

**One framework for pretraining, supervised fine-tuning, continued pretraining and reinforcement learning.**

TitanInfra uses TorchTitan to train language models on text, conversations and
rollouts. The examples below show where to set the data mix, which tokens
contribute to loss, how many GPUs train or generate, and what gets saved.

[5D](#5d) · [Pretrain](#pretrain) · [SFT](#sft) · [CPT](#cpt) · [GRPO](#grpo) · [PPO](#ppo) · [Recipes](#complete-recipes) · [Models](#model-families) · [Repository](#repository-map) · [Installation](#installation) · [Data conversion](#recordv1-and-message-conversion) · [API](#public-api)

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
│ packed rows  │          │ loss masks   │            │ vLLM rollout │
└──────────────┘          └──────────────┘            └──────────────┘
      └──── unified run logging · metrics export · monitoring · resume ────┘
```

For a new stage, use matching model weights and a fresh output directory. To continue an interrupted run, restore its own committed checkpoint.

[Public API by task](docs/en/public-api.md) · [Training settings](docs/en/training-settings.md) · [RL settings and constraints](docs/en/rl-settings.md)

## 5D

**Learn five-dimensional parallelism with [Kimi-VL-A3B](https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking).** This 16B MoE model activates about 3B parameters per token. Two dimensions span GPUs in this four-rank example. Keep the other three at one while tracing a batch.

| Strategy | Settings | What each rank does |
|---|---|---|
| Data parallelism (DP) | `dp_replicate=1`, `dp_shard=4` | Read different rows and shard parameters, gradients and optimizer state within a single FSDP group. |
| Tensor parallelism (TP) | `tp=1` | Compute each projection locally. TP=2 has a known shape limitation with Kimi MLA and QK clipping. |
| Pipeline parallelism (PP) | `pp=1` | Execute every layer. This release does not support PP. |
| Context parallelism (CP) | `cp=1` | Keep a row's context on one GPU. This recipe has no multi-rank CP validation. |
| Expert parallelism (EP) | `ep=4` | Own 16 routed experts per MoE layer on each of the same four ranks. The router selects six experts per token. Two shared experts also run. |

Count training ranks once. `dp_replicate × dp_shard × tp × pp × cp = 4`. EP partitions experts on those ranks. [Trace a row through the five dimensions](docs/en/kimi-vl-5d.md) to see which ranks exchange tokens.

**Why three precision fields?** Suppose an update adds `0.0001` to a weight of 1. The next larger BF16 value is `0.0078125` away, so writing the result directly to BF16 would round it back to 1. Keeping persistent weights in FP32 lets small updates accumulate.

| Setting | Where it applies | What to watch |
|---|---|---|
| `ModelConfig.dtype="bf16"` | FSDP casts weights for mixed-precision forward and backward computation. Some operations still use FP32. | Throughput and activation memory |
| `ModelConfig.param_dtype="fp32"` | Persistent parameters updated by the optimizer | Small updates and weight memory |
| `TrainConfig.optimizer_state_dtype="fp32"` | AdamW's first and second moments for these FP32 parameters | Optimizer memory and numerical behavior after resume |

Start with a short sequence and measure peak memory. `ac_mode="selective"` saves memory by recomputing some activations in backward. `CheckpointSchedule` independently controls the recovery snapshots written to disk.

## One API for Pretrain, SFT, and CPT, extended to RL

From the repository root, **prepare data, define streams, run the same API**. The examples use text only. Follow [installation](#elastic-grain), edit paths visible to all ranks and choose one entry point.

| Stage | Where inputs come from | Batch and run length |
|---|---|---|
| [Pretrain](#pretrain) | `Trainer` reads general text and code | 4 rows, 100,000 updates |
| [SFT](#sft) | `Trainer` reads conversations and supervises assistant replies | 4 rows, 1,000 updates |
| [CPT](#cpt) | `Trainer` samples both text and conversation rows | 8 rows, 1,000 updates |
| [GRPO](#grpo) | `RLTrainer` obtains math prompts from the environment and replies from vLLM | 1 prompt × 2 replies, 2 scheduled steps |
| [PPO](#ppo) | `RLTrainer` interacts with a calculator environment | 2 prompts × 8 replies, 2 scheduled steps |

**Separate the model, encoder and loader.** `name="kimi_k2_7/Kimi-VL-A3B"` selects the architecture. `family="kimi_vl"` selects the encoding rules. `tokenizer_path` locates the vocabulary. `data_backend="in_memory"` selects TitanInfra's `TokenTextDataLoader`. Each process reads and packs all sources in host memory before selecting its own rows. Check RAM on a small split first. Increasing `num_workers` does not turn this into a streaming loader. The default [Grain](#elastic-data-pipeline) path has its own budgeting and recovery rules and does not support this full model. Both loaders use TorchTitan.

The first three scripts start from **Thinking** weights. The independent RL examples use **Instruct**. Provide a full checkpoint with matching `tiktoken.model`, `tokenizer_config.json` and `tokenization_moonshot.py`. Only use reviewed snapshots because the tokenizer loads local Python code. Launch RL with [one controller](docs/en/rl.md). `environment.dataset` supplies prompts and `rollout` controls generation. A step without eligible samples can skip the update.

### Pretrain

The [pretraining script](docs/assets/kimi_vl/train_pretrain.py) reads the `text` column of JSONL and Parquet inputs. `HARD_TRUNCATE` lets long documents cross rows. `block_causal` isolates documents sharing a row. The 70/30 weights apply to packed row draws. Four ranks with a row each give up to `4 × 16,384 = 65,536` input positions per update. Padding and masking reduce the number of supervised tokens.

```python
from titaninfra import ModelConfig, PackStrategy, StreamConfig, TrainConfig, Trainer
from titaninfra.monitoring.config import CheckpointSchedule, LoggingConfig, MetricsConfig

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
    compile=False,  # Avoid the initial graph compilation cost.
)
# Proportions select packed rows. Token counts depend on the lengths of those rows.
streams = [
    StreamConfig(
        family="kimi_vl",  # Use Kimi's native message and text conventions.
        tokenizer_name="kimi_vl",
        local="/data/general.jsonl",
        stream_id="general-text",
        data_type="text",
        proportion=0.7,  # Sampling weight per packed row.
        pack_strategy=PackStrategy.HARD_TRUNCATE,
        add_bos_eos=True,
    ),
    StreamConfig(
        family="kimi_vl",  # Use Kimi's native message and text conventions.
        tokenizer_name="kimi_vl",
        local="/data/code.parquet",
        stream_id="code-text",
        data_type="text",
        proportion=0.3,  # Sampling weight per packed row.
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
    data_backend="in_memory",  # Materialize packed rows in host RAM on each rank.
    num_workers=0,  # Packing runs in this process.
    shuffle_seed=42,  # Fix the draw order for reproducible replay.
    # One local row per rank gives four rows per optimizer update.
    local_batch_size=1,  # Rows per data rank per microbatch.
    global_batch_size=4,
    seq_len=16_384,  # Maximum input positions per row, including padding.
    steps=100_000,
    optimizer_name="AdamW",
    optimizer_state_dtype="fp32",  # Keep AdamW first and second moments in FP32.
    lr=3e-4,  # Peak rate before per-group scaling.
    beta1=0.9,
    beta2=0.95,
    eps=1e-8,
    weight_decay=0.1,  # Decoupled AdamW weight decay.
    warmup_steps=2_000,  # Ramp up the learning rate for this many updates.
    lr_decay_type="cosine",
    min_lr_ratio=0.1,  # Set the decay floor relative to each group's peak.
    max_grad_norm=1.0,  # Clip the global gradient norm before the update.
    seed=42,
    dump_folder="/outputs/kimi-pretrain",
    last_save_model_only=False,  # Keep optimizer and loader state for recovery.
    logging=logging,
)

if __name__ == "__main__":
    result = Trainer(model=model, train=train, streams=streams, hf_ckpt_path=hf)
    print(result)
```

```bash
torchrun --standalone --nproc-per-node=4 docs/assets/kimi_vl/train_pretrain.py
```

### SFT

The [fine-tuning script](docs/assets/kimi_vl/train_sft.py) reads `messages`. Try a line such as `{"messages":[{"role":"user","content":"2+2?"},{"role":"assistant","content":"4"}]}` in `/data/sft.jsonl` to check encoding. Use a representative set of conversations for training. `FULL_SAMPLE` packs conversations as units. Long ones may be truncated. The native encoder adds role and stop markers. Use binary supervision masks with this loader.

```python
from titaninfra import ModelConfig, PackStrategy, StreamConfig, TrainConfig, Trainer
from titaninfra.monitoring.config import CheckpointSchedule, LoggingConfig, MetricsConfig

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
    compile=False,  # Avoid the initial graph compilation cost.
)
# The Kimi message encoder inserts role boundaries and the assistant stop marker.
streams = [
    StreamConfig(
        family="kimi_vl",  # Use Kimi's native message and text conventions.
        tokenizer_name="kimi_vl",
        local="/data/sft.jsonl",
        stream_id="instruction-messages",
        data_type="messages",
        proportion=1.0,  # Sampling weight per packed row.
        pack_strategy=PackStrategy.FULL_SAMPLE,
        add_bos_eos=False,
        truncate_at_last_segment=True,  # Prefer a complete segment when truncating.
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
    data_backend="in_memory",  # Materialize packed rows in host RAM on each rank.
    num_workers=0,  # Packing runs in this process.
    shuffle_seed=42,  # Fix the draw order for reproducible replay.
    # One local row per rank gives four rows per optimizer update.
    local_batch_size=1,  # Rows per data rank per microbatch.
    global_batch_size=4,
    seq_len=8_192,  # Maximum input positions per row, including padding.
    steps=1_000,
    optimizer_name="AdamW",
    optimizer_state_dtype="fp32",  # Keep AdamW first and second moments in FP32.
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
    warmup_steps=100,  # Ramp up the learning rate for this many updates.
    lr_decay_type="cosine",
    min_lr_ratio=0.1,  # Set the decay floor relative to each group's peak.
    max_grad_norm=1.0,  # Clip the global gradient norm before the update.
    seed=42,
    dump_folder="/outputs/kimi-sft",
    last_save_model_only=False,  # Keep optimizer and loader state for recovery.
    logging=logging,
)

if __name__ == "__main__":
    result = Trainer(model=model, train=train, streams=streams, hf_ckpt_path=hf)
    print(result)
```

**Read the learning rate by layer.** In this AdamW example with `pp=1`, the first pattern matching a registered parameter name wins. Anchoring at `^` avoids sublayers of the vision tower. The escaped dot after the layer number prevents matching layer 30. All groups share a 100-step warmup and cosine decay.

| Parameter example | Scale | Peak LR | Floor at `min_lr_ratio=0.1` |
|---|---:|---:|---:|
| First four blocks, e.g. `layers.3.attention.wq.weight` | 0.5 | `5e-6` | `5e-7` |
| `tok_embeddings.weight` | 0.1 | `1e-6` | `1e-7` |
| Remaining unfrozen parameters | 1 | `1e-5` | `1e-6` |

An empty group raises an error at optimizer creation. Here rate overrides precede `freeze_params`, so keep the patterns disjoint. `max_grad_norm=1.0` clips the global gradient norm before the update. The [configuration guide](docs/en/config.md) shows how to tune scalar logs, diagnostics and checkpoints independently.

```bash
torchrun --standalone --nproc-per-node=4 docs/assets/kimi_vl/train_sft.py
```

### CPT

The [continued pretraining script](docs/assets/kimi_vl/train_cpt.py) encodes and packs raw text and conversations separately. Divide eight global rows by four DP ranks and one local row. Each rank accumulates **two microbatches** per update. There are up to 32,768 input positions. Masking user turns changes the proportion of tokens contributing to loss relative to the 70/30 sampling weights.

```python
from titaninfra import ModelConfig, PackStrategy, StreamConfig, TrainConfig, Trainer
from titaninfra.monitoring.config import CheckpointSchedule, LoggingConfig, MetricsConfig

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
    compile=False,  # Avoid the initial graph compilation cost.
)
# Proportions select packed rows. Token counts depend on the lengths of those rows.
streams = [
    StreamConfig(
        family="kimi_vl",  # Use Kimi's native message and text conventions.
        tokenizer_name="kimi_vl",
        local="/data/raw/pretrain.jsonl",
        stream_id="text",
        data_type="text",
        proportion=0.7,  # Sampling weight per packed row.
        pack_strategy=PackStrategy.HARD_TRUNCATE,
        add_bos_eos=True,
    ),
    StreamConfig(
        family="kimi_vl",  # Use Kimi's native message and text conventions.
        tokenizer_name="kimi_vl",
        local="/data/raw/sft.parquet",
        stream_id="messages",
        data_type="messages",
        proportion=0.3,  # Sampling weight per packed row.
        pack_strategy=PackStrategy.FULL_SAMPLE,
        add_bos_eos=False,
        truncate_at_last_segment=True,  # Prefer a complete segment when truncating.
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
    data_backend="in_memory",  # Materialize packed rows in host RAM on each rank.
    num_workers=0,  # Packing runs in this process.
    shuffle_seed=42,  # Fix the draw order for reproducible replay.
    # Eight rows per update / (four ranks x one row) = two accumulation steps.
    local_batch_size=1,  # Rows per data rank per microbatch.
    global_batch_size=8,
    seq_len=4_096,  # Maximum input positions per row, including padding.
    steps=1_000,
    optimizer_name="AdamW",
    optimizer_state_dtype="fp32",  # Keep AdamW first and second moments in FP32.
    lr=3e-4,  # Peak rate before per-group scaling.
    beta1=0.9,
    beta2=0.95,
    eps=1e-8,
    weight_decay=0.1,  # Decoupled AdamW weight decay.
    warmup_steps=100,  # Ramp up the learning rate for this many updates.
    lr_decay_type="cosine",
    min_lr_ratio=0.1,  # Set the decay floor relative to each group's peak.
    max_grad_norm=1.0,  # Clip the global gradient norm before the update.
    dump_folder="/outputs/kimi-cpt",
    last_save_model_only=False,  # Keep optimizer and loader state for recovery.
    logging=logging,
)

if __name__ == "__main__":
    result = Trainer(model=model, train=train, streams=streams, hf_ckpt_path=hf)
    print(result)
```

```bash
torchrun --standalone --nproc-per-node=4 docs/assets/kimi_vl/train_cpt.py
```

The [training guide](docs/en/training.md) covers short trials, label checks and cursor recovery. Use a fresh output directory for a new stage. Keep the original DCP, input order, tokenizer and batch layout for same-run recovery.

### GRPO

The [Kimi math example](examples/rl/kimi_math.py) samples two answers to one
GSM8K training question. The [rollout and reward functions](examples/rl/math_env.py)
generate a reply and score its answer. GRPO compares rewards within the group.
The 1,024-token prompt and 7,168-token reply fit the 8,192-token context.

The [GSM8K loader](titaninfra/rl/datasets/gsm8k.py) reads `openai/gsm8k` at
`GSM8K_REVISION`. Before running with `HF_HUB_OFFLINE=1`, cache that revision’s
`main/train-*.parquet` files in a Hugging Face Hub cache visible to the workers.

Run **one controller** from the repository root. The workers must be able to
import `examples.rl.math_env`. Here Monarch assigns devices 1 and 2 to training
and device 3 to vLLM. Change the IDs for your allocation. Expert replay records
the selected MoE routes during generation and reuses them in training.

```python
import titaninfra.rl as rl
from titaninfra import ModelConfig, TrainConfig
from titaninfra.monitoring.config import CheckpointSchedule, LoggingConfig, MetricsConfig

hf = "/models/Kimi-VL-A3B-Instruct"
model = ModelConfig(
    name="kimi_k2_7/Kimi-VL-A3B",
    # Only the two trainer GPUs form this mesh. The generator pool is separate.
    dp_shard=2,  # Shard dense parameters across trainer ranks.
    dp_replicate=1,  # One copy of the sharded group.
    ep=2,  # Distribute routed experts over the same ranks.
    tp=1,  # Keep each attention projection on one rank.
    pp=1,  # Each rank runs every decoder layer.
    cp=1,  # Each rank processes the full sequence.
    ep_backend="standard",  # Use the standard all-to-all implementation.
    dtype="bf16",  # FSDP casts parameters for mixed-precision computation.
    param_dtype="fp32",  # Keep persistent weights in FP32 for small updates.
    attn_backend="flex",
    attn_mask_type="block_causal",  # Isolate packed documents and conversations.
    ac_mode="selective",  # Recompute selected activations to save memory.
    compile=False,  # Avoid the initial graph compilation cost.
)
algorithm = rl.GRPOConfig(
    # GRPO compares completions of the same prompt.
    num_prompts_per_step=1,
    group_size=2,  # Completions per prompt.
    clip_epsilon=0.2,  # Bound the clipped probability ratio around 1.
    kl_coef=0.0,  # No reference-policy KL penalty.
    loss_reduction="token_mean",
    normalize_advantage=True,  # Scale advantages before computing the policy loss.
    advantage_epsilon=1e-6,
    # Reuse the expert choices made during sampling when scoring the same tokens.
    expert_replay=rl.ExpertReplayConfig(enabled=True),
)
environment = rl.FunctionEnvConfig(
    dataset="titaninfra.rl.datasets.gsm8k:GSM8KDataset.Config",
    dataset_mode="stream",
    dataset_kwargs={"split": "train", "seed": 0, "max_samples": 4, "max_prompt_chars": 4096},
    rollout_fn="examples.rl.math_env:rollout",
    max_turns=1,  # Limit environment turns per completion.
    timeout_seconds=None,
)
rubric = rl.FunctionRubricConfig(fn="examples.rl.math_env:reward")
rollout = rl.RolloutConfig(
    # Keep the total prompt and reply budget within both context windows.
    max_prompt_tokens=1_024,
    max_response_tokens=7_168,  # Reserve space for the generated continuation.
    temperature=0.5,  # Control sampling randomness.
    top_p=1,
    top_k=0,
    seed=0,
    logprobs_mode="processed_logprobs",
)

logging = LoggingConfig(
    metrics=MetricsConfig(interval=1),
    checkpoint=CheckpointSchedule(
        interval=1,
        keep_latest_k=3,
    ),
)
train = TrainConfig(
    local_batch_size=1,  # Rows per data rank per microbatch.
    global_batch_size=algorithm.num_prompts_per_step * algorithm.group_size,
    seq_len=8_192,  # Maximum input positions per row, including padding.
    steps=2,
    freeze_params=[
        "vision_tower",
        "vision_encoder",
        "projector",
    ],  # Keep vision components fixed during text RL.
    optimizer_name="AdamW",
    optimizer_state_dtype="fp32",  # Keep AdamW first and second moments in FP32.
    lr=1e-6,  # Peak rate before per-group scaling.
    beta1=0.9,
    beta2=0.95,
    eps=1e-8,
    weight_decay=0.1,  # Decoupled AdamW weight decay.
    warmup_steps=0,  # Start this short run at the base rate.
    lr_decay_type="cosine",
    min_lr_ratio=0.1,  # Set the decay floor relative to each group's peak.
    max_grad_norm=1.0,  # Clip the global gradient norm before the update.
    dump_folder="/outputs/kimi-grpo",
    ckpt_subdir="ckpt",
    logging=logging,
)
resources = rl.MonarchConfig(
    # List trainer devices first, then one device per vLLM replica.
    trainer_gpus=2,
    generator_gpus=1,  # Allocate separate devices for vLLM.
    device_ids=("1", "2", "3"),
    rollout_workers=1,
    max_concurrent_rollouts=train.global_batch_size,  # Bound in-flight completions.
    startup_timeout_seconds=1800.0,
)
generator = rl.VLLMConfig(
    base_url="http://127.0.0.1:18091",
    max_model_len=train.seq_len,  # Keep the server context aligned with training.
    max_tokens=rollout.max_response_tokens,
    temperature=rollout.temperature,  # Control sampling randomness.
    top_p=rollout.top_p,
    top_k=rollout.top_k,
    seed=rollout.seed,
    # Kimi-VL ends the assistant turn at <|im_end|>.
    stop_token_ids=(163586,),
    enable_prefix_caching=True,
    policy_version=0,
    expected_weight_version="default",
    request_timeout_seconds=None,
    weight_request_timeout_seconds=resources.startup_timeout_seconds,
    sleep_preserve_parameter_names=["vision_tower.*", "multi_modal_projector.*"],
)
config = rl.RLConfig(
    model=model,
    train=train,
    algorithm=algorithm,
    environment=environment,
    rubric=rubric,
    rollout=rollout,
    resources=resources,
    generator=generator,
    weights=rl.VLLMWeightConfig(
        backend="nccl",
        transfer_dtype="bfloat16",
        nccl_base_port=29500,
    ),
    schedule=rl.SyncConfig(),
    stability=rl.StabilityConfig(
        mode="strict_native",
        max_abs_logprob_diff=0.1,  # Limit the largest token log-probability gap.
        max_k3_kl=0.01,
    ),
)

if __name__ == "__main__":
    result = rl.RLTrainer(config, hf_ckpt_path=hf).run()
    print(result.steps)
```

Run the [GRPO controller](docs/assets/kimi_vl/train_grpo.py) with `PYTHONPATH="$PWD" python docs/assets/kimi_vl/train_grpo.py`. The trainer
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

hf = "/models/Kimi-VL-A3B-Instruct"
model = ModelConfig(
    name="kimi_k2_7/Kimi-VL-A3B",
    # Only the two trainer GPUs form this mesh. The generator pool is separate.
    dp_shard=2,  # Shard dense parameters across trainer ranks.
    dp_replicate=1,  # One copy of the sharded group.
    ep=2,  # Distribute routed experts over the same ranks.
    tp=1,  # Keep each attention projection on one rank.
    pp=1,  # Each rank runs every decoder layer.
    cp=1,  # Each rank processes the full sequence.
    ep_backend="standard",  # Use the standard all-to-all implementation.
    dtype="bf16",  # FSDP casts parameters for mixed-precision computation.
    param_dtype="fp32",  # Keep persistent weights in FP32 for small updates.
    attn_backend="flex",
    attn_mask_type="block_causal",  # Isolate packed documents and conversations.
    ac_mode="selective",  # Recompute selected activations to save memory.
    compile=False,  # Avoid the initial graph compilation cost.
)
algorithm = rl.PPOConfig(
    advantage_estimator="batch_mean",
    # Each completion can include both calculator turns.
    num_prompts_per_step=2,
    group_size=8,  # Completions per prompt.
    clip_epsilon=0.2,  # Bound the clipped probability ratio around 1.
    kl_coef=0.0,  # No reference-policy KL penalty.
    loss_reduction="token_mean",
    normalize_advantage=True,  # Scale advantages before computing the policy loss.
    advantage_epsilon=1e-6,
    # Reuse the expert choices made during sampling when scoring the same tokens.
    expert_replay=rl.ExpertReplayConfig(enabled=True),
)
environment = rl.MessageEnvironmentConfig(
    dataset="examples.rl.kimi_tool_math:tool_math_dataset",
    dataset_mode="fixed_batch",
    factory="examples.rl.kimi_tool_math:make_environment",
    timeout_seconds=60.0,
    max_context_tokens=1_024,
)
rubric = rl.FunctionRubricConfig(fn="examples.rl.math_env:reward")
rollout = rl.RolloutConfig(
    # The response limit applies per turn. The environment also caps total history.
    max_prompt_tokens=512,
    max_response_tokens=256,  # Reserve space for the generated continuation.
    temperature=0.5,  # Control sampling randomness.
    top_p=1,
    top_k=0,
    seed=0,
    logprobs_mode="processed_logprobs",
)

logging = LoggingConfig(
    metrics=MetricsConfig(interval=1),
    checkpoint=CheckpointSchedule(
        interval=1,
        keep_latest_k=3,
    ),
)
train = TrainConfig(
    local_batch_size=1,  # Rows per data rank per microbatch.
    global_batch_size=algorithm.num_prompts_per_step * algorithm.group_size,
    seq_len=8_192,  # Maximum input positions per row, including padding.
    steps=2,
    freeze_params=[
        "vision_tower",
        "vision_encoder",
        "projector",
    ],  # Keep vision components fixed during text RL.
    optimizer_name="AdamW",
    optimizer_state_dtype="fp32",  # Keep AdamW first and second moments in FP32.
    lr=1e-6,  # Peak rate before per-group scaling.
    beta1=0.9,
    beta2=0.95,
    eps=1e-8,
    weight_decay=0.1,  # Decoupled AdamW weight decay.
    warmup_steps=0,  # Start this short run at the base rate.
    lr_decay_type="cosine",
    min_lr_ratio=0.1,  # Set the decay floor relative to each group's peak.
    max_grad_norm=1.0,  # Clip the global gradient norm before the update.
    dump_folder="/outputs/kimi-ppo",
    ckpt_subdir="ckpt",
    logging=logging,
)
resources = rl.MonarchConfig(
    # List trainer devices first, then one device per vLLM replica.
    trainer_gpus=2,
    generator_gpus=2,  # Allocate separate devices for vLLM.
    device_ids=("0", "1", "2", "3"),
    rollout_workers=1,
    max_concurrent_rollouts=train.global_batch_size,  # Bound in-flight completions.
    startup_timeout_seconds=1800.0,
)
generator = rl.VLLMConfig(
    base_url="http://127.0.0.1:18091",
    max_model_len=2_048,  # Keep the server context aligned with training.
    max_tokens=rollout.max_response_tokens,
    temperature=rollout.temperature,  # Control sampling randomness.
    top_p=rollout.top_p,
    top_k=rollout.top_k,
    seed=rollout.seed,
    # Kimi-VL ends the assistant turn at <|im_end|>.
    stop_token_ids=(163586,),
    enable_prefix_caching=True,
    policy_version=0,
    expected_weight_version="default",
    request_timeout_seconds=120.0,
    weight_request_timeout_seconds=resources.startup_timeout_seconds,
    sleep_preserve_parameter_names=["vision_tower.*", "multi_modal_projector.*"],
)
config = rl.RLConfig(
    model=model,
    train=train,
    algorithm=algorithm,
    environment=environment,
    rubric=rubric,
    rollout=rollout,
    resources=resources,
    generator=generator,
    weights=rl.VLLMWeightConfig(
        backend="nccl",
        transfer_dtype="bfloat16",
        nccl_base_port=29500,
    ),
    schedule=rl.SyncConfig(max_consecutive_empty_steps=32),
    diagnostics=rl.DiagnosticsConfig(record_rollouts=True, weight_ulp_sample_size=1024),
    stability=rl.StabilityConfig(
        mode="strict_native",
        max_abs_logprob_diff=0.1,  # Limit the largest token log-probability gap.
        max_k3_kl=0.01,
    ),
)

if __name__ == "__main__":
    result = rl.RLTrainer(config, hf_ckpt_path=hf).run()
    print(result.steps)
```

Run the [PPO controller](docs/assets/kimi_vl/train_ppo.py) with `PYTHONPATH="$PWD" python docs/assets/kimi_vl/train_ppo.py`. To use [actor-critic PPO](examples/rl/kimi_ppo_critic.py),
replace only the `algorithm` assignment above with the following one and choose
a fresh output directory. The shared backbone now trains a value head. GAE
computes a separate advantage for each token. This setup requires synchronous
updates and keeps the value head on the trainer.

```python
import titaninfra.rl as rl

algorithm = rl.PPOConfig(
    advantage_estimator="gae",
    critic=rl.CriticConfig(gae_gamma=0.99, gae_lambda=0.95, value_coef=0.5),
    num_prompts_per_step=2,
    group_size=8,  # Completions per prompt.
    clip_epsilon=0.2,  # Bound the clipped probability ratio around 1.
    kl_coef=0.0,  # No reference-policy KL penalty.
    loss_reduction="token_mean",
    normalize_advantage=True,  # Scale advantages before computing the policy loss.
    advantage_epsilon=1e-6,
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

**These budgets apply to models supported by Grain.** Both paths can read local JSONL, Parquet, Lance or a full RecordV1 bundle via `StreamConfig.local`. The Kimi-VL examples use `in_memory`. Older configs using `"torchtitan"` normalize to this name. The in-memory loader treats `choose` as a sampling weight and requires `steps`. For exact record quotas, check [Grain support](docs/en/training.md#grain-cp-sft).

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

The tutorial uses `kimi_k2_7/Kimi-VL-A3B`. The registry also covers the families below. Parallelism support varies by model.

| Family | Architecture and use |
|---|---|
| **Kimi-VL** | MoonViT vision tower + projector + DeepSeek-V3 language tower. |
| **Qwen3** | Dense and MoE GQA models with native Qwen3 messages and thinking/history support. |
| **Qwen2.5** | Dense GQA with QKV biases, FSDP2, and native messages. |
| **Llama3** | Dense GQA, position-aware document masks, and native messages. |
| **DeepSeek V3** | MLA + MoE, group-limited routing, shared experts, and Kimi/Moonlight variants. |
| **DeepSeek V4** | CSA/HCA compressed attention, MoE, MTP/hyper-connections, and custom gather kernels. |
| **GPT-OSS** | Attention-sink and MoE variants, Harmony/native messages, and reasoning effort. |
| **Gemma4** | Sliding/full hybrid attention, parallel MLP+MoE, GELU experts, and weight tying. |
| **Qwen3.5** | GatedDeltaNet/full-attention hybrid decoder, vision encoder, MRoPE, and multimodal training. |
| **[Inkling 2 Mini](docs/en/training.md#inkling-2-mini)** | `inkling2_loop/Mini`: three shared-core passes, 128 experts with top-8 routing, text pretraining and text/image SFT. |
| **TorchTitan fallback** | Additional families such as Llama4 and Kimi K2.7/Kimi-VL through upstream registries. |

## Custom GPU kernels

We also maintain custom GPU kernels for selected compressed-attention, vision,
and MoE operations. These paths are designed to improve performance on supported
GPUs while preserving the standard implementations for other backends. See
`titaninfra/kernels/` and the model-specific configuration before enabling an
optimized path.

## Complete recipes

The [Inkling 2 Mini recipes](recipes/README.md) show how to launch [text pretraining](recipes/inkling2_mini/pretrain.py), [text and image SFT](recipes/inkling2_mini/sft.py) and [co-located GRPO](recipes/inkling2_mini/grpo.py).
The table links the flat training scripts and the reference RL tasks. Start each RL controller once with its matching HF checkpoint.
The linked Kimi files describe each task. The worker loads its dataset and reward function from the import paths in the configuration.

| Example | Input and batch | Training or scoring rule |
|---|---|---|
| [Pretrain](docs/assets/kimi_vl/train_pretrain.py) | General JSONL and code Parquet, 70/30 by row | 16,384 tokens per row, AdamW at `3e-4`. [Tokenizer requirements](docs/en/training.md#2-complete-pretrain-recipe) |
| [SFT](docs/assets/kimi_vl/train_sft.py) | Conversations, 1,000 updates | Whole samples, AdamW at `1e-5`. [Tune per-layer rates](docs/en/training.md#3-complete-sft-recipe) |
| [CPT](docs/assets/kimi_vl/train_cpt.py) | Text and messages, 70/30 by row | Batch 8, length 4,096, 100 warmup steps |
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
    max_turns=1,  # Limit environment turns per completion.
    timeout_seconds=None,
)
rubric = rl.FunctionRubricConfig(fn="titaninfra.rl.rubrics.math:boxed_math_reward")
evaluation = rl.EvaluationConfig(
    dataset=environment.dataset,
    dataset_kwargs={
        "seed": 0,
        "offset": 16,
        "max_samples": 16,
        "scan_rows": 1024,
        "max_prompt_chars": 4096,
    },
    sample_count=16,
    interval=8,
    before_training=True,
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
    timeout_seconds=60.0,
    max_context_tokens=1_024,
)
rubric = rl.FunctionRubricConfig(fn="examples.rl.math_env:reward")
task_pair = ToolTaskPair(
    dataset=environment.dataset,
    factory=environment.factory,
    rubric=rubric.fn,
    tool="calculator",
    dataset_seed=0,
)
```

**Instruction following.** Set `num_prompts_per_step=4` to match `gym.size`. With eight completions per prompt, `global_batch_size=32`. The source sets the turn limit.

```python
import titaninfra.rl as rl

environment = rl.IFEnvironmentConfig(
    gym=rl.IFGymConfig(source="builtin_single", split="train", size=4, seed=0),
    timeout_seconds=90.0,
    max_context_tokens=1_536,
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
    timeout_seconds=60.0,
    max_context_tokens=1_024,
)
rubric = rl.FunctionRubricConfig(fn="titaninfra.rl.gym:rl_gym_reward")
```

## Installation

### Elastic Grain

**Install the pinned training engine first.** Run these commands from the repository root on a Linux GPU host. We pin [TorchTitan v0.5.0](https://pypi.org/project/torchtitan/0.5.0/). The build verifies the official source archive and dependency file, changes only Grain 0.2.18 to 0.2.19 in a temporary copy and labels the wheel `0.5.0+titaninfra.grain019`. Keep other TorchTitan checkouts off `PYTHONPATH`. For a local archive, replace `--pypi` with the path to the official `torchtitan-0.5.0.tar.gz`.

On Debian/Ubuntu, install the matching `python3.12-venv` package before creating the virtual environment so `ensurepip` is available.

```bash
python3.12 -m venv .venv-grain
source .venv-grain/bin/activate
python -m pip install --upgrade pip
# Linux CUDA 13.2 only: if your mirror lacks this version, uncomment the next line to install from the official PyTorch index first.
# python -m pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.16.0
work=$(mktemp -d)
bash scripts/build_grain_engine.sh --pypi "$work/wheels"

python -m pip install "$work"/wheels/torchtitan-*.whl -e '.[train]'
python -m pip check
bash scripts/verify_install.sh --quick
python - <<'PYTHON'
from importlib.metadata import version
from titaninfra.engine.pretrain import check_grain_runtime

check_grain_runtime()  # Verify both versions and detect a shadowed installation.
for package in ("torch", "torchtitan", "grain", "transformers", "tiktoken"):
    print(package, version(package))
PYTHON
```

**Choose a dependency set.** Reuse the same wheel for the training extras below. Replace `.[train]` in the installation command with the desired extra. TitanInfra requires Python 3.12 or newer.

| Workload | Extra | What it installs |
|---|---|---|
| Data conversion | `.[data]` | PyArrow, PyLance, Transformers and tiktoken. For conversion alone, skip the engine build. |
| Pretrain, SFT, CPT | `.[train]` | The adapted TorchTitan 0.5.0 wheel, Grain 0.2.19, TorchData 0.11.0, torchvision 0.29.2 for image inputs and Kimi tokenization dependencies |
| GRPO, PPO | `.[rl]` | Training dependencies, TorchTitan RL requirements, Monarch 0.8.1 and evaluation tools. Build vLLM 0.35.0 against the installed PyTorch as in the [Dockerfile](Dockerfile). |
| Additional logs and development | `.[train,trackio,dev]` | Optional local Trackio logs, pytest and Ruff |

With the adapted engine installed, `--quick` checks core and `train` requirements from the installed distribution metadata. `pip check` alone can miss optional dependency conflicts.

Prepare the full model with the [four-GPU Kimi-VL guide](docs/en/training.md). The following Thinking-2506 check covers a separate tokenizer revision and Grain data processing only.

For `data_backend="grain"`, see [RecordV1](docs/en/data.md#recordv1), [local image references](docs/en/data.md#recordv1-image-references) and [static RL tasks](docs/en/rl.md#recordv1-rl).

**Kimi-VL-A3B-Thinking-2506 CPU data check.** From the repository root in a Grain test environment, point this command at a trusted local directory containing `tiktoken.model`, `tokenizer_config.json` and `tokenization_moonshot.py` (loaded as Python code). It checks JSONL, Parquet and Lance conversion, text-only messages and lower-level GrainLoader resume for text and interleaved PNG pretraining (`image_refs` bundles). Grain accepts one user turn with inline Base64 PNG images and a text assistant reply. The standalone Kimi encoder remains text-only. Official pixel preprocessing parity and Kimi model training require separate validation.

[Thinking-2506](https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking-2506/tree/aa1730989e7558695b44ee493623e03bd325a994) For single-turn Grain data checks use `family="kimi_vl_thinking_2506"` and `full_sample`. Manual masking and an empty `message_mask` are the defaults. Use `message_mask={"type_overrides": {"thinking": 0.25}}` for optional thinking before text. Legacy `thinking_scale` is an alternative. Explicit `auto` or combining the two settings is rejected.

```bash
KIMI_VL_TOKENIZER_DIR=/path/to/Kimi-VL-A3B-Thinking-2506 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_grain_kimi_pipeline.py
```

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

stream = StreamConfig(
    local=sys.argv[1],
    stream_id="chat",
    data_type="messages",
    family="kimi_vl",
    tokenizer_name="kimi_vl",
    proportion=1.0,
    add_bos_eos=False,
    pack_strategy=PackStrategy.FULL_SAMPLE,
)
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
        {
            "role": "assistant",
            "blocks": [
                {"type": "text", "text": "4"},
            ],
        },
    ],
}
decode_sample(json.dumps(sample))
hf_messages, weights = normalize_to_hf_messages(sample["messages"], system=sample["system"])
assert weights == [0.0, 0.0, 1.0]
restored = to_ir_messages(hf_messages[1:])
assert [block["type"] for block in restored[-1]["blocks"]] == ["text"]
```

To inspect the training labels, continue with the same `sample` and a local
Kimi-VL tokenizer. At each position you can now compare the input token, its
label and its position within the document.

```python
from transformers import AutoTokenizer
from titaninfra.data.sft.dispatch import tokenize_sample

# Use a reviewed local snapshot. Its tokenizer loads tokenization_moonshot.py.
tokenizer = AutoTokenizer.from_pretrained(
    "/models/Kimi-VL-A3B-Thinking",
    local_files_only=True,
    trust_remote_code=True,
)
encoded = tokenize_sample(sample, tokenizer=tokenizer, family="kimi_vl")
print(encoded.input_ids, encoded.labels, encoded.positions)
```

See the complete [RecordV1/message API reference](docs/en/api.md#grain-cli-and-recordv1-api)
and [Message system guide](docs/en/data.md#message-system-schema) for schemas,
loss weights, history policy, tools, images, validation, and end-to-end usage.

## Public API

### Checkpoint conversion

Pick one direction and a fresh destination. With `task_name=None` this CPT script writes completed steps to `dump_folder/checkpoints`. Preserve the original DCP for optimizer and cursor recovery. Keep the trusted snapshot containing the tokenizer code and vocabulary alongside the export.

```python
from titaninfra import from_hf, to_hf

to_hf(
    dcp_path="/outputs/kimi-cpt/checkpoints/step-1000",
    output_path="/exports/kimi-vl-cpt",
    model_name="kimi_k2_7/Kimi-VL-A3B",
    hf_assets_path="/models/Kimi-VL-A3B-Thinking",
    export_dtype="bfloat16",  # Only the exported weights are rounded. Keep the training DCP.
)

# Independent example: import the original HF weights into a new directory.
from_hf(
    hf_path="/models/Kimi-VL-A3B-Thinking",
    output_path="/exports/kimi-vl-dcp",
    model_name="kimi_k2_7/Kimi-VL-A3B",
)
```

### Tokenizers, model checks and loss curves

The download only fetches tokenizer assets. Point the diagnostic at a full
local model directory and the loss comparison at two existing runs.

```python
from titaninfra import compare_losses, diagnose_hf_checkpoint, download_hf_assets

# This downloads tokenizer assets only. Review custom Python code before loading it.
tokenizer_dir = download_hf_assets(
    "moonshotai/Kimi-VL-A3B-Thinking",
    asset_types="tokenizer",
    additional_patterns=["tiktoken.model", "tokenization_moonshot.py"],
)
# Inspect a separate full local checkpoint.
report = diagnose_hf_checkpoint(
    "/models/Kimi-VL-A3B-Thinking",
    model_name="Kimi-VL-A3B-Thinking",
    verbose=True,
)
# Point each path at a run containing tb/ events or a compatible CSV file.
curves = compare_losses(["/outputs/run-a", "/outputs/run-b"], metric="loss", show=False)
```

### Templates and MoE monitoring

Reuse the `tokenizer` above to check the assistant stop marker. Kimi uses its native encoder. An empty `model_parts` list checks monitor construction only. Collecting routing data requires the actual expert layers.

```python
from titaninfra import MoEBiasSchedule, MoEHealthPlugin
from titaninfra.data.sft.encoders.kimi_vl import KIMI_VL_IM_END_TOKEN_ID

# Check the tokenizer against the stop ID used by both RL examples.
assert tokenizer.convert_tokens_to_ids("<|im_end|>") == KIMI_VL_IM_END_TOKEN_ID == 163586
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

- **Training** supports text, conversations and mixed streams with the in-memory and Grain loaders, checkpoint recovery, monitoring, and supported combinations of FSDP2, TP, CP and EP. See the [model families](#model-families) for the available architectures.
- **RL** includes GRPO, critic-free PPO and synchronous actor-critic PPO. Synchronous multi-turn expert replay can be combined with the value head. The [RL guide](docs/en/rl.md) lists supported models, optimizers and schedules.
- **Limits.** This release excludes pipeline parallelism, disaggregated prefill and decode, and policy lag beyond one update in the pipelined schedule.

## Documentation

- [5D parallelism and memory](docs/en/kimi-vl-5d.md) · [Public API by task](docs/en/public-api.md) · [Training settings](docs/en/training-settings.md) · [RL settings and constraints](docs/en/rl-settings.md)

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
