# TitanInfra

[简体中文](README.zh-CN.md) · **English** · [BSD 3-Clause](LICENSE) · Python 3.12 / PyTorch 2.15 verified

<div align="center">
  <img src="docs/assets/titaninfra-logo.svg" alt="TitanInfra — Full-Stack LM Development" width="440"/>
</div>

**A full-stack LM development framework built around elastic data streams.**

We built TitanInfra to make large-model training data easier to compose, scale, and resume. We build on TorchTitan and unify Pretrain, SFT, CPT, and RL, so you can keep your model and distributed strategy while changing text and message streams, packing, mixing, RL algorithms, and checkpoints. **New in 1.4.0:** the RL module adds actor-critic PPO (shared value head, token-level GAE) and synchronous multi-turn expert replay, including their combination — see the [RL guide](docs/en/rl.md). **New in 1.3.0:** the native message-centric RL module under `titaninfra.rl` grows from synchronous GRPO to bounded multi-turn rollouts, critic-free PPO, on-policy/overlap pipeline schedules, an instruction-following gym, and a standalone CPU environment actor — see the [RL guide](docs/en/rl.md).

## Project goal

We are building TitanInfra from the ground up as a complete LLM training
framework—not a thin wrapper around fine-tuning tools. With TorchTitan as the
distributed runtime, our goal is to take users from **from-scratch pretraining**
through SFT and CPT with one coherent programming model.

| Goal area | What we provide |
|---|---|
| **Distributed data scheduling** | DP-aware sharding, token-aware epoch/step sizing, `proportion`/`repeat`/`choose` mixing, packing, and deterministic resume. |
| **Data policies** | MDS conversion, exact token statistics, two-layer packing, history/turn policies, optimizer and LR scheduling, and precision controls. |
| **Post-training Message system** | Native family encoders, rich message blocks, loss masks, thinking/effort, tools, history, and mixed Pretrain+SFT streams. |
| **MoE and parameter visibility** | Expert utilization, imbalance/dead-expert detection, expert-bias lifecycle, and MoE health metrics. |
| **Model parameter and compute statistics** | Parameter/FLOP estimation, singular-value entropy to observe changes in parameter distributions, MFU/profiling, and operator attribution. |

The full path is **data preparation → model definition → distributed execution →
checkpoint/export → monitoring and diagnosis**. The sections below show the
concrete APIs and recipes rather than treating these as separate products.

## One model, one runtime: the full Pretrain → SFT → RL lifecycle

TitanInfra covers a model's whole development lifecycle. Each stage hands its
checkpoint to the next; the model definition, distributed strategy, checkpoint
format, and monitoring stay identical throughout.

```text
              one ModelConfig · one distributed runtime · one DCP checkpoint format
┌──────────────┐   DCP    ┌──────────────┐   DCP→HF   ┌──────────────┐
│ 1. PRETRAIN  │─────────▶│ 2. SFT       │───────────▶│ 3. RL        │
│ text streams │          │ rich messages│            │ GRPO / PPO   │
│ MDS packing  │          │ loss masks   │            │ vLLM rollout │
└──────────────┘          └──────────────┘            └──────────────┘
      └──── unified run logging · metrics export · monitoring · resume ────┘
```

```python
# 1. Pretrain: text streams → DCP checkpoint.
pretrain = Trainer(model=model, train=train, streams=[pretrain_stream])

# 2. SFT: same model and runtime, warm-started from the pretrain checkpoint.
sft_train = train.model_copy(
    update={"resume_from": "/outputs/pretrain/checkpoints/step-100000"}
)
sft = Trainer(model=model, train=sft_train, streams=[sft_stream])

# 3. RL: export the SFT weights once, then train GRPO against vLLM rollouts.
to_hf("/outputs/sft/checkpoints/step-3000", "/exports/sft-hf", model_name="qwen3/8B")
rl_config = make_kimi_math_config(dump_folder="/outputs/rl", ckpt_subdir="ckpt")
rl_result = RLTrainer(rl_config, hf_ckpt_path="/exports/sft-hf").run()
```

Every stage resumes from its own committed checkpoints as well, so a model can
move pretrain → SFT → RL — and back for another round — without leaving the
framework.

## One API for Pretrain, SFT, and CPT, extended to RL

Our main usability goal is to make training-stage design feel like data design.
Once the runtime and model assets are ready, you can keep the same
`ModelConfig`, distributed strategy, optimizer, and checkpoint workflow. Prepare
the MDS streams, then compose the process you need:

```python
# 1. Pretrain: one or more text streams.
pretrain_stream = StreamConfig(
    local="/data/mds/general/train", tokenizer_name="qwen3",
    data_type="text", proportion=1.0,
)
result = Trainer(model=model, train=train, streams=[pretrain_stream])

# 2. SFT: native rich messages with the same model/runtime configuration.
sft_stream = StreamConfig(
    local="/data/mds/sft/train", tokenizer_name="qwen3",
    data_type="messages", family="qwen3", proportion=1.0,
)
result = Trainer(model=model, train=train, streams=[sft_stream],
                 hf_ckpt_path="/models/Qwen3-8B")

# 3. CPT: mix the two data types in one run—no framework migration.
result = Trainer(
    model=model,
    train=train,
    streams=[
        pretrain_stream.model_copy(update={"proportion": 0.7}),
        sft_stream.model_copy(update={"proportion": 0.3}),
    ],
    hf_ckpt_path="/models/Qwen3-8B",
)

# 4. RL: the same ModelConfig/TrainConfig plus a typed algorithm recipe.
from titaninfra.rl import RLTrainer
from examples.rl.kimi_math import make_kimi_math_config

rl_config = make_kimi_math_config(dump_folder="/outputs/rl", ckpt_subdir="ckpt")
# rl_config composes the same model/train sections with GRPOConfig, a
# message-native environment, rubric, rollout, vLLM weights, and schedule.
result = RLTrainer(rl_config, hf_ckpt_path="/models/Kimi-VL-A3B").run()
```

That is the core workflow: **prepare data, define streams, run the same API**.
Moving from Pretrain to SFT, CPT, or RL does not require a different trainer,
model registry, distributed runtime, or checkpoint format. Initial HF weights
or a resume checkpoint are still supplied when the recipe requires them.

## Native RL: GRPO and PPO on the same runtime

The `titaninfra.rl` module grows RL out of the same distributed runtime instead
of bolting on a separate stack. Environments speak **messages**; a symmetric
pure-Python template system renders the exact token stream for both training
and vLLM inference, so the policy you sample is the policy you train.

| Capability | What you get |
|---|---|
| **Algorithms** | GRPO, critic-free PPO, and actor-critic PPO (shared value head, token-level GAE). Each algorithm ships its own typed config — new algorithms extend the config union instead of forking the trainer. |
| **Rollout & weight sync** | vLLM rollout backend with NCCL weight broadcast, born-fresh checksum verification on every replica, and ULP-level train/inference consistency metrics. |
| **Scheduling** | Synchronous static-disjoint placement, pipelined age-0/age-1 overlap, and **co-located sleep mode**: vLLM level-1 sleep plus trainer memory release time-multiplexes training and rollout on the *same* GPUs — a 16B MoE recipe that OOMs a 4-GPU static split completes two committed updates on the same 4 cards. |
| **Environments & rubrics** | Slime-style function environments, bounded multi-turn tool loops, `rl_gym` (math and IFEval/MultiIF-compatible instruction following), composable rubrics with full reward breakdowns. |
| **Reliability** | DCP checkpoints with committed-barrier resume — a fresh process restores model/optimizer/scheduler/RNG/policy version/data cursor, replays weights to every replica, passes a born-fresh probe, and continues training with closed accepted/excluded/pending counts. Fixed held-out evaluation tracks reward without touching training data. |
| **Observability** | Unified run logging across pretrain/SFT/CPT/RL, metrics export to JSONL/TensorBoard/offline W&B, opt-in resource health (GPU/allocator/vLLM serving), and checkpoint progress heartbeats. |

Validated end to end on **Kimi-VL-A3B (16B MoE), 4 GPUs**: math GRPO with a
fixed held-out set improved mean reward 0.227 → 0.391 over two committed
updates, and a fresh-process resume from the step-2 checkpoint passed weight
replay, born-fresh probes, one more committed update, and checkpoint/held-out
verification (`RESUME_AND_HELDOUT_PASS`). See the [RL guide](docs/en/rl.md) and
[examples/rl](examples/rl) for recipes.

## One Python example: the public API tour

We put the complete, import-safe tour in [examples/api_tour.py](examples/api_tour.py).
The calls below show how the pieces fit together. Run conversion and training
only after preparing the input paths; importing the example itself has no
training or network side effects.

```python
from titaninfra import (
    ModelConfig, TrainConfig, StreamConfig, PackStrategy, Trainer, TrainResult,
    to_hf, from_hf, download_hf_assets, compare_losses, diagnose_hf_checkpoint,
    get_template, list_templates, register_template, MoEHealthPlugin, MoEBiasSchedule,
)
from titaninfra.data.converter import DataConvertConfig, DataConverter, convert_messages_to_mds
from titaninfra.data.sft.message_converter import normalize_to_hf_messages, to_ir_messages
from titaninfra.rl import GRPOConfig, PPOConfig, RLConfig, RLResult, RLTrainer
from examples.api_tour import MODEL_DEFAULTS, MODEL_NAMES
from examples.rl.kimi_math import make_kimi_math_config

# Define several model families with one shared policy.
models = {name: ModelConfig(name=name, **MODEL_DEFAULTS) for name in MODEL_NAMES}

# Mixed Pretrain text + SFT messages (CPT), with 70%/30% proportions.
model = ModelConfig(name="qwen3/debugmodel", **MODEL_DEFAULTS)
train = TrainConfig(
    local_batch_size=1,
    global_batch_size=8,
    seq_len=4096,
    steps=1000,
    optimizer_name="AdamW",
    lr=3e-4,
    beta1=0.9,
    beta2=0.95,
    eps=1e-8,
    weight_decay=0.1,
    optimizer_state_dtype="fp32",
    min_lr_ratio=0.1,
    lr_decay_type="cosine",
    warmup_steps=100,
    max_grad_norm=1.0,
)
streams = [
    StreamConfig(
        local="/data/mds/general/train",
        tokenizer_name="qwen3",
        data_type="text",
        proportion=0.7,
        pack_strategy=PackStrategy.HARD_TRUNCATE,
    ),
    StreamConfig(
        local="/data/mds/sft/train",
        tokenizer_name="qwen3",
        data_type="messages",
        family="qwen3",
        proportion=0.3,
        pack_strategy=PackStrategy.FULL_SAMPLE,
    ),
]
rich_messages = [{"role": "user", "blocks": [{"type": "text", "text": "Hello"}]}]

# MDS conversion for text and rich messages.
DataConverter(DataConvertConfig(
    source="/data/raw/pretrain.jsonl", output="/data/mds/general/train",
    tokenizer_path="/models/Qwen3-8B", tokenizer_name="qwen3", num_shards=16,
)).convert()
convert_messages_to_mds(
    source="/data/raw/sft.jsonl", output="/data/mds/sft/train",
    tokenizer_path="/models/Qwen3-8B", tokenizer_name="qwen3", family="qwen3",
)

# Train after MDS and model assets are ready.
result: TrainResult = Trainer(
    model=model, train=train, streams=streams, hf_ckpt_path="/models/Qwen3-8B"
)

# Native RL on the same runtime: typed algorithm configs (GRPOConfig/PPOConfig),
# message-native environments, NCCL weight sync, and DCP resume. The recipe
# factory composes the same ModelConfig/TrainConfig sections; full recipes
# live under examples/rl/.
rl_config: RLConfig = make_kimi_math_config(dump_folder="/outputs/rl", ckpt_subdir="ckpt")
rl_result: RLResult = RLTrainer(rl_config, hf_ckpt_path="/models/Kimi-VL-A3B").run()

# Rich blocks <-> Hugging Face message dictionaries.
hf_messages, weights = normalize_to_hf_messages(rich_messages, system="Be helpful.")
rich_messages = to_ir_messages(hf_messages)

# DCP <-> Hugging Face checkpoints.
dcp_path = "/outputs/run/checkpoints/step-1000"
output_path = "/exports/qwen3-8b"
hf_path = "/models/Qwen3-8B"
to_hf(dcp_path, output_path, model_name="qwen3/8B", hf_assets_path="/models/Qwen3-8B")
dcp_output_path = "/outputs/qwen3-8b-dcp"
from_hf(hf_path, dcp_output_path, model_name="qwen3/8B")

# Assets, diagnostics, templates, and MoE monitoring.
model_dir = download_hf_assets("Qwen/Qwen3-8B", asset_types="tokenizer")
diagnose_hf_checkpoint(model_dir, verbose=True)
compare_losses(["/outputs/run-a", "/outputs/run-b"], show=False)
register_template(get_template("qwen3"))
print(list_templates())
health = MoEHealthPlugin(model_parts=[])
bias_schedule = MoEBiasSchedule(calibration_steps=100)
```

The full file also includes the exact `TrainConfig`, native `decode_sample` and
`tokenize_sample` usage, and side-effect-free `main()` for configuration checks.

## Elastic data pipeline

“Elastic” describes data composition, sequence packing, shard utilization, and resumable scaling—not automatic cluster resizing.

```text
JSONL / Parquet
      │
      ▼
DataConverter / convert_messages_to_mds
      │  MDS shards + stream_stats.json
      ▼
Per-stream StreamingDataset
      │  token-aware epoch sizing + DP-aware sharding
      ▼
Packing: hard_truncate / sentence_boundary / full_sample / no_pack
      │
      ▼
Mixing: proportion / repeat / choose
      │
      ▼
Trainer → DCP checkpoints → resume or HF export
```

| Layer | What TitanInfra provides |
|---|---|
| **Per-stream conversion** | Balanced MDS shards, exact token counts, `stream_stats.json`, and resumable conversion. |
| **Two-layer packing** | Offline shard balancing followed by runtime sequence packing with explicit document boundaries. |
| **Token-aware scheduling** | Epoch sizes and total steps use real token statistics and packing-efficiency estimates. |
| **Three mixing modes** | `proportion` for token-weighted Pretrain, `repeat` for epoch-based SFT/CPT, and `choose` for exact sample counts. |
| **DP-aware sharding** | Every data-parallel rank receives a deterministic shard; TP/CP peers share the same DP column. |
| **Remote + local streams** | MDS can stream from shared storage into per-node local caches. |
| **Checkpoint continuity** | DCP resume preserves model, optimizer, scheduler, and dataloader state without an HF round trip. |

See the [data pipeline guide](docs/en/data.md) for schemas, conversion APIs, packing constraints, and scheduling combinations.

## Repository map

We organize the repository around data streams. Use this map to find the right
entry point instead of reading the whole tree first.

| Area | What it does | Main entry points |
|---|---|---|
| **Configuration** | Pydantic model, training, and stream configs with explicit algorithm fields. | `titaninfra/config/`, [Configuration reference](docs/en/config.md) |
| **MDS conversion** | Converts JSONL/Parquet into balanced MDS shards and exact `stream_stats.json`. | `titaninfra/data/converter.py`, `recompute_stats.py`, [Conversion APIs](docs/en/api.md#mds-conversion-apis) |
| **Runtime data pipeline** | MDS loading, token-aware epoch sizing, packing, mixing, and DP-aware sharding. | `streaming_dataset.py`, `packer.py`, `token_estimator.py` |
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

Family support is configuration-specific; this table is a navigation guide, not a
claim that every parallel/kernel combination is validated for every family.

| Family | Architecture and typical use |
|---|---|
| **Qwen3** | Dense and MoE GQA models with native Qwen3 messages and thinking/history support. |
| **Qwen2.5** | Dense GQA with QKV biases, FSDP2, and native messages. |
| **Llama3** | Dense GQA, position-aware document masks, and native messages. |
| **DeepSeek V3** | MLA + MoE, group-limited routing, shared experts, and Kimi/Moonlight variants. |
| **DeepSeek V4** | CSA/HCA compressed attention, MoE, MTP/hyper-connections, and custom gather kernels. |
| **GPT-OSS** | Attention-sink and MoE variants, Harmony/native messages, and reasoning effort. |
| **Gemma4** | Sliding/full hybrid attention, parallel MLP+MoE, GELU experts, and weight tying. |
| **Qwen3.5** | GatedDeltaNet/full-attention hybrid decoder, vision encoder, MRoPE, and multimodal training. |
| **Kimi-VL** | MoonViT vision tower + projector + DeepSeek-V3 language tower. |
| **[Inkling 2 Mini](docs/en/training.md#inkling-2-mini)** | `inkling2_loop/Mini`: three shared-core passes, 128 experts with top-8 routing, text pretraining and text/image SFT. |
| **TorchTitan fallback** | Additional families such as Llama4 and Kimi K2.7/Kimi-VL through upstream registries. |

## Custom GPU kernels

We also maintain custom GPU kernels for selected compressed-attention, vision,
and MoE operations. These paths are designed to improve performance on supported
GPUs while preserving the standard implementations for other backends. See
`titaninfra/kernels/` and the model-specific configuration before enabling an
optimized path.

## Complete recipes

Every recipe constructs its frozen configuration on CPU with all required
fields explicit; importing one performs no I/O and starts no training. A real
run needs the referenced data/model assets (and GPUs for RL).

| Recipe | Data and schedule | Run |
|---|---|---|
| [Pretrain](examples/pretrain.py) | Two text MDS streams, `proportion=0.7/0.3`, hard truncation, 100K steps, bf16 compute with fp32 master/state. | `python examples/pretrain.py` |
| [SFT](examples/sft.py) | Native Qwen3 message encoding, `repeat=3.0`, full-sample packing, three epochs, fp32 master/state. | `python examples/sft.py` |
| [Math GRPO](examples/rl/kimi_math.py) | Pinned GSM8K train split, 2-sample groups, token-mean GRPO, vLLM NCCL weight sync, 2 updates. | `RLTrainer(make_kimi_math_config(...)).run()` |
| [OpenMath GRPO 16×16](examples/rl/kimi_openmath16.py) | Fixed-batch 16 prompts × 16 samples, static-disjoint or co-located sleep placement, fixed held-out evaluation. | `RLTrainer(make_kimi_openmath16_config(...)).run()` |
| [PPO](examples/rl/kimi_ppo.py) / [actor-critic PPO](examples/rl/kimi_ppo_critic.py) | Critic-free PPO, or the shared value head with token-level GAE. | `RLTrainer(make_kimi_ppo_config(...)).run()`<br>`RLTrainer(make_kimi_ppo_critic_config(...)).run()` |
| [Tool recipes](examples/rl/kimi_gsm8k_tool.py) | Bounded two-turn tool loops ([kimi_tool_math.py](examples/rl/kimi_tool_math.py), [kimi_search_qa.py](examples/rl/kimi_search_qa.py)). | `RLTrainer(make_kimi_gsm8k_tool_config(...)).run()` |
| [Instruction-following gym](examples/rl/kimi_if.py) | IFEval/MultiIF-compatible rubrics in `rl_gym`. | `RLTrainer(make_kimi_if_config(...)).run()` |
| [Deterministic task gym](examples/rl/kimi_rl_gym.py) | Programmatic `rl_gym` tasks with exact verifiers. | `RLTrainer(make_kimi_rl_gym_config(...)).run()` |

RL is a separate public API (`from titaninfra.rl import RLConfig, RLTrainer, RLResult, GRPOConfig, PPOConfig`) with its own narrow support matrix — see the [RL guide](docs/en/rl.md).

Replace the neutral `/data/...`, `/models/...`, and `/outputs/...` paths first. The [training guide](docs/en/training.md) walks through data conversion, all required fields, launch, checkpoint resume, and HF export.

## Installation

For the Ascend NPU platform, follow the [experimental deployment guide](docs/en/ascend.md).
It covers the required compatibility patches and a two-step training check on two NPUs with synthetic data.

The verified training environment is **Python 3.12 + PyTorch 2.15**. We develop TitanInfra on a rolling basis: `open-source` is our public development branch, so pin both its commit and the TorchTitan revision below for reproducible CPU/GPU runs. The README, recipes, and API reference in the same commit are the source of truth.

```bash
git clone https://github.com/zzhaobh/titaninfra.git
cd titaninfra
git checkout open-source

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Install TitanInfra's core dependencies.
python -m pip install -r requirements.txt

# Install the verified public TorchTitan runtime.
git clone https://github.com/pytorch/torchtitan.git ../torchtitan
git -C ../torchtitan checkout 3f967b109edc0c3653fd5a7c82152636a0cb6cdd
python -m pip install --no-deps -e ../torchtitan

# Install MosaicML Streaming from source, avoiding its legacy Transformers<5 cap.
git clone --depth 1 https://github.com/mosaicml/streaming.git ../streaming
(cd ../streaming && git fetch --depth 1 origin 1381ca1213fc95b6573efb44e5ec9f85c765ce1c \
  && git checkout --detach FETCH_HEAD \
  && python -m pip install --no-build-isolation --no-deps .)

# Install TitanInfra without replacing the pinned engine.
python -m pip install --no-deps -e ".[data]"
python -c "from titaninfra import Trainer, ModelConfig, TrainConfig, StreamConfig; print('OK')"
```

Dependency responsibilities:

- `requirements.txt`: PyTorch 2.15, configuration/validation, Transformers, TorchData, Parquet, and the core data runtime. MosaicML Streaming is installed from source as shown above.
- `.[data]`: the matching MDS/data optional dependencies for an editable install without replacing the pinned engine.
- `requirements-dev.txt`: test, lint, packaging, and multimodal/Lance fixtures; use `.[data,dev]` for the equivalent editable-install extras.
- GPU: install the CUDA-enabled PyTorch 2.15 build appropriate for your platform, then check `python -c "import torch; print(torch.cuda.is_available())"` before training.

For development, use `python -m pip install -r requirements-dev.txt` and see the [development guide](docs/en/development.md).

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
pinned engine. Mount your own datasets, model assets, and output directories;
they are not copied into the image. On Apple Silicon, add
`--platform=linux/amd64` to `docker build` and `docker run` because NVIDIA's
CUDA/cuDNN images target amd64.

### Full upstream GPU environment

For the complete upstream dependency stack, use
[docker/titaninfra-full.Dockerfile](docker/titaninfra-full.Dockerfile). It keeps
the full CUDA 13.2.1/cuDNN environment: PyTorch 2.15, DeepEP, FlashMLA, vLLM,
MosaicML Streaming, multimodal libraries, profiling tools, and runtime checks.
The root `Dockerfile` remains the smaller standard environment.

```bash
docker build -f docker/titaninfra-full.Dockerfile -t titaninfra:full .
docker run --rm --gpus all -it \
  -v "$PWD:/workspace" -v /data:/data -v /models:/models -v /outputs:/outputs \
  titaninfra:full
```

Mount the source checkout and model/data assets at runtime; they are not copied
into the image. No prebuilt image is published by this repository.

## MDS and Message conversion APIs

Pretrain text conversion:

```python
from titaninfra.data.converter import DataConvertConfig, DataConverter

config = DataConvertConfig(
    source="/data/raw/pretrain.jsonl",
    output="/data/mds/general/train",
    tokenizer_path="/models/Qwen3-8B",
    tokenizer_name="qwen3",
    text_key="text",
    num_shards=16,
)
DataConverter(config).convert()
```

SFT message conversion uses the same native encoder as training, so token counts and runtime loss masks share one implementation:

```python
from titaninfra.data.converter import convert_messages_to_mds

convert_messages_to_mds(
    source="/data/raw/sft.jsonl",
    output="/data/mds/sft/train",
    tokenizer_path="/models/Qwen3-8B",
    tokenizer_name="qwen3",
    family="qwen3",
    num_shards=16,
    overwrite=True,
)
```

### Message structure conversion

**Our Message system is built for training, not just chat formatting.** Native
family encoders, loss masks, history policy, token statistics, and packing share
one contract from raw messages to the training engine.

Convert rich TitanInfra blocks to Hugging Face messages, or back to the rich IR,
without tokenizing or writing MDS:

```python
from titaninfra.data.sft.message_converter import (
    normalize_to_hf_messages,
    to_ir_messages,
)

hf_messages, weights = normalize_to_hf_messages(
    rich_messages,
    system="You are a helpful assistant.",
)
rich_messages = to_ir_messages(hf_messages)
```

`normalize_to_hf_messages` returns `(hf_messages, weights)` and preserves tool
calls/results and reasoning fields. `to_ir_messages` restores TitanInfra
`blocks`. The resulting messages can be passed to `convert_messages_to_mds` or
`tokenize_sample`.

See the complete [MDS/message API reference](docs/en/api.md#mds-conversion-apis)
and [Message system guide](docs/en/data.md#message-system-schema) for schemas,
loss weights, history policy, tools, images, validation, and end-to-end usage.

## Public API

```python
from titaninfra import (
    ModelConfig, TrainConfig, StreamConfig, PackStrategy,
    Trainer, TrainResult,
    to_hf, from_hf,
    download_hf_assets, compare_losses, diagnose_hf_checkpoint,
    get_template, list_templates, register_template,
    MoEHealthPlugin, MoEBiasSchedule,
)
```

`ModelConfig`, `TrainConfig`, and `StreamConfig` deliberately make algorithm-defining fields explicit. This prevents a recipe from silently depending on hidden optimizer, precision, attention, or warmup defaults. See the [API reference](docs/en/api.md).

## Current scope and future direction

- **Available:** Pretrain, SFT, CPT, native RL (synchronous GRPO and critic-free PPO with single-turn or bounded multi-turn environments, on-policy DCP-save and age-one pipeline schedules, instruction-following and task gyms — pinned `kimi_k2_7/Kimi-VL-A3B` matrix, see the [RL guide](docs/en/rl.md)), text/message streams, MDS conversion, DCP/HF conversion, FSDP2/TP/CP/EP configurations, monitoring, and checkpoint resume.
- **Model registry:** Qwen3, Qwen2.5, Llama3, DeepSeek V3/V4, GPT-OSS, Gemma4, Qwen3.5, Kimi-VL, and Inkling 2 Mini configurations, with TorchTitan fallback for additional families.
- **Not in this release:** Pipeline Parallelism is outside the current supported scope. For RL: actor-critic PPO (GAE/value models), multi-turn expert replay, prefill/decode disaggregation, policy age beyond the bounded age-one schedule, and models or optimizers outside the RL support matrix are not included.

## Documentation

- [Architecture guide](docs/en/architecture.md)
- [Research and design rationale](docs/en/research.md)
- [API reference](docs/en/api.md)
- [Configuration reference](docs/en/config.md)
- [Message system specification](docs/en/message-system.md)
- [Data pipeline and formats](docs/en/data.md)
- [Training and complete recipes](docs/en/training.md)
- [Native RL (GRPO/PPO) guide](docs/en/rl.md)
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
