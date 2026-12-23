# TitanInfra

[简体中文](README.zh-CN.md) · **English** · [BSD 3-Clause](LICENSE) · Install: Python 3.12 / PyTorch 2.16.0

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
| **Data policies** | Local Grain streams, input-token budgets, packing, history policies, optimizer and LR scheduling, and precision control. |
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
│ Grain packing│          │ loss masks   │            │ vLLM rollout │
└──────────────┘          └──────────────┘            └──────────────┘
      └──── unified run logging · metrics export · monitoring · resume ────┘
```

Use compatible weights at each transition. Start SFT from the matching pretrained model and resume each stage from its own committed checkpoint. The Kimi RL example uses its own matching HF weights.

## One API for Pretrain, SFT, and CPT, extended to RL

From the repository root, **prepare data, define streams, run the same API**. The factories below build dense Qwen3-8B recipes with `TrainConfig(data_backend="grain", ...)` and return the model, training settings and `StreamConfig` list. Inspect them before setting local paths and launching training.

```python
from examples.pretrain import build_config as pretrain
from examples.sft import build_config as sft
from examples.api_tour import build_config as cpt

for recipe in (pretrain, sft, cpt):
    model, train, streams = recipe()
    print(model.name, train.data_backend, [(s.local, s.data_type) for s in streams])
```

Pretrain mixes general and code text at 0.7/0.3 by packed row. SFT uses `repeat=3.0` and `full_sample` with no explicit step count. CPT mixes text and messages at 0.7/0.3 by packed row. Streams inherit the model family when omitted. RL uses its own typed recipe and `RLTrainer` below.

Launch pretraining from the repository root. Either input can be local text records or a complete RecordV1 directory. See the [training guide](docs/en/training.md) for stream IDs.

```bash
torchrun --standalone --nproc-per-node=4 examples/pretrain.py --data-a /data/general.jsonl --data-b /data/code.parquet --model-dir /models/Qwen3-8B --output /outputs/pretrain-qwen3-8b
```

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

[API tour](examples/api_tour.py): `python examples/api_tour.py` previews the configuration. Add `--train` to launch CPT. Each input accepts raw records or a complete RecordV1 bundle; see the [training guide](docs/en/training.md) for stream IDs.

```bash
torchrun --standalone --nproc-per-node=4 examples/api_tour.py --train --text /data/raw/pretrain.jsonl --messages /data/raw/sft.parquet --model-dir /models/Qwen3-8B --output /outputs/cpt-qwen3-8b
```
The model list illustrates configuration. [Grain CPT](docs/en/training.md) uses dense Qwen3 Flex with world DP and reads JSONL text and Parquet conversations directly. CPT loads `qwen3/8B` HF weights from `/models/Qwen3-8B`. Set `tokenizer_path` to a compatible fast tokenizer with a valid EOS and a chat template. BOS is optional.

```python
from titaninfra import (
    ModelConfig, TrainConfig, StreamConfig, PackStrategy, Trainer, TrainResult,
    to_hf, from_hf, download_hf_assets, compare_losses, diagnose_hf_checkpoint,
    get_template, list_templates, register_template, MoEHealthPlugin, MoEBiasSchedule,
)
from titaninfra.data.sft.message_converter import normalize_to_hf_messages, to_ir_messages
from titaninfra.rl import GRPOConfig, PPOConfig, RLConfig, RLResult, RLTrainer
from examples.api_tour import HF_CHECKPOINT, MODEL_DEFAULTS, MODEL_NAMES, build_config, convert_records
from examples.rl.kimi_math import make_kimi_math_config

# Define several model families with one shared policy.
models = {name: ModelConfig(name=name, **MODEL_DEFAULTS) for name in MODEL_NAMES}

model, train, streams = build_config()
rich_messages = [{"role": "user", "blocks": [{"type": "text", "text": "Hello"}]}]

# Optional: create two new RecordV1 bundles in an existing directory and verify readback.
# reports = convert_records(streams[0].local, streams[1].local, "/exports")
# assert all(r.same_content and r.same_identity for r in reports)
result: TrainResult = Trainer(model=model, train=train, streams=streams, hf_ckpt_path=HF_CHECKPOINT, task_name="api-tour-cpt")

# Native RL on the same runtime: typed algorithm configs (GRPOConfig/PPOConfig),
# message-native environments, NCCL weight sync, and DCP resume. The recipe
# factory composes the same ModelConfig/TrainConfig sections; full recipes
# live under examples/rl/.
rl_config: RLConfig = make_kimi_math_config(dump_folder="/outputs/rl", ckpt_subdir="ckpt")
rl_result: RLResult = RLTrainer(rl_config, hf_ckpt_path="/models/Kimi-VL-A3B").run()

# Rich blocks <-> Hugging Face message dictionaries.
rich_messages = [
    {"role": "user", "blocks": [{"type": "text", "text": "2+2?"}]},
    {"role": "assistant", "blocks": [{"type": "text", "text": "4"}]},
]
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

Set `StreamConfig.local` to local JSONL, Parquet, Lance or a complete RecordV1 bundle and omit `remote`. Grain reads `text` and `messages` directly. With `add_bos_eos=True`, Qwen3 text streams prepend BOS if defined and append the required EOS once per document. Internal cuts add no markers. Set `False` to omit both.

Use `proportion` with explicit steps, or select finite data with `repeat` or `choose`. Grain’s `grain_budget_policy` requires exact real inputs per update by default (`exact`). For message SFT with fixed steps or finite quotas, see the [cumulative budget examples](docs/en/data.md#choose-a-budget-for-your-data). For fixed-step text pretraining, [`grain_end_policy="cycle"`](docs/en/data.md#cycle-text-streams) fills short rows from the same stream’s next pass. Check actual tokenization and packing on the full split. Grain is the only supported training backend.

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

Start with the [training recipes](recipes/README.md) for a Bash launcher,
annotated Python configs and a walkthrough of offline planning, continued
pretraining, elastic SFT, GRPO, checkpoint recovery and performance comparisons.

Every recipe constructs its frozen configuration on CPU with all required
fields explicit; importing one performs no I/O and starts no training. A real
run needs the referenced data/model assets (and GPUs for RL).

| Recipe | Data and schedule | Run |
|---|---|---|
| [Pretrain](examples/pretrain.py) | Grain reads raw JSONL and Parquet text, `proportion=0.7/0.3` by packed row, hard truncation, 100K steps, bf16 compute with fp32 master/state. See [tokenizer requirements](docs/en/training.md#2-complete-pretrain-recipe). | `python examples/pretrain.py` |
| [SFT](examples/sft.py) | Grain reads local Qwen3 JSONL conversations, `repeat=3.0`, full-sample packing, three epochs, fp32 master/state. [Check the strict budget](docs/en/training.md#3-complete-sft-recipe). | `python examples/sft.py` |
| [Math GRPO](examples/rl/kimi_math.py) | Pinned GSM8K train split, 2-sample groups, token-mean GRPO, vLLM NCCL weight sync, 2 updates. | `RLTrainer(make_kimi_math_config(...)).run()` |
| [OpenMath GRPO 16×16](examples/rl/kimi_openmath16.py) | Fixed-batch 16 prompts × 16 samples, static-disjoint or co-located sleep placement, fixed held-out evaluation. | `RLTrainer(make_kimi_openmath16_config(...)).run()` |
| [PPO](examples/rl/kimi_ppo.py) / [actor-critic PPO](examples/rl/kimi_ppo_critic.py) | Critic-free PPO, or the shared value head with token-level GAE. | `RLTrainer(make_kimi_ppo_config(...)).run()`<br>`RLTrainer(make_kimi_ppo_critic_config(...)).run()` |
| [Tool recipes](examples/rl/kimi_gsm8k_tool.py) | Bounded two-turn tool loops ([kimi_tool_math.py](examples/rl/kimi_tool_math.py), [kimi_search_qa.py](examples/rl/kimi_search_qa.py)). | `RLTrainer(make_kimi_gsm8k_tool_config(...)).run()` |
| [Instruction-following gym](examples/rl/kimi_if.py) | IFEval/MultiIF-compatible rubrics in `rl_gym`. | `RLTrainer(make_kimi_if_config(...)).run()` |
| [Deterministic task gym](examples/rl/kimi_rl_gym.py) | Programmatic `rl_gym` tasks with exact verifiers. | `RLTrainer(make_kimi_rl_gym_config(...)).run()` |

RL is a separate public API (`from titaninfra.rl import RLConfig, RLTrainer, RLResult, GRPOConfig, PPOConfig`) with its own narrow support matrix — see the [RL guide](docs/en/rl.md).

Replace the neutral `/data/...`, `/models/...`, and `/outputs/...` paths first. The [training guide](docs/en/training.md) walks through data conversion, all required fields, launch, checkpoint resume, and HF export.

## Installation

### Elastic Grain

For `data_backend="grain"`, see [RecordV1](docs/en/data.md#recordv1), [local image references](docs/en/data.md#recordv1-image-references) and [static RL tasks](docs/en/rl.md#recordv1-rl).

**Kimi-VL-A3B-Thinking-2506 CPU data check.** From the repository root in a Grain test environment, point this command at a trusted local directory containing `tiktoken.model`, `tokenizer_config.json` and `tokenization_moonshot.py` (loaded as Python code). It checks JSONL, Parquet and Lance conversion, text-only messages and lower-level GrainLoader resume for text and interleaved PNG pretraining (`image_refs` bundles). Grain accepts one user turn with inline Base64 PNG images and a text assistant reply. The standalone Kimi encoder remains text-only. Official pixel preprocessing parity and Kimi model training require separate validation.

[Thinking-2506](https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking-2506/tree/aa1730989e7558695b44ee493623e03bd325a994) For single-turn Grain data checks use `family="kimi_vl_thinking_2506"` and `full_sample`. Manual masking and an empty `message_mask` are the defaults. Use `message_mask={"type_overrides": {"thinking": 0.25}}` for optional thinking before text. Legacy `thinking_scale` is an alternative. Explicit `auto` or combining the two settings is rejected.

```bash
KIMI_VL_TOKENIZER_DIR=/path/to/Kimi-VL-A3B-Thinking-2506 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_grain_kimi_pipeline.py
```

`data_backend="grain"` is the default and only supported training backend. The standard Grain path uses dense Qwen3 or Qwen2.5 with Flex and world DP. See [Grain training layouts and validation scope](docs/en/training.md#grain-cp-sft) for two-rank Qwen3-30B-A3B text pretraining and four experimental CP SFT configurations. Start in the repository root with a separate environment (Python ≥3.11, recommended 3.12, PyTorch 2.16.0). Upstream pins Grain 0.2.18. The script checks the commit and dependency hashes, changes only that pin to 0.2.19 and marks the version `0.2.2+titaninfra.grain019` in a temporary archive. Keep old engine paths off `PYTHONPATH`. Installation needs network access for Git dependencies.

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

Earlier GPU training and resume tests used PyTorch 2.15.0+cu132 and Transformers 5.20.2. Current installs pin PyTorch 2.16.0 and Transformers 5.25.1. Training and resume on these versions require separate validation. We develop TitanInfra on a rolling basis: `open-source` is our public development branch, so pin both its commit and the TorchTitan revision above for reproducible CPU/GPU runs. The README, recipes, and API reference in the same commit are the source of truth.

Root Dockerfile target: CUDA 13.2.2 / PyTorch 2.16.0+cu132 / Transformers 5.25.1 / vLLM 0.35.0 (vLLM built from source against the installed PyTorch).

```bash
git clone https://github.com/zzhaobh/titaninfra.git
cd titaninfra
git checkout open-source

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

### Message structure conversion

**Our Message system is built for training, not just chat formatting.** Native
family encoders, loss masks, history policy, token statistics, and packing share
one contract from raw messages to the training engine.

Convert rich TitanInfra blocks to Hugging Face messages, or back to the rich IR,
without tokenizing or writing bundles:

```python
from titaninfra.data.sft.message_converter import (
    normalize_to_hf_messages,
    to_ir_messages,
)

rich_messages = [
    {"role": "user", "blocks": [{"type": "text", "text": "2+2?"}]},
    {"role": "assistant", "blocks": [{"type": "text", "text": "4"}]},
]
hf_messages, weights = normalize_to_hf_messages(
    rich_messages,
    system="You are a helpful assistant.",
)
rich_messages = to_ir_messages(hf_messages)
```

`normalize_to_hf_messages` returns `(hf_messages, weights)` and preserves tool
calls/results and reasoning fields. `to_ir_messages` restores TitanInfra
`blocks`. The resulting messages can be passed to `tokenize_sample` in a `messages` sample.

See the complete [RecordV1/message API reference](docs/en/api.md#grain-cli-and-recordv1-api)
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

- **Available:** Pretrain, SFT, CPT, native RL (synchronous GRPO and critic-free PPO with single-turn or bounded multi-turn environments, on-policy DCP-save and age-one pipeline schedules, instruction-following and task gyms — pinned `kimi_k2_7/Kimi-VL-A3B` matrix, see the [RL guide](docs/en/rl.md)), text/message streams, Grain, DCP/HF conversion, FSDP2/TP/CP/EP configurations, monitoring, and checkpoint resume.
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
