# TitanInfra

**简体中文** · [English](README.md) · [BSD 3-Clause](LICENSE) · 已验证 Python 3.12 / PyTorch 2.15

<div align="center">
  <img src="docs/assets/titaninfra-logo.svg" alt="TitanInfra — 全栈 LM 模型开发" width="440"/>
</div>

**以弹性数据流为核心的全栈 LM 模型开发框架。**

我们做 TitanInfra，是为了让大模型训练数据更容易组合、扩展和恢复。我们基于 TorchTitan 统一 Pretrain、SFT、CPT 和 RL，让你可以保留模型与分布式策略，灵活调整文本流、消息流、packing、混合方式、RL 算法和 checkpoint。**1.4.0 新增：** RL 模块新增 actor-critic PPO（共享 value head、token 级 GAE）与同步多轮 expert replay，以及二者的组合——见 [RL 指南](docs/zh-CN/rl.md)。**1.3.0 新增：** `titaninfra.rl` 下的原生、以 message 为核心的 RL 模块从同步 GRPO 扩展到有界多轮 rollout、critic-free PPO、on-policy/重叠流水线调度、指令遵循 gym 和独立 CPU 环境 actor——见 [RL 指南](docs/zh-CN/rl.md)。

## 项目目标

我们要把 TitanInfra 从零构建成一个完整的 LLM 训练框架，而不是微调工具的
薄封装。我们以 TorchTitan 作为分布式运行时，目标是让用户从**随机初始化
预训练（from-scratch pretraining）**开始，在同一套编程模型中完成 SFT 和 CPT。

| 目标领域 | 我们提供的能力 |
|---|---|
| **分布式数据调度** | DP 感知分片、token-aware epoch/step sizing、`proportion`/`repeat`/`choose` 混合、packing 和确定性恢复。 |
| **数据策略** | MDS 转换、精确 token 统计、两层 packing、history/turn 策略、优化器与 LR 调度、精度控制。 |
| **后训练 Message 系统** | 原生 family encoder、rich message blocks、loss mask、thinking/effort、tools、history，以及 Pretrain+SFT 混合流。 |
| **MoE 与参数可视化** | Expert 利用率、不均衡/dead-expert 检测、expert-bias 生命周期和 MoE 健康指标。 |
| **模型参数与计算统计** | 参数量/FLOP 估算、通过奇异值熵观察参数分布变化、MFU/profiling 和算子归因。 |

完整链路是 **数据准备 → 模型定义 → 分布式执行 → checkpoint/export →
监控与诊断**。下面的章节会用具体 API 和 recipe 展示这些能力，而不是把它们
拆成彼此独立的产品。

## 一个模型、一套运行时：Pretrain → SFT → RL 全生命周期

TitanInfra 覆盖模型的完整开发周期。每个阶段把 checkpoint 交给下一阶段；
模型定义、分布式策略、checkpoint 格式与监控自始至终保持一致。

```text
              同一 ModelConfig · 同一分布式运行时 · 同一 DCP checkpoint 格式
┌──────────────┐   DCP    ┌──────────────┐   DCP→HF   ┌──────────────┐
│ 1. PRETRAIN  │─────────▶│ 2. SFT       │───────────▶│ 3. RL        │
│ 文本流        │          │ 富消息        │            │ GRPO / PPO   │
│ MDS packing  │          │ loss masks   │            │ vLLM rollout │
└──────────────┘          └──────────────┘            └──────────────┘
      └──── 统一 run 日志 · 指标导出 · 监控 · resume ────┘
```

```python
# 1. Pretrain：文本流 → DCP checkpoint。
pretrain = Trainer(model=model, train=train, streams=[pretrain_stream])

# 2. SFT：同一模型与运行时，从 pretrain checkpoint 热启动。
sft_train = train.model_copy(
    update={"resume_from": "/outputs/pretrain/checkpoints/step-100000"}
)
sft = Trainer(model=model, train=sft_train, streams=[sft_stream])

# 3. RL：导出一次 SFT 权重，然后基于 vLLM rollout 训练 GRPO。
to_hf("/outputs/sft/checkpoints/step-3000", "/exports/sft-hf", model_name="qwen3/8B")
rl_config = make_kimi_math_config(dump_folder="/outputs/rl", ckpt_subdir="ckpt")
rl_result = RLTrainer(rl_config, hf_ckpt_path="/exports/sft-hf").run()
```

每个阶段也都可以从自己的 committed checkpoint 恢复，模型因此可以在
pretrain → SFT → RL 之间流转——需要时还能回到上一阶段再来一轮——全程
不离开框架。

## 一套 API 定义 Pretrain、SFT 和 CPT，并扩展到 RL

我们的核心易用性目标是：**设计训练流程就像设计数据流程一样自然。**
运行时和模型资产准备好之后，你可以保留同一份 `ModelConfig`、分布式策略、
优化器和 checkpoint 工作流，只需准备 MDS 数据并组合需要的 streams：

```python
# 1. Pretrain：一路或多路文本流。
pretrain_stream = StreamConfig(
    local="/data/mds/general/train", tokenizer_name="qwen3",
    data_type="text", proportion=1.0,
)
result = Trainer(model=model, train=train, streams=[pretrain_stream])

# 2. SFT：原生 rich messages，模型和运行时配置保持不变。
sft_stream = StreamConfig(
    local="/data/mds/sft/train", tokenizer_name="qwen3",
    data_type="messages", family="qwen3", proportion=1.0,
)
result = Trainer(model=model, train=train, streams=[sft_stream],
                 hf_ckpt_path="/models/Qwen3-8B")

# 3. CPT：在同一次训练中混合两种数据类型，无需迁移框架。
result = Trainer(
    model=model,
    train=train,
    streams=[
        pretrain_stream.model_copy(update={"proportion": 0.7}),
        sft_stream.model_copy(update={"proportion": 0.3}),
    ],
    hf_ckpt_path="/models/Qwen3-8B",
)
# 4. RL：同一套 ModelConfig/TrainConfig，加上 typed 算法 recipe。
from titaninfra.rl import RLTrainer
from examples.rl.kimi_math import make_kimi_math_config

rl_config = make_kimi_math_config(dump_folder="/outputs/rl", ckpt_subdir="ckpt")
# rl_config 在相同 model/train 之上组合 GRPOConfig、message 原生环境、
# rubric、rollout、vLLM 权重同步与调度。
result = RLTrainer(rl_config, hf_ckpt_path="/models/Kimi-VL-A3B").run()
```

核心工作流就是：**准备数据、定义 streams、调用同一套 API**。从 Pretrain
迁移到 SFT、CPT 或 RL，不需要更换 Trainer、模型注册、分布式运行时或
checkpoint 格式。Recipe 需要时，仍应提供初始 HF 权重或 resume checkpoint。

## 原生 RL：同一运行时上的 GRPO 与 PPO

`titaninfra.rl` 模块从同一套分布式运行时生长出 RL 能力，而不是外挂一套独立
技术栈。环境侧只讲 **message**；对称的纯 Python 模板系统为训练和 vLLM 推理
渲染完全一致的 token 流——你采样的策略就是你在训练的策略。

| 能力 | 说明 |
|---|---|
| **算法** | GRPO、无 critic 的 PPO、actor-critic PPO（共享 value head、token 级 GAE）。每种算法有独立的 typed config——新算法扩展 config union，而不是分叉 trainer。 |
| **Rollout 与权重同步** | vLLM rollout 后端，NCCL 权重广播，每个 replica 的 born-fresh checksum 校验，以及 ULP 级训推一致性指标。 |
| **调度** | 同步 static-disjoint 放置、pipelined age-0/age-1 重叠，以及**同卡 sleep 模式**：vLLM level-1 睡眠 + trainer 显存释放，让训练与 rollout 在*同一批* GPU 上时间复用——一个在 4 卡静态切分下 OOM 的 16B MoE 配方，同 4 卡即可完成两次 committed update。 |
| **环境与 rubric** | slime 风格函数环境、有界多轮工具循环、`rl_gym`（数学与 IFEval/MultiIF 兼容的指令遵循）、可组合 rubric 与完整 reward 分解。 |
| **可靠性** | DCP checkpoint 与 committed-barrier resume——新进程恢复模型/optimizer/scheduler/RNG/policy version/数据游标，向每个 replica 重放权重，通过 born-fresh 探针后继续训练，accepted/excluded/pending 计数闭包。固定 held-out 评估在不接触训练数据的情况下追踪 reward。 |
| **可观测性** | pretrain/SFT/CPT/RL 统一 run 日志，指标导出 JSONL/TensorBoard/offline W&B，opt-in 资源健康（GPU/allocator/vLLM serving），checkpoint 进度心跳。 |

已在 **Kimi-VL-A3B（16B MoE）、4 GPUs** 上完成端到端验证：数学 GRPO 在固定
held-out 集上两次 committed update 将 mean reward 从 0.227 提升到 0.391；
从 step-2 checkpoint 全新进程 resume 通过权重重放、born-fresh 探针、再一次
committed update 与 checkpoint/held-out 验收（`RESUME_AND_HELDOUT_PASS`）。
详见 [RL 指南](docs/zh-CN/rl.md)与 [examples/rl](examples/rl)。

## 一个 Python 示例看遍公开 API

我们把完整、可安全导入的示例放在 [examples/api_tour.py](examples/api_tour.py)。
下面的调用展示各组件如何配合。请先准备好输入路径，再执行转换和训练；
仅导入示例不会启动训练或访问网络。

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

# 用同一套策略定义多个模型家族。
models = {name: ModelConfig(name=name, **MODEL_DEFAULTS) for name in MODEL_NAMES}

# 混合 Pretrain 文本流 + SFT 消息流（CPT），比例 70%/30%。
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

# 文本与 rich message 的 MDS 转换。
DataConverter(DataConvertConfig(
    source="/data/raw/pretrain.jsonl", output="/data/mds/general/train",
    tokenizer_path="/models/Qwen3-8B", tokenizer_name="qwen3", num_shards=16,
)).convert()
convert_messages_to_mds(
    source="/data/raw/sft.jsonl", output="/data/mds/sft/train",
    tokenizer_path="/models/Qwen3-8B", tokenizer_name="qwen3", family="qwen3",
)

# MDS 和模型资产准备好之后再训练。
result: TrainResult = Trainer(
    model=model, train=train, streams=streams, hf_ckpt_path="/models/Qwen3-8B"
)

# 同一运行时上的原生 RL：typed 算法配置（GRPOConfig/PPOConfig）、message
# 原生环境、NCCL 权重同步与 DCP resume。recipe 工厂在相同
# ModelConfig/TrainConfig 之上组合；完整 recipe 见 examples/rl/。
rl_config: RLConfig = make_kimi_math_config(dump_folder="/outputs/rl", ckpt_subdir="ckpt")
rl_result: RLResult = RLTrainer(rl_config, hf_ckpt_path="/models/Kimi-VL-A3B").run()

# Rich blocks <-> Hugging Face messages。
hf_messages, weights = normalize_to_hf_messages(rich_messages, system="Be helpful.")
rich_messages = to_ir_messages(hf_messages)

# DCP <-> Hugging Face checkpoint。
dcp_path = "/outputs/run/checkpoints/step-1000"
output_path = "/exports/qwen3-8b"
hf_path = "/models/Qwen3-8B"
to_hf(dcp_path, output_path, model_name="qwen3/8B", hf_assets_path="/models/Qwen3-8B")
dcp_output_path = "/outputs/qwen3-8b-dcp"
from_hf(hf_path, dcp_output_path, model_name="qwen3/8B")

# 模型资产、诊断、模板和 MoE 监控。
model_dir = download_hf_assets("Qwen/Qwen3-8B", asset_types="tokenizer")
diagnose_hf_checkpoint(model_dir, verbose=True)
compare_losses(["/outputs/run-a", "/outputs/run-b"], show=False)
register_template(get_template("qwen3"))
print(list_templates())
health = MoEHealthPlugin(model_parts=[])
bias_schedule = MoEBiasSchedule(calibration_steps=100)
```

完整文件还包含精确的 `TrainConfig`、原生 `decode_sample` 和
`tokenize_sample` 用法，以及无副作用的 `main()` 配置检查。

## 弹性数据管道

这里的“弹性”指数据组合、序列打包、分片利用率和可恢复的扩展能力，不是自动增减集群节点。

```text
JSONL / Parquet
      │
      ▼
DataConverter / convert_messages_to_mds
      │  MDS 分片 + stream_stats.json
      ▼
每个流独立的 StreamingDataset
      │  基于 token 的 epoch 估算 + DP 感知分片
      ▼
打包：hard_truncate / sentence_boundary / full_sample / no_pack
      │
      ▼
混合：proportion / repeat / choose
      │
      ▼
Trainer → DCP checkpoint → 恢复训练或导出 HF
```

| 层级 | TitanInfra 提供的能力 |
|---|---|
| **逐流转换** | 均衡 MDS 分片、精确 token 统计、`stream_stats.json` 和可恢复转换。 |
| **两层打包** | 离线 shard 均衡与运行时序列打包分层处理，显式保留文档边界。 |
| **基于 token 的调度** | 使用真实 token 统计与 packing 效率估算 epoch size 和总步数。 |
| **三种混合模式** | `proportion` 用于按 token 比例预训练，`repeat` 用于按轮次 SFT/CPT，`choose` 用于精确样本数。 |
| **DP 感知分片** | 每个数据并行 rank 获得确定性分片，TP/CP 同行共享同一 DP 数据列。 |
| **远程 + 本地流** | MDS 可从共享存储流式进入每个节点的本地缓存。 |
| **Checkpoint 连续性** | DCP 恢复保留模型、优化器、调度器和 dataloader 状态，无需经过 HF 往返转换。 |

数据 schema、转换 API、packing 限制与调度组合见[数据管道指南](docs/zh-CN/data.md)。

## 仓库模块地图

我们以数据流为中心组织仓库。先看这张地图，就能快速找到入口，不必从
整个源码树开始阅读。

| 模块 | 作用 | 主要入口 |
|---|---|---|
| **配置系统** | Pydantic 模型、训练和流配置，算法字段显式声明。 | `titaninfra/config/`、[配置参考](docs/zh-CN/config.md) |
| **MDS 转换** | 将 JSONL/Parquet 转为均衡 MDS shard 和精确 `stream_stats.json`。 | `titaninfra/data/converter.py`、`recompute_stats.py`、[转换 API](docs/zh-CN/api.md#mds-格式转换-api) |
| **运行时数据管道** | MDS 加载、token-aware epoch sizing、packing、混合和 DP 感知分片。 | `streaming_dataset.py`、`packer.py`、`token_estimator.py` |
| **Message 系统** | 训练原生 rich blocks、loss mask、history policy、thinking/effort、tools 和 HF/IR 转换。 | `data/schema.py`、`sft/dispatch.py`、`sft/message_converter.py`、[Message 完整规范](docs/zh-CN/message-system.md) |
| **多模态数据** | Lance/图像解码、patch/token 估算、decode pool 和多模态 collate。 | `titaninfra/data/multimodal/` |
| **训练引擎** | Pretrain、SFT、CPT 共用一套模型、优化器、checkpoint 和 data-loader 装配。 | `titaninfra/trainer.py`、`engine/pretrain.py`、`engine/train_step.py` |
| **RL 训练** | 原生、以 message 为核心的 GRPO 与 critic-free PPO：类型化 recipe、函数/消息环境的有界多轮 rollout、指令遵循与任务 gym、Monarch + vLLM rollout、NCCL 权重发布、committed-barrier DCP 恢复，以及 on-policy DCP-save / age-one 流水线调度。 | `titaninfra/rl/`、[RL 指南](docs/zh-CN/rl.md) |
| **模型注册** | 家族配置、attention/model 实现、sharding 和 HF/DCP adapter。 | `titaninfra/models/`、`engine/pretrain.py::_load_model_spec` |
| **分布式运行时** | FSDP2/HSDP、TP/CP/EP 声明、编译和上游兼容层。 | `titaninfra/distributed/` |
| **自研 kernels** | 可选 GPU kernel，提供注册、接入、parity 校验和回退路径。 | `titaninfra/kernels/` |
| **优化器** | Muon、Muon+AdamW 混合优化器、参数组和 QK-Clip。 | `titaninfra/optimizers/` |
| **监控** | MoE 健康度、辅助负载均衡和奇异值熵。 | `titaninfra/monitoring/` |
| **Profiling** | torch.profiler、trace 分析和算子效率归因。 | `titaninfra/profiling/` |
| **Checkpoint 转换** | 通过家族 state-dict adapter 在 DCP 与 HF safetensors 之间转换。 | `titaninfra/convert.py` |
| **工具** | 资产下载、HF 诊断、loss 对比和训练检查。 | `titaninfra/tools/` |
| **通用工具** | resume、WandB、metrics plugin 和 NEFTune。 | `titaninfra/utils/` |
| **示例与脚本** | API tour、Pretrain/SFT recipe、转换、检查和启动工具。 | `examples/`、`scripts/` |
| **测试与 fixture** | CPU/GPU 回归、原生 encoder oracle、调度和 release 检查。 | `tests/`、[开发指南](docs/zh-CN/development.md) |

### 模型家族

下表用于导航，不表示每个家族的所有并行/kernel 组合都已验证。具体能力
以对应配置和测试为准。

| 家族 | 架构与典型用途 |
|---|---|
| **Qwen3** | Dense 和 MoE GQA，支持原生 Qwen3 messages 与 thinking/history。 |
| **Qwen2.5** | 带 QKV bias 的 Dense GQA，支持 FSDP2 和原生 messages。 |
| **Llama3** | Dense GQA、position-aware 文档 mask 和原生 messages。 |
| **DeepSeek V3** | MLA + MoE、分组路由、shared experts，以及 Kimi/Moonlight 变体。 |
| **DeepSeek V4** | CSA/HCA 压缩注意力、MoE、MTP/hyper-connections 和自研 gather kernels。 |
| **GPT-OSS** | Attention-sink 与 MoE 变体、Harmony/native messages 和 reasoning effort。 |
| **Gemma4** | Sliding/full 混合注意力、并行 MLP+MoE、GELU experts 和 weight tying。 |
| **Qwen3.5** | GatedDeltaNet/full-attention 混合 decoder、vision encoder、MRoPE 和多模态训练。 |
| **Kimi-VL** | MoonViT 视觉塔 + projector + DeepSeek-V3 语言塔。 |
| **[Inkling 2 Mini](docs/zh-CN/training.md#inkling-2-mini)** | `inkling2_loop/Mini`：共享核心循环三轮，128 个专家选 8，支持文本预训练、文本与图文 SFT。 |
| **TorchTitan fallback** | 通过上游 registry 接入 Llama4、Kimi K2.7/Kimi-VL 等其他家族。 |

## 自研 GPU kernels

项目还包含自研 GPU kernels，用于压缩注意力、视觉和 MoE 等特定计算路径，
在支持的 GPU 上优化性能；其他后端继续使用标准实现。启用优化路径前，请查看
`titaninfra/kernels/` 和对应模型的配置说明。

## 完整 recipe

每个 recipe 都在 CPU 上构造冻结配置并显式写出全部必填字段；导入不会读取数据，也不会启动训练。真实运行需要相应的数据/模型资产（RL 还需要 GPU）。

| Recipe | 数据与调度 | 运行 |
|---|---|---|
| [Pretrain](examples/pretrain.py) | 两路文本 MDS，`proportion=0.7/0.3`，硬截断，100K steps，bf16 计算 + fp32 master/state。 | `python examples/pretrain.py` |
| [SFT](examples/sft.py) | Qwen3 原生消息编码，`repeat=3.0`，完整样本 packing，三轮训练，fp32 master/state。 | `python examples/sft.py` |
| [数学 GRPO](examples/rl/kimi_math.py) | 固定版本 GSM8K train split，2 样本组，token-mean GRPO，vLLM NCCL 权重同步，2 次更新。 | `RLTrainer(make_kimi_math_config(...)).run()` |
| [OpenMath GRPO 16×16](examples/rl/kimi_openmath16.py) | fixed_batch 16 题 × 16 采样，static-disjoint 或同卡 sleep 放置，固定 held-out 评估。 | `RLTrainer(make_kimi_openmath16_config(...)).run()` |
| [PPO](examples/rl/kimi_ppo.py) / [actor-critic PPO](examples/rl/kimi_ppo_critic.py) | critic-free PPO，或共享 value head + token 级 GAE。 | `RLTrainer(make_kimi_ppo_config(...)).run()`<br>`RLTrainer(make_kimi_ppo_critic_config(...)).run()` |
| [工具 recipe](examples/rl/kimi_gsm8k_tool.py) | 有界两轮工具循环（[kimi_tool_math.py](examples/rl/kimi_tool_math.py)、[kimi_search_qa.py](examples/rl/kimi_search_qa.py)）。 | `RLTrainer(make_kimi_gsm8k_tool_config(...)).run()` |
| [指令遵循 gym](examples/rl/kimi_if.py) | `rl_gym` 中 IFEval/MultiIF 兼容 rubric。 | `RLTrainer(make_kimi_if_config(...)).run()` |
| [确定性任务 gym](examples/rl/kimi_rl_gym.py) | 程序化 `rl_gym` 任务与精确 verifier。 | `RLTrainer(make_kimi_rl_gym_config(...)).run()` |

RL 是独立的公开 API（`from titaninfra.rl import RLConfig, RLTrainer, RLResult, GRPOConfig, PPOConfig`），支持矩阵较窄——见 [RL 指南](docs/zh-CN/rl.md)。

运行前请替换中性的 `/data/...`、`/models/...` 和 `/outputs/...` 路径。[训练指南](docs/zh-CN/training.md) 逐步说明数据转换、全部必填字段、启动、checkpoint 恢复与 HF 导出。

## 安装

请参阅[昇腾 NPU 平台部署指南（实验性）](docs/zh-CN/ascend.md)，了解所需的兼容补丁，以及如何使用合成数据完成双卡两步训练验证。

已验证的训练环境是 **Python 3.12 + PyTorch 2.15**。我们采用滚动开发方式：`open-source` 是公开开发分支，因此要在 CPU/GPU 上复现结果，请同时固定该分支的 commit 和下面的 TorchTitan revision。同一 commit 中的 README、recipe 和 API 文档就是接口依据。

```bash
git clone https://github.com/zzhaobh/titaninfra.git
cd titaninfra
git checkout open-source

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# 安装 TitanInfra 核心依赖。
python -m pip install -r requirements.txt

# 安装已验证的公开 TorchTitan 运行时。
git clone https://github.com/pytorch/torchtitan.git ../torchtitan
git -C ../torchtitan checkout 3f967b109edc0c3653fd5a7c82152636a0cb6cdd
python -m pip install --no-deps -e ../torchtitan

# 从源码安装 MosaicML Streaming，避开旧版 Transformers<5 元数据限制。
git clone --depth 1 https://github.com/mosaicml/streaming.git ../streaming
(cd ../streaming && git fetch --depth 1 origin 1381ca1213fc95b6573efb44e5ec9f85c765ce1c \
  && git checkout --detach FETCH_HEAD \
  && python -m pip install --no-build-isolation --no-deps .)

# 安装 TitanInfra，同时避免替换固定引擎。
python -m pip install --no-deps -e ".[data]"
python -c "from titaninfra import Trainer, ModelConfig, TrainConfig, StreamConfig; print('OK')"
```

依赖分工如下：

- `requirements.txt`：PyTorch 2.15、配置校验、Transformers、TorchData、Parquet 和核心数据运行时。MosaicML Streaming 按上面的步骤从源码安装。
- `.[data]`：与可编辑安装匹配的 MDS/数据可选依赖，不会替换固定版本的引擎。
- `requirements-dev.txt`：测试、lint、构建和多模态/Lance fixture；对应的可编辑安装 extras 为 `.[data,dev]`。
- GPU：请安装适合当前平台的 CUDA 版 PyTorch 2.15，训练前执行 `python -c "import torch; print(torch.cuda.is_available())"` 检查。

开发环境请运行 `python -m pip install -r requirements-dev.txt`，并阅读[开发指南](docs/zh-CN/development.md)。

## 标准 Docker 运行环境

仓库只保留一份公开 [Dockerfile](Dockerfile)，基于 **NVIDIA CUDA 13.2 +
cuDNN / Ubuntu 24.04**，包含 Python 3.12、固定 TorchTitan revision 和完整
数据依赖。构建并检查运行环境：

```bash
docker build -t titaninfra:rolling .
docker run --rm -it titaninfra:rolling \
  python -c "from titaninfra import Trainer, ModelConfig; print('OK')"
```

GPU 训练需要宿主机安装 NVIDIA Container Toolkit，然后运行：

```bash
docker run --rm --gpus all -it \
  -v /data:/data -v /models:/models -v /outputs:/outputs \
  titaninfra:rolling
```

容器中的源码位于 `/workspace`，固定引擎位于 `/opt/torchtitan`。数据集、模型
资产和输出目录由你自行挂载，不会复制进镜像。Apple Silicon 上请在
`docker build` 和 `docker run` 时加上 `--platform=linux/amd64`，因为 NVIDIA
CUDA/cuDNN 镜像面向 amd64。

### 完整上游 GPU 环境

完整的上游依赖栈见
[docker/titaninfra-full.Dockerfile](docker/titaninfra-full.Dockerfile)。其中保留
CUDA 13.2.1/cuDNN、PyTorch 2.15、DeepEP、FlashMLA、vLLM、MosaicML Streaming、
多模态依赖、profiling 工具和运行时检查。根目录 `Dockerfile` 仍是精简标准环境。

```bash
docker build -f docker/titaninfra-full.Dockerfile -t titaninfra:full .
docker run --rm --gpus all -it \
  -v "$PWD:/workspace" -v /data:/data -v /models:/models -v /outputs:/outputs \
  titaninfra:full
```

源码、模型和数据资产在运行时挂载，不复制进镜像；仓库不发布预构建镜像。

## MDS 与 Message 格式转换 API

预训练文本转换：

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

SFT 消息转换与训练使用同一个原生 encoder，因此 token 统计和运行时 loss mask 共享同一实现：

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

### Message 结构转换

**我们的 Message 系统是为训练而生的，而不只是聊天格式工具。** 从原始消息到
训练引擎，原生 family encoder、loss mask、history policy、token 统计和
packing 共用同一套契约。

在不 tokenize、不写 MDS 的情况下，将 TitanInfra rich blocks 转为 HF
messages，或转回 rich IR：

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

`normalize_to_hf_messages` 返回 `(hf_messages, weights)`，并保留 tool
call/result 和推理字段；`to_ir_messages` 还原为 TitanInfra `blocks`。转换后的
messages 可交给 `convert_messages_to_mds` 或 `tokenize_sample`。

完整的 [MDS/Message API 参考](docs/zh-CN/api.md#mds-格式转换-api)和
[Message 系统指南](docs/zh-CN/data.md#message-系统-schema)包含 schema、loss
weight、history policy、tools、image、校验和端到端用法。

## 公开 API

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

`ModelConfig`、`TrainConfig` 和 `StreamConfig` 刻意要求显式写出算法相关字段，避免 recipe 静默依赖隐藏的优化器、精度、attention 或 warmup 默认值。详见 [API 参考](docs/zh-CN/api.md)。

## 当前范围与未来方向

- **当前可用：** Pretrain、SFT、CPT、原生 RL（同步 GRPO 与 critic-free PPO，单轮或有界多轮环境，on-policy DCP-save 与 age-one 流水线调度，指令遵循与任务 gym——固定 `kimi_k2_7/Kimi-VL-A3B` 支持矩阵，见 [RL 指南](docs/zh-CN/rl.md)）、文本/消息流、MDS 转换、DCP/HF 转换、FSDP2/TP/CP/EP 配置、监控和 checkpoint 恢复。
- **模型注册：** Qwen3、Qwen2.5、Llama3、DeepSeek V3/V4、GPT-OSS、Gemma4、Qwen3.5、Kimi-VL 和 Inkling 2 Mini 配置；其他家族可通过 TorchTitan fallback 接入。
- **当前不包含：** Pipeline Parallelism 不在当前支持范围内。RL 方面：actor-critic PPO（GAE/value model）、多轮 expert replay、prefill/decode 分离、超出有界 age-one 的 policy age，以及支持矩阵以外的模型与优化器，均不在本 release。

## 文档

- [架构指南（英文）](docs/en/architecture.md)
- [研究与设计动机（英文）](docs/en/research.md)
- [API 参考](docs/zh-CN/api.md)
- [配置参考](docs/zh-CN/config.md)
- [Message 系统完整规范](docs/zh-CN/message-system.md)
- [数据管道与格式](docs/zh-CN/data.md)
- [训练与完整 recipe](docs/zh-CN/training.md)
- [原生 RL（GRPO/PPO）指南](docs/zh-CN/rl.md)
- [开发与测试](docs/zh-CN/development.md)
- [贡献指南](CONTRIBUTING.md)
- [第三方声明](THIRD_PARTY_NOTICES.md)

## 引用

如果 TitanInfra 用于你的研究或生产工作，请使用以下 BibTeX 引用：

```bibtex
@software{titaninfra2026,
  title  = {TitanInfra: Elastic Data Pipelines and Training Recipes},
  author = {TitanInfra Contributors},
  year   = {2026},
  url    = {https://github.com/zzhaobh/titaninfra},
  license = {BSD-3-Clause}
}
```

## 许可证

TitanInfra 使用与 TorchTitan 一致的 [BSD 3-Clause License](LICENSE)。派生第三方代码保留原始声明，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
