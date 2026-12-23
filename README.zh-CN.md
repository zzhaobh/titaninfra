# TitanInfra

**简体中文** · [English](README.md) · [BSD 3-Clause](LICENSE) · 安装：Python 3.12 / PyTorch 2.16.0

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
| **数据策略** | Grain 本地数据流、输入 token 预算、打包、历史策略、优化器与学习率调度、精度控制。 |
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
│ Grain packing│          │ loss masks   │            │ vLLM rollout │
└──────────────┘          └──────────────┘            └──────────────┘
      └──── 统一 run 日志 · 指标导出 · 监控 · resume ────┘
```

阶段切换时使用匹配的权重。SFT 从对应的预训练模型初始化，各阶段从自己的已提交检查点恢复。Kimi RL 示例使用配套的 HF 权重。

## 一套 API 定义 Pretrain、SFT 和 CPT，并扩展到 RL

从仓库根目录开始，**准备数据、定义 streams、调用同一套 API**。下列工厂通过 `TrainConfig(data_backend="grain", ...)` 构造稠密 Qwen3-8B 配方，返回模型、训练配置及 `StreamConfig` 列表。先检查配置，再设置本地路径并启动训练。

```python
from examples.pretrain import build_config as pretrain
from examples.sft import build_config as sft
from examples.api_tour import build_config as cpt

for recipe in (pretrain, sft, cpt):
    model, train, streams = recipe()
    print(model.name, train.data_backend, [(s.local, s.data_type) for s in streams])
```

Pretrain 按打包行以 0.7/0.3 混合通用文本和代码。SFT 使用 `repeat=3.0` 和 `full_sample`，省略显式步数。CPT 按打包行以 0.7/0.3 混合文本与消息。流省略 family 时继承模型家族。RL 使用下文的独立配方和 `RLTrainer`。

在仓库根目录启动预训练。两路输入均可分别使用本地原文记录或完整 RecordV1 目录。流标识设置见[训练指南](docs/zh-CN/training.md)。

```bash
torchrun --standalone --nproc-per-node=4 examples/pretrain.py --data-a /data/general.jsonl --data-b /data/code.parquet --model-dir /models/Qwen3-8B --output /outputs/pretrain-qwen3-8b
```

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

[API 示例](examples/api_tour.py)：`python examples/api_tour.py` 默认预览配置，显式传入 `--train` 才启动 CPT。两路输入均可使用原始记录或完整 RecordV1 包，流标识见[训练指南](docs/zh-CN/training.md)。

```bash
torchrun --standalone --nproc-per-node=4 examples/api_tour.py --train --text /data/raw/pretrain.jsonl --messages /data/raw/sft.parquet --model-dir /models/Qwen3-8B --output /outputs/cpt-qwen3-8b
```
模型列表仅演示配置。稠密 Qwen3 Flex 纯 DP 的 [Grain CPT](docs/zh-CN/training.md) 直接读取 JSONL 原文和 Parquet 对话。CPT 使用 `qwen3/8B`，从 `/models/Qwen3-8B` 加载 HF 权重。`tokenizer_path` 指向带有效 EOS 和聊天模板的兼容快速分词器，BOS 可选。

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

# 用同一套策略定义多个模型家族。
models = {name: ModelConfig(name=name, **MODEL_DEFAULTS) for name in MODEL_NAMES}

model, train, streams = build_config()
rich_messages = [{"role": "user", "blocks": [{"type": "text", "text": "Hello"}]}]

# 可选：在已有目录中创建两个新 RecordV1 包并核对读回。
# reports = convert_records(streams[0].local, streams[1].local, "/exports")
# assert all(r.same_content and r.same_identity for r in reports)
result: TrainResult = Trainer(model=model, train=train, streams=streams, hf_ckpt_path=HF_CHECKPOINT, task_name="api-tour-cpt")

# 同一运行时上的原生 RL：typed 算法配置（GRPOConfig/PPOConfig）、message
# 原生环境、NCCL 权重同步与 DCP resume。recipe 工厂在相同
# ModelConfig/TrainConfig 之上组合；完整 recipe 见 examples/rl/。
rl_config: RLConfig = make_kimi_math_config(dump_folder="/outputs/rl", ckpt_subdir="ckpt")
rl_result: RLResult = RLTrainer(rl_config, hf_ckpt_path="/models/Kimi-VL-A3B").run()

# Rich blocks <-> Hugging Face messages。
rich_messages = [
    {"role": "user", "blocks": [{"type": "text", "text": "2+2?"}]},
    {"role": "assistant", "blocks": [{"type": "text", "text": "4"}]},
]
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

将 `StreamConfig.local` 指向本地 JSONL、Parquet、Lance 或完整 RecordV1 包，省略 `remote`。Grain 直接读取 `text` 和 `messages`。Qwen3 文本流启用 `add_bos_eos=True` 时，每篇仅在词表定义了 BOS 时添加一次篇首 BOS，篇尾追加一次 EOS。切分处不补标记，设为 `False` 时两端都不加。

`proportion` 配合显式步数；有限数据可用 `repeat` 或 `choose`。Grain 的 `grain_budget_policy` 默认使用 `exact`，每步真实输入必须恰好达到预算。固定步数或有限配额的消息 SFT 可参考[累计预算示例](docs/zh-CN/data.md#为自己的数据选择预算)。固定步数文本预训练可用 [`grain_end_policy="cycle"`](docs/zh-CN/data.md#逐流循环文本)，从同一流的下一轮补齐短行。按完整数据集的实际分词和打包结果核对预算。Grain 是唯一支持的训练后端。

**Elastic Grain（实验性）**：调度器从本地 JSONL、Parquet 或 Lance 读取原始记录，逐流打包，再把整行分配给各张 GPU。选择配方前，先检查[输入预算与 GPU 分配](docs/zh-CN/data.md#elastic-grain输入预算)和[尾批处理](docs/zh-CN/data.md#elastic-grain尾批处理)。

数据 schema、转换 API、packing 限制与调度组合见[数据管道指南](docs/zh-CN/data.md)。

## 仓库模块地图

我们以数据流为中心组织仓库。先看这张地图，就能快速找到入口，不必从
整个源码树开始阅读。

| 模块 | 作用 | 主要入口 |
|---|---|---|
| **配置系统** | Pydantic 模型、训练和流配置，算法字段显式声明。 | `titaninfra/config/`、[配置参考](docs/zh-CN/config.md) |
| **数据转换** | 跨 JSONL、Parquet 和 Lance 的无损 RecordV1 导出、格式转换与来源核对。 | `titaninfra/data/grain_records.py`、`titaninfra/data/grain_cli.py`、[数据指南](docs/zh-CN/data.md#recordv1) |
| **运行时数据管道** | Grain 本地读取、弹性 token 预算、打包与 DP/CP 调度，支持完整断点恢复。 | `grain_loader.py`、`elastic_plan.py`、`titaninfra/engine/grain.py` |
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

从 [训练实战指南](docs/zh-CN/recipes.md) 开始，了解离线规划、继续预训练、弹性 SFT、GRPO、断点续训和性能对照。
[recipes/](recipes/README.md) 收录带注释的 Python 配置、训练入口和 Bash 启动脚本。

每个 recipe 都在 CPU 上构造冻结配置并显式写出全部必填字段；导入不会读取数据，也不会启动训练。真实运行需要相应的数据/模型资产（RL 还需要 GPU）。

| Recipe | 数据与调度 | 运行 |
|---|---|---|
| [Pretrain](examples/pretrain.py) | Grain 直读 JSONL 和 Parquet 原文，按打包行混合 `proportion=0.7/0.3`，硬截断，100K steps，bf16 计算 + fp32 master/state。见[分词器要求](docs/zh-CN/training.md#2-完整-pretrain-recipe)。 | `python examples/pretrain.py` |
| [SFT](examples/sft.py) | Grain 直读本地 Qwen3 对话 JSONL，`repeat=3.0`，完整样本 packing，三轮训练，fp32 master/state。[核对严格预算](docs/zh-CN/training.md#3-完整-sft-recipe)。 | `python examples/sft.py` |
| [数学 GRPO](examples/rl/kimi_math.py) | 固定版本 GSM8K train split，2 样本组，token-mean GRPO，vLLM NCCL 权重同步，2 次更新。 | `RLTrainer(make_kimi_math_config(...)).run()` |
| [OpenMath GRPO 16×16](examples/rl/kimi_openmath16.py) | fixed_batch 16 题 × 16 采样，static-disjoint 或同卡 sleep 放置，固定 held-out 评估。 | `RLTrainer(make_kimi_openmath16_config(...)).run()` |
| [PPO](examples/rl/kimi_ppo.py) / [actor-critic PPO](examples/rl/kimi_ppo_critic.py) | critic-free PPO，或共享 value head + token 级 GAE。 | `RLTrainer(make_kimi_ppo_config(...)).run()`<br>`RLTrainer(make_kimi_ppo_critic_config(...)).run()` |
| [工具 recipe](examples/rl/kimi_gsm8k_tool.py) | 有界两轮工具循环（[kimi_tool_math.py](examples/rl/kimi_tool_math.py)、[kimi_search_qa.py](examples/rl/kimi_search_qa.py)）。 | `RLTrainer(make_kimi_gsm8k_tool_config(...)).run()` |
| [指令遵循 gym](examples/rl/kimi_if.py) | `rl_gym` 中 IFEval/MultiIF 兼容 rubric。 | `RLTrainer(make_kimi_if_config(...)).run()` |
| [确定性任务 gym](examples/rl/kimi_rl_gym.py) | 程序化 `rl_gym` 任务与精确 verifier。 | `RLTrainer(make_kimi_rl_gym_config(...)).run()` |

RL 是独立的公开 API（`from titaninfra.rl import RLConfig, RLTrainer, RLResult, GRPOConfig, PPOConfig`），支持矩阵较窄——见 [RL 指南](docs/zh-CN/rl.md)。

运行前请替换中性的 `/data/...`、`/models/...` 和 `/outputs/...` 路径。[训练指南](docs/zh-CN/training.md) 逐步说明数据转换、全部必填字段、启动、checkpoint 恢复与 HF 导出。

## 安装

### Elastic Grain

`data_backend="grain"` 的用法见 [RecordV1](docs/zh-CN/data.md#recordv1)、[本地图像引用](docs/zh-CN/data.md#recordv1-图片引用)和[静态 RL 任务](docs/zh-CN/rl.md#recordv1-rl)。

**Kimi-VL-A3B-Thinking-2506 CPU 数据验证。** 在 Grain 测试环境的仓库根目录运行[定向测试](tests/test_grain_kimi_pipeline.py)，将路径替换为受信的本地词表目录（会执行其中的 `tokenization_moonshot.py`）。测试覆盖 JSONL、Parquet、Lance 互转、纯文本消息，以及底层 GrainLoader 的纯文本与外部 PNG 图文预训练跨格式恢复。Grain 消息入口支持一轮用户内联 Base64 PNG 多图与助手纯文本回复；独立 Kimi 编码器仍只接受文本。官方像素处理等价性和模型训练需独立验证。

[Thinking-2506](https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking-2506/tree/aa1730989e7558695b44ee493623e03bd325a994) 单轮 Grain 数据验证使用 `family="kimi_vl_thinking_2506"` 和 `full_sample`。默认使用 manual 掩码和空 `message_mask`。助手可在正文前提供思考块，用 `message_mask={"type_overrides": {"thinking": 0.25}}` 调整倍率。旧 `thinking_scale` 可单独使用。显式 `auto` 或两项并用会报错。

```bash
KIMI_VL_TOKENIZER_DIR=/path/to/Kimi-VL-A3B-Thinking-2506 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_grain_kimi_pipeline.py
```

`data_backend="grain"` 是默认且唯一支持的训练后端。Grain 的常规训练路径支持稠密 Qwen3 和 Qwen2.5 的 Flex 纯 DP。Qwen3-30B-A3B 双卡文本预训练和四种实验性 CP 对话微调配置见[Grain 训练布局与验收范围](docs/zh-CN/training.md#grain-cp-sft)。请从仓库根目录新建独立环境（Python ≥3.11，推荐 3.12，PyTorch 2.16.0）。上游固定版本要求 Grain 0.2.18；脚本核对提交和依赖文件哈希，只在临时归档中将其改为 0.2.19，并将版本标为 `0.2.2+titaninfra.grain019`。不要把旧引擎放在 `PYTHONPATH`。安装需要网络访问 Git 依赖。

在 Debian/Ubuntu 上，请先安装对应的 `python3.12-venv` 软件包，确保创建虚拟环境时可用 `ensurepip`。

```bash
python3.12 -m venv .venv-grain
source .venv-grain/bin/activate
python -m pip install --upgrade pip
# 仅限 Linux CUDA 13.2：若默认镜像缺少此版本，取消下一行注释，先从 PyTorch 官方索引安装。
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

安装适配引擎后，`--quick` 还会按已安装包的元数据检查核心和 `train` 直接依赖，补充 `pip check` 可能漏掉的可选依赖冲突。

接下来运行[四卡 SFT 与文本预训练](docs/zh-CN/data.md#elastic-grain输入预算)，参见[恢复训练](docs/zh-CN/training.md#grain-dcp)。

### 数据包与环境

使用 `python -m titaninfra.data.grain_cli convert SOURCE BUNDLE --dst-format parquet --stream-id NAME` 从 JSONL、Parquet 或 Lance 记录准备训练数据包。请参阅[昇腾 NPU 平台部署指南（实验性）](docs/zh-CN/ascend.md)，了解所需的兼容补丁，以及如何使用合成数据完成双卡两步训练验证。

此前 GPU 训练和恢复测试使用 PyTorch 2.15.0+cu132 和 Transformers 5.20.2。当前安装固定为 PyTorch 2.16.0 和 Transformers 5.25.1，训练和恢复需另行验证。我们采用滚动开发方式：`open-source` 是公开开发分支，因此要在 CPU/GPU 上复现结果，请同时固定该分支的 commit 和上面的 TorchTitan revision。同一 commit 中的 README、recipe 和 API 文档就是接口依据。

根 Dockerfile 的目标环境：CUDA 13.2.2 / PyTorch 2.16.0+cu132 / Transformers 5.25.1 / vLLM 0.35.0 （使用已安装的 PyTorch 源码编译 vLLM）。

```bash
git clone https://github.com/zzhaobh/titaninfra.git
cd titaninfra
git checkout open-source

# 从此目录执行上方 Elastic Grain 安装步骤。
```

开发时在 [Grain 环境](#elastic-grain)中运行 `python -m pip install -e '.[dev]'`。详见[开发指南](docs/zh-CN/development.md)。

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

容器中的源码位于 `/workspace`，引擎构建源码位于 `/opt/torchtitan`，运行时使用兼容 Grain 的引擎 wheel。数据集、模型
资产和输出目录由你自行挂载，不会复制进镜像。Apple Silicon 上请在
`docker build` 和 `docker run` 时加上 `--platform=linux/amd64`，因为 NVIDIA
CUDA/cuDNN 镜像面向 amd64。

### 完整上游 GPU 环境

完整的上游依赖栈见
[docker/titaninfra-full.Dockerfile](docker/titaninfra-full.Dockerfile)。其中保留
CUDA 13.2.1/cuDNN、PyTorch 2.16（实验性）、DeepEP、FlashMLA、vLLM、Grain、
多模态依赖、profiling 工具和运行时检查。根目录 `Dockerfile` 仍是精简标准环境。

```bash
docker build -f docker/titaninfra-full.Dockerfile -t titaninfra:full .
docker run --rm --gpus all -it \
  -v "$PWD:/workspace" -v /data:/data -v /models:/models -v /outputs:/outputs \
  titaninfra:full
```

源码、模型和数据资产在运行时挂载，不复制进镜像；仓库不发布预构建镜像。

## RecordV1 与 Message 转换

在已安装 Grain 依赖的仓库根目录，用同一个本地样本核对三个新包。检查每份报告的 `same_content` 和 `same_identity`。详见 [CLI](docs/zh-CN/data.md#recordv1-cli)。

```bash
set -e
src=tests/fixtures/datasets/math_tools_multiturn.jsonl
out=$(mktemp -d)
for fmt in jsonl parquet lance; do
  python -m titaninfra.data.grain_cli convert "$src" "$out/chat.$fmt" --stream-id chat
  python -m titaninfra.data.grain_cli inspect "$out/chat.$fmt" --baseline "$src" --baseline-stream-id chat --stats
done
```

使用完整包目录作为 `local`，并匹配流 ID。以下示例为 Lance 输出构造原生消息流。

```bash
python - "$out/chat.lance" <<'PYTHON'
import sys
from titaninfra import PackStrategy, StreamConfig

stream = StreamConfig(local=sys.argv[1], stream_id="chat", data_type="messages",
                      repeat=1.0, pack_strategy=PackStrategy.FULL_SAMPLE)
print(stream.local)
PYTHON
```

### Message 结构转换

**我们的 Message 系统是为训练而生的，而不只是聊天格式工具。** 从原始消息到
训练引擎，原生 family encoder、loss mask、history policy、token 统计和
packing 共用同一套契约。

在不 tokenize、不写数据包 的情况下，将 TitanInfra rich blocks 转为 HF
messages，或转回 rich IR：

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

`normalize_to_hf_messages` 返回 `(hf_messages, weights)`，并保留 tool
call/result 和推理字段；`to_ir_messages` 还原为 TitanInfra `blocks`。转换后的
messages 可作为样本的 `messages` 字段交给 `tokenize_sample`。

完整的 [RecordV1/Message API 参考](docs/zh-CN/api.md#grain-cli-and-recordv1-api)和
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

- **当前可用：** Pretrain、SFT、CPT、原生 RL（同步 GRPO 与 critic-free PPO，单轮或有界多轮环境，on-policy DCP-save 与 age-one 流水线调度，指令遵循与任务 gym——固定 `kimi_k2_7/Kimi-VL-A3B` 支持矩阵，见 [RL 指南](docs/zh-CN/rl.md)）、文本/消息流、Grain、DCP/HF 转换、FSDP2/TP/CP/EP 配置、监控和 checkpoint 恢复。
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
- [离线 Checkpoint 评估](docs/zh-CN/eval.md)
- [原生 RL（GRPO/PPO）指南](docs/zh-CN/rl.md) · [异步导出 rollout 到 Parquet](docs/zh-CN/rl.md#rollout-parquet)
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
