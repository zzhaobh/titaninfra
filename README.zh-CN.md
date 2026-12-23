# TitanInfra

**简体中文** · [English](README.md) · [BSD 3-Clause](LICENSE) · 安装：Python 3.12 / PyTorch 2.16.0

<div align="center">
  <img src="docs/assets/titaninfra-logo.svg" alt="TitanInfra — 全栈 LM 模型开发" width="440"/>
</div>

**以弹性数据流为核心的全栈 LM 模型开发框架。**

TitanInfra 基于 TorchTitan，支持用原始文本、对话和模型采样结果训练语言模型。
下方示例直接展示如何设置数据比例、决定哪些 token 参与损失计算、分配训练与推理 GPU，以及何时保存检查点。

[预训练](#pretrain) · [监督微调](#sft) · [混合续训](#cpt) · [GRPO](#grpo) · [PPO](#ppo) · [配方](#完整-recipe) · [模型](#模型家族) · [仓库地图](#仓库模块地图) · [安装](#安装) · [数据转换](#recordv1-与-message-转换) · [API](#公开-api)

## 项目目标

我们从零构建 TitanInfra，让随机初始化预训练、监督微调、继续预训练和强化学习共用一套分布式运行时。

| 目标领域 | 我们提供的能力 |
|---|---|
| **分布式数据调度** | DP 感知分片、token-aware epoch/step sizing、`proportion`/`repeat`/`choose` 混合、packing 和确定性恢复。 |
| **数据策略** | Grain 本地数据流、输入 token 预算、打包、历史策略、优化器与学习率调度、精度控制。 |
| **后训练 Message 系统** | 原生 family encoder、rich message blocks、loss mask、thinking/effort、tools、history，以及 Pretrain+SFT 混合流。 |
| **MoE 与参数可视化** | Expert 利用率、不均衡/dead-expert 检测、expert-bias 生命周期和 MoE 健康指标。 |
| **模型参数与计算统计** | 参数量/FLOP 估算、通过奇异值熵观察参数分布变化、MFU/profiling 和算子归因。 |

## 一个模型、一套运行时：Pretrain → SFT → RL 全生命周期

跨阶段传递权重时，保持模型家族和分词器兼容。每个阶段都可以单独选择并行布局、优化器和数据调度方式。

```text
              同一 ModelConfig · 同一分布式运行时 · 同一 DCP checkpoint 格式
┌──────────────┐   DCP    ┌──────────────┐   DCP→HF   ┌──────────────┐
│ 1. PRETRAIN  │─────────▶│ 2. SFT       │───────────▶│ 3. RL        │
│ 文本流        │          │ 富消息        │            │ GRPO / PPO   │
│ Grain packing│          │ loss masks   │            │ vLLM rollout │
└──────────────┘          └──────────────┘            └──────────────┘
      └──── 统一 run 日志 · 指标导出 · 监控 · resume ────┘
```

切换阶段时，使用配套权重和新的输出目录。恢复中断的训练时，加载该次训练已提交的检查点。下方 Qwen3 与 Kimi RL 示例各自使用配套的权重。

## 一套 API 定义 Pretrain、SFT 和 CPT，并扩展到 RL

**Pretrain、SFT 和 CPT** 都调用 `Trainer`。从仓库根目录开始，按同样的顺序
**准备数据、定义 streams、调用同一套 API**。这三个示例都从本地 Qwen3-8B 权重初始化，
需要带 EOS 的快速分词器。对话数据还需要聊天模板。**RL** 通过 `RLTrainer` 协调训练、vLLM 采样和奖励计算。

| 阶段 | 一个批次里有什么 | 训练多久 |
|---|---|---|
| [Pretrain](#pretrain) | 通用文本和代码，按打包行数以 70/30 混合 | 更新 100,000 步 |
| [SFT](#sft) | 完整对话，默认只监督助手回复 | 遍历数据三轮 |
| [CPT](#cpt) | 文本和对话，按打包行数以 70/30 混合 | 更新 1,000 步 |
| [GRPO](#grpo) | 每道数学题采样两次，每批一道题 | 三张 GPU，更新两步 |
| [PPO](#ppo) | 每道计算器题采样八次，每批两道题 | 四张 GPU，更新两步 |

每个训练示例单独保存为一个 Python 文件。先按实际环境修改路径和设备编号。
导入文件时只在 CPU 上构造配置，直接运行才会进入 `__main__` 启动训练。
下方 `torchrun` 命令调用仓库中的脚本。运行自己保存的文件时，在文件里设置路径，执行 `torchrun --standalone --nproc-per-node=4 my_train.py`。
训练器会在 `dump_folder` 后追加 `_{task_name}`，可用较短的输出前缀避免任务名重复。
RL 需要先准备好[运行时环境](docs/zh-CN/rl.md#运行时环境)，再用 `python` 启动一个控制进程。

### Pretrain

[Qwen3 文本预训练](examples/pretrain.py)从两路数据中抽取打包行。`HARD_TRUNCATE` 可以在行边界切分长文档。
分词器只在每篇文档末尾加一次 EOS，定义了 BOS 时才在开头添加。Flex 的分块因果掩码隔离同一行里的不同文档。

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

`dp_shard=-1` 按分配到的设备推导分片数。每个 rank 一行，`global_batch_size=-1` 时由初始数据并行规模确定全局批量。完整续训沿用已保存的输入预算。
如果使用 RecordV1，将 `local` 指向整个包目录，省略 `stream_id` 和 `split`，由清单提供两者。详见[训练指南](docs/zh-CN/training.md)。

```bash
torchrun --standalone --nproc-per-node=4 examples/pretrain.py \
  --data-a /data/general.jsonl --data-b /data/code.parquet \
  --model-dir /models/Qwen3-8B --output /outputs/pretrain-qwen3-8b
```

### SFT

[监督微调](examples/sft.py)保留完整对话。`repeat=3.0` 决定训练数据量，因此 `TrainConfig` 里要省略 `steps`。
消息编码器生成助手回复的监督标签。使用 `exact` 和 `strict` 时，每步都要凑齐真实输入预算，最后一批也必须对齐。
短对话较多时，先查看[预算选项](docs/zh-CN/data.md#为自己的数据选择预算)。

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

[继续预训练](examples/api_tour.py)把原文和带监督的对话放在同一次训练中。原文可在行边界切分，对话保持完整。
70/30 决定打包行的抽样比例，实际参与损失计算的 token 比例可能不同。
每次更新需要 `8 × 4,096 = 32,768` 个移位后的真实输入 token。启动前要用完整数据集核对行边界。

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

运行 `python examples/api_tour.py` 可以在 CPU 上预览配置。仓库中的这个脚本需要显式传入 `--train` 才会启动 CPT。

```bash
torchrun --standalone --nproc-per-node=4 examples/api_tour.py --train \
  --text /data/raw/pretrain.jsonl --messages /data/raw/sft.parquet \
  --model-dir /models/Qwen3-8B --output /outputs/cpt-qwen3-8b
```

### GRPO

[Kimi 数学示例](examples/rl/kimi_math.py)每次从 GSM8K 训练集取一道题，生成两个答案。
[采样和奖励函数](examples/rl/math_env.py)负责生成回复并对答案打分。GRPO 在同一题的组内比较奖励。
提示词上限为 1,024 个 token，回复上限为 7,168，合计正好是 8,192 的上下文窗口。

从仓库根目录启动**一个控制进程**，确保各 worker 能导入 `examples.rl.math_env`。
这里 Monarch 把设备 1、2 分给训练，设备 3 分给 vLLM。按实际分配修改编号。
专家回放会记录生成时选择的 MoE 专家，并在训练时复用相同的路由。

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

把这段保存为 `train_grpo.py`，运行 `python train_grpo.py`。训练端冻结视觉编码器和投影层，
每次通过 NCCL 发布权重时，vLLM 保留这两部分的原始参数。两端注册的模块路径不同，所以保留列表与冻结列表里的名字也不同。

### PPO

[PPO 示例](examples/rl/kimi_ppo.py)使用[两轮计算器任务](examples/rl/kimi_tool_math.py)。
模型先调用计算器，再根据工具返回的结果作答。每批两道题，每题采样八次，全局批量为 16。
两张 GPU 训练，两张 GPU 推理。回复上限为**每轮** 256 个 token。
`batch_mean` 使用批内奖励均值作为基线，无需价值头。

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

保存为 `train_ppo.py` 后运行 `python train_ppo.py`。切换到 [actor-critic PPO](examples/rl/kimi_ppo_critic.py) 时，
用下方配置替换上面的 `algorithm`，再选一个新的输出目录。
共享骨干网络会同时训练一个价值头，GAE 逐 token 计算优势。该配置要求同步更新，价值头只留在训练端。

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

## 原生 RL：同一运行时上的 GRPO 与 PPO

环境把消息发给 vLLM。训练端对采样动作打分、更新策略并发布新权重。两端需要使用匹配的渲染器和分词器。1.3.0 引入了有界多轮环境、无价值头的 PPO、重叠调度和可选的独立 CPU 环境进程。

| 能力 | 说明 |
|---|---|
| **算法** | GRPO 和无价值头的 PPO 使用采样奖励。1.4.0 加入了使用逐 token GAE 的 actor-critic PPO 和同步多轮专家回放。 |
| **Rollout 与权重同步** | vLLM rollout 后端，NCCL 权重广播，每个 replica 的 born-fresh checksum 校验，以及 ULP 级训推一致性指标。 |
| **调度** | 同步 static-disjoint 放置、pipelined age-0/age-1 重叠，以及**同卡 sleep 模式**：vLLM level-1 睡眠 + trainer 显存释放，让训练与 rollout 在*同一批* GPU 上时间复用——一个在 4 卡静态切分下 OOM 的 16B MoE 配方，同 4 卡即可完成两次 committed update。 |
| **环境与 rubric** | slime 风格函数环境、有界多轮工具循环、`rl_gym`（数学与 IFEval/MultiIF 兼容的指令遵循）、可组合 rubric 与完整 reward 分解。 |
| **可靠性** | DCP checkpoint 与 committed-barrier resume——新进程恢复模型/optimizer/scheduler/RNG/policy version/数据游标，向每个 replica 重放权重，通过 born-fresh 探针后继续训练，accepted/excluded/pending 计数闭包。固定 held-out 评估在不接触训练数据的情况下追踪 reward。 |
| **可观测性** | pretrain/SFT/CPT/RL 统一 run 日志，指标可写入 JSONL、TensorBoard、离线 W&B 和可选的本地 Trackio，opt-in 资源健康（GPU/allocator/vLLM serving），checkpoint 进度心跳。 |

另一次使用 **四张 GPU 的 Kimi-VL-A3B（16B MoE）实验**中，固定留出集上的平均奖励从训练前的 0.227 变为两次 GRPO 更新后的 0.391。新进程恢复第 2 步检查点、重放权重、校验各副本后又完成一次更新（`RESUME_AND_HELDOUT_PASS`）。这次短测验证了恢复流程。详见 [RL 指南](docs/zh-CN/rl.md)和[示例](examples/rl)。

## 弹性数据管道

将 `StreamConfig.local` 指向本地 JSONL、Parquet、Lance 或完整 RecordV1 包，省略 `remote`。Grain 直接读取 `text` 和 `messages`。Qwen3 文本流启用 `add_bos_eos=True` 时，每篇仅在词表定义了 BOS 时添加一次篇首 BOS，篇尾追加一次 EOS。切分处不补标记，设为 `False` 时两端都不加。

`proportion` 配合显式步数；有限数据可用 `repeat` 或 `choose`。Grain 的 `grain_budget_policy` 默认使用 `exact`，每步真实输入必须恰好达到预算。固定步数或有限配额的消息 SFT 可参考[累计预算示例](docs/zh-CN/data.md#为自己的数据选择预算)。固定步数文本预训练可用 [`grain_end_policy="cycle"`](docs/zh-CN/data.md#逐流循环文本)，从同一流的下一轮补齐短行。按完整数据集的实际分词和打包结果核对预算。这些数据预算用于 Grain 数据流。RL 示例由环境提供提示词。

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

可以用调试模型查看各家族的配置。训练前请按具体模型核对已支持的并行布局和算子。

| 家族 | `ModelConfig.name` 示例 | 架构与典型用途 |
|---|---|---|
| **Qwen3** | `qwen3/debugmodel` | Dense 和 MoE GQA，支持原生 Qwen3 messages 与 thinking/history。 |
| **Qwen2.5** | `qwen2_5/debugmodel_titaninfra` | 带 QKV bias 的 Dense GQA，支持 FSDP2 和原生 messages。 |
| **Llama3** | `llama3/debugmodel` | Dense GQA、position-aware 文档 mask 和原生 messages。 |
| **DeepSeek V3** | `deepseek_v3/debugmodel` | MLA + MoE、分组路由、shared experts，以及 Kimi/Moonlight 变体。 |
| **DeepSeek V4** | `deepseek_v4/debugmodel` | CSA/HCA 压缩注意力、MoE、MTP/hyper-connections 和自研 gather kernels。 |
| **GPT-OSS** | `gpt_oss/debugmodel` | Attention-sink 与 MoE 变体、Harmony/native messages 和 reasoning effort。 |
| **Gemma4** | `gemma4/debugmodel` | Sliding/full 混合注意力、并行 MLP+MoE、GELU experts 和 weight tying。 |
| **Qwen3.5** | `qwen3_5/debugmodel` | GatedDeltaNet/full-attention 混合 decoder、vision encoder、MRoPE 和多模态训练。 |
| **Kimi-VL** | `kimi_k2_7/Kimi-VL-A3B` | MoonViT 视觉塔 + projector + DeepSeek-V3 语言塔。 |
| **[Inkling 2 Mini](docs/zh-CN/training.md#inkling-2-mini)** | `inkling2_loop/Mini` | `inkling2_loop/Mini`：共享核心循环三轮，128 个专家选 8，支持文本预训练、文本与图文 SFT。 |
| **TorchTitan fallback** | 见上游注册表 | 通过上游 registry 接入 Llama4、Kimi K2.7/Kimi-VL 等其他家族。 |

## 自研 GPU kernels

项目还包含自研 GPU kernels，用于压缩注意力、视觉和 MoE 等特定计算路径，
在支持的 GPU 上优化性能；其他后端继续使用标准实现。启用优化路径前，请查看
`titaninfra/kernels/` 和对应模型的配置说明。

## 完整 recipe

[训练实战指南](docs/zh-CN/recipes.md)和 [Inkling 2 Mini 配方](recipes/README.md)给出[文本预训练](recipes/inkling2_mini/pretrain.py)、[图文 SFT](recipes/inkling2_mini/sft.py) 和[同卡 GRPO](recipes/inkling2_mini/grpo.py) 的启动方式。
下表列出各示例的数据、批量和训练目标。Kimi 作业使用上方对应的控制进程代码，填好 HF 路径后只启动一次。
表中链接的 RL 文件提供可导入的配置。

| 示例 | 输入和批量 | 训练或评分规则 |
|---|---|---|
| [Pretrain](examples/pretrain.py) | 通用 JSONL 和代码 Parquet，按行混合 70/30 | 每行 16,384 个 token，AdamW 学习率 `3e-4`。[分词器要求](docs/zh-CN/training.md#2-完整-pretrain-recipe) |
| [SFT](examples/sft.py) | 对话，遍历三轮 | 保留完整样本，AdamW 学习率 `1e-5`。[核对严格预算](docs/zh-CN/training.md#3-完整-sft-recipe) |
| [CPT](examples/api_tour.py) | 文本和消息，按行混合 70/30 | 批量 8，长度 4,096，预热 100 步 |
| [数学 GRPO](examples/rl/kimi_math.py) | GSM8K 训练集，1 题 × 2 次采样 | 同题组内比较奖励，对有效 token 的损失取平均 |
| [OpenMath GRPO](examples/rl/kimi_openmath16.py) | 固定批次 16 × 16，或流式 2 × 16 | 检查方框中的答案，`lr=1e-5`，更新 32 步，分 8 块计算损失 |
| [PPO](examples/rl/kimi_ppo.py) / [actor-critic PPO](examples/rl/kimi_ppo_critic.py) | 两道计算器题各采样 8 次 | 使用批内奖励基线，或用共享价值头逐 token 算 GAE |
| [GSM8K 计算器](examples/rl/kimi_gsm8k_tool.py) | 两道带标注的算式各采样 8 次，每次两轮 | 评分器检查标注的中间算式的值。也可选[本地算术题](examples/rl/kimi_tool_math.py)和[搜索问答](examples/rl/kimi_search_qa.py) |
| [指令遵循](examples/rl/kimi_if.py) | 默认 4 条内置指令各采样 8 次 | PPO 汇总各轮指令检查结果。IFEval 为单轮，Multi-IF 最多三轮 |
| [任务环境](examples/rl/kimi_rl_gym.py) | 两道可复现的计算器或搜索题各采样 8 次 | GRPO 用每类任务的精确校验器评分 |

**OpenMath 评估**使用固定批次时，每步都训练同一组 16 道题。设置 `dataset_mode="fixed_batch"`、
`num_prompts_per_step=16`、`group_size=16` 和 `global_batch_size=256`。
要保留独立评估集，使用相同的种子和扫描窗口，评估从训练所用的 16 条记录之后开始。
[RL 指南](docs/zh-CN/rl.md)还介绍了训练和推理分卡或同卡部署的方式。以下片段分别展示各任务在 `RLConfig` 中的专用字段。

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

**GSM8K 计算器任务**从数据中提取算式，worker 为每次采样新建计算器会话，模型给出标注算式的值即完成任务。把 `task_pair` 传入 `RLConfig`，让它校验数据、工具和评分器的组合。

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

**指令遵循任务**使用 `num_prompts_per_step=4` 匹配 `gym.size`，每题采样八次，对应 `global_batch_size=32`。轮数上限由数据源决定。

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

**确定性任务**默认启用算术和搜索，种子设为零。校验器可以根据任务重建标准答案。

```python
import titaninfra.rl as rl

environment = rl.RLGymEnvironmentConfig(
    gym=rl.RLGymConfig(size=2, seed=0),
    timeout_seconds=60.0, max_context_tokens=1_024,
)
rubric = rl.FunctionRubricConfig(fn="titaninfra.rl.gym:rl_gym_reward")
```

## 安装

### Elastic Grain

`data_backend="grain"` 的用法见 [RecordV1](docs/zh-CN/data.md#recordv1)、[本地图像引用](docs/zh-CN/data.md#recordv1-图片引用)和[静态 RL 任务](docs/zh-CN/rl.md#recordv1-rl)。

**Kimi-VL-A3B-Thinking-2506 CPU 数据验证。** 在 Grain 测试环境的仓库根目录运行[定向测试](tests/test_grain_kimi_pipeline.py)，将路径替换为受信的本地词表目录（会执行其中的 `tokenization_moonshot.py`）。测试覆盖 JSONL、Parquet、Lance 互转、纯文本消息，以及底层 GrainLoader 的纯文本与外部 PNG 图文预训练跨格式恢复。Grain 消息入口支持一轮用户内联 Base64 PNG 多图与助手纯文本回复；独立 Kimi 编码器仍只接受文本。官方像素处理等价性和模型训练需独立验证。

[Thinking-2506](https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking-2506/tree/aa1730989e7558695b44ee493623e03bd325a994) 单轮 Grain 数据验证使用 `family="kimi_vl_thinking_2506"` 和 `full_sample`。默认使用 manual 掩码和空 `message_mask`。助手可在正文前提供思考块，用 `message_mask={"type_overrides": {"thinking": 0.25}}` 调整倍率。旧 `thinking_scale` 可单独使用。显式 `auto` 或两项并用会报错。

```bash
KIMI_VL_TOKENIZER_DIR=/path/to/Kimi-VL-A3B-Thinking-2506 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_grain_kimi_pipeline.py
```

`data_backend="grain"` 是文本和对话训练的默认数据后端。Grain 的常规训练路径支持稠密 Qwen3 和 Qwen2.5 的 Flex 纯 DP。Qwen3-30B-A3B 双卡文本预训练和四种实验性 CP 对话微调配置见[Grain 训练布局与验收范围](docs/zh-CN/training.md#grain-cp-sft)。请从仓库根目录新建独立环境（Python ≥3.11，推荐 3.12，PyTorch 2.16.0）。上游固定版本要求 Grain 0.2.18；脚本核对提交和依赖文件哈希，只在临时归档中将其改为 0.2.19，并将版本标为 `0.2.2+titaninfra.grain019`。不要把旧引擎放在 `PYTHONPATH`。安装需要网络访问 Git 依赖。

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

此前 GPU 训练和恢复测试使用 PyTorch 2.15.0+cu132 和 Transformers 5.20.2。当前安装固定为 PyTorch 2.16.0 和 Transformers 5.25.1，训练和恢复需另行验证。要复现实验，请记录 TitanInfra 和 TorchTitan 的确切提交，并使用同一版本的 README、配方和 API 文档。

根 Dockerfile 的目标环境：CUDA 13.2.2 / PyTorch 2.16.0+cu132 / Transformers 5.25.1 / vLLM 0.35.0 （使用已安装的 PyTorch 源码编译 vLLM）。

```bash
git clone https://github.com/zzhaobh/titaninfra.git
cd titaninfra
git rev-parse HEAD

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

### 用 Python 转换 RecordV1

以下代码使用 CPT 的两路原始输入。先创建 `/exports`，两个目标目录都应尚不存在。
`write` 写出已经读取的记录，`convert` 一次完成读取和写入。虽然路径带有文件后缀，
两份输出都是包目录。切换训练路径前，分别检查内容和身份是否一致。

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

### Message 结构转换

先校验样本结构，再把对话转换为 Hugging Face 消息字典。系统提示词占据第一项，
权重依次对应系统、用户和助手。转回内容块时需要另存自定义权重。此文本转换会跳过图像。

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

要检查训练标签，接着把同一个 `sample` 交给本地 Qwen3 分词器。
逐个位置对照输入 token、对应标签和文档内的位置。

```python
from transformers import AutoTokenizer
from titaninfra.data.sft.dispatch import tokenize_sample

tokenizer = AutoTokenizer.from_pretrained("/models/Qwen3-8B", local_files_only=True)
encoded = tokenize_sample(sample, tokenizer=tokenizer, family="qwen3")
print(encoded.input_ids, encoded.labels, encoded.positions)
```

完整的 [RecordV1/Message API 参考](docs/zh-CN/api.md#grain-cli-and-recordv1-api)和
[Message 系统指南](docs/zh-CN/data.md#message-系统-schema)包含 schema、loss
weight、history policy、tools、image、校验和端到端用法。

## 公开 API

### 检查点转换

CPT 示例会给输出路径追加 `_api-tour-cpt`。导出时使用已完成的 step 目录。
下面两个方向可以独立执行，选择需要的一项并指定新目录。要恢复优化器状态和 Grain 游标，请使用原始分布式检查点（DCP）。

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

### 分词器、模型检查与损失曲线

下载操作只获取分词器文件。检查权重时要指向完整的本地模型目录，比较损失时要提供两个已有的训练日志目录。

```python
from titaninfra import compare_losses, diagnose_hf_checkpoint, download_hf_assets

tokenizer_dir = download_hf_assets("Qwen/Qwen3-8B", asset_types="tokenizer")
report = diagnose_hf_checkpoint("/models/Qwen3-8B", model_name="Qwen3-8B", verbose=True)
curves = compare_losses(["/outputs/run-a", "/outputs/run-b"], metric="loss", show=False)
```

### 模板与 MoE 监控

模板按名称注册。传入空的 `model_parts` 可以在 CPU 上检查监控对象。
要观察实际路由，监控器需要拿到包含专家层的模型分片。

```python
from titaninfra import MoEBiasSchedule, MoEHealthPlugin, get_template, list_templates, register_template

template = get_template("qwen3")
register_template(template)
print(list_templates())

health = MoEHealthPlugin(model_parts=[])
bias_schedule = MoEBiasSchedule(calibration_steps=100)
print(health.has_moe, bias_schedule.calibration_steps)
```

### 常用导入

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

`ModelConfig`、`TrainConfig` 和 `StreamConfig` 刻意要求显式写出算法相关字段，避免 recipe 静默依赖隐藏的优化器、精度、attention 或 warmup 默认值。详见 [API 参考](docs/zh-CN/api.md)。

## 当前范围与未来方向

- **训练**支持 Grain 文本、对话和混合数据流，提供断点恢复、监控以及适用的 FSDP2、TP、CP、EP 组合。可用架构见[模型家族](#模型家族)。
- **强化学习**支持 GRPO、无价值头的 PPO 和同步 actor-critic PPO。同步多轮专家回放可与价值头组合使用。支持的模型、优化器和调度方式见 [RL 指南](docs/zh-CN/rl.md)。
- **当前限制**包括流水线并行和预填充与解码分离部署尚未开放。采用流水线调度时，采样策略最多落后一次更新。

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
