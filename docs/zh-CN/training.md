# 训练与完整 recipe

[English](../en/training.md) · [README](../../README.zh-CN.md)

我们使用同一个 TorchTitan 引擎执行 Pretrain、SFT 和 CPT。训练阶段由数据流决定，因此你可以在不同 recipe 中共用模型与分布式配置。全部字段见[配置参考](config.md)。

## 1. 准备 MDS 数据

按照[数据指南](data.md)生成文本和/或消息 MDS，并包含 `stream_stats.json`。有效训练目录必须包含 MDS 分片和 `index.json`，tokenizer 名称必须与 recipe 一致。

## 2. 完整 Pretrain recipe

打开 [examples/pretrain.py](../../examples/pretrain.py) 并替换中性路径。其 `build_config()` 返回 `(model, train, streams)`，没有副作用。

关键设置：

- 模型：`qwen3/8B`，`dp_shard=-1`，bf16 计算，fp32 master weight，flex + block-causal attention，选择性激活重计算。
- 优化器：AdamW，`lr=3e-4`，`beta1=0.9`，`beta2=0.95`，`eps=1e-8`，`weight_decay=0.1`，fp32 optimizer state。
- 调度：`steps=100_000`，`warmup_steps=2_000`，cosine decay，`min_lr_ratio=0.1`，`max_grad_norm=1.0`。
- 数据：两路文本流，`proportion=0.7/0.3`，`HARD_TRUNCATE`，16K 序列长度，显式 epoch 余量。
- Checkpoint：每 1,000 步保存一次，保留最近三份。

文件显式设置了全部必填字段：

```text
Model: dtype, param_dtype, attn_backend, attn_mask_type, ac_mode, compile
Train: local_batch_size, global_batch_size, seq_len, optimizer_name,
       lr, beta1, beta2, eps, weight_decay, optimizer_state_dtype,
       warmup_steps, min_lr_ratio, lr_decay_type, max_grad_norm
```

本地或分布式启动：

```bash
python examples/pretrain.py
# 分布式示例；请按节点实际 GPU 数调整：
torchrun --nproc_per_node=8 examples/pretrain.py
```

`proportion` 必须显式设置 `steps`，因为 token 比例本身不能决定训练应在何时结束。

## 3. 完整 SFT recipe

打开 [examples/sft.py](../../examples/sft.py)。该 recipe 使用原生 Qwen3 消息编码和 `repeat=3.0`，总步数由 MDS 统计自动推导。

关键设置：

- 模型和精度设置与 Pretrain 相同。
- AdamW 使用 `lr=1e-5`，fp32 master weight 和 optimizer state。
- 序列长度 8,192，200 warmup steps，cosine decay。
- 消息流使用 `family="qwen3"`、`data_type="messages"` 和 `FULL_SAMPLE` packing。
- 每 500 步保存 checkpoint。

```bash
python examples/sft.py
# 或：
torchrun --nproc_per_node=8 examples/sft.py
```

`FULL_SAMPLE` 保护 chat template 和 assistant loss 边界。不要把 SFT 流改为 `HARD_TRUNCATE`，配置校验会拒绝该设置。

### Inkling 2 Mini

[四卡示例](../../examples/inkling2_loop.py)使用独立家族 `inkling2_loop/Mini`。[官方快照](https://huggingface.co/thinkingmachines/Inkling-2-Mini)有 24 个物理层，第 6–17 层共享权重并固定运行三轮。每轮从同一前缀开始，后两轮通过 Q、K、V 和 MLP 四路门读取上一轮的消息。每个 token 共访问 48 层；最后计算一次交叉熵，梯度贯通三轮。`thinking_intent.effort` 控制提示中的推理强度，循环次数由权重配置确定。

先用单独的 `transformers==5.25.0` 环境运行[转换脚本](../../scripts/tools/convert_inkling2_loop.py)。它保留原始 FP32 尺度，解码前 20 层 NVFP4 和后 4 层 MXFP8 专家，输出带视觉塔、词表、模板和处理器的浮点 HF 目录。`mtp.safetensors` 是独立的辅助预测权重。转换和导出都使用与源目录分开的新目录或空目录。

```bash
hf download thinkingmachines/Inkling-2-Mini --revision 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c --local-dir /models/mini-raw
python scripts/tools/convert_inkling2_loop.py /models/mini-raw /models/mini-hf
```

在训练环境中准备 MDS。原文用 `convert_to_mds(..., tokenizer_path="/models/mini-hf", tokenizer_name="inkling2_loop", add_bos=False, add_eos=True, store_token_count=True)`，每篇追加 EOS `200006`。对话用下列命令；图文 JSONL 的 `image` block 使用 `source={"type":"base64","data":"..."}`。模型按原始分辨率补齐 40×40 网格，每个位置展开一个图片 token `200054`。该 ID 只用于图片。

```bash
python scripts/data/convert_sft_to_mds.py --family inkling2_loop --tokenizer /models/mini-hf --source /data/chat.jsonl --output /data/mds/chat
torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py pretrain --hf-path /models/mini-hf --data /data/mds/text --output /outputs/mini-pretrain
torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py sft --hf-path /models/mini-hf --data /data/mds/chat --output /outputs/mini-sft
```

- `scratch` 和 `pretrain` 分别随机初始化、加载官方权重，训练 20 步。`sft` 和 `vision-sft` 分别使用文本、图文消息，训练 15 步。只有 `scratch` 更新专家路由修正偏置。各模式使用不同输出目录。
- 配方使用 FSDP2、标准 all-to-all EP（`pretrain` 为 2，其余为 4）、Flex 文档掩码、全量激活重计算、BF16 计算和 FP32 主权重，`tp=cp=pp=dp_replicate=1`。默认 `--seq-len 2048`；`full_sample` 需要按长度分桶，移位前最多容纳 `seq_len+1` 个 token。
- 也支持 HSDP：`ep` 必须同时整除 `dp_shard` 和专家数。四卡 `debugmodel` 已验证 `dp_replicate=2, dp_shard=2, ep=1/2` 的副本同步和更新；全尺寸示例使用单副本。Mini 目前要求 `tp=cp=pp=1` 和 `ep_backend="standard"`。
- 精确续训：保持数据、打包、随机种子、worker 数和拓扑一致，使用新输出目录，加 `--resume-step /outputs/mini-pretrain/checkpoints/step-10`。对于缺少文档游标的打包流，新建的加载器校验序长、批大小、打乱设置、流顺序、MDS 索引摘要和实际 epoch 大小，再在 CPU 重放已交付的批次。旧检查点缺少这组信息时会提示。恢复耗时随已消费批次数增加。用 `to_hf` 导出时传 `model_name="inkling2_loop/Mini"`、`hf_assets_path="/models/mini-hf"`、`export_dtype="bfloat16"`。

## 4. CPT：混合文本和消息

CPT 使用同一引擎混合不同 stream 类型。所有流使用同一种调度模式，例如都使用 `repeat`：

```python
streams = [
    StreamConfig(
        local="/data/mds/general/train",
        tokenizer_name="qwen3",
        data_type="text",
        repeat=2.0,
        pack_strategy=PackStrategy.HARD_TRUNCATE,
    ),
    StreamConfig(
        local="/data/mds/sft/train",
        tokenizer_name="qwen3",
        data_type="messages",
        family="qwen3",
        repeat=1.0,
        pack_strategy=PackStrategy.FULL_SAMPLE,
    ),
]
```

不要在一次训练中混用 `proportion`、`repeat` 和 `choose`。

## 5. 分布式策略

`ModelConfig` 提供：

- `dp_replicate`：用于 HSDP 布局的数据复制。
- `dp_shard`：FSDP 分片，`-1` 根据 mesh 自动推导。
- `tp`：Tensor Parallelism。
- `cp`：用于长序列的 Context Parallelism。
- `ep`：用于 MoE 模型的 Expert Parallelism。

Pipeline Parallelism 不在当前支持范围内。存在某个配置字段或模型能力，不代表所有 GPU/模型组合都已验证。请先用 debug 模型验证目标拓扑、tokenizer 和 checkpoint 路径。

## 6. Checkpoint 恢复

Trainer 默认在 `dump_folder/ckpt_subdir` 下查找最新 DCP checkpoint。若要从其他 checkpoint 迁移，设置：

```python
train.resume_from = "/outputs/run/checkpoints/step-1000"
```

模型、优化器、调度器和 dataloader 状态可以一起恢复。只有在明确需要部分恢复时，才使用 `exclude_from_loading`。

## 7. 导出 Hugging Face 权重

训练后可将 DCP 转成 safetensors：

```python
from titaninfra import to_hf

to_hf(
    dcp_path="/outputs/run/checkpoints/step-1000",
    output_path="/exports/qwen3-8b",
    model_name="qwen3/8B",
    hf_assets_path="/models/Qwen3-8B",
    export_dtype="bfloat16",
    max_shard_size="5GB",
)
```

如果需要从 HF 权重以 DCP 形式开始训练，使用 `from_hf(...)`。详见 [API 参考](api.md)。

## 8. 原生 RL（GRPO 与 PPO）

原生 RL 是 `titaninfra.rl` 下的独立公开 API（`from titaninfra.rl import
RLConfig, RLTrainer, RLResult, GRPOConfig, PPOConfig`）。它复用
`ModelConfig`/`TrainConfig`，但运行自己以 message 为核心的
rollout/update 运行时：同步 GRPO 或 critic-free PPO、单轮或有界多轮环境、
指令遵循 gym、on-policy DCP-save 与 age-one 流水线调度，以及
committed-barrier DCP 恢复；支持矩阵固定（`kimi_k2_7/Kimi-VL-A3B`，
TP=PP=CP=1，FSDP 之上 EP=2/4，AdamW，fp32 master/state，`kl_coef=0`，
`token_mean`，受控采样）。actor-critic PPO、多轮 expert replay、PD 分离、
超过 1 的 policy age，以及其他模型/优化器都不在本 release。

[examples/rl/](../../examples/rl/) 下的 recipe——从
[kimi_math.py](../../examples/rl/kimi_math.py) 到
[kimi_ppo.py](../../examples/rl/kimi_ppo.py) 与
[kimi_if.py](../../examples/rl/kimi_if.py)——都可安全导入并在 CPU 上构造
冻结配置；CPU 上仅支持构造配置。完整契约见 [RL 指南](rl.md)。
