# Kimi-VL-A3B 五维并行教程

[English](../en/kimi-vl-5d.md) · [项目首页](../../README.zh-CN.md) · [训练指南](training.md) · [配置参考](config.md)

**四张训练卡可以同时做四路 FSDP 和四路专家并行。** 同一组 rank 既分摊稠密参数，也负责 MoE 层的专家计算。下面用 16B 的 Kimi-VL-A3B 演示如何分卡和计算批量。

语言主干采用多头潜在注意力（MLA），共 27 个解码层。第一层使用稠密前馈网络。后续每个 MoE 层为每个 token 从 64 个路由专家中选出 6 个，另有 2 个共享专家独立参与计算。语言和视觉主干的参数见[模型配置](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct/blob/main/config.json)。

## 第一步，算清训练进程数

“五维”可以用来描述以下五种并行策略。实际构建稠密网格时，数据并行拆成两个物理轴，专家并行复用已有 rank。

| 并行策略 | 配置 | rank 之间如何分工 |
|---|---|---|
| 数据并行 DP | `dp_replicate`、`dp_shard` | 各自读取不同的输入行。FSDP 在组内分片保存训练状态，HSDP 再复制分片组并跨副本同步梯度。 |
| 张量并行 TP | `tp` | 多个 rank 分工完成同一层的张量运算。 |
| 流水线并行 PP | `pp` | 把连续的模型层分配到不同流水线阶段。 |
| 上下文并行 CP | `cp` | 切分同一条样本的序列。MLA 的上下文并行实现会收集各段的键和值来计算注意力。 |
| 专家并行 EP | `ep` | 把路由专家分配给不同 rank，再按路由结果把 token 发往对应专家。 |

令 `W` 表示**训练进程数**，`D` 表示独立读取输入的数据并行度。下面的乘法只用于计数，不指定网格轴在内存中的排列顺序。

```text
D = dp_replicate × dp_shard
W = D × pp × cp × tp

S = dp_shard × cp × tp
edp_shard = S / ep                    （S 必须能被 ep 整除）
W = pp × dp_replicate × edp_shard × ep
```

设 `dp_shard=-1` 时，根据第一组公式反推整数分片数。开启 EP 后，稀疏网格重新组织相同的 rank。`edp_shard` 表示每个专家分区剩下的分片度。当前[配置接口](../../titaninfra/config/model.py)没有单独的专家张量并行（ETP）选项。计算总卡数时不要再乘一次 EP 或 ETP。两种网格的维度关系可对照[网格测试](../../tests/test_parallelism_matrix.py)。

## 第二步，跟踪四张卡上的一次更新

设置 `dp_replicate=1, dp_shard=4, pp=cp=tp=1, ep=4`，得到 `D=4`、`edp_shard=1`。每个 EP rank 负责每层 16 个路由专家。下表用连续的专家编号示意分工，每个 rank 每个微批读取一行，共处理两个微批。

| Rank | 先后读取的输入行 | 稠密状态分片编号（共 4 片） | 路由专家编号 |
|---:|---|---:|---|
| 0 | A、E | 0 | 0–15 |
| 1 | B、F | 1 | 16–31 |
| 2 | C、G | 2 | 32–47 |
| 3 | D、H | 3 | 48–63 |

假设 rank 0 上的一个 token 选中了 `2, 9, 17, 23, 40, 63` 号专家。其中两个专家在本地，另外四个分布在其余三个 rank。标准后端通过 NCCL all-to-all 分发 token 并回传结果，再按路由权重合并。这个过程不会增加输入行数。

对于这里的定长文本加载器，梯度累积次数 `global_batch_size / (local_batch_size × D)` 应当是整数。本例为 `8 / (1 × 4) = 2`。每行长度 2,048，每次更新共有 **16,384 个输入位置**。统计损失时要另算有效标签数，因为填充、掩码和文档边界都可能影响监督目标数量。

## 第三步，启动文本继续预训练

本例从已有权重继续训练。由于只使用 `text` 流，`Trainer` 返回的 `result.stage` 为 `"pretrain"`。混合使用 `text` 和 `messages` 流时，阶段才是 `"cpt"`。

将代码保存为仓库根目录下的 `train_kimi.py`。准备带权重和分词器的可信 [Thinking 快照](https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking)、每行包含 `text` 字段的 JSONL 文件以及新的输出目录。模型通过 TorchTitan 的 `kimi_k2_7` 注册表加载，数据流用 `kimi_vl` 选择分词方式。这里使用 `data_loading="full_preload"`，加载进程数设为 0。

计算精度和存储精度可以分开选。支持混合精度的算子使用 BF16，可减少计算时的显存占用。主权重保留 FP32，避免小幅更新舍入后消失。AdamW 还要用 FP32 存储一阶矩和二阶矩。分片前，每个可训练参数的主权重和两个矩合计约占 12 字节，梯度、激活和临时缓冲区另计。

加长序列后如果显存不足，可以减小本地批量、增加梯度累积次数，保持全局批量不变。本例本地批量已经是 1，因此使用选择性激活重计算，在反向传播时重做部分前向计算，减少需要保留的激活。这不会缩小 AdamW 状态。需要为不同层设置学习率时，参见[配置指南](config.md)。

```python
from titaninfra import Trainer
from titaninfra.config import AdamWConfig, CosineSchedulerConfig, ModelConfig, PackStrategy, StreamConfig, TrainConfig

hf = "/models/Kimi-VL-A3B-Thinking"
model = ModelConfig(
    name="kimi_k2_7/Kimi-VL-A3B",
    # For a new allocation, recompute dp_shard and check EP divisibility.
    dp_replicate=1,  # One copy of the sharded group.
    dp_shard=4,  # Shard dense parameters across trainer ranks.
    pp=1,  # Each rank runs every decoder layer.
    cp=1,  # Each rank processes the full sequence.
    tp=1,  # Keep each attention projection on one rank.
    ep=4,  # Distribute routed experts over the same ranks.
    ep_backend="standard",  # Use the standard all-to-all implementation.
    dtype="bf16",  # Cast weights for mixed-precision computation.
    param_dtype="fp32",  # Update persistent weights in FP32.
    attn_backend="flex",
    attn_mask_type="block_causal",  # Isolate packed documents and conversations.
    ac_mode="selective",  # Recompute selected activations to save memory.
    compile=False,  # Keep Kimi-VL defaults. FlexAttention compiles separately.
)
stream = StreamConfig(
    local="/data/kimi-text.jsonl",
    data_type="text",
    family="kimi_vl",  # Use Kimi's native message and text conventions.
    tokenizer_name="kimi_vl",
    proportion=1.0,  # Sampling weight per packed row.
    pack_strategy=PackStrategy.HARD_TRUNCATE,
    add_bos_eos=True,
)
train = TrainConfig(
    # Keep tokenizer_path and hf_ckpt_path on the same snapshot.
    data_loading="full_preload",  # Materialize packed rows in host RAM on each rank.
    tokenizer_path=hf,
    # Preserve global batch for a fixed row budget. Here we accumulate twice.
    local_batch_size=1,  # Rows per data rank per microbatch.
    global_batch_size=8,
    seq_len=2_048,  # Maximum input positions per row, including padding.
    # Revisit warmup and save cadence when changing the update count.
    steps=20,
    scheduler=CosineSchedulerConfig(
        warmup_steps=5,  # Ramp up the learning rate for this many updates.
        min_lr_ratio=0.1,  # Set the decay floor relative to each group's peak.
    ),
    optimizer=AdamWConfig(
        state_dtype="fp32",
        lr=1e-5,  # Peak rate before per-group scaling.
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,  # Decoupled AdamW weight decay.
    ),
    max_grad_norm=1.0,  # Clip the global gradient norm before the update.
    dump_folder="/outputs/kimi",
    task_name="ep4",
    ckpt_subdir="ckpt",
    log_interval=1,
    ckpt_interval=10,
    num_workers=0,  # Packing runs in this process.
    enable_wandb=False,
)

if __name__ == "__main__":
    result = Trainer(model=model, train=train, streams=[stream], hf_ckpt_path=hf)
    print(result)
```

```bash
torchrun --standalone --nproc-per-node=4 train_kimi.py
```

先在四张卡上试改一个参数。将 `ep` 改为 2 后，每个 EP 分区负责 32 个路由专家，`edp_shard=2`，全局批量仍为 8 行。如果改为把 `seq_len` 加倍到 4,096，想维持每次更新 16,384 个输入位置，就将 `global_batch_size` 调到 4，此时一个微批即可完成一次更新。调整训练步数时也要检查预热步数和保存间隔。

## 第四步，推算更大的网格

**以下只演示算术。** 在 32 个训练 rank 上，假设五个稠密轴的并行度都为 2，EP 为 4。稠密网格有 `2 × 2 × 2 × 2 × 2 = 32` 个 rank。固定流水线阶段和数据副本后，每组有 `2 × 2 × 2 = 8` 个 rank 可供重排，因此 `edp_shard=8/4=2`。稀疏网格的乘积也是 `2 × 2 × 2 × 4 = 32`。本地批量为 1 时，每个微批只读取 4 行独立输入。虽然 32 能被 16 整除，但组内只有 8 个 rank，无法设置 EP=16。

维度能整除并不保证 Kimi-VL 能按该布局训练。TP=2 时，QK-Clip 钩子可能把全局注意力头的缩放系数应用到本地 MLA 分片上，导致形状不匹配。本教程的 Kimi-VL 配方保持 TP、CP、PP 和 `num_pp_microbatches` 均为 1。其他模型请先核对[流水线约束](config.md#并行与显存)。

## RL 分卡算例

先取 `W = resources.trainer_gpus`。每增加一张生成专用卡，就多一个 vLLM 副本，
`W` 保持不变。下表设置 `dp_shard=-1`、TP=CP=PP=1。算完 rank 数量后，
还要核对具体模型的限制。

| [设备分配](rl-settings.md#5-资源) | 训练卡数 `W` | 副本数 `dp_replicate` | `dp_shard` | EP 选择和结果 |
|---|---:|---:|---:|---|
| 8 张全部同卡 | 8 | 1 | 8 | EP8 对应 `edp_shard=1` |
| 8 张全部同卡 | 8 | 2 | 4 | 每个副本内能用 EP4，EP8 会跨副本 |
| 8 张生成卡中前 4 张兼做训练 | 4 | 1 | 4 | 能用 EP4，生成副本 4–7 使用专用卡显存预算 |
| 4 张训练卡和 4 张独立生成卡 | 4 | 1 | 4 | 能用 EP4，显式指定 `dp_shard=8` 会报错 |
| 2 张训练卡和 6 张独立生成卡 | 2 | 1 | 2 | 能用 EP2，6 个 TP1 vLLM 副本提供采样 |
| 6 张全部同卡，Mini 有 128 个专家 | 6 | 1 | 6 | EP2 对应 `edp_shard=3`。EP6 虽能整除 6，却无法均分 128 个专家 |

分片数必须是正整数。例如 4 张训练卡不能组成 3 个等大的副本。
选择布局时传入 `device_ids=("3", "1", "0", "2")`，指定两张训练卡，
则逻辑设备 3 和 1 负责训练。`ColocatedGPUConfig(gpus=4, trainer_gpus=2)`
在 4 张卡上都运行生成副本。`DisjointGPUConfig(trainer_gpus=2, generator_gpus=2)`
只在 0 和 2 上生成。逻辑编号对应作业获配设备列表中的位置。

## 启动前自检

- 核对实际训练进程数、`S` 是否能被 EP 整除，以及 64 个路由专家能否均分。改变 EP 会改变专家归属，每个 token 仍选择 6 个路由专家。对比各 rank 收到的 token 数，检查路由偏斜。
- 改动 DP 后重算梯度累积次数。对比效率时固定全局输入预算，同时记录最慢 rank 的单步耗时和有效 token 数。
- 只启动一个 Python 控制进程。[GRPO](../assets/kimi_vl/train_grpo.py)
  使用 2 张 EP2 训练卡和 1 张独立的 vLLM 卡。[PPO](../assets/kimi_vl/train_ppo.py)
  使用 2 张 EP2 训练卡和 2 张独立的 vLLM 卡。四卡共享见
  [OpenMath16](rl.md#gpu-分配)。图像 GRPO 要关闭专家回放，文本 MoE 配方可以复用生成时的专家编号。
