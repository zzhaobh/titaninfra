# 训练与完整 recipe

[English](../en/training.md) · [README](../../README.zh-CN.md)

我们使用同一个 TorchTitan 引擎执行 Pretrain、SFT 和 CPT。训练阶段由数据流决定，因此你可以在不同 recipe 中共用模型与分布式配置。全部字段见[配置参考](config.md)。

以下三份 **Kimi-VL-A3B（16B MoE）** 配方使用纯文本数据，分别从同一份
Thinking 权重开始训练，写入独立目录。将每段 Python 代码单独保存为文件，
修改路径后再启动。示例按四张 GPU 配置，长跑前请在实际设备上检查显存和断点恢复。

TorchTitan 注册的模型名为 `kimi_k2_7/Kimi-VL-A3B`，数据流编码器使用
`kimi_vl`。新配方省略 `train.data_loading` 即使用 Grain，已有的 `"streaming"` 写法保持有效。
请按实际模型和布局核对 [Grain 支持范围](#grain-cp-sft)。Kimi-VL 搭配 AdamW 时使用按文档隔离的
FlexAttention、标准 EP、`tp=pp=cp=1` 和原生路由。冻结 `vision_encoder` 时，须省略验证流和
分层学习率配置。正式训练前请先在目标环境验证示例。

**修改训练设置。** 在 `TrainConfig` 中用 `optimizer=AdamWConfig(...)` 设置基础学习率
`lr` 和矩状态精度 `state_dtype`，用 `scheduler=CosineSchedulerConfig(...)` 设置预热和衰减。
`max_grad_norm` 保持在外层。切换优化器前请核对
[字段归属和限制](config.md#优化器与-lr-调度)。调整学习率后，可在申请设备前
[检查每个参数组的峰值](training-settings.md#核对计划与实际运行值)。

<a id="1-准备-grain-输入"></a>

## 1. 准备 Kimi-VL 权重和数据

按[训练依赖安装说明](../../README.zh-CN.md#elastic-grain)安装固定版本的
TorchTitan 引擎，另确认环境中有 `tiktoken`。所有进程都要能读取
`/models/Kimi-VL-A3B-Thinking` 下的完整 HF 检查点，以及与其配套的
`tiktoken.model`、`tokenizer_config.json` 和 `tokenization_moonshot.py`。
分词器加载时可能执行本地 Python 代码，请使用可信版本。

Grain 可在支持的数据流上读取本地 JSONL、Parquet、Lance 和完整的
[RecordV1 目录](data.md#recordv1)。使用数据包时，`local` 指向整个目录，
省略 `stream_id` 和 `split`，让训练器从清单继承。各流应使用不同的 ID。

Grain 按窗口规划，各数据并行 rank 重建分配到的行。加载进程由 Grain 自动分配。三个示例都显式指定 `steps`，
使用默认的 `strict` 耗尽策略。过滤和打包后须有足够的有效输入才能完成所设步数。
多条流均指定比例时，默认按非填充输入分配。

若 CPT 或预训练中的小流会提前读完，可在 `TrainConfig` 中加入
`grain_end_policy="infinite"`。各流可独立续读，Grain 持续按累计输入配比。
例如，占比 30% 的代码流可能在通用文本第一遍读完前已经循环多次。
更改步数或预算前可核对[混合规则](data.md#混合与调度)。

若要固定记录用量，把所有比例换成 `choose` 或 `repeat`，并省略 `steps`。
例如，`choose=700` 和 `choose=300` 表示不放回地选取 700 条通用文本和 300 条代码。
先核对两路有效记录是否充足。训练步数由打包结果决定，启动前请重新检查预热步数。
详见[有限配额与旧预加载实验](data.md#混合与调度)。

## 2. 完整 Pretrain recipe

保存为 `train_pretrain.py`。两路数据的每条记录都应含一个 `text` 字符串，
原文中不预加首尾标记。分词器处理文档边界，`HARD_TRUNCATE` 允许长文档跨行。
通用文本和代码的目标输入占比分别为 70% 和 30%。本例从已有 HF 权重继续训练。
默认的 `exact` 预算要求每步读取 `4 × 16,384 = 65,536` 个非填充输入 token。

```python
from titaninfra.config import (
    AdamWConfig,
    CheckpointSchedule,
    CosineSchedulerConfig,
    LoggingConfig,
    MetricsConfig,
    ModelConfig,
    PackStrategy,
    StreamConfig,
    TrainConfig,
)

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
    compile=False,  # Keep Kimi-VL defaults. FlexAttention compiles separately.
)
# A fresh run targets a 70/30 split of nonpadding inputs across these two streams.
streams = [
    StreamConfig(
        family="kimi_vl",  # Use Kimi's native message and text conventions.
        tokenizer_name="kimi_vl",
        local="/data/general.jsonl",
        stream_id="general-text",
        data_type="text",
        proportion=0.7,  # Target share of nonpadding inputs.
        pack_strategy=PackStrategy.HARD_TRUNCATE,
        add_bos_eos=True,
    ),
    StreamConfig(
        family="kimi_vl",  # Use Kimi's native message and text conventions.
        tokenizer_name="kimi_vl",
        local="/data/code.parquet",
        stream_id="code-text",
        data_type="text",
        proportion=0.3,  # Target share of nonpadding inputs.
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
    shuffle_seed=42,  # Fix the draw order for reproducible replay.
    # One local row per rank gives four rows per optimizer update.
    local_batch_size=1,  # Rows per data rank per microbatch.
    global_batch_size=4,
    seq_len=16_384,  # Maximum input positions per row, including padding.
    steps=100_000,
    optimizer=AdamWConfig(
        state_dtype="fp32",  # Keep AdamW first and second moments in FP32.
        lr=3e-4,  # Peak rate before per-group scaling.
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,  # Decoupled AdamW weight decay.
    ),
    scheduler=CosineSchedulerConfig(
        warmup_steps=2_000,  # Ramp up the learning rate for this many updates.
        min_lr_ratio=0.1,  # Set the decay floor relative to each group's peak.
    ),
    max_grad_norm=1.0,  # Clip the global gradient norm before the update.
    seed=42,
    dump_folder="/outputs/kimi-pretrain",
    last_save_model_only=False,  # Keep optimizer and loader state for recovery.
    logging=logging,
)

if __name__ == "__main__":
    from titaninfra import OfflineTrainer

    result = OfflineTrainer(model=model, train=train, streams=streams, hf_ckpt_path=hf).run()
    print(result)
```

```bash
torchrun --standalone --nproc-per-node=4 train_pretrain.py
```

**按用途选择精度。** `dtype` 控制混合精度计算，本例使用 BF16。
`param_dtype` 控制主权重的存储精度，使用 FP32 有助于保留小幅更新。
`train.optimizer.state_dtype` 单独控制 AdamW 一阶矩和二阶矩的存储精度，本例也用 FP32。
显存紧张时可先缩短序列。若调整精度，先在相同批次上比较损失和梯度范数，再开始长跑。

**先试跑 10 步。** 将 `steps`、`scheduler.warmup_steps`、`MetricsConfig.interval` 和 `CheckpointSchedule.interval`
分别改成 10、2、1 和 5，使用新的输出目录。检查损失和梯度范数是否为有限值，
确认第 5 步已保存。缩短 `seq_len` 可以减少激活占用，也会降低每步的输入容量。
正式训练另用新目录，避免自动续训试跑任务。

## 3. 完整 SFT recipe

保存为 `train_sft.py`。`/data/sft.jsonl` 每行放一段纯文本对话。
用户和助手消息均使用普通文本，省略图片、工具调用和单独的思考块。
原生编码器处理对话边界和助手标签。本例使用 `FULL_SAMPLE`。
8,192 个输入位置可容纳编码后的 8,193 个 token，最后一个仅作预测目标。
更长的对话会被整条跳过。
Grain 按完整行对齐累计预算，目标为每步 `4 × 8,192 = 32,768` 个非填充输入 token。请备足 1,000 步所需的对话。

```json
{"messages":[{"role":"user","content":"2+2?"},{"role":"assistant","content":"4"}]}
```

```python
from titaninfra.config import (
    AdamWConfig,
    CheckpointSchedule,
    CosineSchedulerConfig,
    LoggingConfig,
    MetricsConfig,
    ModelConfig,
    PackStrategy,
    StreamConfig,
    TrainConfig,
)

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
    compile=False,  # Keep Kimi-VL defaults. FlexAttention compiles separately.
)
# The Kimi message encoder inserts role boundaries and the assistant stop marker.
streams = [
    StreamConfig(
        family="kimi_vl",  # Use Kimi's native message and text conventions.
        tokenizer_name="kimi_vl",
        local="/data/sft.jsonl",
        stream_id="instruction-messages",
        data_type="messages",
        proportion=1.0,  # One stream with an explicit step budget.
        pack_strategy=PackStrategy.FULL_SAMPLE,
        add_bos_eos=False,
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
    grain_budget_policy="cumulative",  # Stay close to the token budget without splitting messages.
    shuffle_seed=42,  # Fix the draw order for reproducible replay.
    # Target four full rows of input tokens. Keep the last conversation intact.
    local_batch_size=1,  # Rows per data rank per microbatch.
    global_batch_size=4,
    seq_len=8_192,  # Maximum input positions per row, including padding.
    steps=1_000,
    optimizer=AdamWConfig(
        state_dtype="fp32",  # Keep AdamW first and second moments in FP32.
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
    ),
    scheduler=CosineSchedulerConfig(
        warmup_steps=100,  # Ramp up the learning rate for this many updates.
        min_lr_ratio=0.1,  # Set the decay floor relative to each group's peak.
    ),
    max_grad_norm=1.0,  # Clip the global gradient norm before the update.
    seed=42,
    dump_folder="/outputs/kimi-sft",
    last_save_model_only=False,  # Keep optimizer and loader state for recovery.
    logging=logging,
)

if __name__ == "__main__":
    from titaninfra import OfflineTrainer

    result = OfflineTrainer(model=model, train=train, streams=streams, hf_ckpt_path=hf).run()
    print(result)
```

```bash
torchrun --standalone --nproc-per-node=4 train_sft.py
```

**按层调整学习率。** AdamW 按顺序用正则表达式匹配模型注册的参数名。
以 `1e-5` 为基础学习率，经过分组后，第 0 至 3 层使用 `5e-6`，
词嵌入使用 `1e-6`，其他参数保留 `1e-5`。预热和衰减再按同一进度缩放各组。
修改 `train.optimizer.lr` 会同时改变各组学习率。该模型采用首个匹配的参数组。
新任务若要统一学习率或设置 `freeze_params=["vision_encoder"]`，请省略
`optimizer.layer_lr_overrides`。

**训练前检查数据。** 可选的转换命令先导出数据，再对照源数据检查记录。用[原生分词示例](api.md)核对助手标签。
目标目录必须是新路径。使用导出包时，将 `local` 改为 `/data/chat.parquet`。
编码长度和监督范围仍需用实际分词器核对。若要接续第 2 节的预训练结果，
按第 7 节导出对应检查点，再将 SFT 的 `OfflineTrainer` 调用中的 `hf_ckpt_path`
改为导出目录。`tokenizer_path=hf` 仍指向原始可信快照。

```bash
python -m titaninfra.data.grain_cli convert /data/sft.jsonl /data/chat.parquet --stream-id instruction-messages
python -m titaninfra.data.grain_cli inspect /data/chat.parquet --baseline /data/sft.jsonl --baseline-stream-id instruction-messages --stats
```

## 4. CPT：混合文本和消息

修改 [train_cpt.py](../assets/kimi_vl/train_cpt.py) 中的路径，从仓库根目录运行。
文本沿用第 2 节的格式，对话沿用第 3 节的格式。每段对话编码后最多可有
4,097 个 token，包含最后一个预测目标。超长对话整条跳过。
目标为每步 `8 × 4,096 = 32,768` 个非填充输入 token。`grain_budget_policy="cumulative"`
按完整行对齐累计预算，每步行数和微批数可能变化。被掩蔽的提示词会减少监督量。

```python
from titaninfra.config import (
    AdamWConfig,
    CheckpointSchedule,
    CosineSchedulerConfig,
    LoggingConfig,
    MetricsConfig,
    ModelConfig,
    PackStrategy,
    StreamConfig,
    TrainConfig,
)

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
    reduce_dtype="fp32",  # Keep gradient reduction precision fixed across runs.
    fsdp_defer_gradient_reduction=False,  # Reduce FSDP gradients after each group.
    attn_backend="flex",
    attn_mask_type="block_causal",  # Isolate packed documents and conversations.
    ac_mode="selective",  # Recompute selected activations to save memory.
    compile=False,  # Keep Kimi-VL defaults. FlexAttention compiles separately.
)
# A fresh run targets a 70/30 split of nonpadding inputs across these two streams.
streams = [
    StreamConfig(
        family="kimi_vl",  # Use Kimi's native message and text conventions.
        tokenizer_name="kimi_vl",
        local="/data/raw/pretrain.jsonl",
        stream_id="text",
        data_type="text",
        proportion=0.7,  # Target share of nonpadding inputs.
        pack_strategy=PackStrategy.HARD_TRUNCATE,
        add_bos_eos=True,
    ),
    StreamConfig(
        family="kimi_vl",  # Use Kimi's native message and text conventions.
        tokenizer_name="kimi_vl",
        local="/data/raw/sft.parquet",
        stream_id="messages",
        data_type="messages",
        proportion=0.3,  # Target share of nonpadding inputs.
        pack_strategy=PackStrategy.FULL_SAMPLE,
        add_bos_eos=False,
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
    grain_budget_policy="cumulative",  # Stay close to the token budget without splitting messages.
    shuffle_seed=42,  # Fix the draw order for reproducible replay.
    # Target eight full rows of input tokens. Whole conversations can change the group count.
    accelerator_graph="off",  # EP=4 already requires eager execution.
    # Compare preparing all groups up front with preparing each just before use.
    preprocess_microbatch_groups_lazily=False,  # Set True for the second run.
    local_batch_size=1,  # Rows per data rank per microbatch.
    global_batch_size=8,
    seq_len=4_096,  # Maximum input positions per row, including padding.
    steps=1_000,
    optimizer=AdamWConfig(
        state_dtype="fp32",  # Keep AdamW first and second moments in FP32.
        lr=3e-4,  # Peak rate before per-group scaling.
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,  # Decoupled AdamW weight decay.
    ),
    scheduler=CosineSchedulerConfig(
        warmup_steps=100,  # Ramp up the learning rate for this many updates.
        min_lr_ratio=0.1,  # Set the decay floor relative to each group's peak.
    ),
    max_grad_norm=1.0,  # Clip the global gradient norm before the update.
    dump_folder="/outputs/kimi-cpt",
    last_save_model_only=False,  # Keep optimizer and loader state for recovery.
    logging=logging,
)

if __name__ == "__main__":
    from titaninfra import OfflineTrainer

    result = OfflineTrainer(model=model, train=train, streams=streams, hf_ckpt_path=hf).run()
    print(result)
```

```bash
torchrun --standalone --nproc-per-node=4 docs/assets/kimi_vl/train_cpt.py
```

## 5. 分布式策略

### Kimi-VL 的 5D 并行

先看稠密层的进程布局，再看路由专家如何使用这些进程。改变稠密层布局会影响
能独立取数的进程数。专家并行在已有进程内分配 MoE 工作。详见 [Kimi-VL](kimi-vl-5d.md)。

| 维度 | 切分或分配的对象 | 四卡配置 |
|---|---|---|
| DP 数据并行 | 各进程读取不同的行，组内切分模型状态，组间复制 | `dp_replicate=1`、`dp_shard=4` |
| TP 张量并行 | 单层内部的张量运算 | `tp=1` |
| PP 流水线并行 | 按层划分的流水线阶段 | `pp=1` |
| CP 上下文并行 | 同一序列中的位置 | `cp=1` |
| EP 专家并行 | 路由专家及发给专家的 token | `ep=4`、`ep_backend="standard"` |

稠密层的进程数为 `dp_replicate × dp_shard × cp × tp × pp`，
这里是 `1 × 4 × 1 × 1 × 1 = 4`。EP 复用这四个进程。只有 DP 和 EP 跨卡。
此前 Kimi-VL 的双路 TP 试验在第一次优化器更新时因 QK 裁剪失败，因此保留
`tp=1`。这些示例也没有验证该模型的 PP 或 CP 训练。

**核对梯度累积。** 四个 DP 进程使用 `local_batch_size=1`，
[每组只有一个微批](config.md#并行与显存)，每组最多可容纳 `4 × seq_len` 个输入位置。
预训练和 SFT 的目标各相当于装满一组，CPT 的目标相当于装满两组。
SFT 与 CPT 使用累计预算，每步实际使用的完整行数与微批数可能变化。
查看 `grain.jsonl` 中的 `gas` 核对每个进程的微批数，用 `per_stream` 核对各流的输入和监督 token 数。

### 用保存的计划启动

[共享启动脚本](../../scripts/tools/launch_multinode.sh)可以通过可选的
`TITANINFRA_PLAN` 读取计划文件。用实际要运行的配方生成 JSON，
修改配方或资源分配后重新生成。

预训练和 SFT 的所有进程都要使用同一份计划，包括完整的候选节点数列表。
创建运行目录前，各进程会核对已验证的计划摘要。各节点的本地路径和 JSON
缩进可以不同。如果部分进程缺少计划或读到了不同版本，先逐台检查
`TITANINFRA_PLAN` 和挂载文件，再重新启动。

假设仓库根目录下的 `train_mini.py` 采用[两个副本的并行布局](config.md#在-cpu-上检查-gpu-分配)，
在模块顶层定义 `model` 和 `train`，只在 `if __name__ == "__main__":` 中启动训练。
提交作业前，在该目录运行一次下面的脚本。将输出路径换成可写且所有节点都能读取的共享路径。

```python
from pathlib import Path

from titaninfra.config import ClusterConfig, preflight
from train_mini import model, train

cluster = ClusterConfig(nodes=2, gpus_per_node=8, gpu_memory_gb=96)
report = preflight(cluster=cluster, model=model, train=train, node_counts=range(1, 9))
report.require_valid(nodes=2)
Path("/shared/mini-plan.json").write_text(report.to_json(), encoding="utf-8")
```

启动前可调用 `report.explain(model=model, train=train, nodes=2)`。
`report.summary()` 给出候选节点和检查结果，`explain` 进一步显示输入值、解析值和依据。
计划版本 2 使用嵌套优化器和调度器配置生成指纹。旧版计划请用原配方对应的新配置重新生成。
恢复检查点时保留历史清单，参见[读取旧清单](training-settings.md#读取旧清单)。

保存计划不会自动分配 GPU。请向调度器申请 **2 个节点，每节点 8 卡**。
使用调度器提供的节点编号、主节点地址和 GPU 数，在每个 Pod 的仓库根目录各执行一次以下命令。

```bash
export TITANINFRA_PLAN=/shared/mini-plan.json
bash scripts/tools/launch_multinode.sh train_mini.py
```

同时使用 `ELASTIC=1`（默认）和 `TITANINFRA_PLAN` 时，每次组网后所有进程共享同一轮次
`generation`。只要还有原来的启动代理，就能沿用作业身份 `owner`。各进程要按相同顺序
调用训练入口，从零开始的调用序号就是 `slot`。可在 `run.json` 的 `elastic_membership`
中核对轮次和序号。

未提供计划时，弹性作业沿用普通 c10d 重启机制。静态启动（`ELASTIC=0`）仍会校验传入的计划。
这两种方式都不能写入受保护的 Grain 检查点目录。

弹性作业的 `N:M` 是闭区间，两个端点以及中间每个整数都必须通过检查。
本例的 `2:8` 包含 3、5、7 个节点，这三种规模都无法组成完整的 EP8 组。
可以从 `report.valid_node_counts` 中选定一个固定规模，或把候选值逐个列给支持离散取值的调度器。
调整规模前还要检查 [Grain 恢复条件](#grain-dcp)。

对各候选规模比较 `token_target`。准备 [Grain 恢复](#6-checkpoint-恢复)时，向预检传入 `checkpoint=`，
扩缩容前核对已存预算和下一步游标。历史 `full_preload` 报告记录 `rows_per_step`，
自动设置的行数可能随 DP 规模变化。

RL 请[单独生成单机计划](config.md#单机-rl)，在一台主机上用启动脚本的
`--controller` 选项运行。控制器会自行启动训练和生成进程。

## 6. Checkpoint 恢复

上面的示例请按 [Grain DCP](#grain-dcp) 恢复。切换训练阶段时使用导出权重和新目录。
跨加载器迁移请保留原配方和检查点。

**历史 `full_preload` 恢复。** 使用原版本从 `dump_folder/checkpoints` 下最近的完整 DCP 同时恢复模型、
优化器、调度器、`dataloader` 和 `train_state`。仅更改加载模式无法转换游标。以下说明限此旧格式。

恢复[旧预加载实验](data.md#混合与调度)时保留原来的 `choose` 或 `repeat` 配方。
若要迁移到按比例抽取打包行的配方，请新开实验。

保持源数据内容及顺序、分词器、流权重或配额、打乱设置和种子、`seq_len`、模型并行布局
（TP、PP、CP、EP）及每步全局打包行数不变。加载器重新构造打包行并重放已完成的抽样。
训练后期恢复时，重放耗时可能增加。

只在一次优化器更新完成后调整规模。原来的每步全局行数必须能被新布局下的
`DP × local_batch_size × num_pp_microbatches` 整除，商就是新的梯度累积步数（GAS）。
若自动批量会改变行数，请显式设置 `global_batch_size`。修改配方后，已有启动计划须重新生成。

- **加载器 v2。** 可以同时调整 DP 规模和 `local_batch_size`。
  加载器把已消费的全局行数换算为新布局下的微批数。
- **加载器 v1。** 即使调整 DP 规模，也必须沿用原 `local_batch_size`。
  旧检查点未记录原始本地批量和序列长度，恢复前请对照原配方核实这两项。

加载器和训练状态都读入后，系统用已完成的更新步数和累计输入 token 数核对游标，
再按新 DP 规模换算每个 rank 的累计 token 数。计数不一致时恢复会中止。
多机扩缩容恢复仍待实测。

## 7. 导出 Hugging Face 权重

CPT 完成后，在能容纳模型及导出缓冲区的主机上单独执行一次转换。
导出其他任务时，同时替换输入步目录和目标路径，分词器和模型配置应与原训练一致。
请保留 DCP 供训练恢复。

```python
from titaninfra import to_hf

to_hf(
    dcp_path="/outputs/kimi-cpt/checkpoints/step-1000",
    output_path="/exports/kimi-vl-cpt",
    model_name="kimi_k2_7/Kimi-VL-A3B",
    hf_assets_path="/models/Kimi-VL-A3B-Thinking",
    export_dtype="bfloat16",
    max_shard_size="5GB",
)
```

**保留原始分词器。** 导出会复制常规配置文件，但不包含 Kimi 快照根目录的
`tiktoken.model` 和 `tokenization_moonshot.py`。加载导出权重时，请单独指定
原始分词器目录。

用 `from_hf` 可以将 HF 权重导入 DCP。详见 [API 参考](api.md)。

## 8. 原生 RL（GRPO 与 PPO）

从 `titaninfra.config` 导入 `ModelConfig`、`TrainConfig`、`RLConfig` 和算法配置。
用 `from titaninfra import RLTrainer` 导入控制器，用 `from titaninfra.rl import RLResult` 导入结果类型。
控制器采集消息、给回答打分、更新策略，再将权重发布到推理副本。
GRPO 和 PPO 都须省略 `train.data_loading`。训练器直接接收 rollout 批次。
用 `environment.dataset` 和 `dataset_kwargs` 选择题目来源。
GRPO、PPO、专家回放、调度和恢复的支持组合见 [RL 参数指南](rl-settings.md)。

[examples/rl/](../../examples/rl/) 下的 recipe——从
[kimi_math.py](../../examples/rl/kimi_math.py) 到
[kimi_ppo.py](../../examples/rl/kimi_ppo.py) 与
[kimi_if.py](../../examples/rl/kimi_if.py)——都可安全导入并在 CPU 上构造
冻结配置；CPU 上仅支持构造配置。完整契约见 [RL 指南](rl.md)。

## Grain 兼容性说明

这些检查仅适用于所列的模型和布局。Kimi-VL AdamW 示例对纯文本使用精确预算，含对话时使用累计预算。
校准、验证流和弹性恢复须分别核实。

**扩容前核对实际执行。** 稠密 Qwen3 可用同一批 Grain 数据对照[融合激活函数](config.md#kernelconfig)
和原生实现。两组均使用 FlexAttention、`tp=pp=cp=ep=1`，保持保存或重算的投影层一致。
CPU 检查覆盖规划、组批后的标签与实际绑定的逐层策略。比较训练速度前，需在 CUDA 上核对
前向损失和梯度。

[稠密模型 TP 或 PP](config.md#并行与显存)先用 AdamW 和无权重文本。
小规模 Gloo 对照覆盖了分片组件，目标 GPU 布局的完整训练和恢复仍需验证。
[Kimi K3 DistMuon](config.md#优化器与-lr-调度)使用精确的文本预算与原生分词器。
请分别核对优化器分组、已保存的后端与[数据游标连续性](data.md#选择训练数据加载方式)。

### Grain 分块指标

Qwen3 Grain 消息训练及固定消息验证集通过 `TrainConfig.logging.diagnostics` 启用分块指标，见 [Grain 监控示例](config.md#profilingconfig)。CPT 的预训练目标归入 `text`。

训练日志窗口及验证集分别按有效目标跨微批和 DP 求和。`loss_block/tool_use` 为未加权平均 CE，`tokens_block/tool_use` 和 `token_ratio/tool_use` 为数量和占比，`loss_contribution/tool_use` 为加权 CE 和除以窗口全部有效目标数。另有 `thinking`、`text`、`stop`。验证键加 `eval_`。空块省略 CE。

## Grain chunked CE

稠密模型的 Grain SFT 在 Flex 和纯 DP 下支持分块交叉熵。一个微批含 8,192 个位置，分为 8 块时每块含 1,024 个位置。

TorchTitan 的 `ChunkedLossWrapper` 保留输出头，加权流由内部 `WeightedCELoss` 应用逐 token 权重。训练以本次更新的全局有效标签数为分母。验证跨批次、跨 rank 汇总交叉熵分子后，除以验证集有效标签总数。权重只缩放分子。

DCP 恢复须保持 `chunked_loss` 开关一致，启用时还须保持 `loss_num_chunks` 一致。该配方不支持 MoE/EP、Inkling 和图像。

## GPT-OSS 20B Grain 纯文本

`gpt_oss/20b_titaninfra` 使用双进程（`dp_shard=2`，`dp_replicate=tp=pp=cp=ep=1`）、Flex `block_causal`、BF16 参数与计算、全量激活重计算，设置 `compile=False`。MuonAdamW 设置 `muon_gather_mode=False`、`muon_include_router=False`。指定 `grain_budget_policy="exact"`、`grain_end_policy="infinite"`，本地/全局批量 1/2，序列长 4096，30 步，打乱种子 42。`dump_folder` 与 HF 权重和输入分开存放。

单个本地 `text` 流指向原始 JSONL 或完整 RecordV1 包。使用权重附带的分词器，指定 `family=tokenizer_name="gpt_oss"`、`proportion=1.0`、`hard_truncate` 和 `add_bos_eos=True`。长文跨行时也只在文档首尾各加一次 BOS 和 EOS。实测范围为双进程 CPU/Gloo 数据路径。

## Grain CP SFT

常规 Grain 训练使用已注册的稠密 Qwen3 或 Qwen2.5、Flex 和纯 DP（`tp=pp=cp=ep=1`），支持 AdamW 或 MuonAdamW。打包用 `block_causal`，causal 需显式 `no_pack`。下表列出实验性 CP 对话微调的全部组合。CPU/Gloo 已验证小样本分片、计数和恢复；16 或 32 进程的 GPU 训练、DeepEP 通信和分布式断点恢复仍待验收。

下表的 CP 布局要求单个本地 RecordV1 消息包、完整样本打包、累计预算、本地分词器和 Flex 分块因果注意力。各布局均使用八路 DP 分片、一个副本和 TP=PP=1，不包含媒体、验证流、LoRA、MTP、专家偏置调度或分块交叉熵。

| 模型 | CP / EP | 全局 / 本地批量 | `seq_len` | 流配额或步数 | 优化器 |
|---|---:|---:|---:|---|---|
| `qwen2_5/32B-Instruct_titaninfra` | 4 / 1 | 64 / 4 | 4–36864 | `repeat=10` | AdamW |
| `qwen3/30B-A3B_titaninfra` | 2 / 8 | 32 / 4 | 32768 | `repeat=2` | AdamW |
| `qwen3/30B-A3B_titaninfra` | 4 / 8 | 96 / 6 | 32768 | `repeat=3` | MuonAdamW |
| `qwen3/30B-A3B_titaninfra` | 4 / 8 | 96 / 6 | 32768 | `proportion=1.0`, `steps=50` | MuonAdamW |

稠密模型设 `compile=False`，序列长度须为 4 的倍数。两种 MoE 布局都用 `ep_backend="deepep"`、`compile=True`、`ac_mode="selective"`，保留默认 top-8 路由，不覆盖 `moe_top_k`、辅助损失或负载均衡系数，不冻结专家偏置。

两个 MoE CP4 配方（Math Agent 和 Agentic Think）还要求 `dtype="bf16"`、`param_dtype="fp32"`、`shuffle=True`、`shuffle_seed=9176`、`muon_gather_mode=True`、`muon_include_router=True`、`muon_min_ndim_size=4096`，其余 Muon 必填项也须显式提供。流设 `add_bos_eos=False`、`sft_mask_mode="auto"`，省略 `message_mask` 和 `thinking_scale`。

前三行设置 `grain_end_policy="strict"`，省略 `steps`，按所有入选轨迹推导更新次数。最后一行设置 `grain_end_policy="infinite"`，不设 `repeat` 或 `choose`，跨轮完成 50 步。每次更新选择最接近[累计目标](data.md#为自己的数据选择预算)的整行前缀。只有 8 个逻辑 DP 坐标分配数据；进程数为 DP × CP，EP 在其中划分专家。短行和空槽的填充不计入移位后真实输入或路由。每个 CP 分片的损失贡献只计一次，权重缩放分子，分母是全局有效标签数（`!= -100`）。

### 双阶段 Grain SFT（CP1）

独立的 CP1 布局在 `qwen3/30B-A3B_titaninfra` 上使用八路 DP 分片和 DeepEP EP8。
AdamW 训练的全局批量为 32，本地批量为 1，序列长度为 36,096。
前 100 步学习率为零，AdamW 仍更新动量。该模型没有专家偏置反馈。
从第 101 步开始，消息流独立计算三轮配额并预热学习率。
完整恢复时同时还原两个数据游标、共享优化器和调度器。

## Grain DCP

每个作业在共享 POSIX 文件系统上使用独立的检查点目录。先在实际挂载上验证跨机
`flock` 互斥。Grain 先在临时目录写入分片，再加锁核对写入权限和父检查点，发布 `.metadata`。
保留 `.grain-commit.lock` 和 `.grain-writer.json`，不要改写或删除。如果锁被占用或父检查点已变化，
先停止旧作业的写入，核对最新完整检查点后再重试。双机恢复与扩缩容仍需实测。

- **自动重启。** 如果计划指定了恢复步，首次恢复必须匹配该步。后续轮次沿用相同的作业身份、
  计划和调用序号时，可从同一目录中更新的 FULL 检查点继续，前提是继承记录能核对到
  指定步及其校验摘要。每个代理单独计算 `TORCHELASTIC_RESTART_COUNT`，它不能授权跳过指定步。
- **重新提交。** 全部代理都更换后，即使沿用 `JOB_ID` 也会产生新的作业身份。先停止旧作业的写入。
  要继续写入受保护的目录，使用 `ELASTIC=1` 和新计划，明确指定该目录最新提交的 FULL 检查点为父检查点。
  对可信的检查点步目录 `path`，用 `titaninfra.checkpointing.grain` 中的函数取得
  `receipt = verify(path, full=True)` 和 `data, info = header(path)`，
  再向 `preflight` 传入 `checkpoint={"data": data, "info": info, "receipt": receipt}`。
- **写入权限已转交，但新检查点尚未提交。** 若没有与目录记录的写入者匹配的已提交检查点，
  请换用空的 `dump_folder`，将 `resume_from` 指向最近已验证的源检查点根目录后重新生成计划。
  若没有可用的检查点，从原始输入重新开始。只读恢复（`train.logging.save_weights=False`）
  不会申请写入权限。

检查点中的 `weighted` 仅用于恢复训练，包括旧版加权纯文本训练。恢复前后，只有验证流中包含消息时，验证才使用加权损失。

完整恢复 Grain 检查点时保留旧版 `pad=0`；其他保存的填充 ID 必须与分词器一致。

本地文本和消息的 GrainLoader 数据状态绑定逐流有序摘要。同源切换使用完整 [RecordV1 目录](data.md#recordv1)，保持分区、流名、处理器与配方一致。缺少摘要的旧状态须使用原始源。验证游标独立。跨格式验证范围为 CPU 加载器，完整 GPU DCP 恢复另行验收。

`qwen3/30B-A3B_titaninfra` 的实验性 Grain MoE 文本布局包括双路 DP
配合本地专家或标准 EP2，以及八路 DP 配合本地专家或 DeepEP EP8。
两者都要求精确预算和逐流循环，使用硬切分的完整文本行。
单流和混流均使用 `grain_end_policy="infinite"`。
其优化器、注意力和检查点要求仅适用于各自布局。

在支持验证的 Grain 布局中，训练和验证分别绑定分词器。验证从头按源顺序
读取至指定上限，必要时重复读取，不沿用训练配额或打乱顺序。

- 设置 `async_checkpoint="disabled"`、`last_save_model_only=False`、`last_save_in_hf=False`，保持 `exclude_from_loading` 为空。用 `enable_first_step_checkpoint=True` 检查权限，`ckpt_interval` 定期保存。共享 POSIX 目标仅允许一个作业写入，各进程需要读取、遍历、创建及重命名权限。为完整模型、优化器、学习率、RNG、训练与加载器状态、临时副本和历史步预留空间；哈希校验与同步发布增加 I/O。
- 对支持 `hard_truncate` 的 Qwen3 八路数据并行文本配方，各进程和恢复前后必须使用相同的位置规则。`causal` 在整行内使用连续位置，EP8 还可用 `block_causal` 在文档边界归零。切换规则时，加载器和 FULL 恢复都会在取批前拒绝断点。旧断点无法区分这两种规则，按 `block_causal` 读取；若原作业使用连续位置，请在新目录中只加载权重，重新开始 `causal` 训练。
- `train.grain_checkpoint_hash_workers` 控制 Grain 完整断点校验的并发读取数。取值为 1–8 的整数，默认 4，实际并发数不超过分片数。对比时在同一份断点上交换两种并发数的先后顺序，避免把文件缓存收益当成并行收益。每次都校验全部分片。
- Grain MoE FULL 检查点在 `ep > 1` 时记录实际专家并行度，恢复时须保持相同度数。缺少 `expert_parallel_degree` 字段按 EP1 处理，因此缺少该字段的历史断点不能按 EP8 恢复。
- 从 Grain FULL 检查点恢复 `MuonAdamW` 时，`muon_gather_mode=False` 要求 DP 总度数和每个副本的分片数都不变。`muon_gather_mode=True` 时按完整二维矩阵更新，通过其余恢复检查后可改变 DP 度。CUDA 结果不保证逐字节一致。
- Grain 在 `dump_folder` 下选择带 `.metadata` 的最新 `checkpoints/step-N`，若有计划还会核对恢复条件。保持逻辑配方、分词器、快照、总步数和移位后预算一致。调整 DP 或本地批量会改变布局和 GAS；`global_batch_size=-1` 复用已保存预算。显式预算冲突会失败；恢复原设置或新建目录只加载权重。
- 迁移用 `resume_from="/shared/old/checkpoints"` 和新的 `dump_folder`。即使传 `step-N` 也选同级最新步。目标已有检查点时必须与源一致或为其后代，优先使用目标。
- 如果 FULL 检查点记录了弹性作业的写入者，首次在目标目录保存前，Grain 直接从源目录读取，目标目录独立管理写入权限。只要还指定了 `resume_from`，包括中断重试时，都应保持源目录内容不变且可访问。核验首个本地 FULL 检查点后，新启动的作业可以省略 `resume_from`，用该检查点重新生成计划。
- 未选择续训检查点时，`initial_load_path` 优先于 `OfflineTrainer(..., hf_ckpt_path=...)`。HF 设 `initial_load_in_hf=True`；DCP 设 `False`，可传根目录或精确步。兼容旧权重用空目录和 `initial_load_model_only=True`；第零步仅作初始化。完整 Grain 恢复需要包含 `READY` 的完整事务。
- 从 `logs/<stage>/*/attempt-*/grain.jsonl` 检查 `gas`、`per_stream`、`occurrences`、`exclusions`、`pending`、`spans`、填充、负载偏差和计划摘要。核对已接纳数 = 已训练 + 待处理 + 已丢弃。检查点根目录用 `titaninfra.tools.training_checks.check_checkpoint_dir(root, checkpoint_format="grain", expected_next=expected_next)`。非终点需从相同配方独立重放获取下一计划证据，不能取自待检检查点；终点可省略。
- 新版提交事件和 DCP `steps.jsonl` 的 `coordinates.sources` 按流保存源快照摘要。`rows` 按全局打包顺序列出 `[stream_id, 切片列表]`，行号为 `first_row` 加零基下标。切片 `[epoch, ordinal, index, start, stop]` 依次表示轮次、抽取序号、源记录下标及移位前编码文档的半开区间 `[start, stop)`。包括完整消息，不含预取或占位行。旧日志缺失该字段时仅能使用已有证据。

例如待检根目录最新为 `step-2`，从相同配方、快照和种子的独立未中断运行中选取一个 `grain.jsonl`。已完成两步，下一事件的零基 `step` 为 2。替换以下路径：

```python
import json
from titaninfra.data.grain_packing import digest
from titaninfra.tools.training_checks import check_checkpoint_dir

with open("reference/grain.jsonl", encoding="utf-8") as log:
    event, = (e for e in map(json.loads, log) if e["step"] == 2)
expected_next = digest([event[k] for k in ("step", "plan_digest", "row_hashes", "per_stream")])
check_checkpoint_dir("interrupted/checkpoints", checkpoint_format="grain", expected_next=expected_next)
```

终点单独检查： `check_checkpoint_dir("finished/checkpoints", checkpoint_format="grain")`.

## Inkling 2 Mini

Mini 配方可以在 CPU 上读取专家数和学习率规则。根据 `loop.num_experts` 选择能同时整除
单机 GPU 数和专家数的专家并行度。将 `loop.layer_lr_overrides` 传给优化器的 `layer_lr_overrides`。
设置 `loop_lr_multiplier=None` 可省略共享层规则。

```python
from titaninfra.config import inkling2_loop_settings

loop = inkling2_loop_settings("Mini", loop_lr_multiplier=0.5)
```

[Python SFT 配方](../../recipes/inkling2_mini/sft.py)默认使用 AdamW，冻结视觉编码器。
`train.optimizer.layer_lr_overrides` 对第 6–17 层的每个共享参数只应用一次，
三次访问的梯度共同用于一次更新，学习率为当步调度值的 0.5 倍。

[命令行示例](../../examples/inkling2_loop.py)有独立的参数。
`--router-lr-multiplier 0.3` 让循环外的门控使用当步学习率的 0.3 倍，循环内使用 0.15 倍。
两个倍率都必须是有限正数。`--freeze-router` 优先，只冻结门控权重。
专家选择偏置单独控制。复现旧的未缩放调度时可用 `--legacy-unscaled-loop`。
恢复时须沿用原分组和冻结设置。

### DeepEP v2

在 [Mini 预训练、SFT 和 GRPO 配方](../../recipes/inkling2_mini/README.md)中，
只需将 `ModelConfig` 的 `ep_backend="standard"` 改为 `ep_backend="deepep"`。
保持 `tp=cp=pp=1`。配方将 `ep` 设为实际分片数 `dp_shard` 与专家数 128 的最大公约数。
DeepEP 要求 `ep>1`。例如，8 个分片使用 EP8 时，每个 rank 持有每层的 16 个专家。
GRPO 需保持有序专家回放（R3）开启，并在 `RLConfig` 中保留 `inkling2_pre_w2=False`。

每个 worker 需具备 CUDA、SM90 或更新架构的 GPU、DeepEP v2 和 NCCL GIN。
开启日志后，在 `deepep_execution` 中核对 `ep_group_ranks`，
并确认 `dispatcher="GroupUniformDeepEPTokenDispatcher"`。

**核对精度。** 标准 EP 在专家输出投影（W2）后乘以路由权重，DeepEP 在 W2 前相乘，
可能产生不同的 BF16 舍入误差。用相同批次比较损失、梯度和更新后的权重。
GRPO 还需核对专家编号及顺序，并[比较相同动作的对数概率](rl.md#训练与采样精度)。
在相同后端和并行拓扑上单独验证确定性恢复。

**测量每卡每秒有效 token 数。** 固定硬件、并行拓扑、初始权重、优化器、token 预算和存档频率。
预热后，Grain 每个日志窗口计一次有效标签数（`grain/window_labels`），
GRPO 每次更新计一次有效动作 token 数（`train/num_loss_tokens`）。
将全局总数除以实际耗时（秒）和 GPU 数。
Mini 的 DeepEP 支持仍处于实验阶段，端到端训练、恢复和提速效果均待验证。

### 纯文本 SFT 的 DistMuon 配置

[Mini SFT 配方](../../recipes/inkling2_mini/sft.py) 使用 **DistMuon**。已有 AdamW 任务和独立对照可沿用 [AdamW 配方](../../recipes/inkling2_mini/sft_adamw.py)。
在另一组八卡 EP8 的两步对照中，按通用问题答案的
20 个 token 计算，平均负对数似然在 TitanInfra 和 TorchTitan 两种实现下分别上升了
0.132 和 0.120 纳特，均超过该小样本设定的每 token 0.02 纳特上限。
长期训练稳定性、模型质量和持续提速效果仍待验证。

1. 将 [`sft.py`](../../recipes/inkling2_mini/sft.py) 复制为 `recipes/inkling2_mini/distmuon_sft.py`。保留导入和模型设置，基线使用 `freeze_expert_bias=True` 和 `ep_backend="standard"`。将 `hf` 指向已转换的 Mini 浮点权重目录，该目录不能含 `vocab_override.json`。
2. 只保留一条纯文本 `messages` 流，将 `StreamConfig` 中的 `local` 改为本地 Parquet 文件（如 `"/data/chat.parquet"`）或 Parquet 格式的 RecordV1 目录。保持 `full_sample` 和 `add_bos_eos=False`，不设 `resolution_policy`。移位前每段对话不能超过 `seq_len + 1` 个 token。
3. 将副本中从 `logging = LoggingConfig(` 到文件末尾的内容替换为下面的代码。将 `dump_folder` 设为所有 rank 均可访问的新目录。复现短程对照时使用 512 或 1,024 个位置，其他长度请核对 [Mini DistMuon 约束](config.md#mini-distmuon)。保持 QK 裁剪和 `vision_training` 未设置。

```python
from titaninfra.config import DistMuonConfig

logging = LoggingConfig(
    metrics=MetricsConfig(interval=1),
    checkpoint=CheckpointSchedule(interval=1, keep_latest_k=2),
)
base_lr = 5e-6
train = TrainConfig(
    grain_budget_policy="cumulative",
    grain_end_policy="infinite",
    seq_len=512,
    local_batch_size=1,
    global_batch_size=8,
    steps=2,
    scheduler=CosineSchedulerConfig(
        warmup_steps=1,
        min_lr_ratio=0.1,
    ),
    seed=42,
    deterministic_training=True,
    shuffle=False,
    shuffle_seed=42,
    chunked_loss=True,
    loss_num_chunks=8,
    freeze_params=["vision_encoder"],
    optimizer=DistMuonConfig(
        layer_lr_overrides=loop.layer_lr_overrides,
        state_dtype="bf16",
        lr=base_lr,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        muon_lr=base_lr,
        muon_momentum=0.95,
        muon_nesterov=True,
        muon_ns_steps=5,
        muon_ns_dtype="bf16",
        muon_weight_decay=0.01,
        muon_min_ndim_size=4096,
        muon_scale_factor=0.2,
    ),
    max_grad_norm=1.0,
    logging=logging,
    dump_folder="/runs/mini-distmuon",
    tokenizer_path=hf,
    initial_load_path=hf,
    initial_load_in_hf=True,
)

if __name__ == "__main__":
    preflight(model=model, train=train, cluster=cluster).require_valid()
    from titaninfra import OfflineTrainer

    OfflineTrainer(model=model, train=train, streams=streams).run()
```

在每个 Pod 的仓库根目录运行一次[共享启动脚本](../../scripts/tools/launch_multinode.sh)。
单机八卡使用一个 DP 副本、八路分片和 EP8。两个四卡 Pod 使用 HSDP 2×4 和 EP4。
适配器只接受这两种布局。跨主机性能与恢复仍需单独验证。

```bash
bash scripts/tools/launch_multinode.sh recipes/inkling2_mini/distmuon_sft.py
```

示例显式填写八项 Muon 参数。Mini 适配器自动取 `muon_gather_mode=True` 和 `muon_include_router=False`。每个专家的 W13 门控投影和上投影分别更新。共享循环层先累积各次访问的梯度，每个物理权重只更新一次。其余可训练参数由 AdamW 更新，包括路由器。

示例默认用 `"titaninfra"` 后端即时执行 BF16 Newton–Schulz，省略 `dist_muon_compile_ns` 与设置 `False` 等效。另开即时 BF16 参照组时，设置 `dist_muon_ns_backend="torchtitan"`。仅 Mini EP4 搭配 `"titaninfra"` 时可设 `dist_muon_compile_ns=True`，此时可选 `muon_ns_inductor_deterministic`。精度选项见 [Mini 布局](config.md#mini-distmuon)，在线训练见 [Mini GRPO](rl-settings.md#mini-distmuon)。

检查两步的损失和梯度范数是否均为有限值。做[恢复对照](#grain-dcp)时，
选择新的 `dump_folder`，将 `initial_load_path` 指向原来的 `checkpoints/step-1`，
并设置 `initial_load_in_hf=False` 和 `initial_load_model_only=False`。
保持 `resume_from` 未设置，避免选中更晚的断点。保持网格、输入、后端、优化器分组和两步调度不变，
用第二步的结果与连续运行对照。切换优化器或后端时只加载模型权重，重新初始化优化器和学习率调度器。

### AdamW 的视觉训练设置

命令行示例的 `vision-sft` 接受下面的 `train.vision_training` 设置，
让视觉模块中只有连接层参与训练。

```shell
--vision-training '{"backbone":{"freeze":true},"connector":{"lr_multiplier":0.25}}'
```

Mini 的连接层位于视觉塔内部。模型声明也可以指定独立的 projector。SFT 中未指定的组默认可训练，倍率为 1。倍率须为有限正数。冻结优先，冻结组不参与更新、优化器状态和梯度裁剪。该配置与 `freeze_params` 分开使用，语言层学习率规则不能覆盖视觉组。完整 Grain 断点恢复要求原分组和原配置一致。切换分组时需从模型权重开始新的优化器调度。RL 继续冻结两组，权重发布通过验证前会拒绝解冻。

命令行示例可用 `--freeze-vision-encoder` 冻结整个视觉塔及 merger。
Python SFT 配方已设置 `freeze_params=["vision_encoder"]`。
使用 AdamW 时，改用 `vision_training` 前先清除此字段。冻结后的视觉塔仍参与前向计算。
在 `vision-sft` 流上可按下例设置 `image_budget`。窗口要同时容纳正文、图像标记和回答。任何一张图无法保比例放入时，整条样本会被拒绝。

```python
from titaninfra.config import Inkling2ImageBudgetConfig, ResolutionPolicy, StreamConfig

budget = Inkling2ImageBudgetConfig(
    min_side=40, max_side=4096, max_tokens_per_image=1024, max_tokens_total=2048
)
stream = StreamConfig(
    local="/data/messages.parquet", family="inkling2_loop", tokenizer_name="inkling2_loop",
    data_type="messages", pack_strategy="full_sample", add_bos_eos=False,
    resolution_policy=ResolutionPolicy(min_pixels=1, max_pixels=4096**2),
    image_budget=budget,
)
```

`StreamConfig.image_budget` 默认为 `None`，省略时沿用原有序列化和编码。上例使用 Mini 的默认限制。
[Kimi-VL（含 Thinking-2506）](data.md#kimi-vl-图像预处理) 使用 `ImageBudgetConfig`、`ResolutionPolicy()` 和手动掩码。
两种模型均要求完整的 `messages`，使用 `full_sample` 或[受支持的有限配额 `no_pack` 训练流](data.md#为自己的数据选择预算)。
Grain 在移位前的 `seq_len + 1` 个位置中先为完整回答和结束标记预留空间，再安排图像。RL 训练不支持此预算。

[Mini 训练示例](../../examples/inkling2_loop.py)使用独立家族 `inkling2_loop/Mini`。[官方快照](https://huggingface.co/thinkingmachines/Inkling-2-Mini)有 24 个物理层，第 6–17 层共享权重并固定运行三轮。每轮从同一前缀开始，后两轮通过 Q、K、V 和 MLP 四路门读取上一轮的消息。每个 token 共访问 48 层；最后计算一次交叉熵，梯度贯通三轮。`thinking_intent.effort` 控制提示中的推理强度，循环次数由权重配置确定。

先用单独的 `transformers==5.25.0` 环境运行[转换脚本](../../scripts/tools/convert_inkling2_loop.py)。它保留原始 FP32 尺度，解码前 20 层 NVFP4 和后 4 层 MXFP8 专家，输出带视觉塔、词表、模板和处理器的浮点 HF 目录。`mtp.safetensors` 是独立的辅助预测权重。转换和导出都使用与源目录分开的新目录或空目录。

```bash
hf download thinkingmachines/Inkling-2-Mini --revision 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c --local-dir /models/mini-raw
python scripts/tools/convert_inkling2_loop.py /models/mini-raw /models/mini-hf
```

### Grain 数据只读预检

[命令行示例](../../examples/inkling2_loop.py)在从头训练、继续预训练、文本 SFT、图文 SFT 和数据预检中默认使用
`train.seq_len=32768`。`--check-data` 只检查命令行示例自身的配方，不读取上文修改的 Python DistMuon 配方。
命令行示例根据 `torchrun` 的总进程数推导布局。八进程新任务在所有序列长度下
默认使用一个八路分片组和 EP8，每个进程在每个 MoE 层持有 16 个完整专家。
复现历史双副本组布局时指定 `--dp-shard 4 --ep 4`。复现八路分片配 EP4 的历史任务时
指定 `--dp-shard 8 --ep 4`。
其他规模默认一个全局分片组。可用 `--dp-shard` 和 `--ep` 显式覆盖。
EP 必须同时整除分片度和 128 个专家。四进程预训练保留 EP2，SFT 保留 EP4。
启用副本的图文 SFT 必须显式指定 `--freeze-vision-encoder` 或 `--vision-training`。

默认 `global_batch_size=-1`，Grain 按序列长度、DP 宽度、本地批大小和流水线微批
推导初始输入预算。Mini 在 32K、每个进程一行时，四进程的目标是每步 131,072 个
真实输入 token，八进程的目标是 262,144 个。EP 复用这些进程，不额外增加数据副本。

恢复 Grain 游标时沿用已保存的目标，显式传入的 `--global-batch-size` 也要满足这个目标。
在 32K CPU/Gloo 验证中，把同一个 DP8 游标恢复到 1、2、4、8 个进程，下一批均包含
相同的 21 行、255,339 个输入 token 和 53,760 个监督标签，分别累积 21、11、6、3 轮。
完整 DCP 续训仍需兼容的模型和优化器拓扑。

通过 `--resume-step` 续训时，配方从封存的 Grain 检查点读取序列长度、预算策略和
可选的裁切对齐值。显式指定的值须与记录一致。同一 DP 规模下还会沿用已记录的分片度和
EP。旧八卡检查点缺少布局信息时，保留原来两个副本组的默认值。旧作业若用过自定义
布局，需传入原 `--dp-shard` 和 `--ep`。未封存的 2,048 token 作业需传入 `--seq-len 2048`。

常规 Mini AdamW SFT 可用 `--grain-trim-alignment 128` 裁去每个微批在所有 rank 上
都属于填充的尾部。对齐值须为 128 的整数倍，能整除 `seq_len`，且为 `loss_num_chunks`
的整数倍。每个 rank 一行，使用按文档隔离的 FlexAttention。各 rank 从同一计划推导
本轮执行宽度，空行也保持同宽。该选项保留数据游标及全局监督和路由计数，形状变化
可能带来浮点误差。可对照 `grain/window_slots`、`grain/window_executed_slots` 以及
有效输入和监督 token 吞吐。新作业默认关闭裁切。

Grain 使用融合 AdamW 时，`train.optimizer.adamw_moment_cpu_offload_fraction` 或
`--adamw-moment-cpu-offload-fraction` 控制放入主机锁页内存的一、二阶矩比例。
范围为 0（默认，全部保留在设备）到 1（全部放入主机）。循环层等各优化器组
独立按完整参数向上取整。使用时须关闭 FSDP CPU 卸载。GPU 每步都要通过主机
链路读写这些状态，建议从能容纳训练的最小比例开始，同时检查主机内存和单步耗时。
大张量场景可以在启动前向 `PYTORCH_ALLOC_CONF` 追加
`pinned_max_round_threshold_mb:1`。新进程按本次配置放置动量。

在仓库根目录运行，`--hf-path` 指向本地 Mini 词表目录，`--data` 指向本地 Grain 数据源。`--check-data` 使用已启动的 CPU 进程通过 Gloo 运行 `check_streams()`，可省略 `--output`。预检不接受 `--resume-step`。

预检只需词表和数据。它按训练配方构造 TorchTitan `Trainer.Config`，从该配置创建分词器和数据加载器，并按加载器的实际每步 token 预算绑定训练步数和预热步数。配方会校验上下文长度、EP 配置和专家偏置冻结设置；`--seq-len` 超过模型上下文上限时，在读取首批数据前报错。

以下小规模预检显式使用 2,048 token。用实际训练数据预检 32K 配方时，省略
`--seq-len 2048`。

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py pretrain --check-data --hf-path /models/mini-hf --data /data/text.jsonl --seq-len 2048
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py sft --check-data --hf-path /models/mini-hf --data /data/chat.jsonl --seq-len 2048 --grain-budget-policy cumulative
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py vision-sft --check-data --hf-path /models/mini-hf --data /data/vision-chat.jsonl --seq-len 2048 --grain-budget-policy cumulative
```

使用完整 RecordV1 包时，传入含 `manifest.json` 的目录（如 `--data /data/vision-chat.lance`）。预检自动继承 `stream_id` 和 `split`。

从原始文件转包时，若要在相同种子和配方下复现打乱顺序，请显式沿用原流标识。例如，预检对 `/data/vision-chat.jsonl` 使用 `vision-chat.jsonl`，而转换命令默认使用 `default`。

```bash
python -m titaninfra.data.grain_cli convert /data/vision-chat.jsonl /data/vision-chat.parquet --stream-id vision-chat.jsonl
```

示例默认使用 `sft_mask_mode="auto"`：助手消息的正权重归为 1，零权重保持为零。显式块权重仍会缩放正文，EOS 继承解析后的消息权重。

- `scratch` 和 `pretrain` 以 `hard_truncate` 检查 20 步 `text`。Mini 没有 BOS，每篇文档仅在末尾追加一次 EOS `200006`。`sft` 以 `full_sample` 检查 15 步纯文本 `messages`，每条对话移位前最多容纳 `seq_len + 1` 个 token。
- `vision-sft` 按 `full_sample` 检查 15 步图文对话。使用本地 Parquet 或 Lance 的 `messages`：用户消息包含 `image` 块（`source.type="bytes"`，`source.data` 填原始图片二进制字节）和文本提示，随后是助手回复。JSONL 仅支持纯文本。移位前须为图像展开位置留足空间。`images` 统计图片出现次数，`image_tokens` 统计展开的图像位置数。图像位置计入 `inputs`，监督时屏蔽。`labels` 统计有效目标数，`weight` 汇总其有效权重。
- 序列长度须为 8 的整数倍。默认 `exact` 要求每步全局真实输入（不含填充）恰好达到解析后的预算。四进程、序列长度为 2,048 的预检每步 8,192 个，20 步共 163,840 个，15 步共 122,880 个。
- `sft` 和 `vision-sft` 的训练与预检均可显式选择[累计预算](data.md#为自己的数据选择预算)，按给定步数跨轮读取（`infinite`）。四进程预检的 `seq_len=2048` 时，目标值为 122,880。每完成一步 `g`，实际累计输入 `A` 须满足 `-1024 <= A - g*8192 < 1024`。各 rank 的实际计数须与计划一致。
- Rank 0 逐步输出 JSON，包括零基 `step`、各 rank 的 `inputs` 和有效 `labels`，以及 `coordinates`。最终报告含 `check_data`、`dp`、`ep`、`steps`、输入总数 `inputs`、有效标签总数 `labels` 和 `weight`（损失权重之和，未加权时为有效标签数）。

最终报告包含实际解析的 `dp`、`dp_shard` 和 `ep`。预检不调用 `OfflineTrainer.run()`、不加载模型权重，也不恢复 DCP 检查点。GPU 训练和专家通信须另行验证。

规范文本对话和图文对话分别转换到新的 RecordV1 目录，再用四进程 Grain 预检。多模态 Parquet/Lance 消息使用二进制图片字节（`source.type="bytes"`，`source.data` 存原始字节）；JSONL 仅支持纯文本。

```bash
python -m titaninfra.data.grain_cli convert /data/chat.jsonl /data/chat.parquet --stream-id chat.jsonl
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py sft --check-data --hf-path /models/mini-hf --data /data/chat.parquet --grain-budget-policy cumulative
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py vision-sft --check-data --hf-path /models/mini-hf --data /data/vision-chat.parquet --grain-budget-policy cumulative
```

`--check-data` 仅核验 Grain 输入与预算计数。训练布局与恢复条件见 [Grain DCP 指南](#grain-dcp)。
