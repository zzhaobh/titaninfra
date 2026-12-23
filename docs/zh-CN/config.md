# 配置参考

[English](../en/config.md) · [README](../../README.zh-CN.md) · [API 参考](api.md)

我们使用三个 Pydantic 配置类描述一次训练。算法相关字段必须显式写出，
让 recipe 成为可复现的规格，而不是依赖隐藏默认值。

| 配置类 | 职责 |
|---|---|
| `ModelConfig` | 模型 family/flavor、精度、attention、激活重计算和并行策略。 |
| `TrainConfig` | 优化器、LR 调度、batch/step、checkpoint、验证、监控和 profiling。 |
| `StreamConfig` | 数据源、分词器、打包、历史策略与混流。 |

辅助类型包括 `MoEBiasSchedule`、`TrainResult`，以及
[数据格式](data.md)中的 Message schema。恢复训练使用当前新配置，checkpoint
提供权重和状态，不会静默覆盖 recipe。

**哪些设置需要一起改？** 先按下文确定设备布局和批量，再参考
[Kimi-VL 训练教程](training.md)运行完整脚本。重启前请核对
[检查点选择、日志和诊断开销](training-settings.md)。
TitanInfra 把下列对象转换为 TorchTitan v0.5.0 的训练器配置。
Grain 扩展依赖固定为 `0.5.0+titaninfra.grain019`。数据流预算、实验归档和诊断调度由 TitanInfra 管理。

## 选择数据后端

[Kimi-VL-A3B 16B MoE 微调脚本](../assets/kimi_vl/train_sft.py)在普通训练中使用
`data_backend="in_memory"`。两种数据后端都由 TorchTitan 执行模型训练。
旧配方仍可传入 `"torchtitan"`，校验后统一使用 `"in_memory"`，导出配置也写入新名称。
RL 直接消费 rollout 生成的批次，省略 `train.data_backend`。

**内存加载。** 每个 rank 先读入全部数据源并在主机内存中打包，再取自己负责的行。
建议先用有代表性的小样本检查内存。所有训练流统一使用一种混合模式。

| 模式 | 如何设置 `steps` | 采样方式 |
|---|---|---|
| `proportion` 或无配额 | 显式指定正整数 | 按相对权重选流，再取该流的下一条打包行。所有流均省略权重时等概率选流。 |
| `choose` | 显式指定正整数 | Grain 的有限记录配额。在 `in_memory` 下作为相对采样权重，须显式给出 `steps`。 |
| `repeat` | 省略 | Grain 遍数倍数。在 `in_memory` 下乘以打包行数来规划采样。 |

流耗尽后会重新开始一遍。恢复时加载器会重放历史抽样，请保持数据、分词器、
随机种子、批量和并行布局不变。加载器只接受二值损失掩码，受监督的目标若带有
小数损失权重会报错。流的采样权重仍可使用小数。

**Grain** 是受支持模型的默认后端。Kimi-VL-A3B 的预训练、微调和继续预训练均需
`in_memory`。使用 Grain 时，同组内各流的 `stream_id` 须唯一。
`proportion` 或无配额时显式给出 `steps`。有限配额 `choose`、`repeat` 会推导步数。
默认的 `grain_budget_policy="exact"` 要求显式步数与推导结果一致。
[累计预算消息微调](data.md#为自己的数据选择预算)使用有限配额时须省略
`steps` 并使用 `grain_end_policy="strict"`。其他耗尽策略包括 `drop_last`、
`infinite` 和[精确预算下的纯文本硬截断循环](data.md#逐流循环文本)。
更改布局前请查看[预算](data.md#elastic-grain输入预算)、
[恢复](training.md#grain-dcp)和 [CP 限制](training.md#grain-cp-sft)。

用 `model_dump()` 或 `model_dump_json()` 保存 `TrainConfig` 和各个 `StreamConfig`，用 `model_validate()` 或 `model_validate_json()` 重载。未指定的调度选项仍保持隐式。旧文件若已展开所有默认值，请从原始配方重新导出；显式 `steps=100` 仍表示指定 100 步。

## ModelConfig

### 核心字段

| 字段 | 默认值 | 含义 |
|---|---|---|
| `name` | 必填 | TorchTitan 注册名，此处为 `kimi_k2_7/Kimi-VL-A3B`。 |
| `dtype` | 必填 | 计算精度。此配方用 `bf16`。配置还接受 `fp16`、`fp32` 和 `mxfp8`，取决于设备与模型支持。 |
| `param_dtype` | 必填 | 参数持久存储精度可选 `fp32` 或 `bf16`。使用 `fp32` 以保留小幅更新。 |
| `attn_backend` | 必填 | Kimi-VL 的 QK 裁剪要求使用 `flex`。仅部分模型家族支持 `varlen`。 |
| `attn_mask_type` | 必填 | 普通 causal 使用 `causal`，打包文档使用 `block_causal`。 |
| `ac_mode` | 必填 | `none` 保留激活，`selective` 使用 TorchTitan 默认重算策略，`full` 在反向时重算更多内容。转换时拒绝 `memory_budget`。 |
| `compile` | 必填 | `True` 时启用 `torch.compile`。 |

先看微调脚本的模型部分。后面的训练配置沿用这里的导入和 `hf` 路径。
请将 `hf` 指向可信的完整权重目录，其中需包含 Kimi 分词器代码、词表和权重索引。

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
```

**精度选择。** `dtype="bf16"` 控制混合精度计算。`param_dtype="fp32"`
让优化器更新的主权重保持 FP32，减少微小更新被舍入的风险。AdamW 设置
`optimizer_state_dtype="fp32"` 时一阶矩和二阶矩跟随参数精度，因此要保留
FP32 矩状态也应保留 FP32 主权重。选择 BF16 矩状态会启用融合版 AdamW，
并要求 FP32 主权重。支持的 Hopper 及更新 GPU 可用 `dtype="mxfp8"`
将线性层转换为 MXFP8，基础计算精度仍为 BF16。

### 并行与显存

| 字段 | 默认值 | 含义 |
|---|---|---|
| `dp_shard` | `-1` | FSDP shard 度，`-1` 由设备 mesh 推导。 |
| `dp_replicate` | `1` | HSDP/DDP 复制度；`dp_replicate × dp_shard` 是 DP world size。 |
| `tp` | `1` | Tensor Parallel 度。 |
| `pp` | `1` | 流水线阶段按层拆分。Kimi 本配方和定期全模型探针保持为一。 |
| `cp` | `1` | 长序列 Context Parallel 度。 |
| `ep` | `1` | MoE Expert Parallel 度。 |
| `ep_backend` | `"standard"` | 标准后端用 all-to-all。`deepep` 和 `hybridep` 需匹配硬件、库和形状。EP=1 时回退至标准后端。 |
| `fsdp_reshard_after_forward` | `"default"` | FSDP reshard 策略；`always` 偏显存，`never` 偏通信。 |
| `fsdp_explicit_prefetch` | `False` | Kimi 保持关闭。PP 路径告警并跳过，DeepSeek V3 路径拒绝。 |
| `pipeline_parallel_schedule` | `"1F1B"` | 在支持 PP 的路径中决定前向和反向顺序。单阶段不生效。 |
| `context_parallel_load_balancer` | `"ptrr"` | CP 中 `ptrr` 分配 FlexAttention 工作量，`headtail` 配对首尾位置，`None` 关闭均衡。回放时保持不变。 |
| `enable_async_tensor_parallel` | `False` | 仅在接入该选项的编译 TP 路径上请求计算与通信重叠，需有 TP 网格并开启编译。本例保持关闭。 |
| `ac_memory_budget` | `0.5` | 旧版字段。TorchTitan v0.5.0 根据具名区域决定是否重算，打开编译也无法恢复旧版预算搜索。 |
| `ac_offload_block_input` | `False` | 仅普通 CUDA Grain Mini 支持把保留的块输入卸载到主机，要求 `ac_mode="full"`、`compile=False` 和 `cpu_offload=False`。 |
| `cpu_offload` | `False` | FSDP 把分片参数和梯度卸载到主机，需预留内存和传输时间。不能与 AdamW 部分动量卸载并用。 |
| `kernel_impls` | `[]` | 按算子名启用已注册自定义 kernel，未知名称会明确报错。 |

**读懂[五维并行](kimi-vl-5d.md)。** 稠密层使用 4 个 rank，EP 复用这 4 个 rank。
每层 MoE 的 64 个路由专家分到每个 rank 上各 16 个。本例保持 TP、PP 和 CP 为 1。

```text
dp_world_size = dp_replicate × dp_shard
world_size = dp_world_size × cp × tp × pp
gradient_accumulation_steps = global_batch_size / (local_batch_size × dp_world_size)
input_positions_per_step = global_batch_size × seq_len
```

梯度累积次数必须是正整数。每个 rank 本地批量为 1 时，把全局批量从 4 调到 8，
每次更新需要累积的微批数就从 1 变为 2。填充和被掩码的标签会减少实际监督量。

### MoE 模型选项

| 字段 | 默认值 | 含义 |
|---|---|---|
| `freeze_router` | `False` | 仅 Inkling-2。冻结路由器参数，专家偏置是否更新另行控制。 |
| `freeze_expert_bias` | `False` | 在支持的 MoE 模型上，路由时保留专家选择偏置并停止更新该偏置。 |
| `moe_load_balance_coeff` | `None` | 覆盖家族声明的 expert-bias 步长；不能给未声明均衡机制的家族强行启用它。 |
| `moe_aux_loss_coeff` | `None` | 覆盖家族声明的 aux-loss 权重，作用域来自模型 balance spec。 |
| `moe_top_k` | `None` | 覆盖每个 token 选择的 expert 数。 |

均衡机制是模型家族属性，不是可以任意打开的通用开关。详见下方 MoE 部分。

### LoRA

在支持的路径上从基础权重开始，设置 `initial_load_model_only=True`。
按步保存的检查点排除冻结的基础权重，恢复时保留原始基础权重，并保持适配器布局与目标不变。
Kimi 教程采用全量训练。

| 字段 | 默认值 | 如何选择 |
|---|---|---|
| `lora_rank` | `None` | 正整数启用适配器。GroupedLinear 要求 8 的倍数。 |
| `lora_alpha` | `16.0` | 更新缩放为 alpha 除以秩。调秩时联动修改以维持比例。 |
| `lora_target_modules` | `None` | 默认选所有支持的投影。传入完整名称的后缀，不用通配符。空列表不匹配任何层。 |
| `lora_trainable_modules` | `[]` | 按配置路径保留全量可训练模块，并为其预留检查点空间。 |
| `lora_expert_adapter_layout` | `"per_expert"` | 默认每个专家独享一对因子。`shared_outer` 在 EP 间复制模型维一侧的因子（W13 的 A 和 W2 的 B）。 |

## TrainConfig

### 必填字段

| 字段 | 默认值 | 如何选择 |
|---|---|---|
| `local_batch_size` | 必填 | 每个 DP rank 每个微批的行数。减小可省激活显存，需重算累积次数。 |
| `global_batch_size` | 必填 | 内存后端每次更新的行数。`-1` 用初始 DP 和本地行数推算。Grain 恢复沿用已解析的 token 预算。 |
| `seq_len` | 必填 | 行宽。增大它还会提高 Grain 预算并改变打包。 |
| `optimizer_name` | 必填 | 本例用 `AdamW`。训练配置拒绝 `Adam`，引擎没有独立的 Adam 实现。`MuonAdamW` 和 `DistMuon` 依赖特定配方。 |
| `lr` | 必填 | 分组缩放与调度之前的峰值学习率。 |
| `beta1` | 必填 | Adam 一阶矩衰减系数，增大后保留更长梯度历史。 |
| `beta2` | 必填 | 二阶矩衰减系数，越大越慢适应梯度尺度变化。 |
| `eps` | 必填 | 正数，用于二阶矩较小时稳定分母。 |
| `weight_decay` | 必填 | AdamW 解耦权重衰减，Muon 的衰减单独配置。 |

还须填写下方优化器表中的 `optimizer_state_dtype`、`min_lr_ratio`、`lr_decay_type` 和 `max_grad_norm`。
显式填写 `warmup_steps` 或 `warmup_ratio`。若两者都填，比例优先且会发出警告。
缩短训练时也应缩短预热。下面摘自 [train_sft.py](../assets/kimi_vl/train_sft.py)，
使用单个 `proportion=1.0` 的消息流。流定义和启动命令见[训练指南](training.md)。

```python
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
```

### TorchTitan 运行时与组件替换

环境准备、版本要求和可运行的双卡示例见[昇腾 NPU 平台部署指南](ascend.md)。

`use_torchtitan_npu` 默认为 `False`，开启后在训练前加载兼容的 TorchTitan-NPU 插件。
`torchtitan_overrides` 独立于该开关，默认是空列表，接受已注册的 TorchTitan
组件替换函数路径，格式为 `module.function`。请只填写可信模块的路径。

使用独立的昇腾 NPU 平台 Kimi 调试配方时，可以在配方的 `TrainConfig` 中传入以下参数。

```python
use_torchtitan_npu=True,
torchtitan_overrides=["torchtitan_npu.override.common.rope.workaround"],
```

TorchTitan 会导入列表中的模块，并对匹配的组件应用替换函数。仅开启插件不会自动选择 RoPE 实现。

### 优化器与 LR 调度

| 字段 | 默认值 | 含义 |
|---|---|---|
| `steps` | `100` | `proportion` 和 `in_memory` 下的 `choose` 均须显式给出。 |
| `optimizer_implementation` | `"fused"` | GPU 上通常使用 `fused`。还可填 `foreach`、`for-loop` 或 `fused_opt_states_bf16`。请用 `optimizer_state_dtype` 选择矩状态精度。 |
| `optimizer_state_dtype` | 必填 | 通常 `fp32`；`bf16` moment 要求 `param_dtype="fp32"`。 |
| `adamw_moment_cpu_offload_fraction` | `0.0` | 仅 CUDA/ROCm 上的 Grain 融合 AdamW。按参数向上取整，将本地动量字节的指定比例（0–1）放入锁页内存。GPU 经主机链路访问，从能满足显存的最小比例开始。关闭 FSDP CPU 卸载。 |
| `warmup_steps` | `200` | 显式 warmup 步数，也可改用 `warmup_ratio`。 |
| `warmup_ratio` | `None` | `(0, 1]` 的 warmup 比例，设置后覆盖按步数指定的 warmup。 |
| `min_lr_ratio` | 必填 | 最终 LR 相对 base LR 的比例。 |
| `lr_decay_type` | 必填 | `cosine`、`linear`、`sqrt` 或 `constant`。 |
| `decay_ratio` | `None` | Warmup-Stable-Decay 比例，例如 `0.2` 表示最后 20% 步数才衰减。 |
| `max_grad_norm` | 必填 | 请使用正数限制全局梯度范数。当前固定版本的引擎在阈值为零时会将非零梯度裁剪到零。 |
| `chunked_loss` | `False` | 稠密 Qwen3 Flex 纯 DP 配方可启用原生 [Grain 分块交叉熵](training.md#grain-chunked-ce)。 |
| `loss_num_chunks` | `1` | 启用后，`local_batch_size * seq_len` 必须能被该分块数整除。恢复时保持分块数一致。 |
| `neftune_noise_alpha` | `None` | NEFTune embedding 噪声强度 α，SFT 常用 5–15。 |

NEFTune 使用 `Embedding(input) + Uniform(-1, 1) × α / √(L × d)`，其中 `L`
是序列长度，`d` 是 hidden size。

### MuonAdamW

MuonAdamW 将符合条件的 2D linear 权重交给 Muon，其余参数交给 AdamW。
公开控制项如下：

| 字段 | 默认值 | 含义 |
|---|---|---|
| `muon_lr` | `0.02` | Muon 学习率，通常大于 AdamW LR。 |
| `muon_momentum` | `0.95` | 动量 EMA 系数。 |
| `muon_nesterov` | `True` | 在 Newton–Schulz 正交化前使用 Nesterov 动量。 |
| `muon_ns_steps` | `5` | Newton–Schulz 迭代次数，范围 1–20。 |
| `muon_weight_decay` | `0.0` | Muon 解耦权重衰减。 |
| `muon_min_ndim_size` | `4096` | 2D 权重进入 Muon 的最小 numel。 |
| `muon_include_router` | `False` | router/gate 默认走 AdamW；是否改走 Muon 取决于模型。 |
| `muon_ns_dtype` | `"bf16"` | Newton–Schulz 计算精度，也可选 `fp32`。 |
| `muon_scale_factor` | `1.0` | 更新缩放：KellerJordan 用 `1.0`，Moonlight/Kimi K2 用 `0.2`。 |
| `muon_gather_mode` | `False` | 对 2D shard 聚合成全矩阵做精确 NS，而不是 per-shard NS。 Grain FULL 恢复时，`False` 要求逻辑 DP 度不变；`True` 在其余检查通过后允许扩缩容。 |
| `dist_muon_compile_ns` | `None` | Mini Grain DistMuon 显式设 `False` 走即时执行，`True` 编译 Newton–Schulz。其他路径省略。 |
| `dist_muon_ns_backend` | `None` | Mini 候选默认使用 TitanInfra 五次迭代（`titaninfra`）。`torchtitan` 参照实现要求即时执行 BF16，重启保持后端一致。 |
| `muon_ns_inductor_deterministic` | `None` | MuonAdamW 或编译版 Mini DistMuon 可显式开关 Inductor 确定性。原生参照和即时执行 Mini 省略。回放时保持一致。 |
| `muon_qk_clip_tau` | `None` | 启用 QK-Clip 的阈值 τ，常用 30–100。 |

两种常见配方是独立 Muon LR（`muon_lr=0.02`、`muon_scale_factor=1.0`）
和共享 LR（`muon_lr == lr`、`muon_scale_factor=0.2`）。除非已经专门验证
其他精度配方，否则保持 `optimizer_state_dtype="fp32"` 和
`param_dtype="fp32"`。

`MuonAdamW` 和 Mini Grain `DistMuon` 必须显式填写表中从 `muon_lr` 到
`muon_gather_mode` 的十项参数，即使数值与表中默认值相同。Mini 文本 SFT 的
DistMuon 依赖完整逻辑矩阵，要求 `muon_gather_mode=True`、缩放 0.2、阈值 4096、
动量小于 1、路由器由 AdamW 更新，并设置 `freeze_params=["vision_encoder"]`。
省略 QK 裁剪和 `vision_training`。变更重分布布局会改变检查点兼容性。Kimi 示例不使用这条路径。

### 参数组

**Kimi-VL 使用 AdamW 和 `in_memory` 时**，优化器按声明顺序对注册参数名
做正则匹配。每个参数归入首个命中的组。开头的 `^` 要求从参数名起始位置匹配，
因此文本层规则会跳过 `vision_encoder.layers.*`。

| 参数 | 倍率 | 峰值学习率 | `min_lr_ratio=0.1` 时的余弦衰减下限 |
|---|---:|---:|---:|
| 文本层 0–3 | 0.5 | `5e-6` | `5e-7` |
| 词嵌入 | 0.1 | `1e-6` | `1e-7` |
| 其余可训练参数 | 1 | `1e-5` | `1e-6` |

调节 `lr` 会同时缩放三组学习率。只想调整某一组时，修改该组倍率即可。
梯度累积结束后，先按 `max_grad_norm=1.0` 限制全局梯度范数，再由 AdamW
用各组学习率更新。每组在每个模型分段中都必须分到可训练参数。
本例保持 `pp=1`，换模型时请重新检查参数名。

该模型的普通训练先匹配 `layer_lr_overrides`，再匹配 `freeze_params`，
最后处理剩余参数。冻结规则会产生学习率为零的组，组内参数仍参与梯度计算。
各规则应避免重叠，恢复训练时保持分组不变。RL 在创建优化器前冻结命中参数，
应避免再为这些参数单独设置学习率。[Inkling 2 Mini](training.md#inkling-2-mini)
有独立的分组规则。

**标准 Grain 路径**不接受 `layer_lr_overrides`。冻结配置仅支持 `freeze_params=["vision_encoder"]`，要求使用 AdamW、`pp=tp=cp=ep=1`、纯 `text` 流（无媒体、无验证流），且模型仅声明 `vision_encoder` 为多模态编码器。创建优化器前冻结整个模块，并将其排除在优化器参数组之外。FULL 断点保留其权重，恢复时须使用相同的冻结布局。训练仍须满足[模型与并行布局限制](training.md#grain-dcp)。

| 字段 | 默认值 | 如何选择 |
|---|---|---|
| `layer_lr_overrides` | `None` | 正则按顺序匹配，取首个命中的组，倍率为有限非负数。 |
| `freeze_params` | `None` | 冻结语义见上文，模块更名后重新检查分组。 |
| `vision_training` | `None` | 适用于声明了视觉分组的模型。Grain 要求 AdamW 且不能同时配置 `freeze_params`。 |

`VisionTrainingConfig` 的 `backbone`（不含连接器的视觉塔）和 `connector`
（合并层或投影层）默认均为 `None`，沿用当前阶段设置，至少指定一组。
每个 `VisionGroupTrainingConfig` 至少填写 `freeze` 和 `lr_multiplier` 之一，
两者默认均为 `None`。`freeze=True` 使整组退出更新。可训练组的有限正倍率
乘到调度后的基础学习率上。冻结组没有学习率。

### MoE bias 调度

| 字段 | 默认值 | 含义 |
|---|---|---|
| `moe_bias_schedule` | `None` | `MoEBiasSchedule(calibration_steps=..., calibration_multiplier=..., freeze_after=...)`。 |

[Mini 配方](training.md#inkling-2-mini) 使用家族默认步长 `bias_gamma=0.001`，未配置调度或辅助均衡损失。Mini 的 `moe_load_balance_coeff=None` 表示继承默认值，也可用正数覆盖。零值会被拒绝；要停止更新，请设 `freeze_expert_bias=True`。

`MoEBiasSchedule` 默认继承家族的偏置基础步长，显式设置 `ModelConfig.moe_load_balance_coeff` 可覆盖该值。引擎在前向与反向计算前按 `num_completed_steps + 1` 确定从 1 开始的步号。完成第 20 步后恢复，下一步按第 21 步调度。

- `calibration_steps=N`（默认 `0`）增加 N 个参数学习率为零的校准步。第 1 至第 N 步的偏置步长为基础步长乘以 `calibration_multiplier`（默认 `50.0`），之后使用基础步长。
- `freeze_after=K`（默认 `None`）从第 K+1 步起将偏置步长设为零，即使仍处于校准期也生效。
- `freeze_expert_bias=True` 优先于偏置调度，仅冻结偏置更新。已配置的学习率校准仍会执行。

### 验证、数据加载与 checkpoint

| 字段 | 默认值 | 含义 |
|---|---|---|
| `data_backend` | `"grain"` | Kimi 选择 `in_memory`。更换后端会改变调度和恢复语义。 |
| `grain_budget_policy` | `"exact"` | `exact` 逐步满足预算。`cumulative` 在完整消息行上选择最接近累计目标的前缀，要求校准步数为零，尾批策略为 `strict` 或 `infinite`。 |
| `grain_end_policy` | `"strict"` | 默认严格对齐，`drop_last` 丢弃不足的尾批，`infinite` 跨轮续读，`cycle` 逐流循环，要求明确步数、精确预算、纯文本硬截断且无配额。 |
| `grain_trim_alignment` | `None` | 仅 Mini SFT。把 DP 最长行向上对齐后裁掉公共右侧填充。取 128 的倍数，需整除 `seq_len` 且能被 `loss_num_chunks` 整除。要求本地批量为一、AdamW、分块交叉熵与块因果 Flex。形状变化可能影响舍入。 |
| `grain_max_bytes` | `None` | 每个窗口的原始输入上限。`None` 或零自动选择纯文本 1 GiB、多模态 32 GiB。窗口并发增加仍可能提高内存占用。 |
| `grain_max_pixels` | `None` | 每个窗口解码像素上限。`None` 或零自动选择纯文本 64 Mi 像素、含媒体 1 Gi 像素。 |
| `grain_device_memory_budget` | `268435456` | 每个 rank 设备输入张量（含视觉图块）预算 256 MiB。模型与激活显存另计。 |
| `val_streams` | `None` | 与训练相同的 `StreamConfig` 验证流。 |
| `eval_freq` | `500` | 验证间隔（optimizer steps）。 |
| `eval_steps` | `-1` | 使用 `val_streams` 时必须为正数。 |
| `tokenizer_path` | `None` | tokenizer 路径，通常与模型资产目录一致。 |
| `num_workers` | `1` | 每个 rank 的 Grain worker 数。`in_memory` 在当前进程中打包，设为 `0`。 |
| `prefetch_factor` | `None` | 未填 `prefetch_depth` 时采用的兼容值。先检查 worker 内存与数据等待再增加。 |
| `image_decode_workers` | `None` | 旧版图像解码池，自动最多八线程。Grain 使用自身 worker 池，纯文本忽略。 |
| `image_decode_prefetch` | `None` | 旧版解码任务队列默认深度为线程数两倍。Grain 请调 `prefetch_depth`。 |
| `prefetch_depth` | `2` | Grain worker 预取深度（1~64）；未设置时沿用 `prefetch_factor`，否则为 `2`。 |
| `multimodal_worker_cpu_ratio` | `1.0` | 多模态图片解码任务与 tokenization 任务的绑定核心数比例。按 CPU 任务类型而非 stream 调度：tokenization 任务进 tokenization 池，图片/视频解码任务进多模态池；混合 rank 按该比例切分核域并逐样本汇合拼回；不可拆分路径（结构化 interleaved、`kimi_vl` `_kimi_chat`）保持整 job 走多模态池。 |
| `worker_cpu_cores` | `None` | 显式覆盖每 rank（每 GPU）worker 绑定核心数；`None` 自动按可用 CPU ÷ 本机 DP rank/GPU 数推算。 |
| `shuffle` | `False` | 在打包前打乱各流内部的记录顺序。 |
| `shuffle_seed` | `9176` | 即使 `shuffle=False` 也控制选流顺序，与模型的 `seed` 分开。 |
| `persistent_workers` | `False` | 兼容字段。内存加载器不使用 worker 池。 |
| `pin_memory` | `True` | 兼容字段。内存加载器不读取此选项。 |
| `skip_corrupted_samples` | `True` | 内存加载器会跳过被拒绝的记录，其他未预期异常仍会抛出，此开关不改变该行为。 |
| `max_consecutive_errors` | `10` | 内存加载器不应用这一上限。若某个流没有可用打包行则报错。 |
| `logging.save_weights` | `True` | 只保留日志时设为 `False`，跳过所有检查点写入，包括末步。此时须关闭 `last_save_model_only` 和 `last_save_in_hf`。 |
| `logging.checkpoint` | `None` | 可用 `CheckpointSchedule` 指定 `enabled`、`interval`、`save_first`、`save_last` 和 `keep_latest_k`。同一选项只需设置一次，与兼容字段冲突时会报错。 |
| `ckpt_subdir` | `"checkpoints"` | 运行输出下的检查点目录。新阶段请使用空目标目录。 |
| `grain_checkpoint_hash_workers` | `4` | Grain 检查点哈希使用 1–8 个 worker。共享存储上其他任务读入受阻时可调低。 |
| `initial_load_path` | `None` | 初始化 HF 目录或 DCP 根目录、指定步目录。初始化优先于训练器 HF 参数。 |
| `initial_load_in_hf` | `False` | 显式 HF 路径设为真。DCP 保持假。 |
| `initial_load_model_only` | `None` | HF 默认仅权重，DCP 默认完整状态。支持的跨阶段迁移需要新优化器或加载 LoRA 基础权重时设为真。 |
| `ckpt_interval` | `500` | 按优化器更新次数计算的检查点保存间隔。[RL](rl.md#检查点和权重校验开销) 的空批次不计入间隔。 |
| `keep_latest_k` | `3` | 保留最近 k 个 checkpoint；`0` 全保留，不支持 `1`。 |
| `resume_from` | `None` | 用于迁移的可选 checkpoint 路径，而不是默认加载最新 checkpoint。 |
| `exclude_from_loading` | `[]` | 跳过的状态类别：`optimizer`、`lr_scheduler`、`dataloader`、`train_state`。 |
| `async_checkpoint` | `"disabled"` | `disabled`、`async` 或 `async_with_pinned_mem`。 |
| `last_save_model_only` | `False` | 结束时仅保存模型权重。 |
| `last_save_in_hf` | `False` | 同时导出最终 HF safetensors，要求 `last_save_model_only=True`。 |
| `export_dtype` | `"float32"` | HF 导出精度：`float16`、`bfloat16` 或 `float32`。 |
| `enable_first_step_checkpoint` | `False` | step 1 保存一次，提前验证 checkpoint 存储。 |

### 日志

`logging` 和 `diagnostics` 的默认行为、归档路径、探针与恢复选择详见[训练系统设置](training-settings.md)。

**分别设置采集周期。** 给上面的微调示例增加诊断时，在构造 `TrainConfig`
之前替换原来的 `logging = LoggingConfig(...)` 代码块，保留之前的导入并补充下列类型。

```python
from titaninfra.monitoring.config import MoEHealthConfig, PeriodicDiagnosticsConfig

logging = LoggingConfig(
    metrics=MetricsConfig(interval=10),  # Report training scalars every 10 updates.
    diagnostics=PeriodicDiagnosticsConfig(
        interval=50,  # Default interval for enabled probes.
        moe_health=MoEHealthConfig(
            enabled=True,
            ep_reduce_interval=200,  # Reduce expert counts less often than local sampling.
        ),
    ),
    checkpoint=CheckpointSchedule(
        interval=500,  # Checkpoint writes follow their own schedule.
        keep_latest_k=3,
        save_last=True,
    ),
)
```

第 50 步采集本地路由统计，第 200 步还会请求 EP 归约。第 500 步首次按周期保存。
想减少通信可延长归约周期，设为零则只看本地数据。按计划采集 MoE、奇异值和
权重范数指标要求 `pp=1`。每个周期只设置一次，避免再用旧字段重复配置。

| 字段 | 默认值 | 含义 |
|---|---|---|
| `deterministic_training` | `False` | 必须指定 `seed`。回放比对还需核对设备布局、数据顺序与内核选择。 |
| `seed` | `None` | 可选全局训练随机种子。 |
| `log_interval` | `10` | 指标/日志间隔。 |
| `dump_folder` | `./outputs` | 输出根目录。 |
| `task_name` | `None` | 输出和 checkpoint 目录的可选后缀。 |
| `comm_init_timeout_seconds` | `3600` | 进程组初始化超时。 |
| `comm_train_timeout_seconds` | `3600` | 训练集合通信超时。 |
| `fsdp_gas_no_sync` | `False` | 为旧配方保留。开启 DP 副本时，TorchTitan 0.5 自动在最后一个梯度累积组做跨副本 all-reduce。此参数不改变同步时机，也不关闭分片组内的 reduce-scatter。 |
| `enable_wandb` | `False` | 启用 Weights & Biases。 |
| `wandb_project`, `wandb_entity`, `wandb_run_name`, `wandb_run_id` | `None` | WandB 项目、团队、显示名和恢复 ID。 |
| `wandb_tags`, `wandb_notes` | `None` | 可选逗号分隔标签和备注。 |
| `wandb_mode` | `"offline"` | `offline`、`dryrun` 或 `online`。 |

## DiagnosticsConfig

预训练、SFT 和 CPT 使用 `TrainConfig.diagnostics`，RL 使用 `RLConfig.diagnostics`。将下例对应的对象传给 `diagnostics=`。下方示例中的训练分块指标仅适用于 Grain。

```python
from titaninfra import BlockMetricsConfig, DiagnosticsConfig

train_diagnostics = DiagnosticsConfig(
    resources={"enabled": True},
    block_metrics=BlockMetricsConfig(enabled=True, loss=True, token_counts=True),
)
rl_diagnostics = DiagnosticsConfig(block_metrics=True, rollout_parquet=True)
```

- **资源监控：** `resources.enabled` 默认 `False`。开启后记录资源日志并采样（默认每 5 秒一次），`training_memory` 和 `vllm_scrape` 都要求先开启监控。训练内存指标来自主机侧观测。标量日志周期使用 `logging.metrics.interval` 或旧版的 `log_interval` 设置。
- **Grain：** 至少启用损失或 token 计数之一，详见[分块指标](training.md#grain-分块指标)。
- **RL：** `block_metrics` 使用布尔开关。`record_rollouts`、`rollout_parquet`、`logprob_ulp`、`record_gae_evidence` 等重型诊断在 `RLConfig.diagnostics` 中配置，详见 [RL 诊断](rl.md#诊断边界)。RL 会拒绝下表训练专用字段的非默认值。

MoE 健康监控观测专家负载，可用 `TrainConfig.moe_bias_schedule` 调整偏置更新步长。未设置 `logging.metrics` 和 `logging.diagnostics` 时，正的 EP 归约间隔必须是 `log_interval` 的整数倍。

| 字段 | 默认值 | 含义 |
|---|---|---|
| `enable_moe_health_monitor` | `False` | 采集 expert 利用率、CV、不均衡和 dead-expert 指标。 |
| `moe_health_ep_reduce_interval` | `0` | EP 全局归约间隔，`0` 仅保留本地指标。 |
| `enable_sv_entropy_monitor` | `False` | 采样 Muon 权重并上报奇异值熵。 |
| `sv_entropy_interval` | `100` | 采样周期。使用旧版调度时须为 `log_interval` 的整数倍。 |
| `sv_entropy_max_layers` | `4` | 每次最多采样的层数。 |
| `enable_profiling` | `False` | 启用 torch.profiler trace。 |
| `profile_freq` | `100` | trace cycle 频率。 |
| `profile_active` | `2` | 每 cycle 活跃采集步数。 |
| `profile_warmup` | `3` | 正式采集前 warmup 步数。 |
| `profile_skip_first` | `5` | 首轮前跳过的步数。 |
| `profile_export_dir` | `"profile_traces"` | 兜底 trace 输出目录；受管理的训练运行会统一写入 run 的 `profiles/traces` 目录。 |
| `profile_memory` | `False` | OOM 诊断时启用 memory snapshot。 |
| `profile_with_stack` | `False` | 记录 Python 调用栈，开销较大。 |
| `profile_with_flops` | `True` | 采集 FLOPs 估算用于 MFU 分析。 |

兼容 `TrainConfig` 旧的顶层诊断参数和 `logging.resources`，同一项只配置一次。

## StreamConfig

### 数据源与 tokenization

| 字段 | 默认值 | 含义 |
|---|---|---|
| `local` | 必填 | 本地数据源或完整包；设置 `remote` 时为独立可写缓存目录。 |
| `remote` | `None` | 远程 Parquet 或 Lance 数据源。 |
| `split` | `None` | 数据集 split 名称。 |
| `cache_limit` | `None` | 每流远程文件缓存上限，省略时为 1 GiB，不含输出目录中的元数据。 |
| `tokenizer_name` | `None` | Kimi-VL 使用 `kimi_vl`，从 `TrainConfig.tokenizer_path` 加载分词器资产。 |
| `data_type` | `"text"` | `text` 或 `messages`。 |
| `text_key` | `"text"` | `text` 模式读取的原始文本字段。 |
| `messages_key` | `"messages"` | `messages` 模式读取的原始对话字段。 |
| `family` | `None` | Kimi 消息流使用 `kimi_vl`。Grain 从模型解析编码器家族。 |
| `image_budget` | `None` | 仅支持 Inkling 消息，要求设置 `resolution_policy` 和 `FULL_SAMPLE`，关闭分段截断和模板对齐检查。 |
| `resolution_policy` | `None` | 可选多模态图像分辨率预算。多模态数据源须使用 Parquet 或 Lance 的二进制媒体列（`images` 或 `media.media_bytes`）；JSONL 仅支持纯文本。 |
| `add_bos_eos` | `True` | 仅文本流插入 BOS/EOS；消息流不要显式设为 `True`。 |
| `validate_template_alignment` | `False` | 诊断用：将前若干样本与 HF tokenize 结果比较。 |

文本流和消息流共享转换、调度、packing 与恢复机制。Message tokenization
使用原生 family encoder，不回退到 Jinja 训练渲染。文档边界来自
`positions == 0`，不是 BOS/EOS。

### Packing、混合与 history

| 字段 | 默认值 | 含义 |
|---|---|---|
| `pack_strategy` | `HARD_TRUNCATE` | 文本默认 `HARD_TRUNCATE`。消息默认 `FULL_SAMPLE`，禁止硬截断。其他枚举值为 `SENTENCE_BOUNDARY` 和 `NO_PACK`，需核对后端支持。 |
| `sentence_end_tokens` | `[]` | `SENTENCE_BOUNDARY` 的自定义句子结束符。 |
| `proportion` | `None` | 打包行权重；须显式设置 `steps`。 |
| `repeat` | `None` | 有限抽取的遍数倍数。 |
| `choose` | `None` | 有限抽取的记录配额。 |
| `stream_id` | `None` | 组内唯一；显式指定时须匹配数据包 ID。 |
| `message_mask` | `None` | 消息流启用手动监督，省略 `thinking_scale` 和显式 `sft_mask_mode="auto"`。 |
| `sft_mask_mode` | `"auto"` | 默认对 assistant 目标做二值监督，保留显式零权重。`manual` 沿用消息权重。`in_memory` 仅支持二值掩码。 |
| `thinking_scale` | `None` | 流级 thinking loss 缩放，覆盖 sample 的 thinking override。 |
| `thinking_mode` | `None` | 流级 `on`/`off`，覆盖 thinking 分支。 |
| `max_turns` | `None` | 只保留最后 N 轮，保留 system 且不按消息中间切分。 |
| `truncate_at_last_segment` | `False` | 允许按 segment 边界截断并告警，而不是超长即失败。 |
| `history_policy` | `None` | 按类型 `keep`/`drop`/`summarize`、`keep_last_n` 或 `insert_summary`。 |

同一训练中的所有流必须使用相同混合模式。`insert_summary=True` 用上游提供的
`HistorySummaryBlock` 替换 history，与 `keep_last_n` 互斥，且不消费
`per_type`。其他 history policy 需要同时给出 `keep_last_n` 和 `per_type`。
Current-turn block 不会被修改。参见 [RecordV1 导入导出](api.md#grain-cli-and-recordv1-api)。

### 嵌套数据流选项

- `MessageMaskConfig.history_scope` 默认 `all_assistant`，可缩小到 `last_user_turn` 或 `last_assistant`。`type_overrides` 默认 `{}`，按块类型设置非负倍率。外部图像、工具结果与摘要权重必须为零。`supervise_only` 默认 `None`，非空白名单从 `action`、`text`、`thinking` 和 `tool_use` 中选取。白名单与 action 权重覆盖仅支持 Inkling 或 Qwen3 消息。Kimi 训练保持二值掩码。
- `HistoryPolicy.per_type` 默认 `{}`。每个 `HistoryAction` 必须指定 `action`。选择 `summarize` 时需提供含 `{content}` 的 `summary_template`（默认 `None`）。`insert_summary` 默认 `False`，`keep_last_n` 默认 `None`。
- `ResolutionPolicy.min_pixels` 与 `max_pixels` 默认分别为 65,536 和 16,777,216。下限应为正且不超过上限。具体缩放取决于编码器。Mini 采用补齐的 40 像素网格。
- `ImageBudgetConfig` 的四个上限与下限均需填写。Mini 边长需满足 `40 ≤ min_side ≤ max_side ≤ 4096` 像素。`max_tokens_per_image` 和 `max_tokens_total` 都要能容纳最小网格，整组图像还需满足提示词剩余空间。Kimi 纯文本教程省略两项图像设置。
