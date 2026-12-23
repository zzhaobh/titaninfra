# 配置参考

[English](../en/config.md) · [README](../../README.zh-CN.md) · [API 参考](api.md)

我们使用三个 Pydantic 配置类描述一次训练。算法相关字段必须显式写出，
让 recipe 成为可复现的规格，而不是依赖隐藏默认值。

| 配置类 | 职责 |
|---|---|
| `ModelConfig` | 模型 family/flavor、精度、attention、激活重计算和并行策略。 |
| `TrainConfig` | 优化器、LR 调度、batch/step、checkpoint、验证、监控和 profiling。 |
| `StreamConfig` | Grain 数据源、分词器、打包、历史策略与混合配额。 |

辅助类型包括 `MoEBiasSchedule`、`TrainResult`，以及
[数据格式](data.md)中的 Message schema。恢复训练使用当前新配置，checkpoint
提供权重和状态，不会静默覆盖 recipe。

**Elastic Grain**：`TrainConfig.data_backend` 默认且仅支持 `"grain"`。`grain_budget_policy` 可选 `"exact"`（默认，每步真实输入固定）或[固定步数或有限配额消息 SFT 的 `"cumulative"`](data.md#为自己的数据选择预算)。数据耗尽策略 `grain_end_policy` 可为 `"strict"`（默认）、`"drop_last"`、`"infinite"` 或[纯文本 `hard_truncate` 的 `"cycle"`（仅 `exact`）](data.md#逐流循环文本)。每组内使用唯一的 `stream_id`。训练流统一使用一种混合模式：有限的 `choose` 或 `repeat` 自动推导步数（`cumulative` 必须省略 `steps`；`exact` 的显式值须与推导值一致）；使用 `proportion` 或不设配额时须显式设置正整数 `steps`，方可选 `infinite` 或 `cycle`。达不到指定步数会报错。参见[预算](data.md#elastic-grain输入预算)和[验证与恢复](training.md#grain-dcp)。Grain 可用 `AdamW` 或 `MuonAdamW`，不支持 `layer_lr_overrides`。参见[唯一支持的冻结配置](#参数组)。使用 Muon 时须显式填写其必填项。 [实验性 CP 消息微调](training.md#grain-cp-sft)对批量、配额、优化器和并行度有额外限制。

用 `model_dump()` 或 `model_dump_json()` 保存 `TrainConfig` 和各个 `StreamConfig`，用 `model_validate()` 或 `model_validate_json()` 重载。未指定的调度选项仍保持隐式。旧文件若已展开所有默认值，请从原始配方重新导出；显式 `steps=100` 仍表示指定 100 步。

## ModelConfig

### 核心字段

| 字段 | 默认值 | 含义 |
|---|---|---|
| `name` | 必填 | `family/flavor`，如 `qwen3/8B` 或 `deepseek_v3/debugmodel`。 |
| `dtype` | 必填 | 前向/反向计算精度，标准 recipe 使用 `bf16`。 |
| `param_dtype` | 必填 | 参数/master weight 存储精度，标准混合精度使用 `fp32`。 |
| `attn_backend` | 必填 | `flex`，当前唯一支持的 attention 后端。 |
| `attn_mask_type` | 必填 | 普通 causal 使用 `causal`，打包文档使用 `block_causal`。 |
| `ac_mode` | 必填 | `none`、`selective`、`full` 或 `memory_budget`。 |
| `compile` | 必填 | `True` 时启用 `torch.compile`。 |

`dtype`、`param_dtype` 和 `TrainConfig.optimizer_state_dtype` 相互独立：
计算精度、master 权重和 optimizer moment 不应由一个开关隐式决定。推荐起点
是 bf16 计算 + fp32 master + fp32 moment。纯 bf16 master 可能把小更新舍入为零。
`dtype="mxfp8"` 在支持的 Hopper+ GPU 上启用 MXFP8 linear transform，计算基底
仍为 bf16，不改变 master weight 的语义。

### 并行与显存

| 字段 | 默认值 | 含义 |
|---|---|---|
| `dp_shard` | `-1` | FSDP shard 度，`-1` 由设备 mesh 推导。 |
| `dp_replicate` | `1` | HSDP/DDP 复制度；`dp_replicate × dp_shard` 是 DP world size。 |
| `tp` | `1` | Tensor Parallel 度。 |
| `pp` | `1` | Pipeline Parallel 字段保留，但 PP 不在当前支持范围内。 |
| `cp` | `1` | 长序列 Context Parallel 度。 |
| `ep` | `1` | MoE Expert Parallel 度。 |
| `ep_backend` | `"standard"` | Expert 通信后端；`deepep`/`hybridep` 需要支持的硬件和库。 |
| `fsdp_reshard_after_forward` | `"default"` | FSDP reshard 策略；`always` 偏显存，`never` 偏通信。 |
| `fsdp_explicit_prefetch` | `False` | 在支持的路径上显式启用 FSDP 前向/反向预取。 |
| `pipeline_parallel_schedule` | `"1F1B"` | PP 调度字段，不代表当前支持 PP。 |
| `context_parallel_load_balancer` | `"ptrr"` | FlexAttention 的 CP 负载均衡策略。 |
| `enable_async_tensor_parallel` | `False` | 异步 TP，需要 `compile=True`。 |
| `ac_memory_budget` | `0.5` | `ac_mode="memory_budget"` 且 `compile=True` 时的显存/速度平衡。 |
| `cpu_offload` | `False` | 将 optimizer state offload 到 CPU。 |
| `kernel_impls` | `[]` | 按算子名启用已注册自定义 kernel，未知名称会明确报错。 |

Batch 语义：

```text
dp_world_size = dp_replicate × dp_shard
gradient_accumulation_steps = global_batch_size / (local_batch_size × dp_world_size)
tokens_per_step = global_batch_size × seq_len
```

### MoE 模型选项

| 字段 | 默认值 | 含义 |
|---|---|---|
| `freeze_expert_bias` | `False` | 在支持的 MoE 模型上，路由时保留专家选择偏置并停止更新该偏置。 |
| `moe_load_balance_coeff` | `None` | 覆盖家族声明的 expert-bias 步长；不能给未声明均衡机制的家族强行启用它。 |
| `moe_aux_loss_coeff` | `None` | 覆盖家族声明的 aux-loss 权重，作用域来自模型 balance spec。 |
| `moe_top_k` | `None` | 覆盖每个 token 选择的 expert 数。 |

均衡机制是模型家族属性，不是可以任意打开的通用开关。详见下方 MoE 部分。

## TrainConfig

### 必填字段

```text
local_batch_size、global_batch_size、seq_len、
optimizer_name、lr、beta1、beta2、eps、weight_decay、
optimizer_state_dtype、min_lr_ratio、lr_decay_type、max_grad_norm
```

`warmup_steps` 和 `warmup_ratio` 必须二选一。`proportion` 模式必须显式给出
`steps`；使用 `repeat` 或 `choose` 时省略，由 Grain 按实际打包行推导步数。

### TorchTitan 运行时与组件替换

环境准备、版本要求和可运行的双卡示例见[昇腾 NPU 平台部署指南](ascend.md)。

`use_torchtitan_npu` 默认为 `False`，开启后在训练前加载兼容的 TorchTitan-NPU 插件。
`torchtitan_overrides` 独立于该开关，默认是空列表，接受已注册的 TorchTitan
组件替换函数路径，格式为 `module.function`。请只填写可信模块的路径。

在昇腾 NPU 平台上运行 Kimi 时，可以在配方的 `TrainConfig` 中传入以下参数。

```python
use_torchtitan_npu=True,
torchtitan_overrides=["torchtitan_npu.override.common.rope.workaround"],
```

TorchTitan 会导入列表中的模块，并对匹配的组件应用替换函数。仅开启插件不会自动选择 RoPE 实现。

### 优化器与 LR 调度

| 字段 | 默认值 | 含义 |
|---|---|---|
| `steps` | `100` | 总 optimizer steps；`proportion` 必须显式给出。 |
| `optimizer_implementation` | `"fused"` | `fused`、`foreach` 或 `for-loop`，GPU 通常使用 fused。 |
| `optimizer_state_dtype` | 必填 | 通常 `fp32`；`bf16` moment 要求 `param_dtype="fp32"`。 |
| `warmup_steps` | `200` | 显式 warmup 步数，也可改用 `warmup_ratio`。 |
| `warmup_ratio` | `None` | `(0, 1]` 的 warmup 比例，设置后覆盖按步数指定的 warmup。 |
| `min_lr_ratio` | 必填 | 最终 LR 相对 base LR 的比例。 |
| `lr_decay_type` | 必填 | `cosine`、`linear`、`sqrt` 或 `constant`。 |
| `decay_ratio` | `None` | Warmup-Stable-Decay 比例，例如 `0.2` 表示最后 20% 步数才衰减。 |
| `max_grad_norm` | 必填 | 梯度裁剪阈值，`0` 表示不裁剪。 |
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
| `muon_qk_clip_tau` | `None` | 启用 QK-Clip 的阈值 τ，常用 30–100。 |

两种常见配方是独立 Muon LR（`muon_lr=0.02`、`muon_scale_factor=1.0`）
和共享 LR（`muon_lr == lr`、`muon_scale_factor=0.2`）。除非已经专门验证
其他精度配方，否则保持 `optimizer_state_dtype="fp32"` 和
`param_dtype="fp32"`。

### 参数组

**Grain**：仅支持 `freeze_params=["vision_encoder"]`，要求使用 AdamW、`pp=tp=cp=ep=1`、纯 `text` 流（无媒体、无验证流），且模型仅声明 `vision_encoder` 为多模态编码器。创建优化器前冻结整个模块，并将其排除在优化器参数组之外。FULL 断点保留其权重，恢复时须使用相同的冻结布局。训练仍须满足[模型与并行布局限制](training.md#grain-dcp)。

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
| `val_streams` | `None` | 与训练相同的 `StreamConfig` 验证流。 |
| `eval_freq` | `500` | 验证间隔（optimizer steps）。 |
| `eval_steps` | `-1` | 使用 `val_streams` 时必须为正数。 |
| `tokenizer_path` | `None` | tokenizer 路径，通常与模型资产目录一致。 |
| `num_workers` | `1` | DataLoader worker 数，多流训练不要随意增大。 |
| `prefetch_depth` | `2` | Grain worker 预取深度（1~64）；未设置时沿用 `prefetch_factor`，否则为 `2`。 |
| `multimodal_worker_cpu_ratio` | `1.0` | 多模态图片解码任务与 tokenization 任务的绑定核心数比例。按 CPU 任务类型而非 stream 调度：tokenization 任务进 tokenization 池，图片/视频解码任务进多模态池；混合 rank 按该比例切分核域并逐样本汇合拼回；不可拆分路径（结构化 interleaved、`kimi_vl` `_kimi_chat`）保持整 job 走多模态池。 |
| `worker_cpu_cores` | `None` | 显式覆盖每 rank（每 GPU）worker 绑定核心数；`None` 自动按可用 CPU ÷ 本机 DP rank/GPU 数推算。 |
| `shuffle` | `False` | 打乱 Grain 源记录顺序。 |
| `shuffle_seed` | `9176` | 数据 shuffle 种子，与模型 `seed` 不同。 |
| `persistent_workers` | `False` | worker > 0 时跨 epoch 保持 worker。 |
| `pin_memory` | `True` | 使用 CUDA pinned memory 加速主机到 GPU 拷贝。 |
| `skip_corrupted_samples` | `True` | 对损坏样本警告并跳过，而不是立即失败。 |
| `max_consecutive_errors` | `10` | 连续样本错误达到该值后停止。 |
| `logging.save_weights` | `True` | 只保留日志时设为 `False`，跳过所有检查点写入，包括末步。此时须关闭 `last_save_model_only` 和 `last_save_in_hf`。 |
| `logging.checkpoint` | `None` | 可用 `CheckpointSchedule` 指定 `enabled`、`interval`、`save_first`、`save_last` 和 `keep_latest_k`。同一选项只需设置一次，与兼容字段冲突时会报错。 |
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

| 字段 | 默认值 | 含义 |
|---|---|---|
| `seed` | `None` | 可选全局训练随机种子。 |
| `log_interval` | `10` | 指标/日志间隔。 |
| `dump_folder` | `./outputs` | 输出根目录。 |
| `task_name` | `None` | 输出和 checkpoint 目录的可选后缀。 |
| `comm_init_timeout_seconds` | `3600` | 进程组初始化超时。 |
| `comm_train_timeout_seconds` | `3600` | 训练集合通信超时。 |
| `fsdp_gas_no_sync` | `False` | 在支持的 non-PP GAS>1 路径上，仅最后一个 microbatch 做跨 replica all-reduce。 |
| `enable_wandb` | `False` | 启用 Weights & Biases。 |
| `wandb_project/entity/run_name/run_id` | `None` | WandB 项目、团队、显示名和恢复 ID。 |
| `wandb_tags/notes` | `None` | 可选逗号分隔标签和备注。 |
| `wandb_mode` | `"offline"` | `offline`、`dryrun` 或 `online`。 |

## DiagnosticsConfig

预训练、SFT 和 CPT 使用 `TrainConfig.diagnostics`，RL 使用 `RLConfig.diagnostics`。将下例对应的对象传给 `diagnostics=`。训练示例需要 `data_backend="grain"`。

```python
from titaninfra import BlockMetricsConfig, DiagnosticsConfig

train_diagnostics = DiagnosticsConfig(
    resources={"enabled": True},
    block_metrics=BlockMetricsConfig(enabled=True, loss=True, token_counts=True),
)
rl_diagnostics = DiagnosticsConfig(block_metrics=True, rollout_parquet=True)
```

- **资源监控：** `resources.enabled` 默认 `False`。开启后记录资源日志并采样（默认每 5 秒一次），`training_memory` 和 `vllm_scrape` 都要求先开启监控。训练内存指标来自主机侧观测。运行身份由 `TrainConfig.logging.run_id` 指定，日志间隔由 `TrainConfig.log_interval` 控制。
- **Grain：** 至少启用损失或 token 计数之一，详见[分块指标](training.md#grain-分块指标)。
- **RL：** `block_metrics` 使用布尔开关。`record_rollouts`、`rollout_parquet`、`logprob_ulp`、`record_gae_evidence` 等重型诊断在 `RLConfig.diagnostics` 中配置，详见 [RL 诊断](rl.md#诊断边界)。RL 会拒绝下表训练专用字段的非默认值。

MoE 健康监控观测专家负载，可用 `TrainConfig.moe_bias_schedule` 调整偏置更新步长。开启健康监控且 EP > 1 时可做全局归约，正的归约间隔必须是 `log_interval` 的整数倍。

| 字段 | 默认值 | 含义 |
|---|---|---|
| `enable_moe_health_monitor` | `False` | 采集 expert 利用率、CV、不均衡和 dead-expert 指标。 |
| `moe_health_ep_reduce_interval` | `0` | EP 全局归约间隔，`0` 仅保留本地指标。 |
| `enable_sv_entropy_monitor` | `False` | 采样 Muon 权重并上报奇异值熵。 |
| `sv_entropy_interval` | `100` | 采样间隔，启用时必须是 `log_interval` 的整数倍。 |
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
| `tokenizer_name` | `None` | 默认使用模型家族，显式设置须与其一致。资产由 `TrainConfig.tokenizer_path` 提供。 |
| `data_type` | `"text"` | `text` 或 `messages`。 |
| `text_key` | `"text"` | `text` 模式读取的原始文本字段。 |
| `messages_key` | `"messages"` | `messages` 模式读取的原始对话字段。 |
| `family` | `None` | 原生编码器家族，Grain 从模型解析。 |
| `resolution_policy` | `None` | 可选多模态图像分辨率预算。多模态数据源须使用 Parquet 或 Lance 的二进制媒体列（`images` 或 `media.media_bytes`）；JSONL 仅支持纯文本。 |
| `add_bos_eos` | `True` | 仅文本流插入 BOS/EOS；消息流不要显式设为 `True`。 |
| `validate_template_alignment` | `False` | 诊断用：将前若干样本与 HF tokenize 结果比较。 |

文本流和消息流共享转换、调度、packing 与恢复机制。Message tokenization
使用原生 family encoder，不回退到 Jinja 训练渲染。文档边界来自
`positions == 0`，不是 BOS/EOS。

### Packing、混合与 history

| 字段 | 默认值 | 含义 |
|---|---|---|
| `pack_strategy` | `HARD_TRUNCATE` | `HARD_TRUNCATE`、`SENTENCE_BOUNDARY`、`FULL_SAMPLE` 或 `NO_PACK`。 |
| `sentence_end_tokens` | `[]` | `SENTENCE_BOUNDARY` 的自定义句子结束符。 |
| `proportion` | `None` | 打包行权重；须显式设置 `steps`。 |
| `repeat` | `None` | 有限抽取的遍数倍数。 |
| `choose` | `None` | 有限抽取的记录配额。 |
| `stream_id` | `None` | 组内唯一；显式指定时须匹配数据包 ID。 |
| `sft_mask_mode` | `"auto"` | assistant 二值 loss，显式 0 始终生效；`manual` 保留连续消息权重。 |
| `thinking_scale` | `None` | 流级 thinking loss 缩放，覆盖 sample 的 thinking override。 |
| `thinking_mode` | `None` | 流级 `on`/`off`，覆盖 thinking 分支。 |
| `max_turns` | `None` | 只保留最后 N 轮，保留 system 且不按消息中间切分。 |
| `truncate_at_last_segment` | `False` | 允许按 segment 边界截断并告警，而不是超长即失败。 |
| `history_policy` | `None` | 按类型 `keep`/`drop`/`summarize`、`keep_last_n` 或 `insert_summary`。 |

同一训练中的所有流必须使用相同混合模式。`insert_summary=True` 用上游提供的
`HistorySummaryBlock` 替换 history，与 `keep_last_n` 互斥，且不消费
`per_type`。其他 history policy 需要同时给出 `keep_last_n` 和 `per_type`。
Current-turn block 不会被修改。参见 [RecordV1 导入导出](api.md#grain-cli-and-recordv1-api)。
