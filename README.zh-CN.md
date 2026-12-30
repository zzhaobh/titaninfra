# TitanInfra

**简体中文** · [English](README.md) · [BSD 3-Clause](LICENSE) · 安装：Python 3.12 / PyTorch 2.16.0

<div align="center">
  <img src="docs/assets/titaninfra-logo.svg" alt="TitanInfra — 全栈 LM 模型开发" width="440"/>
</div>

**用同一套框架完成预训练、监督微调、混合续训和强化学习。**

TitanInfra 基于 TorchTitan，支持用原始文本、对话和模型采样结果训练语言模型。
下方示例直接展示如何设置数据比例、决定哪些 token 参与损失计算、分配训练与推理 GPU，以及何时保存检查点。

**从[配置参考](docs/zh-CN/config.md)开始。** 所有配置类型都从 `titaninfra.config` 导入。在 IDE 中输入 `from titaninfra.config import`，通过自动补全浏览[全部公开名称](titaninfra/config/__init__.py)。启动训练进程前，可在 CPU 上检查[配方](docs/zh-CN/recipes.md)。

| 任务 | 类型、字段和函数 |
|---|---|
| [在 CPU 上检查 GPU 分配](docs/zh-CN/config.md#在-cpu-上检查-gpu-分配) | `ClusterConfig`、`preflight`（函数） |
| 模型结构、精度和[并行布局](docs/zh-CN/config.md#并行与显存) | `ModelConfig` |
| [MoE 路由、偏置更新与辅助损失](docs/zh-CN/config.md#moe-模型选项) | `ModelConfig.moe_top_k`、`ModelConfig.moe_load_balance_coeff`、`ModelConfig.moe_aux_loss_coeff` |
| [激活保存与局部编译](docs/zh-CN/config.md#激活与编译区域) | `ModelConfig.ac_mode`、`ModelConfig.compile`、`ModelConfig.local_compile_regions` |
| [图捕获与输入显存](docs/zh-CN/config.md#图捕获与预处理) | `TrainConfig.accelerator_graph="auto"`、`TrainConfig.preprocess_microbatch_groups_lazily=False` |
| [训练批次来源](docs/zh-CN/data.md#选择训练数据加载方式) | 省略 `train.data_loading`。预训练、CPT 和 SFT 使用 Grain，RL 直接接收 rollout 批次。 |
| [复用已编码记录](docs/zh-CN/data.md#已编码记录的缓存) | Grain 在主机内存预算内自动复用符合条件的记录。可按流查看覆盖情况和命中次数。 |
| [Grain 规划与预取](docs/zh-CN/config.md#验证数据加载与-checkpoint) | Grain 自动管理规划窗口。每个供数 rank 在单步内默认最多同时预取两个窗口（`train.prefetch_depth=2`）。 |
| 数据来源、打包和参与监督的 token | `StreamConfig`、`PackStrategy`、`MessageMaskConfig` |
| [优化器与学习率](docs/zh-CN/config.md#优化器与-lr-调度) | `TrainConfig` 必填 `optimizer` 和 `scheduler`。用 `train.optimizer.lr` 设置 AdamW 学习率，在 `train.scheduler` 中选择一种预热方式。 |
| [日志和断点恢复](docs/zh-CN/training-settings.md) | `LoggingConfig` 控制监控，`CheckpointSchedule` 独立控制保存。 |
| [采样、奖励和策略更新](docs/zh-CN/rl-settings.md) | `RLConfig`、`RolloutConfig`、`GRPOConfig`、`PPOConfig` |
| [同步 RL 在空轮后恢复](docs/zh-CN/rl-settings.md#syncconfig) | `SyncConfig.max_consecutive_empty_steps=8`。请把 `rl_state.json` 与检查点一起保留。即使策略没有更新，已提交的采样轮也会消耗题目。 |
| [RL 训练卡、生成卡与显存](docs/zh-CN/rl-settings.md#5-资源) | `ColocatedGPUConfig`、`DisjointGPUConfig`、`RLGeneratorConfig` |

<details open>
<summary><code>titaninfra.config</code> 全部 118 个公开名称，按用途分组</summary>

点击用途查看设置方法和限制。启动前可以在 CPU 上[查看必填字段、默认值和约束](docs/zh-CN/config.md#查看全部配置字段)。

| 训练、数据和监控 | 从 `titaninfra.config` 导入 |
|---|---|
| [描述集群并逐个检查候选节点数](docs/zh-CN/config.md#在-cpu-上检查-gpu-分配) | `ClusterConfig`、`preflight`（函数） |
| [选择 Qwen3 激活函数或 MoonViT 注意力](docs/zh-CN/config.md#kernelconfig) | `KernelConfig`、`FusedSwiGLU`、`MoonViTSDPA` |
| [跨作业复用编译缓存](docs/zh-CN/config.md#compilecacheconfig) | `CompileCacheConfig` |
| [选择精度和 GPU 布局](docs/zh-CN/config.md#modelconfig) | `ModelConfig` |
| [配置低秩适配器](docs/zh-CN/config.md#lora) | `LoRAConfig` |
| [读取 Mini 专家数并设置共享层学习率](docs/zh-CN/training.md#inkling-2-mini) | `inkling2_loop_settings`（函数） |
| [设置批量和 MoE 偏置更新](docs/zh-CN/config.md#trainconfig) | `TrainConfig`、`MoEBiasSchedule` |
| [选择更新算法](docs/zh-CN/config.md#优化器与-lr-调度)，传给 `train.optimizer` | `AdamWConfig`、`MuonAdamWConfig`、`DistMuonConfig` |
| [指定预热与衰减](docs/zh-CN/config.md#优化器与-lr-调度)，传给 `train.scheduler` | `CosineSchedulerConfig`、`LinearSchedulerConfig`、`SqrtSchedulerConfig`、`ConstantSchedulerConfig` |
| [混合数据流、打包样本和选择监督目标](docs/zh-CN/config.md#streamconfig) | `StreamConfig`、`PackStrategy`、`MessageMaskConfig` |
| [定义角色和内容块的边界](docs/zh-CN/public-api.md#templateconfig) | `TemplateConfig`、`RoleTag`、`BlockTag` |
| [限制图像尺寸和 token 用量](docs/zh-CN/config.md#嵌套数据流选项) | `ResolutionPolicy`、`ImageBudgetConfig`、`Inkling2ImageBudgetConfig` |
| [单独设置视觉模块的学习率](docs/zh-CN/config.md#参数组) | `VisionTrainingConfig`、`VisionGroupTrainingConfig` |
| [安排指标记录和检查点保存](docs/zh-CN/config.md#日志) | `LoggingConfig`、`MetricsConfig`、`CheckpointSchedule`、`Schedule` |
| [跟踪实验](docs/zh-CN/training-settings.md#定位实验) | `TensorBoardConfig`、`TrackioConfig`、`WandbConfig` |
| [监测权重和专家路由](docs/zh-CN/training-settings.md#安排测量频率) | `PeriodicDiagnosticsConfig`、`ProbeConfig`、`MoEHealthConfig`、`SVEntropyConfig` |
| [分析训练性能，监测分块指标和资源占用](docs/zh-CN/training-settings.md#控制主机诊断开销) | `ProfilingConfig`、`BlockMetricsConfig`、`ResourceMonitorConfig` |
| [离线评测本地检查点](docs/zh-CN/public-api.md#evalconfig) | `EvalConfig` |

RL 配方须显式选择调度方式。先用同步调度验证任务和奖励，再考虑重叠采样与训练。

| 强化学习 | 从 `titaninfra.config` 导入 |
|---|---|
| [组装控制器配方](docs/zh-CN/rl-settings.md#1-配方) | `RLConfig` |
| [构建数学和阅读理解数据集](docs/zh-CN/rl-settings.md#数据集工厂) | `ArithmeticDatasetConfig`、`GSM8KDatasetConfig`、`GSM8KToolDatasetConfig`、`OpenMathDatasetConfig`、`SQuADDatasetConfig`、`SQuADSearchDatasetConfig` |
| [连接任务环境、执行进程和工具](docs/zh-CN/rl-settings.md#2-任务) | `FunctionEnvConfig`、`MessageEnvironmentConfig`、`ActorEnvironmentConfig`、`ToolTaskPair` |
| [为同步 GRPO 接入批量仿真器](docs/zh-CN/rl-settings.md#vectorenvironmentconfig) | `VectorEnvironmentConfig` |
| [管理多轮上下文和策略版本变化](docs/zh-CN/rl-settings.md#messageenvironmentconfig) | `MessageRolloutConfig`、`BaseCompactionConfig`、`CompactionConfig`、`PolicyCompactionConfig`、`PartialRolloutConfig` |
| [选择任务组合和课程难度](docs/zh-CN/rl-settings.md#rlgymconfig) | `RLGymEnvironmentConfig`、`RLGymConfig`、`CurriculumConfig` |
| [定义练习题和搜索用例](docs/zh-CN/rl-settings.md#rlgymconfig) | `ArithmeticConfig`、`DecimalArithmeticConfig`、`LegCountingConfig`、`WordSortingConfig`、`SearchConfig`、`SearchTaskConfig` |
| [检查指令遵循能力](docs/zh-CN/rl-settings.md#ifenvironmentconfig) | `IFEnvironmentConfig`、`IFGymConfig` |
| [为单条回复和整组回复评分](docs/zh-CN/rl-settings.md#functionrubricconfig) | `FunctionRubricConfig`、`CompositeRubricConfig`、`RewardTermConfig`、`GroupTermConfig` |
| [用外部模型给回答评分](docs/zh-CN/rl-settings.md#llmjudgeconfig) | `LLMJudgeConfig` |
| [选择组相对优化目标](docs/zh-CN/rl-settings.md#3-目标函数) | `GRPOConfig`、`DAPOConfig`、`DrGRPOConfig`、`GSPOConfig`、`CISPOConfig`、`IcePopConfig`、`DPPOConfig` |
| [选择 PPO 基线或训练价值模型](docs/zh-CN/rl-settings.md#ppoconfig) | `PPOConfig`、`CriticConfig` |
| [设置长度惩罚、重要性采样和专家路由回放](docs/zh-CN/rl-settings.md#3-目标函数) | `LengthPenaltyConfig`、`TISConfig`、`ExpertReplayConfig` |
| [渲染提示词并控制生成](docs/zh-CN/rl-settings.md#4-采样) | `RendererConfig`、`RolloutConfig`、`RLGeneratorConfig`、`VLLMConfig`、`RepetitionDetectionConfig` |
| [为独立评估设置输出约束，训练时禁用](docs/zh-CN/rl-settings.md#structuredoutputconfig) | `StructuredOutputConfig` |
| [按角色选择 GPU 卡位](docs/zh-CN/config.md#检查-rl-的-gpu-归属) | `GPUSet`、`PlacementConfig` |
| [转换已有资源配置并查看分配结果](docs/zh-CN/config.md#检查-rl-的-gpu-归属) | `normalize_legacy_placement`、`resolve_placement`、`PlacementResolution`、`ResolvedPlacement` |
| [分配 GPU 并发布权重](docs/zh-CN/rl-settings.md#5-资源) | `ColocatedGPUConfig`、`DisjointGPUConfig`、`VLLMWeightConfig` |
| [调度采样和训练更新](docs/zh-CN/rl-settings.md#6-调度) | `ScheduleMode`、`SyncConfig`、`PipelinedConfig`、`AsyncConfig` |
| [按采样组的到达时机累积梯度](docs/zh-CN/rl-settings.md#streamtrainingconfig) | `StreamTrainingConfig` |
| [训练前试采样](docs/zh-CN/rl-settings.md#7-核验) | `RolloutTestConfig` |
| [检查稳定性并在留出集上评估](docs/zh-CN/rl-settings.md#7-核验) | `StabilityConfig`、`EvaluationConfig` |
| [限制指标队列，核对采样和训练打分](docs/zh-CN/training-settings.md#rl-记录与比对) | `RLDiagnosticsConfig`、`MetricQueueConfig`、`RolloutParityConfig` |
| [训练内置预测头或独立草稿](docs/zh-CN/rl-settings.md#mtpconfig) | `MTPConfig`、`DSparkConfig` |
| [选择生成时使用的草稿](docs/zh-CN/rl-settings.md#选择推理时使用的草稿) | `SpeculativeDecodingConfig` |

</details>

**选择优化器。** 通用训练用 `AdamWConfig`，默认启用 `implementation="fused"`。混合配方可用 `MuonAdamWConfig`。在支持的 Kimi-VL 和 Inkling 2 Mini 布局上，新建分布式 Muon 任务用 **`DistMuonConfig`**。TorchTitan FlexShard 按完整逻辑矩阵分配计算，TitanInfra 使用五次多项式 Newton–Schulz 迭代。[Kimi K3 的 Grain 配方](docs/zh-CN/config.md#优化器与-lr-调度)使用具名矩阵和单个本地文本流，恢复前需核实精确预算和已保存的后端。

**续训沿用保存的后端。** 用 `TrainConfig.from_manifest` 读取历史训练设置。旧 K3 清单未记录后端时，保留原来的 TorchTitan 算法。切换优化器或后端时，只加载模型权重，换新输出目录，重新初始化优化器与学习率调度器。

**DistMuon 候选配方。** 启动前核对卡数和两组学习率，矩阵更新用 `muon_lr`，AdamW 参数组用 `lr`。示例数值仅作初值，端到端 GPU 验证尚未完成。

| 模型 | 训练入口 | GRPO 入口 |
|---|---|---|
| [Kimi-VL Instruct](docs/zh-CN/config.md#kimi-vl-distmuon) | 4 个训练进程运行 [Grain 图文 SFT](recipes/kimi_vl/sft_dist_muon.py) | [Geometry3K](examples/rl/kimi_geometry3k_dist_muon.py) 用 4 张训练卡，另用 4 张卡运行 vLLM |
| [Inkling 2 Mini](docs/zh-CN/config.md#mini-distmuon) | 8 个训练进程运行[文本预训练或 CPT](recipes/inkling2_mini/pretrain.py)与[图文 SFT](recipes/inkling2_mini/sft.py) | [文本 GRPO](recipes/inkling2_mini/grpo.py) 使用 8 张卡，训练与生成同卡。实验性 [Base 图文配方](docs/zh-CN/rl.md#mini-base-图文-grpo) 还要求有序 R3。 |

**在 PyCharm 中查字段。** 在实际运行训练的工作树中打开 [Mini SFT 配方](recipes/inkling2_mini/sft.py)。如果从 `lr=` 跳不到声明，可以从 `DistMuonConfig` 进入基类，或在有类型标注的配置对象上从 `train.optimizer.lr` 跳转。查看默认值和约束时，也可直接打开 [`train.data_loading`](titaninfra/config/train.py)、[`train.optimizer.lr`](titaninfra/config/optimizer.py) 和 [`train.scheduler.warmup_steps`](titaninfra/config/scheduler.py) 所在的定义文件。

**[修改 SFT 配方](docs/zh-CN/training-settings.md#修改配方)。** 教程给 `train.optimizer` 传入 `AdamWConfig`，Mini SFT 候选配方传入 `DistMuonConfig`。用 `TrainConfig.model_validate(...)` 读取字典时，优化器和调度器各自都要填写 `name`。使用 Muon 时，矩阵组的学习率单独设置在 `train.optimizer.muon_lr`。预热参数 `warmup_steps` 和 `warmup_ratio` 二选一，无需预热就写 `warmup_steps=0`。全局梯度裁剪仍由 `train.max_grad_norm` 控制。

**启动前检查。** 在 CPU 上用 `preflight` 检查分配，再用 `plan.explain(...)` 查看批量、并行度和学习率。没有实际观测的项目保留为待核实。可按 [SFT 预检示例](docs/zh-CN/training-settings.md#核对计划与实际运行值)或 [RL 调试示例](docs/zh-CN/rl.md#debug-rl)逐步核对。

**确定训练预算。** 新配方省略 `TrainConfig.data_loading`。已有的 `data_loading="streaming"` 配方已使用 Grain。验证流也用 Grain 读取，保留独立的评估顺序。

| 输入方式 | 加载与内存 | 如何设置 `steps` |
|---|---|---|
| 预训练、CPT 和 SFT | Grain 按窗口读有索引的数据源，默认 `prefetch_depth=2`。启动时[按 rank 自动分配加载进程](docs/zh-CN/data.md#训练行的准备方式)。 | 指定有限配额 `choose` 或 `repeat` 时省略，按 `proportion` 混合或未设配额时显式填写。 |
| [RL](#grpo) | 省略 `train.data_loading`。直接接收 rollout 批次，无需普通训练加载器和加载进程。 | 设置更新步数。用 `environment.dataset` 和 `dataset_kwargs` 选择提示词来源。 |

**接续旧训练。** 保留 `full_preload` 运行的原始版本和完整检查点。仅修改加载器名称无法还原下一批数据。切到 Grain 前先[核对回放条件](docs/zh-CN/config.md#选择训练数据加载方式)。无法验证的存档请在原版本续训，或另开实验并使用新游标。

**监控和保存可以分别开关。** 预训练、SFT 和 RL 都通过 `TrainConfig(logging=logging)` 配置。下面的写法关闭可选监控，每 500 次更新保存一次，最后一次更新也保存。

```python
from titaninfra.config import CheckpointSchedule, LoggingConfig

logging = LoggingConfig(
    enabled=False,
    checkpoint=CheckpointSchedule(interval=500, save_last=True),
)
```

保留监控时，可分别用 `metrics` 调整标量上报、`diagnostics` 采样专家负载和资源占用、`profiling` 采集性能轨迹、`rl` 记录采样结果。仅关闭保存可用 `LoggingConfig(checkpoint=CheckpointSchedule(enabled=False))`。运行记录和安全检查始终保留。详见[监控设置](docs/zh-CN/training-settings.md#安排测量频率)。

**提交作业前先核对卡数。** [Mini 的 CPU 示例](docs/zh-CN/config.md#在-cpu-上检查-gpu-分配)使用两个数据并行副本和 EP8。每节点 8 卡时，2、4、6、8 个节点满足并行布局，最小可选 **2 个节点**。加载这份计划后，[启动脚本](docs/zh-CN/training.md#用保存的计划启动)会拒绝弹性区间 `2:8`，因为它包含无法分组的节点数。显存峰值仍需上机测量。

**性能调优建议。** 先使用下表的默认值。查看[模型并行与显存](docs/zh-CN/config.md#并行与显存)和[训练配置](docs/zh-CN/config.md#trainconfig)，确认当前模型支持相应选项，再固定同一批数据，每次只改一个设置。

| 配置类 | 字段默认值 | 用法和注意事项 |
|---|---|---|
| [`CompileCacheConfig`](docs/zh-CN/config.md#compilecacheconfig) | `mode="auto"` | 重启时沿用同一节点本地的 `LOCAL_CACHE_ROOT`。启用托管缓存时，在启动日志中查找 `source=local`。启动器默认保留自定义后端路径。只测一次冷启动时，在命令前加 `TITANINFRA_COMPILE_CACHE='{"mode":"cold"}'`。 |
| `ModelConfig` | `fsdp_defer_gradient_reduction=False`、`reduce_dtype="fp32"` | 延迟归约能减少通信次数，但完整梯度驻留更久。改用 BF16 会改变舍入误差。 |
| `ModelConfig` | `fsdp_symm_mem_scope=None`、`fsdp_unshard_in_current_stream=False` | 启用对称内存前先确认 GPU 支持。在计算流上聚合参数需要按执行顺序预取。 |
| `ModelConfig` | `enable_sequence_parallel=True` | 本例 Kimi-VL 和 RL 使用 `tp=1`。稠密模型另查 [Grain 的 TP 限制](docs/zh-CN/config.md#并行与显存)。开启序列并行时，每个微批的位置数（含填充）须能被 `cp × tp` 整除。 |
| `ModelConfig` | `ep_backend="standard"` | Mini 的并行配置满足要求且 `ep>1` 时，只需将此字段改为 `"deepep"` 即可试用[实验性的 DeepEP v2](docs/zh-CN/training.md#deepep-v2)。`ep=1` 时保留 `"standard"`。 |
| `ModelConfig` | `cpu_offload=False` | 将 FSDP 参数、梯度和优化器状态放到主机内存。要求 `tp=cp=1`。开启后须关闭块输入卸载和 AdamW 动量卸载。 |
| `ModelConfig` | `ac_offload_block_input=False` | 将块输入保存到主机锁页内存。仅支持 CUDA 上的 Inkling-2-Mini Grain 训练，要求 `ac_mode="full"` 且 `compile=False`。 |
| `ModelConfig` | `num_pp_microbatches=1`、`pipeline_parallel_schedule="1F1B"` | `pp=1` 时保持流水线配置默认值。变更布局前先查[并行限制](docs/zh-CN/config.md#并行与显存)。 |
| `ModelConfig` | `pipeline_parallel_layers_per_stage=None`、`pipeline_parallel_first_stage_less_layers=1`、`pipeline_parallel_last_stage_less_layers=1` | 先使用自动分层。首尾阶段各少分配一层，为嵌入层和输出层留出空间。 |
| `ModelConfig` | `pipeline_parallel_max_outstanding_sends=None`、`pp_max_unsharded_active_stages=None`、`pp_num_unshard_lookahead_factor="auto"` | 仅当每个进程负责多个阶段时，才调整发送队列、常驻阶段数和预取距离。 |
| `ModelConfig` | `ac_save_regions=None`、`ac_recompute_regions=None`、`ac_offload_regions=None` | 选择性重算时，保存名单和重算名单二选一。卸载会使用主机锁页内存。 |
| `ModelConfig` | `local_compile_regions=None`、`kernel_impls=[]` | 指定编译区域需要 `compile=True`。显式选择内核时，模型和设备都必须支持该实现。 |
| [`ModelConfig.kernels`](docs/zh-CN/config.md#kernelconfig) | `KernelConfig(overrides=())` | Grain 默认保留原生激活函数。稠密 Qwen3 使用 CUDA、Flex 和 `tp=pp=cp=ep=1` 时可选 `FusedSwiGLU()`。[Qwen3-0.6B 对话 GRPO](docs/zh-CN/rl-settings.md#qwen3-对话-grpo) 可在训练和生成两端同时启用 `FusedSwiGLU()`。 |
| `TrainConfig` | `accelerator_graph="auto"`、`preprocess_microbatch_groups_lazily=False` | 延迟预处理会逐组构建掩码。此时 `"auto"` 和 `"off"` 均关闭图捕获，强制捕获会报错。 |
| `AdamWConfig` | `adamw_moment_cpu_offload_fraction=0.0` | 使用 CUDA 上的 Grain 融合 AdamW 时，按字节指定放在主机内存的一阶、二阶矩比例，范围为 0 到 1。按完整参数向上取整，需预留内存和传输时间。 |
| `DistMuonConfig` | `dist_muon_compile_ns=None`、`dist_muon_ns_backend=None` | 新任务默认使用 `"titaninfra"` 后端，即时执行。编译选项设为 `False` 也即时执行。仅 [Mini EP4](docs/zh-CN/config.md#mini-distmuon) 支持编译此内核。Mini 和 K3 可选 `"torchtitan"` 做即时 BF16 对照。[Kimi-VL](docs/zh-CN/config.md#kimi-vl-distmuon) 仅支持 `"titaninfra"` 即时 BF16。 |
| `DistMuonConfig` | `max_nccl_ctas_for_comms=None` | Kimi-VL 和 Mini 默认为 0（不设上限）。设置正数时，参数须驻留在 GPU。K3 旧布局默认上限为 8，要求 `tp=1`，需单独核实 Grain 支持范围。 |

用 `from titaninfra import OfflineTrainer, RLTrainer` 导入训练器。Pretrain、SFT 和 CPT 用 `OfflineTrainer`，GRPO 和 PPO 用 `RLTrainer`。构造时只记录训练请求，调用 `.run()` 才开始训练。

[5D](#5d) · [预训练](#pretrain) · [监督微调](#sft) · [混合续训](#cpt) · [GRPO](#grpo) · [PPO](#ppo) · [配方](#完整-recipe) · [模型](#模型家族) · [仓库地图](#仓库模块地图) · [安装](#安装) · [数据转换](#recordv1-与-message-转换) · [API](#公开-api)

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
│ packed rows  │          │ loss masks   │            │ vLLM rollout │
└──────────────┘          └──────────────┘            └──────────────┘
      └──── 统一 run 日志 · 指标导出 · 监控 · resume ────┘
```

切换阶段时，使用配套权重和新的输出目录。恢复中断的训练时，加载该次训练已提交的检查点。续训 Qwen2.5、Gemma4 或 DeepSeek V3/V4 前，请核对[哪些配置必须与原 DCP 一致](docs/zh-CN/training-settings.md#完整-dcp-恢复条件)。

[公开 API 导览](docs/zh-CN/public-api.md) · [训练系统配置](docs/zh-CN/training-settings.md) · [RL 参数与限制](docs/zh-CN/rl-settings.md)

## 5D

**用 [Kimi-VL-A3B](https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking) 读懂五维并行。** 这个 16B MoE 模型每个 token 激活约 3B 参数。下面从四张训练卡开始。DP 和 EP 同时跨卡，另外三维保持 1。五个维度分别回答了谁读数据、谁算一层、谁负责哪些层、谁处理长序列、谁持有专家。

| 并行方式 | 本例设置 | 每张卡负责什么 |
|---|---|---|
| 数据并行 DP | `dp_replicate=1`，`dp_shard=4` | 一个 FSDP 组内分摊参数、梯度和优化器状态，四个 rank 读不同的行。|
| 张量并行 TP | `tp=1` | 本地完成每层矩阵计算。Kimi 的 MLA 与 QK 裁剪组合在 TP=2 时有形状限制。|
| 流水线并行 PP | `pp=1` | 每个 rank 执行全部层。本例保持 `num_pp_microbatches=1`。|
| 上下文并行 CP | `cp=1` | 同一行的上下文留在一张卡上。此配方未验证跨卡切分序列。|
| 专家并行 EP | `ep=4` | 复用这四个 rank，每个 rank 持有每个 MoE 层的 16 个路由专家。路由器每个 token 选 6 个，另有 2 个共享专家。|

训练卡数按 `dp_replicate × dp_shard × tp × pp × cp = 4` 计算。EP 负责专家分工，计算卡数时只数这四张卡一次。可在[五维并行教程](docs/zh-CN/kimi-vl-5d.md)逐个 rank 看数据和 token 的去向。

RL 先选 `RLConfig.resources`。在 8 张卡上，`ColocatedGPUConfig(gpus=8)`
让训练和生成共用全部 8 张卡。加上 `trainer_gpus=4` 后，训练只用前 4 张，生成仍用 8 张。
`DisjointGPUConfig(trainer_gpus=4, generator_gpus=4)` 则给训练和生成各分 4 张卡。
[五维并行计算](docs/zh-CN/rl-settings.md#5-资源)只计训练卡。两种布局都能用 `SyncConfig()`，采样设置放在 `RLGeneratorConfig`。
使用实验性的[向量环境接口](docs/zh-CN/rl-settings.md#vectorenvironmentconfig)时，选同步 GRPO，
在 `DisjointGPUConfig` 中用 `environment_gpus` 预留生成卡之后的独立设备。
每张环境卡运行一个 actor，每个 actor 有 `num_envs_per_worker` 个独立槽位。

**四个精度字段分别管什么？** 假设某个权重等于 1，本次要加 `0.0001`。BF16 在 1 上方相邻值的间距为 `0.0078125`。如果每次直接写回 BF16，这次更新就会舍入到 1。下面把小更新先积累在 FP32 权重中。

| 配置 | 生效位置 | 调节时先看什么 |
|---|---|---|
| `ModelConfig.dtype="bf16"` | 混合精度前后向计算，FSDP 临时转换计算权重。部分运算仍会使用 FP32。 | 计算吞吐和激活显存 |
| `ModelConfig.param_dtype="fp32"` | 优化器实际更新的持久参数 | 小更新能否保留、权重显存 |
| `ModelConfig.reduce_dtype="fp32"` | FSDP 梯度归约 | 使用 `"bf16"` 时的通信量与梯度舍入误差 |
| `train.optimizer.state_dtype="fp32"` | 这组 FP32 参数对应的 AdamW 一阶和二阶矩 | 动量显存和恢复后的数值一致性 |

先用短序列观察峰值显存。`ac_mode="selective"` 通过反向时重算部分激活节省显存。`CheckpointSchedule` 控制写盘恢复点。这两项可独立调整。

梯度累积时，`fsdp_defer_gradient_reduction=True` 可减少通信次数，但完整梯度会驻留更久。启用 TP 时，`enable_sequence_parallel=True` 可切分支持的激活。调整前先核对[位置数整除条件和流水线分层](docs/zh-CN/config.md#并行与显存)，在相同负载下实测显存峰值与每秒有效 token 数后再决定是否采用。

Hopper GPU 上沿用 BF16。MXFP8 训练要求 SM100 或更新架构和兼容的 `torchao` 内核。升级旧实验时，请先[迁移清单中的配置](docs/zh-CN/training-settings.md#读取旧清单)，再修改配方。

## 一套 API 定义 Pretrain、SFT 和 CPT，并扩展到 RL

从仓库根目录**准备数据、定义 streams、调用同一套 API**。这里的注意力、分词和标签都用于纯文本。把路径换成每个 rank 都能访问的本地文件，先读[安装步骤](#elastic-grain)，再选择一个入口。

| 入口 | 数据从哪里来 | 每次更新与训练长度 |
|---|---|---|
| [Pretrain](#pretrain) | `OfflineTrainer` 读取普通文本和代码 | 每步 65,536 个输入 token，100,000 步 |
| [SFT](#sft) | `OfflineTrainer` 读取对话，监督助手回复 | 每步目标 32,768 个输入 token，1,000 步 |
| [CPT](#cpt) | `OfflineTrainer` 抽取文本行和对话行 | 每步目标 32,768 个输入 token，1,000 步 |
| [GRPO](#grpo) | `RLTrainer` 从环境取数学题，vLLM 生成答案 | 1 题 × 2 次采样，设定 2 步 |
| [PPO](#ppo) | `RLTrainer` 与计算器环境交互 | 2 题 × 8 次采样，设定 2 步 |

三个普通训练示例都使用 `grain_end_policy="strict"`，请准备足量有效记录完成指定步数。小数据试跑时同步缩短步数和预热，在新目录启动。

**分清模型、编码器和加载器。** `name="kimi_k2_7/Kimi-VL-A3B"` 选模型结构，`family="kimi_vl"` 选编码器，`tokenizer_path` 指向词表。三个 AdamW 示例都由 [Grain](#弹性数据管道) 自动分配加载进程。它们用于说明配置，具体数据流、布局和优化器组合仍需通过预检和训练验证。[Kimi-VL DistMuon SFT 配方](docs/zh-CN/config.md#kimi-vl-distmuon) 有单独的适用条件。

普通训练示例都从 **Thinking** 快照初始化，RL 示例独立使用 **Instruct** 快照。准备完整权重和配套的 `tiktoken.model`、`tokenizer_config.json`、`tokenization_moonshot.py`。分词器会执行本地 Python，只使用审阅过的快照。RL 使用[单个控制进程](docs/zh-CN/rl.md)启动训练与推理，`environment.dataset` 决定题目来源，`rollout` 控制生成。没有有效样本时可能跳过更新。

### Pretrain

[预训练脚本](docs/assets/kimi_vl/train_pretrain.py)从 JSONL 和 Parquet 的 `text` 字段读取原文。`HARD_TRUNCATE` 允许长文档跨行，`block_causal` 隔离同一行内的文档。新开训练时，非填充输入位置的目标比例为 `0.7/0.3`。精确预算为每步 `4 × 16,384 = 65,536` 个非填充输入 token。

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
torchrun --standalone --nproc-per-node=4 docs/assets/kimi_vl/train_pretrain.py
```

### SFT

[微调脚本](docs/assets/kimi_vl/train_sft.py)读取 `messages`。把一行 `{"messages":[{"role":"user","content":"2+2?"},{"role":"assistant","content":"4"}]}` 写入 `/data/sft.jsonl` 即可检查编码。训练时使用足量对话。`FULL_SAMPLE` 按完整对话打包。编码并对齐输入和目标后，若对话超过训练上下文，就整条跳过。原生编码器插入角色和结束标记，本例使用二值监督掩码。Grain 按整行对齐累计输入，目标为每步 `4 × 8,192` 个 token。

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

**分层学习率怎么读？** 这里用 AdamW，`pp=1`。规则按顺序匹配模型注册的参数名，首个命中生效。正则开头的 `^` 排除视觉塔中的同名子层，层号后的点号防止误匹配第 30 层。每组共享 100 步预热和余弦衰减。

| 参数示例 | 倍率 | 峰值学习率 | `min_lr_ratio=0.1` 对应的下限 |
|---|---:|---:|---:|
| `layers.3.attention.wq.weight` 所在的前四层 | 0.5 | `5e-6` | `5e-7` |
| `tok_embeddings.weight` | 0.1 | `1e-6` | `1e-7` |
| 其余未冻结参数 | 1 | `1e-5` | `1e-6` |

没有匹配任何参数的规则会在创建优化器时报错。此 Kimi-VL AdamW 示例使用分层学习率，省略 `freeze_params`。在此 Grain 布局上冻结视觉编码器时，须同时省略分层学习率覆盖和验证流。`max_grad_norm=1.0` 在更新前裁剪全局梯度范数。[配置指南](docs/zh-CN/config.md)还解释了如何独立调整标量日志、诊断和保存频率。

```bash
torchrun --standalone --nproc-per-node=4 docs/assets/kimi_vl/train_sft.py
```

### CPT

[混合续训脚本](docs/assets/kimi_vl/train_cpt.py)对原文和对话分别编码、打包。目标为每步 `8 × 4,096 = 32,768` 个非填充输入 token。保留完整对话时，每步行数和微批数可能变化。对话会屏蔽用户提问，参与损失的 token 占比可能偏离 70/30 的输入目标。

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

[训练指南](docs/zh-CN/training.md)介绍了如何缩短试跑、核对标签和恢复游标。新阶段用新的输出目录。同一任务续跑时保留原始 DCP、训练数据顺序、分词器和批量布局。

### GRPO

GRPO 和 PPO 都须在 `TrainConfig` 中省略 `data_loading`，显式填写普通训练的默认值也会报错。`environment.dataset_mode` 决定如何抽取题目，训练器直接接收筛选后的 rollout 轨迹。

两个示例都给[独立漂移检查器](docs/zh-CN/rl-settings.md#stabilityconfig)提供了阈值。
要[比较采样和训练打分](docs/zh-CN/rl.md#训练与采样精度)，请设置 `train.logging.rl.logprob_ulp=True`。
同策略版本、同输入时，跨 rank 汇总有效动作 token，以 logprob MAE ≤ 0.1 为日常参考。
报告绝对差超过 0.1 的数量、有效动作总数和超标百分比，再对超标动作报告超出 0.1
部分的均值与最大值。可选的 [`parity.mode="native"` 检查](docs/zh-CN/rl.md#优化器更新前的一致性检查)
默认要求每个 rank 的 MAE ≤ 0.05，还会检查超标比例和 ULP。

[Kimi 数学示例](examples/rl/kimi_math.py)每次从 GSM8K 训练集取一道题，生成两个答案。
[采样和奖励函数](examples/rl/math_env.py)负责生成回复并对答案打分。GRPO 在同一题的组内比较奖励。
提示词上限为 1,024 个 token，回复上限为 7,168，合计正好是 8,192 的上下文窗口。

[GSM8K 加载器](titaninfra/rl/datasets/gsm8k.py)读取 `openai/gsm8k` 的 `GSM8K_REVISION` 固定版本。
若使用 `HF_HUB_OFFLINE=1`，先将该版本的 `main/train-*.parquet` 文件放入各 worker 可访问的 Hugging Face Hub 缓存。

从仓库根目录启动**一个控制进程**，确保各 worker 能导入 `examples.rl.math_env`。
这里 Monarch 把逻辑设备 0、1 分给训练，设备 2 分给 vLLM。按实际分配修改编号。
专家回放会记录生成时选择的 MoE 专家，并在训练时复用相同的路由。

```python
from examples.rl import math_env
from titaninfra.config import (
    AdamWConfig,
    CheckpointSchedule,
    CosineSchedulerConfig,
    DisjointGPUConfig,
    ExpertReplayConfig,
    FunctionEnvConfig,
    FunctionRubricConfig,
    GRPOConfig,
    LoggingConfig,
    MetricsConfig,
    ModelConfig,
    RLConfig,
    RLGeneratorConfig,
    RolloutConfig,
    StabilityConfig,
    SyncConfig,
    TrainConfig,
    VLLMWeightConfig,
)

hf = "/models/Kimi-VL-A3B-Instruct"
model = ModelConfig(
    name="kimi_k2_7/Kimi-VL-A3B",
    # Only the two trainer GPUs form this mesh. The generator pool is separate.
    dp_shard=2,  # Shard dense parameters across trainer ranks.
    dp_replicate=1,  # One copy of the sharded group.
    ep=2,  # Distribute routed experts over the same ranks.
    tp=1,  # Keep each attention projection on one rank.
    pp=1,  # Each rank runs every decoder layer.
    cp=1,  # Each rank processes the full sequence.
    ep_backend="standard",  # Use the standard all-to-all implementation.
    dtype="bf16",  # FSDP casts parameters for mixed-precision computation.
    param_dtype="fp32",  # Keep persistent weights in FP32 for small updates.
    attn_backend="flex",
    attn_mask_type="block_causal",  # Isolate packed documents and conversations.
    ac_mode="selective",  # Recompute selected activations to save memory.
    compile=False,  # Keep Kimi-VL defaults. FlexAttention compiles separately.
)
algorithm = GRPOConfig(
    # GRPO compares completions of the same prompt.
    num_prompts_per_step=1,
    group_size=2,  # Completions per prompt.
    clip_epsilon=0.2,  # Bound the clipped probability ratio around 1.
    kl_coef=0.0,  # No reference-policy KL penalty.
    loss_reduction="token_mean",
    normalize_advantage=True,  # Scale advantages before computing the policy loss.
    advantage_epsilon=1e-6,
    # Reuse the expert choices made during sampling when scoring the same tokens.
    expert_replay=ExpertReplayConfig(enabled=True),
)
environment = FunctionEnvConfig(
    dataset="titaninfra.config:GSM8KDatasetConfig",
    dataset_mode="stream",
    dataset_kwargs={"split": "train", "seed": 0, "max_samples": 4, "max_prompt_chars": 4096},
    rollout_fn=math_env.rollout,
    max_turns=1,  # Limit environment turns per completion.
    timeout_seconds=None,
)
rubric = FunctionRubricConfig(fn=math_env.reward)
rollout = RolloutConfig(
    # Keep the total prompt and reply budget within both context windows.
    max_prompt_tokens=1_024,
    max_response_tokens=7_168,  # Reserve space for the generated continuation.
    temperature=0.5,  # Control sampling randomness.
    top_p=1,
    top_k=0,
    seed=0,
    logprobs_mode="processed_logprobs",
)

logging = LoggingConfig(
    metrics=MetricsConfig(interval=1),
    checkpoint=CheckpointSchedule(
        interval=1,
        keep_latest_k=3,
    ),
)
train = TrainConfig(
    local_batch_size=1,  # Rows per data rank per microbatch.
    global_batch_size=algorithm.num_prompts_per_step * algorithm.group_size,
    seq_len=8_192,  # Maximum input positions per row, including padding.
    steps=2,
    freeze_params=[
        "vision_tower",
        "vision_encoder",
        "projector",
    ],  # Keep vision components fixed during text RL.
    optimizer=AdamWConfig(
        state_dtype="fp32",  # Keep AdamW first and second moments in FP32.
        lr=1e-6,  # Peak rate before per-group scaling.
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,  # Decoupled AdamW weight decay.
    ),
    scheduler=CosineSchedulerConfig(
        warmup_steps=0,  # Start this short run at the base rate.
        min_lr_ratio=0.1,  # Set the decay floor relative to each group's peak.
    ),
    max_grad_norm=1.0,  # Clip the global gradient norm before the update.
    dump_folder="/outputs/kimi-grpo",
    ckpt_subdir="ckpt",
    logging=logging,
)
resources = DisjointGPUConfig(
    # List trainer devices first, then one device per vLLM replica.
    trainer_gpus=2,
    generator_gpus=1,  # Allocate separate devices for vLLM.
    device_ids=("0", "1", "2"),
    rollout_workers=1,
    max_concurrent_rollouts=train.global_batch_size,  # Bound in-flight completions.
    sleep_preserve_parameter_names=["vision_tower.*", "multi_modal_projector.*"],
    startup_timeout_seconds=1800.0,
)
generator = RLGeneratorConfig(
    base_url="http://127.0.0.1:18091",
    max_model_len=train.seq_len,  # Keep the server context aligned with training.
    max_tokens=rollout.max_response_tokens,
    temperature=rollout.temperature,  # Control sampling randomness.
    top_p=rollout.top_p,
    top_k=rollout.top_k,
    seed=rollout.seed,
    # Kimi-VL ends the assistant turn at <|im_end|>.
    stop_token_ids=(163586,),
    enable_prefix_caching=True,
    policy_version=0,
    expected_weight_version="default",
    request_timeout_seconds=None,
    weight_request_timeout_seconds=resources.startup_timeout_seconds,
)
config = RLConfig(
    model=model,
    train=train,
    algorithm=algorithm,
    environment=environment,
    rubric=rubric,
    rollout=rollout,
    resources=resources,
    generator=generator,
    weights=VLLMWeightConfig(
        backend="nccl",
        transfer_dtype="bfloat16",
        nccl_base_port=29500,
    ),
    schedule=SyncConfig(),
    stability=StabilityConfig(
        mode="strict_native",
        max_abs_logprob_diff=0.1,  # Used when calling check_drift explicitly.
        max_k3_kl=0.01,
    ),
)

if __name__ == "__main__":
    from titaninfra import RLTrainer

    result = RLTrainer(config, hf_ckpt_path=hf).run()
    print(result.steps)
```

在仓库根目录用 `PYTHONPATH="$PWD" python docs/assets/kimi_vl/train_grpo.py` 启动 [GRPO 控制进程](docs/assets/kimi_vl/train_grpo.py)。训练端冻结视觉编码器和投影层，
每次通过 NCCL 发布权重时，vLLM 保留这两部分的原始参数。两端注册的模块路径不同，所以保留列表与冻结列表里的名字也不同。

### PPO

[PPO 示例](examples/rl/kimi_ppo.py)使用[两轮计算器任务](examples/rl/kimi_tool_math.py)。
模型先调用计算器，再根据工具返回的结果作答。每批两道题，每题采样八次，全局批量为 16。
两张 GPU 训练，两张 GPU 推理。回复上限为**每轮** 256 个 token。
`batch_mean` 使用批内奖励均值作为基线，无需价值头。

```python
from examples.rl import math_env
from titaninfra.config import (
    AdamWConfig,
    CheckpointSchedule,
    CosineSchedulerConfig,
    DisjointGPUConfig,
    ExpertReplayConfig,
    FunctionRubricConfig,
    LoggingConfig,
    MessageEnvironmentConfig,
    MetricsConfig,
    ModelConfig,
    PPOConfig,
    RLConfig,
    RLDiagnosticsConfig,
    RLGeneratorConfig,
    RolloutConfig,
    StabilityConfig,
    SyncConfig,
    TrainConfig,
    VLLMWeightConfig,
)

hf = "/models/Kimi-VL-A3B-Instruct"
model = ModelConfig(
    name="kimi_k2_7/Kimi-VL-A3B",
    # Only the two trainer GPUs form this mesh. The generator pool is separate.
    dp_shard=2,  # Shard dense parameters across trainer ranks.
    dp_replicate=1,  # One copy of the sharded group.
    ep=2,  # Distribute routed experts over the same ranks.
    tp=1,  # Keep each attention projection on one rank.
    pp=1,  # Each rank runs every decoder layer.
    cp=1,  # Each rank processes the full sequence.
    ep_backend="standard",  # Use the standard all-to-all implementation.
    dtype="bf16",  # FSDP casts parameters for mixed-precision computation.
    param_dtype="fp32",  # Keep persistent weights in FP32 for small updates.
    attn_backend="flex",
    attn_mask_type="block_causal",  # Isolate packed documents and conversations.
    ac_mode="selective",  # Recompute selected activations to save memory.
    compile=False,  # Keep Kimi-VL defaults. FlexAttention compiles separately.
)
algorithm = PPOConfig(
    advantage_estimator="batch_mean",
    # Each completion can include both calculator turns.
    num_prompts_per_step=2,
    group_size=8,  # Completions per prompt.
    clip_epsilon=0.2,  # Bound the clipped probability ratio around 1.
    kl_coef=0.0,  # No reference-policy KL penalty.
    loss_reduction="token_mean",
    normalize_advantage=True,  # Scale advantages before computing the policy loss.
    advantage_epsilon=1e-6,
    # Reuse the expert choices made during sampling when scoring the same tokens.
    expert_replay=ExpertReplayConfig(enabled=True),
)
environment = MessageEnvironmentConfig(
    dataset="examples.rl.kimi_tool_math:tool_math_dataset",
    dataset_mode="fixed_batch",
    factory="examples.rl.kimi_tool_math:make_environment",
    timeout_seconds=60.0,
    max_context_tokens=1_024,
)
rubric = FunctionRubricConfig(fn=math_env.reward)
rollout = RolloutConfig(
    # The response limit applies per turn. The environment also caps total history.
    max_prompt_tokens=512,
    max_response_tokens=256,  # Reserve space for the generated continuation.
    temperature=0.5,  # Control sampling randomness.
    top_p=1,
    top_k=0,
    seed=0,
    logprobs_mode="processed_logprobs",
)

logging = LoggingConfig(
    metrics=MetricsConfig(interval=1),
    rl=RLDiagnosticsConfig(record_rollouts=True, weight_ulp_sample_size=1024),
    checkpoint=CheckpointSchedule(
        interval=1,
        keep_latest_k=3,
    ),
)
train = TrainConfig(
    local_batch_size=1,  # Rows per data rank per microbatch.
    global_batch_size=algorithm.num_prompts_per_step * algorithm.group_size,
    seq_len=8_192,  # Maximum input positions per row, including padding.
    steps=2,
    freeze_params=[
        "vision_tower",
        "vision_encoder",
        "projector",
    ],  # Keep vision components fixed during text RL.
    optimizer=AdamWConfig(
        state_dtype="fp32",  # Keep AdamW first and second moments in FP32.
        lr=1e-6,  # Peak rate before per-group scaling.
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,  # Decoupled AdamW weight decay.
    ),
    scheduler=CosineSchedulerConfig(
        warmup_steps=0,  # Start this short run at the base rate.
        min_lr_ratio=0.1,  # Set the decay floor relative to each group's peak.
    ),
    max_grad_norm=1.0,  # Clip the global gradient norm before the update.
    dump_folder="/outputs/kimi-ppo",
    ckpt_subdir="ckpt",
    logging=logging,
)
resources = DisjointGPUConfig(
    # List trainer devices first, then one device per vLLM replica.
    trainer_gpus=2,
    generator_gpus=2,  # Allocate separate devices for vLLM.
    device_ids=("0", "1", "2", "3"),
    rollout_workers=1,
    max_concurrent_rollouts=train.global_batch_size,  # Bound in-flight completions.
    sleep_preserve_parameter_names=["vision_tower.*", "multi_modal_projector.*"],
    startup_timeout_seconds=1800.0,
)
generator = RLGeneratorConfig(
    base_url="http://127.0.0.1:18091",
    max_model_len=2_048,  # Keep the server context aligned with training.
    max_tokens=rollout.max_response_tokens,
    temperature=rollout.temperature,  # Control sampling randomness.
    top_p=rollout.top_p,
    top_k=rollout.top_k,
    seed=rollout.seed,
    # Kimi-VL ends the assistant turn at <|im_end|>.
    stop_token_ids=(163586,),
    enable_prefix_caching=True,
    policy_version=0,
    expected_weight_version="default",
    request_timeout_seconds=120.0,
    weight_request_timeout_seconds=resources.startup_timeout_seconds,
)
config = RLConfig(
    model=model,
    train=train,
    algorithm=algorithm,
    environment=environment,
    rubric=rubric,
    rollout=rollout,
    resources=resources,
    generator=generator,
    weights=VLLMWeightConfig(
        backend="nccl",
        transfer_dtype="bfloat16",
        nccl_base_port=29500,
    ),
    schedule=SyncConfig(max_consecutive_empty_steps=32),
    stability=StabilityConfig(
        mode="strict_native",
        max_abs_logprob_diff=0.1,  # Used when calling check_drift explicitly.
        max_k3_kl=0.01,
    ),
)

if __name__ == "__main__":
    from titaninfra import RLTrainer

    result = RLTrainer(config, hf_ckpt_path=hf).run()
    print(result.steps)
```

在仓库根目录用 `PYTHONPATH="$PWD" python docs/assets/kimi_vl/train_ppo.py` 启动 [PPO 控制进程](docs/assets/kimi_vl/train_ppo.py)。切换到 [actor-critic PPO](examples/rl/kimi_ppo_critic.py) 时，
用下方配置替换上面的 `algorithm`，再选一个新的输出目录。
共享骨干网络会同时训练一个价值头，GAE 逐 token 计算优势。该配置要求同步更新，价值头只留在训练端。

```python
from titaninfra.config import CriticConfig, ExpertReplayConfig, PPOConfig

algorithm = PPOConfig(
    advantage_estimator="gae",
    critic=CriticConfig(gae_gamma=0.99, gae_lambda=0.95, value_coef=0.5),
    num_prompts_per_step=2,
    group_size=8,  # Completions per prompt.
    clip_epsilon=0.2,  # Bound the clipped probability ratio around 1.
    kl_coef=0.0,  # No reference-policy KL penalty.
    loss_reduction="token_mean",
    normalize_advantage=True,  # Scale advantages before computing the policy loss.
    advantage_epsilon=1e-6,
    expert_replay=ExpertReplayConfig(enabled=True),
)
```

## 原生 RL：同一运行时上的 GRPO 与 PPO

环境把消息发给 vLLM。训练端对采样动作打分、更新策略并发布新权重。两端需要使用匹配的渲染器和分词器。1.3.0 引入了有界多轮环境、无价值头的 PPO、重叠调度和可选的独立 CPU 环境进程。

| 能力 | 说明 |
|---|---|
| **算法** | GRPO 和无价值头的 PPO 使用采样奖励。1.4.0 加入了使用逐 token GAE 的 actor-critic PPO 和同步多轮专家回放。 |
| **Rollout 与权重同步** | vLLM rollout 后端，NCCL 权重广播，每个 replica 的 born-fresh checksum 校验，以及 ULP 级训推一致性指标。 |
| **调度** | 同步运行或只重叠检查点写入时，可以同卡或分卡。同卡时，控制进程让 vLLM 在训练期间休眠。要同时采样和训练，必须分卡。 |
| **环境与 rubric** | slime 风格函数环境、有界多轮工具循环、`rl_gym`（数学与 IFEval/MultiIF 兼容的指令遵循）、可组合 rubric 与完整 reward 分解。 |
| **可靠性** | DCP checkpoint 与 committed-barrier resume——新进程恢复模型/optimizer/scheduler/RNG/policy version/数据游标，向每个 replica 重放权重，通过 born-fresh 探针后继续训练，accepted/excluded/pending 计数闭包。固定 held-out 评估在不接触训练数据的情况下追踪 reward。 |
| **可观测性** | pretrain/SFT/CPT/RL 统一 run 日志，指标可写入 JSONL、TensorBoard、离线 W&B 和可选的本地 Trackio，opt-in 资源健康（GPU/allocator/vLLM serving），checkpoint 进度心跳。 |

另一次使用 **四张 GPU 的 Kimi-VL-A3B（16B MoE）实验**中，固定留出集上的平均奖励从训练前的 0.227 变为两次 GRPO 更新后的 0.391。新进程恢复第 2 步检查点、重放权重、校验各副本后又完成一次更新（`RESUME_AND_HELDOUT_PASS`）。这次短测验证了恢复流程。详见 [RL 指南](docs/zh-CN/rl.md)和[示例](examples/rl)。

## 弹性数据管道

**[Grain 输入预算](docs/zh-CN/data.md#为自己的数据选择预算)。** 用 `StreamConfig.local` 指向所选编码器支持的 JSONL、Parquet、Lance 或 RecordV1 包。新训练的 `choose=100` 表示在打包和分配给各 DP 进程前不放回地选取 100 条有效记录，省略 `steps`。旧检查点请参阅[配额迁移](docs/zh-CN/data.md#混合与调度)。

`proportion` 配合显式步数；有限数据可用 `repeat` 或 `choose`。Grain 的 `grain_budget_policy` 默认使用 `exact`，每步真实输入必须恰好达到预算。固定步数或有限配额的消息 SFT 可参考[累计预算示例](docs/zh-CN/data.md#为自己的数据选择预算)。固定步数的纯文本预训练采用 `exact` 和 `hard_truncate` 时，设置 `grain_end_policy="infinite"` 可从同一流的下一轮补齐短行。按完整数据集的实际分词和打包结果核对预算。这些数据预算用于 Grain 数据流。RL 示例由环境提供提示词。

**Elastic Grain（实验性）**：调度器从本地 JSONL、Parquet 或 Lance 读取原始记录，逐流打包，再把整行分配给各张 GPU。选择配方前，先检查[输入预算与 GPU 分配](docs/zh-CN/data.md#elastic-grain输入预算)和[尾批处理](docs/zh-CN/data.md#elastic-grain尾批处理)。

数据 schema、转换 API、packing 限制与调度组合见[数据管道指南](docs/zh-CN/data.md)。

## 仓库模块地图

我们以数据流为中心组织仓库。先看这张地图，就能快速找到入口，不必从
整个源码树开始阅读。

| 模块 | 作用 | 主要入口 |
|---|---|---|
| **配置系统** | 模型、数据、训练、日志、RL 和评测配置共用一个导入入口。 | `titaninfra/config/`、[配置参考](docs/zh-CN/config.md) |
| **数据转换** | 跨 JSONL、Parquet 和 Lance 的无损 RecordV1 导出、格式转换与来源核对。 | `titaninfra/data/grain_records.py`、`titaninfra/data/grain_cli.py`、[数据指南](docs/zh-CN/data.md#recordv1) |
| **运行时数据管道** | Grain 本地读取、弹性 token 预算、打包与 DP/CP 调度，支持完整断点恢复。 | `grain_loader.py`、`elastic_plan.py`、`titaninfra/engine/grain.py` |
| **Message 系统** | 训练原生 rich blocks、loss mask、history policy、thinking/effort、tools 和 HF/IR 转换。 | `data/schema.py`、`sft/dispatch.py`、`sft/message_converter.py`、[Message 完整规范](docs/zh-CN/message-system.md) |
| **多模态数据** | Lance/图像解码、patch/token 估算、decode pool 和多模态 collate。 | `titaninfra/data/multimodal/` |
| **训练引擎** | Pretrain、SFT、CPT 共用一套模型、优化器、checkpoint 和 data-loader 装配。 | `titaninfra/trainer.py`、`engine/pretrain.py`、`engine/train_step.py` |
| **RL 训练** | 原生、以 message 为核心的 GRPO 与 critic-free PPO：类型化 recipe、函数/消息环境的有界多轮 rollout、指令遵循与任务 gym、Monarch + vLLM rollout、NCCL 权重发布、committed-barrier DCP 恢复，以及 on-policy DCP-save / age-one 流水线调度。 | `titaninfra/rl/`、[RL 指南](docs/zh-CN/rl.md) |
| **模型注册** | 家族配置、attention/model 实现、sharding 和 HF/DCP adapter。 | `titaninfra/models/`、`engine/pretrain.py::_load_model_spec` |
| **分布式运行时** | FSDP2/HSDP、TP/CP/EP 声明、编译和上游兼容层。 | `titaninfra/distributed/` |
| **自研 kernels** | GPU 内核注册、设备检查与数值一致性验证。 | `titaninfra/kernels/` |
| **优化器** | Muon、Muon+AdamW 混合优化器、参数组和 QK-Clip。 | `titaninfra/optimizers/` |
| **监控** | MoE 健康度、辅助负载均衡和奇异值熵。 | `titaninfra/monitoring/` |
| **Profiling** | torch.profiler、trace 分析和算子效率归因。 | `titaninfra/profiling/` |
| **Checkpoint 转换** | 通过家族 state-dict adapter 在 DCP 与 HF safetensors 之间转换。 | `titaninfra/convert.py` |
| **工具** | 资产下载、HF 诊断、loss 对比和训练检查。 | `titaninfra/tools/` |
| **通用工具** | resume、WandB、metrics plugin 和 NEFTune。 | `titaninfra/utils/` |
| **示例与脚本** | API tour、Pretrain/SFT recipe、转换、检查和启动工具。 | `examples/`、`scripts/` |
| **测试与 fixture** | CPU/GPU 回归、原生 encoder oracle、调度和 release 检查。 | `tests/`、[开发指南](docs/zh-CN/development.md) |

### 模型家族

本教程使用 `kimi_k2_7/Kimi-VL-A3B`。下表列出仓库中的模型家族。各模型的并行支持范围不同。

| 家族 | 结构和用途 |
|---|---|
| **Kimi-VL** | MoonViT 视觉塔 + projector + DeepSeek-V3 语言塔。 |
| **Qwen3** | Dense 和 MoE GQA，支持原生 Qwen3 messages 与 thinking/history。 |
| **Qwen2.5** | 带 QKV bias 的 Dense GQA，支持 FSDP2 和原生 messages。 |
| **Llama3** | Dense GQA、position-aware 文档 mask 和原生 messages。 |
| **DeepSeek V3** | MLA + MoE、分组路由、shared experts，以及 Kimi/Moonlight 变体。 |
| **DeepSeek V4** | 滑窗或 CSA/HCA 压缩注意力、MoE、MTP/hyper-connections 和自研 gather kernels。[压缩注意力版本要求 `cp=1`](docs/zh-CN/config.md#并行与显存)。 |
| **GPT-OSS** | Attention-sink 与 MoE 变体、Harmony/native messages 和 reasoning effort。 |
| **Gemma4** | Sliding/full 混合注意力、并行 MLP+MoE、GELU experts 和 weight tying。 |
| **Qwen3.5** | GatedDeltaNet/full-attention 混合 decoder、vision encoder、MRoPE 和多模态训练。 |
| **[Inkling 2 Mini](docs/zh-CN/training.md#inkling-2-mini)** | `inkling2_loop/Mini`：共享核心循环三轮，128 个专家选 8，支持文本预训练、文本与图文 SFT。 |
| **其他本地家族** | Kimi K2.7、K3、K3.1、Inkling 2、Qwen3.6 至 4、Flux 和 Muse。固定版本及来源见[源码清单](titaninfra/models/torchtitan_sources.json)。 |

训练和权重转换共用[本地注册表](titaninfra/models/__init__.py)。
缺少实现或依赖时会直接报错。训练、断点恢复和 rollout 支持范围请分别核对所选配方。

## 自研 GPU kernels

省略 `model.kernels` 即可保留原生组件。尝试融合激活函数前，请先查看所用模型和训练阶段[支持的替换方式](docs/zh-CN/config.md#kernelconfig)。

使用原生算子时保持 `ModelConfig.kernel_impls=[]`。所有 RL 训练和本页的 `kimi_k2_7` 示例都应保留空列表。
普通 CUDA 训练中，DeepSeek V4 可选 `hc_pre`、`hc_post` 和 `hc_head`，
`kimi_vl` 家族可选 `moonvit_patch_merge` 和 `moonvit_rope`。显式请求的内核如果缺少依赖、设备能力或目标层，训练会报错。
启用前请核对[模型和设备要求](docs/zh-CN/config.md#并行与显存)。

## 完整 recipe

[Inkling 2 Mini 配方](recipes/README.md) 保留了原有的 [AdamW 预训练](recipes/inkling2_mini/pretrain_adamw.py)、[AdamW SFT](recipes/inkling2_mini/sft_adamw.py) 和 [MuonAdamW GRPO](recipes/inkling2_mini/grpo_muon_adamw.py) 入口，供对照和续训使用。启动方式见[训练实战指南](docs/zh-CN/recipes.md)。
下表列出各示例的数据、批量和训练目标。Kimi RL 作业使用上面的控制进程，填好 HF 路径后只启动一次。
表中链接的 RL 文件提供可导入的配置。

| 示例 | 输入和批量 | 训练或评分规则 |
|---|---|---|
| [Pretrain](docs/assets/kimi_vl/train_pretrain.py) | 通用 JSONL 和代码 Parquet，输入目标占比 70/30 | 每行 16,384 个 token，AdamW 学习率 `3e-4`。[分词器要求](docs/zh-CN/training.md#2-完整-pretrain-recipe) |
| [SFT](docs/assets/kimi_vl/train_sft.py) | 对话，1,000 步 | 保留完整样本，AdamW 学习率 `1e-5`。[配置分层学习率](docs/zh-CN/training.md#3-完整-sft-recipe) |
| [CPT](docs/assets/kimi_vl/train_cpt.py) | 文本和消息，输入目标占比 70/30 | 批量 8，长度 4,096，预热 100 步 |
| [数学 GRPO](examples/rl/kimi_math.py) | GSM8K 训练集，1 题 × 2 次采样 | 同题组内比较奖励，对有效 token 的损失取平均 |
| [OpenMath GRPO](examples/rl/kimi_openmath16.py) | 固定批次 16 × 16，或流式 2 × 16 | 检查方框中的答案，`lr=1e-5`，更新 32 步，分 8 块计算损失 |
| [PPO](examples/rl/kimi_ppo.py) / [actor-critic PPO](examples/rl/kimi_ppo_critic.py) | 两道计算器题各采样 8 次 | 使用批内奖励基线，或用共享价值头逐 token 算 GAE |
| [GSM8K 计算器](examples/rl/kimi_gsm8k_tool.py) | 两道带标注的算式各采样 8 次，每次两轮 | 评分器检查标注的中间算式的值。也可选[本地算术题](examples/rl/kimi_tool_math.py)和[搜索问答](examples/rl/kimi_search_qa.py) |
| [指令遵循](examples/rl/kimi_if.py) | 默认 4 条内置指令各采样 8 次 | PPO 汇总各轮指令检查结果。IFEval 为单轮，Multi-IF 最多三轮 |
| [任务环境](examples/rl/kimi_rl_gym.py) | 两道可复现的计算器或搜索题各采样 8 次 | GRPO 用每类任务的精确校验器评分 |

**OpenMath 评估**使用固定批次时，每步都训练同一组 16 道题。设置 `dataset_mode="fixed_batch"`、
`num_prompts_per_step=16`、`group_size=16` 和 `global_batch_size=256`。
要保留独立评估集，使用相同的种子和扫描窗口，评估从训练所用的 16 条记录之后开始。
[RL 指南](docs/zh-CN/rl.md)介绍全部同卡、部分同卡和分卡部署。以下片段分别展示各任务在 `RLConfig` 中的专用字段。

```python
from examples.rl import math_env
from titaninfra.config import EvaluationConfig, FunctionEnvConfig, FunctionRubricConfig
from titaninfra.rl.rubrics.math import boxed_math_reward

environment = FunctionEnvConfig(
    dataset="titaninfra.config:OpenMathDatasetConfig",
    dataset_mode="fixed_batch",
    dataset_kwargs={"seed": 0, "max_samples": 16, "scan_rows": 1024, "max_prompt_chars": 4096},
    rollout_fn=math_env.rollout,
    max_turns=1,  # Limit environment turns per completion.
    timeout_seconds=None,
)
rubric = FunctionRubricConfig(fn=boxed_math_reward)
evaluation = EvaluationConfig(
    dataset=environment.dataset,
    dataset_kwargs={
        "seed": 0,
        "offset": 16,
        "max_samples": 16,
        "scan_rows": 1024,
        "max_prompt_chars": 4096,
    },
    sample_count=16,
    interval=8,
    before_training=True,
)
```

**GSM8K 计算器任务**从数据中提取算式，worker 为每次采样新建计算器会话，模型给出标注算式的值即完成任务。把 `task_pair` 传入 `RLConfig`，让它校验数据、工具和评分器的组合。

```python
from examples.rl import math_env
from titaninfra.config import FunctionRubricConfig, MessageEnvironmentConfig, ToolTaskPair

environment = MessageEnvironmentConfig(
    dataset="examples.rl.kimi_gsm8k_tool:gsm8k_tool_dataset",
    dataset_mode="fixed_batch",
    factory="examples.rl.kimi_tool_math:make_environment",
    timeout_seconds=60.0,
    max_context_tokens=1_024,
)
rubric = FunctionRubricConfig(fn=math_env.reward)
task_pair = ToolTaskPair(
    dataset=environment.dataset,
    factory=environment.factory,
    rubric=rubric.fn,
    tool="calculator",
    dataset_seed=0,
)
```

**指令遵循任务**使用 `num_prompts_per_step=4` 匹配 `gym.size`，每题采样八次，对应 `global_batch_size=32`。轮数上限由数据源决定。

```python
from titaninfra.config import (
    CompositeRubricConfig, GroupTermConfig, IFEnvironmentConfig,
    IFGymConfig,
)

environment = IFEnvironmentConfig(
    gym=IFGymConfig(source="builtin_single", split="train", size=4, seed=0),
    timeout_seconds=90.0,
    max_context_tokens=1_536,
)
rubric = CompositeRubricConfig(
    terms=(),
    group=GroupTermConfig(fn="titaninfra.rl.gym:if_turn_rewards", weight=1.0),
    normalize="weight_sum",
)
```

**确定性任务**默认启用算术和搜索，种子设为零。校验器可以根据任务重建标准答案。

```python
from titaninfra.config import FunctionRubricConfig, RLGymConfig, RLGymEnvironmentConfig

environment = RLGymEnvironmentConfig(
    gym=RLGymConfig(size=2, seed=0),
    timeout_seconds=60.0,
    max_context_tokens=1_024,
)
rubric = FunctionRubricConfig(fn="titaninfra.rl.gym:rl_gym_reward")
```

## 安装

### Elastic Grain

**先安装固定的训练引擎。** 在 Linux GPU 环境从仓库根目录执行。训练依赖锁定 [TorchTitan v0.5.0](https://pypi.org/project/torchtitan/0.5.0/)。构建脚本会校验官方源码归档、固定 Grain 0.2.19，并将当前代码的共享模型组件打包到 TorchTitan 命名空间下。请使用独立环境，保留随包生成的 `.models.json` 摘要。旧包也使用版本号 `0.5.0+titaninfra.grain019`，安装检查会逐一核对共享 Python 文件。不要让其他 TorchTitan 源码目录覆盖环境中的包。离线构建可把 `--pypi` 换为已下载的官方 `torchtitan-0.5.0.tar.gz`。

在 Debian/Ubuntu 上，请先安装对应的 `python3.12-venv` 软件包，确保创建虚拟环境时可用 `ensurepip`。

```bash
python3.12 -m venv .venv-grain
source .venv-grain/bin/activate
python -m pip install --upgrade pip
# 仅限 Linux CUDA 13.2：若默认镜像缺少此版本，取消下一行注释，先从 PyTorch 官方索引安装。
# python -m pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.16.0
work=$(mktemp -d)
bash scripts/build_grain_engine.sh --local-models --pypi "$work/wheels"

python -m pip install "$work"/wheels/torchtitan-*.whl -e '.[train]'
python -m pip check
bash scripts/verify_install.sh --quick
python - <<'PYTHON'
from importlib.metadata import version
from titaninfra.engine.pretrain import check_grain_runtime

check_grain_runtime()  # Verify both versions and detect a shadowed installation.
for package in ("torch", "torchtitan", "grain", "transformers", "tiktoken"):
    print(package, version(package))
PYTHON
```

**按任务安装依赖。** 下表的训练选项都使用上一步生成的同一个 wheel。将 `.[train]` 替换为对应的选项。TitanInfra 要求 Python 3.12 或更高版本。

| 运行内容 | 安装选项 | 对应的运行时 |
|---|---|---|
| 读取与转换数据 | `.[data]` | 只做数据转换时，在仓库根目录执行 `python -m pip install -e '.[data]'`，跳过引擎构建、wheel 安装和 Grain 检查。 |
| Pretrain、SFT、CPT | `.[train]` | TorchTitan 0.5.0 适配包、Grain 0.2.19、TorchData 0.11.0、图像处理用的 torchvision 0.29.2 及 Kimi 分词依赖 |
| GRPO、PPO | `.[rl]` | 包含训练依赖、TorchTitan RL 依赖、Monarch 0.8.1 和评测工具。vLLM 0.35.0 需与实际 PyTorch 一起构建，参见 [Dockerfile](Dockerfile)。 |
| 额外日志和开发测试 | `.[train,trackio,dev]` | Trackio 为可选本地日志后端，开发工具包含 pytest 和 Ruff |

安装适配引擎后，`--quick` 还会按已安装包的元数据检查核心和 `train` 直接依赖，补充 `pip check` 可能漏掉的可选依赖冲突。

安装后按[四卡 Kimi-VL 教程](docs/zh-CN/training.md)准备完整模型。下方 Thinking-2506 检查只验证另一版分词器和 Grain 数据处理，不能代替模型训练验证。

Grain 训练和验证的输入示例见 [RecordV1](docs/zh-CN/data.md#recordv1) 和[本地图像引用](docs/zh-CN/data.md#recordv1-图片引用)。[静态 RL 任务](docs/zh-CN/rl.md#recordv1-rl)也可以读取同一格式的提示词。

**Kimi-VL-A3B-Thinking-2506 CPU 数据验证。** 在 Grain 测试环境的仓库根目录运行[定向测试](tests/test_grain_kimi_pipeline.py)，将路径替换为受信的本地词表目录（会执行其中的 `tokenization_moonshot.py`）。测试覆盖 JSONL、Parquet、Lance 互转、纯文本消息，以及底层 GrainLoader 的纯文本与外部 PNG 图文预训练跨格式恢复。更换预处理规则或恢复训练前，请先检查 [Kimi-VL 图像输入和游标兼容性](docs/zh-CN/data.md#kimi-vl-图像预处理)。

[Thinking-2506](https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking-2506/tree/aa1730989e7558695b44ee493623e03bd325a994) 单轮 Grain 数据验证使用 `family="kimi_vl_thinking_2506"` 和 `full_sample`。默认使用 manual 掩码和空 `message_mask`。助手可在正文前提供思考块，用 `message_mask={"type_overrides": {"thinking": 0.25}}` 调整倍率。旧 `thinking_scale` 可单独使用。显式 `auto` 或两项并用会报错。

```bash
KIMI_VL_TOKENIZER_DIR=/path/to/Kimi-VL-A3B-Thinking-2506 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_grain_kimi_pipeline.py
```

### 数据包与环境

使用 `python -m titaninfra.data.grain_cli convert SOURCE BUNDLE --dst-format parquet --stream-id NAME` 从 JSONL、Parquet 或 Lance 记录准备训练数据包。请参阅[昇腾 NPU 平台部署指南（实验性）](docs/zh-CN/ascend.md)，了解所需的兼容补丁，以及如何使用合成数据完成双卡两步训练验证。

此前 GPU 训练和恢复测试使用 PyTorch 2.15.0+cu132 和 Transformers 5.20.2。当前安装固定为 PyTorch 2.16.0 和 Transformers 5.25.1，训练和恢复需另行验证。要复现实验，请记录 TitanInfra 和 TorchTitan 的确切提交，并使用同一版本的 README、配方和 API 文档。

根目录的 [Dockerfile](Dockerfile) 使用 CUDA 13.2.2、PyTorch 2.16.0+cu132、
Transformers 5.25.1 和 FlashInfer 0.7.8。它基于已安装的 PyTorch 从源码
编译 vLLM 0.35.0，并将 vLLM 的 FlashInfer 依赖固定为 0.7.8。
服务和工作进程应使用同一个 `0.35.0+titaninfra.cu132.fi078` 构建版本。
最后一层安装配套的 Cubin 并核对版本。部分内核首次运行时仍需编译，
测量启动耗时时请单独记录。[托管生成器配置](docs/zh-CN/rl-settings.md)
中的 `enable_flashinfer_autotune` 单独控制内核调优。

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
  python -c "from titaninfra import OfflineTrainer; from titaninfra.config import ModelConfig; print('OK')"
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
from titaninfra.config import PackStrategy, StreamConfig

stream = StreamConfig(
    local=sys.argv[1],
    stream_id="chat",
    data_type="messages",
    family="kimi_vl",
    tokenizer_name="kimi_vl",
    proportion=1.0,
    add_bos_eos=False,
    pack_strategy=PackStrategy.FULL_SAMPLE,
)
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
        {
            "role": "assistant",
            "blocks": [
                {"type": "text", "text": "4"},
            ],
        },
    ],
}
decode_sample(json.dumps(sample))
hf_messages, weights = normalize_to_hf_messages(sample["messages"], system=sample["system"])
assert weights == [0.0, 0.0, 1.0]
restored = to_ir_messages(hf_messages[1:])
assert [block["type"] for block in restored[-1]["blocks"]] == ["text"]
```

要检查训练标签，接着把同一个 `sample` 交给本地 Kimi-VL 分词器。
逐个位置对照输入 token、对应标签和文档内的位置。

```python
from transformers import AutoTokenizer
from titaninfra.data.sft.dispatch import tokenize_sample

# Use a reviewed local snapshot. Its tokenizer loads tokenization_moonshot.py.
tokenizer = AutoTokenizer.from_pretrained(
    "/models/Kimi-VL-A3B-Thinking",
    local_files_only=True,
    trust_remote_code=True,
)
encoded = tokenize_sample(sample, tokenizer=tokenizer, family="kimi_vl")
print(encoded.input_ids, encoded.labels, encoded.positions)
```

完整的 [RecordV1/Message API 参考](docs/zh-CN/api.md#grain-cli-and-recordv1-api)和
[Message 系统指南](docs/zh-CN/data.md#message-系统-schema)包含 schema、loss
weight、history policy、tools、image、校验和端到端用法。

## 公开 API

### 检查点转换

选择一个方向执行，使用已完成的 step 和新的输出目录。默认 `task_name=None`，本例直接写入 `dump_folder/checkpoints`。恢复优化器和数据游标需要保留原始 DCP。导出后仍要保留包含原生分词器代码与词表的可信快照。

```python
from titaninfra import from_hf, to_hf

to_hf(
    dcp_path="/outputs/kimi-cpt/checkpoints/step-1000",
    output_path="/exports/kimi-vl-cpt",
    model_name="kimi_k2_7/Kimi-VL-A3B",
    hf_assets_path="/models/Kimi-VL-A3B-Thinking",
    export_dtype="bfloat16",  # Only the exported weights are rounded. Keep the training DCP.
)

# Independent example: import the original HF weights into a new directory.
from_hf(
    hf_path="/models/Kimi-VL-A3B-Thinking",
    output_path="/exports/kimi-vl-dcp",
    model_name="kimi_k2_7/Kimi-VL-A3B",
)
```

### 分词器、模型检查与损失曲线

下载操作只获取分词器文件。检查权重时要指向完整的本地模型目录，比较损失时要提供两个已有的训练日志目录。

```python
from titaninfra import compare_losses, diagnose_hf_checkpoint, download_hf_assets

# This downloads tokenizer assets only. Review custom Python code before loading it.
tokenizer_dir = download_hf_assets(
    "moonshotai/Kimi-VL-A3B-Thinking",
    asset_types="tokenizer",
    additional_patterns=["tiktoken.model", "tokenization_moonshot.py"],
)
# Inspect a separate full local checkpoint.
report = diagnose_hf_checkpoint(
    "/models/Kimi-VL-A3B-Thinking",
    model_name="Kimi-VL-A3B-Thinking",
    verbose=True,
)
# Point each path at a run containing tb/ events or a compatible CSV file.
curves = compare_losses(["/outputs/run-a", "/outputs/run-b"], metric="loss", show=False)
```

### 模板与 MoE 监控

沿用上文的 `tokenizer` 检查助手终止符。Kimi 使用原生编码器。`model_parts=[]` 只能检查监控对象能否创建，采集路由数据还需要实际专家层。

```python
from titaninfra import MoEHealthPlugin
from titaninfra.config import MoEBiasSchedule
from titaninfra.data.sft.encoders.kimi_vl import KIMI_VL_IM_END_TOKEN_ID

# Check the tokenizer against the stop ID used by both RL examples.
assert tokenizer.convert_tokens_to_ids("<|im_end|>") == KIMI_VL_IM_END_TOKEN_ID == 163586
health = MoEHealthPlugin(model_parts=[])
bias_schedule = MoEBiasSchedule(calibration_steps=100)
print(health.has_moe, bias_schedule.calibration_steps)
```

### 常用导入

```python
from titaninfra import (
    OfflineTrainer, RLTrainer, TrainResult,
    to_hf, from_hf,
    download_hf_assets, compare_losses, diagnose_hf_checkpoint,
    get_template, list_templates, register_template,
    MoEHealthPlugin,
)
from titaninfra.config import (
    GRPOConfig, ModelConfig, MoEBiasSchedule, PackStrategy,
    PPOConfig, RLConfig, StreamConfig, TrainConfig,
)
from titaninfra.rl import RLResult
```

旧脚本中的 `Trainer(...)` 通过临时兼容函数立即执行。新脚本请用 `OfflineTrainer(...).run()`。原有的 `from titaninfra.rl import RLTrainer` 仍然有效。

`ModelConfig`、`TrainConfig` 和 `StreamConfig` 刻意要求显式写出算法相关字段，避免 recipe 静默依赖隐藏的优化器、精度、attention 或 warmup 默认值。详见 [API 参考](docs/zh-CN/api.md)。

## 当前范围与未来方向

- **训练**使用 Grain 读取文本、对话和混合数据流，支持断点恢复和监控。启动前请核对[模型家族](#模型家族)和并行布局。
- **强化学习**支持 GRPO、无价值头的 PPO 和同步 actor-critic PPO。同步多轮专家回放可与价值头组合使用。支持的模型、优化器和调度方式见 [RL 指南](docs/zh-CN/rl.md)。
- **当前限制**　请先核对所用 Grain 配方是否支持 TP 和 PP。RL 权重发布要求 `pp=1`。RL 的预填充与解码需要一起部署。采用流水线调度时，采样策略最多落后一次更新。

## 文档

- [五维并行与显存](docs/zh-CN/kimi-vl-5d.md) · [公开 API 导览](docs/zh-CN/public-api.md) · [训练系统配置](docs/zh-CN/training-settings.md) · [RL 参数与限制](docs/zh-CN/rl-settings.md)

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
