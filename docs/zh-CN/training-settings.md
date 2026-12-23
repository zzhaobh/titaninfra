# 训练系统设置与恢复

[English](../en/training-settings.md) · [配置参考](config.md) · [训练](training.md) · [强化学习](rl.md)

## 区分更新、采样和写盘开销

从 [Kimi-VL SFT](../assets/kimi_vl/train_sft.py) 开始，在构造 `TrainConfig` 前只替换 `logging` 赋值。`train.logging` 决定每次优化器更新要触发的工作。`train.diagnostics` 管理普通训练的性能分析与 Grain 分块指标。RL 专属记录放在 `RLConfig.diagnostics`。

```python
from titaninfra.monitoring.config import (
    CheckpointSchedule, LoggingConfig, MetricsConfig, MoEHealthConfig,
    PeriodicDiagnosticsConfig, ResourceMonitorConfig,
)

logging = LoggingConfig(
    project="kimi-vl",
    experiment_name="sft",
    metrics=MetricsConfig(interval=10),  # Count completed optimizer updates.
    diagnostics=PeriodicDiagnosticsConfig(
        interval=50,  # Inherited by enabled probes without an interval.
        moe_health=MoEHealthConfig(enabled=True, ep_reduce_interval=200),
        resources=ResourceMonitorConfig(enabled=True, interval_seconds=5.0),
    ),
    checkpoint=CheckpointSchedule(interval=500, keep_latest_k=3, save_last=True),
)
```

脚本训练 1,000 次更新。第 10 次记录标量，第 50 次增加本地路由采样，第 200 次还请求组内归约。第 500 次首次定期保存。第 1,000 次同时命中定期和末步请求，只保存一次。资源采样按实际时间计。比较调整前后的耗时时，选用检查点频率一致的同类更新窗口。

## 定位实验

`TrainConfig.logging` 默认创建空的 `LoggingConfig`。设置 `project`、`experiment_name`、`wandb` 或 `trackio` 中的任一项就选择项目目录布局，即使传入的后端对象设了 `enabled=False`。四项都省略时，旧布局没有项目层。

```text
<log_root>/<project>/<task>/<run_id>/attempt-0001/
<log_root>/trackio/
```

| 字段 | 默认值 | 作用 |
|---|---|---|
| `log_root` | `None` | 默认 `dump_folder/logs`，各 rank 需使用一致的路径。 |
| `project` | `None` | 项目布局默认 `titaninfra`。`trackio` 为收件目录保留名。 |
| `task` | `None` | 推断为 `pretrain`、`sft`、`cpt` 或 `rl`。 |
| `experiment_name` | `None` | 新项目运行以该字段或任务名为前缀，追加 UTC 时间戳。项目名和前缀均需字母或数字开头，只含字母、数字和 `._-`，每项最多 160 字节。 |
| `run_id` | `None` | 显式目录标识，必须是安全的单个路径分量。固定 ID 可归拢多次尝试。训练状态另行选择。 |
| `attempt` | `None` | 从 1 开始自动分配。固定运行中显式指定已占用的编号会失败。所有 rank 应共享分配结果。 |
| `wandb`、`trackio` | `None` | 两个可独立选择的后端。基础教程均省略。 |

`WandbConfig(enabled=True, mode="offline")` 与 `TrackioConfig(enabled=True, mode="local")` 展示了对象默认值和各自唯一支持的类型化模式。不要再同时使用旧的 `enable_wandb` 与 `wandb_mode` 设置。Trackio 需安装 `trackio` 扩展。`run.json` 中的本地面板命令指向 Trackio 原生 JSONL 收件目录。面板不直接读取训练日志或 W&B 离线文件。排查磁盘或日志开销时可关闭这两个后端。

## 选择恢复点

1. **中断续训。** 保持输出目录和 `ckpt_subdir` 不变。Grain 优先选择目标目录最新完整 DCP，再考虑初始化。`resume_from` 即使指向特定步，也会在来源目录中选择最新完整步。已有目标历史必须与来源一致或是其后继。已封存的非零步 Grain 续训可从事件中恢复归档 ID。
2. **开始新阶段。** 选择空输出目录，省略 `resume_from`，指定 `initial_load_path` 并设置 `initial_load_model_only=True`。HF 使用 `initial_load_in_hf=True`，DCP 保持假。核对架构兼容性，使用新优化器、调度和数据游标。保留源检查点。
3. **测量时关闭保存。** 设置 `logging.save_weights=False`，省略显式末步导出。此时不会生成新恢复点。Grain 常规保存要求同步完整状态，使用 `async_checkpoint="disabled"`，不得排除加载项或在末步仅导出模型或 HF。见 [Grain 恢复](training.md#grain-dcp)。

`logging.checkpoint` 默认 `None`。`CheckpointSchedule` 与下列控制项对应。每项只需配置一次，显式值冲突会校验失败。改变标量间隔不影响保存频率。

| 字段 | 默认值 | 含义 |
|---|---|---|
| `enabled` | `True` | 对应 `logging.save_weights`，同时控制末步写入。 |
| `interval` | `500` | 对应 `ckpt_interval`，取正更新步数。RL 空抽样不计步。 |
| `save_first` | `False` | 对应 `enable_first_step_checkpoint`，可提前检查存储。 |
| `save_last` | `True` | 强制末步保存。关闭后末步仍可能命中定期保存，此时不能显式请求末步导出。 |
| `keep_latest_k` | `3` | 设零保留全部，否则至少保留两份。需预留新旧检查点同时存在的空间。 |

## 安排测量频率

`logging.metrics` 和 `logging.diagnostics` 默认均为 `None`，任设一项会启用独立探针调度。两项都省略时，旧版 MoE 监控按 `log_interval` 累积窗口。每项控制只需配置一次，参见[旧版选项](config.md#diagnosticsconfig)。避免用展开后的全量默认值覆盖显式值。

- `MetricsConfig.interval=10` 控制标量更新间隔，对应 `log_interval`。`flush_interval_seconds=5.0` 控制支持该设置的写入器刷新频率。缩短刷新间隔会增加 I/O，不会增加样本。
- `PeriodicDiagnosticsConfig.interval=100` 为 `moe_health`、`sv_entropy` 和 `weight_norm` 提供默认周期。三者共享 `ProbeConfig` 的 `enabled=False`、`interval=None` 和 `offset=0`。启用后按 `step % effective_interval == offset` 采样，周期为正且 `0 ≤ offset < effective_interval`。周期 100、偏移 5 时采样第 5、105、205 步。可用偏移避开保存开销。
- `MoEHealthConfig.mode="sample"` 统计采样步，`"window"` 持续累积整个窗口。`ep_reduce_interval=0` 关闭全局归约请求，正值在自身的整数倍步数触发，不受偏移控制。Inkling 要求 TP=CP=PP=1，即使请求 EP 归约也只给出 rank 本地数据。
- `SVEntropyConfig.max_layers=4` 限制采样矩阵数量。`asynchronous=False` 默认同步计算。开启异步后由 CPU worker 执行 SVD，收集与复制快照仍需时间。建议先保留 `max_pending=1` 和 `max_snapshot_bytes=268435456`（256 MiB）。仅支持 `on_busy="skip"`。忙碌、超预算或保存时可能缺样。延迟返回的结果应按来源步解读。
- `weight_norm` 直接使用 `ProbeConfig`。全模型范数需访问多个 rank 的权重。由于流水线各阶段持有不同模型部分，定期范数、奇异值和 MoE 探针要求 PP=1。

可用 `LoggingConfig.preset("smoke")`、`"debug"`、`"research"` 或 `"production"` 选择预设。覆盖项逐层合并。smoke 和 debug 关闭检查点。除 smoke 外均启用本地 Trackio、资源采样、MoE、异步奇异值和权重范数，使用前先检查模型兼容性。

## 控制主机诊断开销

在 `PeriodicDiagnosticsConfig` 或 `DiagnosticsConfig` 中配置一次 `resources`。`LoggingConfig.resources` 为兼容入口。`ResourceMonitorConfig` 按实际时间采样，队列有容量上限。

| 字段 | 默认值 | 含义 |
|---|---|---|
| `enabled` | `False` | 开启资源日志与采样。下列两个可选探针依赖此开关。 |
| `interval_seconds` | `5.0` | 正采样周期。若与加载器争用 CPU，可增大间隔。 |
| `queue_capacity` | `32` | 每个采样器容纳 1–1,024 条，超限后丢弃并计数。 |
| `training_memory` | `False` | 在训练阶段和前向边界进行无同步观测，可能错过瞬时峰值。 |
| `vllm_scrape` | `False` | 轮询管理范围内的副本获取指标和健康状态。普通 SFT 保持关闭。 |
| `scrape_timeout_seconds` | `0.5` | 单次请求超时时间，大于零且最多五秒。 |
| `scrape_max_bytes` | `262144` | 单次响应上限，范围 1,024–1,048,576 字节。 |

`DiagnosticsConfig.block_metrics` 默认 `False`。普通 Grain 训练的 `BlockMetricsConfig` 默认 `enabled=False`、`loss=True`、`token_counts=True`，启用时至少保留一项测量。`accuracy` 和 `entropy` 只接受 `False`。RL 使用布尔值。性能分析窗口与轨迹路径见 [DiagnosticsConfig](config.md#diagnosticsconfig)。

## RL 记录与比对

其余字段只放在 [RLConfig.diagnostics](rl.md#诊断边界)。下列开关默认均为 `False`。建议限步开启，并估算主机复制、驻留数据和输出大小。

- `record_rollouts` 写原始 JSONL，`rollout_parquet` 写列式样本。`rollout_parquet_prompt_mode="full"` 保留完整提示词，`"delta"` 使用增量。`rollout_parquet_queue_size=8` 限制待写队列。请按训练数据保护这些文件。
- `metric_queue=None` 不显式配置可选的 RL 标量队列。`MetricQueueConfig` 对每个写入端（含正在写的任务）限制 `max_items=64` 批和 `max_bytes=1048576` 编码字节。`timeout_seconds=10.0` 限制入队或关闭等待。本地日志仍同步记录。
- `weight_ulp_sample_size=1024` 控制每个服务权重张量的采样数。`logprob_ulp` 从 logits 重算逐 token 对数概率。`parity` 使用 `RolloutParityConfig`，默认 `mode="off"`。`"native"` 对各 rank 的打包步检查 `max_ulp=1073741824.0`、`max_mean_abs_diff=0.05`，且超过 `abs_tolerance=0.1` 的比例不能高于 `max_exceed_fraction=0.1`。`"bitwise"` 忽略这些数值容差。
- `record_gae_evidence` 按 rank 保存每个已提交的 GAE 更新证据。`packed_extent_shadow` 在 TP=CP=PP=1 且不用 TIS 的 GRPO 上由主机观测填充，可能保留一个批次，训练宽度不变。
- 对确定性 Mini GRPO 加 MTP，`inkling2_forward_probe` 采集首个微批摘要。再加 `inkling2_router_probe` 获取首层完整路由输入，之后可加 `inkling2_mix_probe` 排查块混合。后两项依次依赖前一项。`inkling2_mtp_loss_probe` 需要 Mini MTP。抽样摘要不能证明张量整体相等。
- 两项 Muon 探针都要求确定性 Mini GRPO、MTP、专家回放，以及使用 BF16 NS 且关闭 gather 的 MuonAdamW。`inkling2_muon_expert_probe` 还依赖前向探针，采集本地专家更新摘要。`inkling2_muon_runtime_probe` 记录编译器选项，要求单 DP 副本、DP 分片与 EP 均为八、TP=CP=PP=1、`muon_ns_inductor_deterministic=False`。
