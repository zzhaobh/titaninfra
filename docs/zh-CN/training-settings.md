# 训练系统设置与恢复

[English](../en/training-settings.md) · [配置参考](config.md) · [训练](training.md) · [强化学习](rl.md)

## 区分更新、采样和写盘开销

预训练、CPT、SFT 和 RL 都在 `TrainConfig.logging` 配置监控。`metrics` 决定标量上报频率，`diagnostics` 控制周期探针和资源采样，`profiling` 选择性能分析方式，`rl` 管理 RL 记录，`checkpoint` 单独控制保存。

在 [Kimi-VL SFT](../assets/kimi_vl/train_sft.py) 中，构造 `TrainConfig` 前只替换 `logging` 赋值。

```python
from titaninfra.config import (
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

**按需关闭监控。** 从下面三个独立示例中选择一个传给 `TrainConfig` 的 `logging`。第一种保留保存，第二种保留标量但关闭保存，第三种只采集 MoE 负载，跳过训练标量和循环间路由比较。

```python
from titaninfra.config import (
    CheckpointSchedule, LoggingConfig, MetricsConfig, MoEHealthConfig,
    PeriodicDiagnosticsConfig,
)

quiet = LoggingConfig(
    enabled=False,
    checkpoint=CheckpointSchedule(interval=500, save_last=True),
)
report = LoggingConfig(
    metrics=MetricsConfig(interval=10),
    checkpoint=CheckpointSchedule(enabled=False),
)
load_only = LoggingConfig(
    metrics=MetricsConfig(enabled=False),
    diagnostics=PeriodicDiagnosticsConfig(
        moe_health=MoEHealthConfig(enabled=True, loop_drift=False),
    ),
)
```

`LoggingConfig.enabled` 默认开启。设为 `False` 后，即使显式开启了探针，也会跳过可选采样、性能分析、标量导出、原始采样文件和跟踪 SDK 初始化。运行身份、错误、RL 步骤和样本记录、Grain 游标、训练损失、梯度裁剪、稳定性及权重校验仍会保留。评估、权重发布和保存各自独立。

只关闭一个输出端时，用 `TensorBoardConfig(enabled=False)`、`WandbConfig(enabled=False)` 或 `TrackioConfig(enabled=False)` 分别配置 `tensorboard`、`wandb`、`trackio`。TensorBoard 默认开启。W&B 和 Trackio 需单独启用。设 `metrics.enabled=False` 可跳过训练标量上报，已启用的独立探针仍可运行。有 MTP 训练头时，标量上报默认包含 `mtp/loss`。隐藏指标不会改变训练目标。

Grain 验证的 `validation_metrics/throughput(tps)` 沿用 TorchTitan 的单卡口径。
先统计上下文分片前本地执行的位置数，包含 padding，再除以耗时和非数据并行组的大小。
验证日志另列全局有效输入和监督 token 数。计算验证 loss 时使用全局监督 token 数作为分母。

## 修改配方

在最外层配置上调用 `model_copy(update=...)`，一次修改相互依赖的设置。
它会重新校验变更及其组合，原配方保持不变。直接给可写字段赋值时，
所属配置也会先校验再写入。校验失败后，原值和 `model_fields_set` 均保持不变。

在仓库根目录运行下例，使用 [SFT 配方](../assets/kimi_vl/train_sft.py)。

```python
from pydantic import ValidationError
from docs.assets.kimi_vl.train_sft import train

trial = train.model_copy(update={"optimizer": {"lr": 5e-6}})
assert train.optimizer.lr == 1e-5
assert trial.optimizer.lr == 5e-6
assert trial.optimizer.layer_lr_overrides == train.optimizer.layer_lr_overrides
previous = trial.global_batch_size
try:
    trial.global_batch_size = 0
except ValidationError as exc:
    print(exc.errors()[0]["loc"])  # ('global_batch_size',)
assert trial.global_batch_size == previous
```

这次修改保留原有参数组和余弦调度。切换优化器、衰减曲线或预热方式时，
建议用完整的新对象替换对应分支。例如，将 `scheduler` 换成
`LinearSchedulerConfig(warmup_ratio=0.1, min_lr_ratio=0.1)` 可避免保留原来的
`warmup_steps`。各分支的必填项见[优化器与 LR 调度](config.md#优化器与-lr-调度)。

修改冻结字段和嵌套配置时，通过外层配置提交变更。例如，修改 `logging.save_weights`
或 `logging.diagnostics.resources` 需要调用 `TrainConfig.model_copy`。列表和字典请整体替换，
原地修改其中一个元素可能绕过校验。

更新日志调度时，嵌套字典只修改传入的字段。例如，
`train.model_copy(update={"logging": {"checkpoint": {"interval": 20}}})`
保留原来的保存开关。换成完整的 `CheckpointSchedule(interval=20)`
会把其余检查点设置恢复为默认值，包括 `enabled=True`。用 `None` 清空已有
调度时，旧调度映射到外层的设置也会清除。如果替换调度后仍要关闭保存，
请显式传入 `enabled=False`。

### 核对计划与实际运行值

1. **先看输入。** 在仓库根目录导入[四卡 Kimi-VL SFT 配方](../assets/kimi_vl/train_sft.py)。
   `train.optimizer.lr` 是 AdamW 分组前的峰值。本例省略 `train.data_loading`，使用 Grain。
   下例只查看原始配方，不使用上一段的 `trial`。
2. **离线解析。** `preflight` 根据候选节点数解析网格和输入预算，`plan.explain` 复用同一个候选。
   传入原配方，改了学习率、规则顺序或加载方式就重新生成计划。

```python
from docs.assets.kimi_vl.train_sft import model, train
from titaninfra.config import ClusterConfig, preflight

plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=4))
trace = plan.explain(model=model, train=train)
print(trace.data_loading, trace.grain_pools)
print(trace.global_batch_size, trace.batch_unit, trace.dp, trace.ep)
for group in trace.learning_rates:
    print(group.optimizer_type, group.rule, group.initial_lr, group.step_lr.status)
```

Grain 启动时分配加载进程，预检阶段还没有进程池实测数据。本例 DP 和 EP 都是 4。每步目标为 `4 × 8,192 = 32,768` 个输入 token。
Grain 按完整行对齐累计进度，实际行数可以变化。
基础学习率为 `1e-5`，前四层和词嵌入的峰值分别为 `5e-6` 和 `1e-6`。
每个字段保留 `requested`、`resolved`、`source` 和 `observed`。省略的加载选项可显示
`requested=None`。没有观测证据的字段显示 `pending`。

3. **追踪执行。** [`OfflineTrainer.run()`](../../titaninfra/engine/train_step.py) 在绑定数据包前核对启动计划，
   再检查实际数据流和精度。[训练引擎](../../titaninfra/engine/pretrain.py) 构建加载器，
   [优化器适配器](../../titaninfra/engine/_pretrain_helpers.py) 按规则生成参数组并绑定调度。
   查看实际 worker 的网格、加载器和更新前的优化器组，区别于配方中的请求值。
4. **用已有记录核验。** 以下函数读取 [Grain](../../titaninfra/engine/grain.py) 的
   `run.json` 中的 `grain` 段。传入同一次流式训练的计划、原配方、节点数和写出记录的 rank。
   缺少实际运行记录时，观测值保留为 `pending`。

```python
from titaninfra.planning.resolution import RuntimeReceipt


def check_grain(plan, model, train, run, *, nodes, rank):
    grain = run["grain"]
    physical = grain["physical"]
    observed = RuntimeReceipt(
        rank=rank,
        token_target=grain["target"],
        dp=physical["dp"],
        grain_pools=physical.get("worker_pools"),
    )
    return plan.explain(model=model, train=train, nodes=nodes, observed=observed)
```

`RuntimeReceipt` 是观测记录。只填实际读取的值。历史预加载实验用 `rows_per_step`，
流式训练用全局输入 token 目标 `token_target`，RL 用过滤前的 `rollout_slots`。
`global_batch_size=-1` 时，先查 `source`，弹性计划或恢复可能沿用已有预算。
观测相符的字段变为 `verified`，值、单位或训练网格不符会抛出 `ValueError`。
`plan.explain` 不开启监控，也不读文件或修改已保存的计划。

**核对有限配额的 `no_pack` 消息批量。** 对[按顺序交付的对话](data.md#为自己的数据选择预算)，
检查 `global_batch_size / (DP × local_batch_size)` 是否为正整数。这个值就是每个 rank 每步累积的微批数。
用所有遍次的入选记录条次除以 `global_batch_size`，核对推导出的更新步数。允许跨遍组批，合计条次须整除。

**核对学习率。** 若有完整参数组记录，在同一个 `RuntimeReceipt` 中填写从 1 开始的
`update_step` 及 `optimizer_groups` 元组。每个 `OptimizerGroupReceipt`（同模块）
需包含 `optimizer_type`、`optimizer_index` 和 `group_index`。分层学习率组的 `rule`
填写实际匹配的正则表达式，基础组用 `None`。`initial_lr` 对照分组峰值，`lr` 是更新前读数，
`actual_step_lr` 是实际更新值。仅在有同组同一步的独立调度读数时填写 `scheduler_lr`。
由 `lr / initial_lr` 反算的比例不能验证调度，缺少独立读数时 `step_lr` 保持 `pending`。
从已知检查点恢复时对照下一次更新。Muon 的矩阵形状缩放在组学习率之外计算。

基础组和分层学习率组默认使用 `role="standard"`。独立的 PPO 价值头使用
`role="value_head"` 和 `rule=None`，其 AdamW 初始学习率要乘以
`rl.algorithm.critic.lr_multiplier`。历史 `full_preload` 检查点中学习率为零的冻结组使用
`role="freeze"`，`rule` 填写 `train.freeze_params` 中的原始正则表达式。
流式训练和 RL 在创建优化器前排除冻结参数。

普通流式视觉 SFT 配置了 `train.vision_training` 时，向 `plan.explain` 提供的每个
活跃 AdamW 视觉组都要按实际参数归属填写 `role="vision_backbone"` 或
`role="vision_connector"`，并设置 `rule=None`。未指定 `lr_multiplier` 的活跃组使用倍率 1。
冻结参数不生成组，无需填写回执。不要根据自动生成的正则表达式、学习率数值或组序号推断归属。

当 `train.optimizer.layer_lr_overrides` 的多条正则命中同一个参数时，
第一条命中的规则决定倍率。各 rank 和重启后的配方都要保留声明顺序。
升级含多条规则的旧任务时，按原顺序配置规则，从核验过的检查点重新启动，
由启动器生成新的运行标识。旧版 `TITANINFRA_RUN_IDENTITY` 缺少顺序校验，
会被拒绝。保留原清单和检查点，无需改写。

### 读取旧清单

先核验原始文件的摘要和运行标识，再把副本交给读取接口。多条学习率规则要保留原顺序。
新运行会在 `run.json` 中另存 `resolved_layer_lr_sha256`。旧版按键排序的摘要无法单独
证明多条规则重叠时哪条先命中。只有历史读取接口会迁移旧的扁平配置。
新配方的构造、`model_validate` 和 `model_copy` 均使用嵌套字段。
即使值一致，混用两种写法也会报错。

| 旧清单中的字段 | 当前访问路径 |
|---|---|
| `data_backend="grain"` | 普通训练对应 `train.data_loading="streaming"`。RL 拒绝该归档设置。 |
| `data_backend="in_memory"` 或 `"torchtitan"` | 读取历史离线训练归档时保留 `train.data_loading="full_preload"`。新 Grain 配方省略该字段，历史 RL 配方使用完整配方读取器。 |
| `optimizer_name`、`optimizer_implementation`、`optimizer_state_dtype` | `train.optimizer.name`、`train.optimizer.implementation`、`train.optimizer.state_dtype` |
| `lr`、`beta1`、`beta2`、`eps`、`weight_decay`、`layer_lr_overrides` 及适用的 Muon 字段 | `train.optimizer` 下同名字段 |
| `lr_decay_type` | `train.scheduler.name` |
| `warmup_steps`、`warmup_ratio`、`min_lr_ratio`、`decay_ratio` | `train.scheduler` 下同名字段 |

梯度裁剪保留在 `train.max_grad_norm`，RL 配方省略 `train.data_loading`。不要把转换后的对象写回历史清单。
[离线计划](training.md#用保存的计划启动)使用新版配方指纹，旧版计划需重新生成。
完整检查点仍须满足[恢复条件](#完整-dcp-恢复条件)。

读取历史监控设置时，使用下表的 `from_manifest` 接口。它会把可识别的旧设置迁移到 `logging.diagnostics`、`logging.profiling` 或 `logging.rl`，发现互相冲突的值会拒绝读取。新配方直接构造 `LoggingConfig`，请保留原始归档以便恢复。

新配方请移除下表已停用的 FSDP、TP 和激活配置。构造函数和 `model_validate` 也会拒绝它们的历史默认值。
只有显式调用下列接口、分别传入清单中对应的配置段，才能移除表中未启用的旧设置。

| 读取接口 | 可移除的历史值 |
|---|---|
| `ModelConfig.from_manifest(model_fields)` | `fsdp_explicit_prefetch=False`、`enable_async_tensor_parallel=False`、`ac_memory_budget=0.5` |
| `TrainConfig.from_manifest(train_fields)` | `fsdp_gas_no_sync=False` 和旧版 AdamW 导出的整组未生效 Muon 默认值，含原有两步动作 SFT 配方 |
| `RLConfig.from_manifest(rl_fields)` | 归档中 `model` 和 `train` 两段内的上述设置，以及原有 Mini 视觉 AdamW 配方未生效的 Muon 学习率 |

从可信的 RL 运行目录读取 `resolved_config.json`，用同目录的 `run.json` 核对配方摘要。
`manifest.json` 不包含配方正文。[学习率规则顺序校验](../../titaninfra/monitoring/output.py)在迁移前执行。
如果旧清单缺少顺序摘要并触发警告，请在恢复前对照原配方核对规则顺序。

```python
import hashlib
import json
import warnings
from pathlib import Path

from titaninfra.config import RLConfig
from titaninfra.monitoring.output import resolved_layer_lr_digest


def read_archived_recipe(attempt: Path) -> RLConfig:
    fields = json.loads((attempt / "resolved_config.json").read_text(encoding="utf-8"))
    run = json.loads((attempt / "run.json").read_text(encoding="utf-8"))
    saved = fields.pop("sha256")
    payload = json.dumps(fields, sort_keys=True, allow_nan=False).encode("utf-8")
    if hashlib.sha256(payload).hexdigest() != saved or run["resolved_config_sha256"] != saved:
        raise ValueError("Archived RL configuration digest mismatch")
    order = resolved_layer_lr_digest(fields, saved)
    if "resolved_layer_lr_sha256" in run:
        if order is None or order != run["resolved_layer_lr_sha256"]:
            raise ValueError("Archived layer_lr_overrides order mismatch")
    elif order is not None:
        warnings.warn("Check the original recipe. This archive cannot verify LR rule order.", RuntimeWarning)
    return RLConfig.from_manifest(fields, model_execution=run.get("model_execution"))
```

将实际运行目录传给 `read_archived_recipe`。默认日志设置下，首次运行的目录为
`<dump_folder>/logs/rl/<run_id>/attempt-0001`。指定 `log_root` 或启用项目归档后，
请选择同时包含上述两个文件的目录。
核对摘要后，只有 `RLConfig.from_manifest` 可将旧 RL 配方中省略的加载设置或历史内联默认值
还原为直接接收 rollout 批次。新 RL 配方须省略 `train.data_loading`。
保留原始文件、配置标识和已提交的任务游标用于恢复。

普通训练也先核对摘要，再调用 `TrainConfig.from_manifest(fields["train"])`。
历史 Grain 输入沿用 `"streaming"`，历史内联加载沿用 `"full_preload"`。
新旧字段混用或与原输入冲突时会报错。该接口只还原配置。保留原始数据顺序、加载游标和检查点标识。
跨加载方式迁移时请先[核对恢复条件](data.md#选择训练数据加载方式)。
模型配置使用 `ModelConfig.from_manifest(fields["model"], model_execution=run.get("model_execution"))`。
以下三种配置在旧版中可能被忽略，因此需要原训练器的运行记录。

- Qwen2.5 指定 `attn_backend="varlen"` 时，须确认每层都使用了 Varlen。
- Gemma4 的 `moe_top_k` 不同于该型号的默认值时，须确认每层的路由器和分发器均使用指定值。
  `debugmodel` 默认选 4 个专家，`26B-A4B` 默认选 8 个，带 `_titaninfra` 后缀时相同。
- DeepSeek V3/V4 的 `moe_aux_loss_coeff` 为正数时，须确认训练器已接入权重相符的逐文档辅助损失。
  仅凭旧配方中的正数无法判断它是否参与了梯度计算。

内置训练器会把上述配置中核实的设置和原始模型配置段的摘要写入 `run.json`。
RL 还要求每个训练 rank 的记录一致。记录缺失或不匹配时，读取接口会拒绝恢复。
若无法核实，请用原代码和未改动的归档回放。其他配方，包括显式使用默认专家数的
Gemma4，均不需要新增记录。

布尔值为真、预算为其他数值或使用 `ac_mode="memory_budget"` 都会校验失败。
TorchTitan 自动选择 FSDP 预取方式。启用 EP 或在计算流上恢复完整参数时，
引擎可能显式安排预取顺序。当前没有异步 TP 开关。引擎自动执行副本同步。
如需在[梯度累积](config.md#并行与显存)时延后分片归约，单独配置 `model.fsdp_defer_gradient_reduction`。
训练配置读取接口还会移除三个更早的顶层数据键 `encoder_mode`、`chat_template`
和 `train_on_inputs`。其余未知键仍会校验失败。

## 定位实验

`TrainConfig.logging` 默认为 `LoggingConfig()`。设置 `project`、`experiment_name`、`wandb` 或 `trackio` 中的任一项就选择项目目录布局，即使传入的后端对象设了 `enabled=False`。四项都省略时，旧布局没有项目层。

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

### 查看超参数和实验结果

实验跟踪器沿用既有指标名。`lr` 取自 `train.optimizer.lr`，
`lr_decay_type` 取自 `train.scheduler.name`。编辑配方时请使用完整路径。

W&B 和 Trackio 收到同一组选定的超参数。可在实验配置中核对 `lr`、适用时的
`muon_lr`、学习率计划和批量大小。自动计算批量时，`global_batch_size=-1`
保留原始设置，计算完成后可查看 `resolved_global_batch_size`。
`layer_lr_overrides` 按声明顺序从 0 开始编号，记录每条规则的倍率。
原始正则和完整配方保存在本地 `resolved_config.json`，请妥善保管。

在归档的 `run.json`、W&B 或 Trackio 中，对比 `performance.requested` 与
`performance.resolved`。`performance.execution_source="trainer_config"` 表示取自训练器配置。
RL 驱动进程在训练进程启动前记录 `"recipe"`，此时 `auto` 可能尚无结论。
内置训练器各 rank 的配置核对一致后，可在 `run.json` 和已启用的实验跟踪器配置中
查看 `trainer_performance.resolved`。运行时未返回启动回执时省略该项。
Trackio 收到第一条指标时才创建记录。恢复时若任务已经完成、没有产生新指标，请查看 `run.json`。
选择图模式的原因见训练器日志 `Accelerator graph mode=`。采纳改动前单独实测吞吐与显存峰值。

`steps` 表示主训练步数。若数据配额改变了显式指定的步数，`requested_steps`
保留请求值。启用 MoE 校准时，`resolved_steps` 还会计入 `calibration_steps`。
预热超过可用步数时看 `resolved_warmup_steps`。指定衰减比例后可查看
`resolved_decay_steps`。恒定学习率计划的最低倍率为 1。

`train/lr/<optimizer>` 记录上报的更新实际使用的学习率。若有多个活跃参数组，
每条曲线末尾会带参数组编号，例如 `train/lr/AdamW/0`。编号按优化器里的参数组
排列，可能与规则编号不同。RL 跳过更新时，学习率曲线不会增加数据点。

W&B 摘要在 `final/` 下记录各项指标最后一次观测值，`elapsed_seconds`
记录本次尝试中日志器的运行时长。若有评估数据，`best/` 会记录最低验证损失
或最高评估平均奖励，以及对应的训练步或策略版本。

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

### 完整 DCP 恢复条件

恢复完整训练状态时，训练器会读取所选检查点自身的 `.metadata`。即使在
`exclude_from_loading` 中排除 `train_state`，或关闭新检查点写入，这项校验仍然生效。
它独立于[读取旧清单](#读取旧清单)，也无需启用实验跟踪服务。下列模型续训时须保持原有训练行为。

| 模型 | 无标记时允许的设置 | 有标记时必须匹配的设置 |
|---|---|---|
| Qwen2.5 | `attn_backend="flex"` | `attn_backend="varlen"` |
| Gemma4 | `moe_top_k` 用默认值，`debugmodel` 选 4 个专家，`26B-A4B` 选 8 个 | 保持原先指定的非默认专家数 |
| DeepSeek V3/V4 | 关闭[逐文档辅助损失](config.md#moe-模型选项) | `moe_aux_loss_coeff` 保持原先的正权重 |

无论启用、关闭还是修改表中需要标记的设置，只要与所选检查点不一致，训练器就会拒绝恢复。
带标记的检查点还要求模型家族和规格相同。单独改变 DP 布局不会改变标记，
其他布局与优化器校验仍然有效。对于无标记的检查点，表中列出的是允许加载的设置。
如果无法核实原训练行为，请用原代码回放。编辑 `run.json` 无法改变检查点标记。

如需改变上述设置，请用兼容权重[开始新阶段](#选择恢复点)。目标目录已有的完整训练步
优先于 `initial_load_model_only=True`，因此请使用空目标目录。

## 安排测量频率

`logging.metrics` 和 `logging.diagnostics` 默认均为 `None`。普通训练按 `log_interval` 上报标量，默认每 10 次更新一次。RL 未配置 `metrics` 时每次提交更新都上报。若需要自定义频率，显式设置 `MetricsConfig(interval=...)`。

- `MetricsConfig.interval=10` 控制标量更新间隔，对应 `log_interval`。`flush_interval_seconds=5.0` 控制支持该设置的写入器刷新频率。缩短刷新间隔会增加 I/O，不会增加样本。
- `PeriodicDiagnosticsConfig.interval=100` 为 `moe_health`、`sv_entropy` 和 `weight_norm` 提供默认周期。三者共享 `ProbeConfig` 的 `enabled=False`、`interval=None` 和 `offset=0`。启用后按 `step % effective_interval == offset` 采样，周期为正且 `0 ≤ offset < effective_interval`。周期 100、偏移 5 时采样第 5、105、205 步。可用偏移避开保存开销。
- `MoEHealthConfig.mode="sample"` 统计采样步，`"window"` 累积已提交的更新，计划末步提交时也上报未满的窗口。`ep_reduce_interval=0` 关闭全局归约请求，正值在自身的整数倍步数触发，不受偏移控制。窗口模式下，末步未满的全局窗口也归约一次。Inkling 要求 TP=CP=PP=1，即使请求 EP 归约也只给出 rank 本地数据。
  - Inkling Mini 启用 MoE 健康监控后，`moe_local/loop_set_drift_0_1` 和 `moe_local/loop_set_drift_1_2` 分别记录第一轮到第二轮、第二轮到第三轮的专家替换比例。在同一次前向中，按同一物理层、同一 token 比较 Top‑8 集合。仅换序记 0，替换两个专家记 0.25。循环间发生变化很正常，不能据此判定后端数值不一致。
  - 每次前向按固定步长最多抽取 64 个位置，再排除 padding。`moe_local/loop_sampled_tokens` 是报告期内的有效采样 token 数。按有效 token 和循环层数加权，采样全为空时省略这三项。原有负载统计仍覆盖全部有效 token。
- `SVEntropyConfig.max_layers=4` 限制采样矩阵数量。`asynchronous=False` 默认同步计算。开启异步后由 CPU worker 执行 SVD，收集与复制快照仍需时间。建议先保留 `max_pending=1` 和 `max_snapshot_bytes=268435456`（256 MiB）。仅支持 `on_busy="skip"`。忙碌、超预算或保存时可能缺样。延迟返回的结果应按来源步解读。
- `weight_norm` 直接使用 `ProbeConfig`。全模型范数需访问多个 rank 的权重。由于流水线各阶段持有不同模型部分，定期范数、奇异值和 MoE 探针要求 PP=1。

`MoEHealthConfig.loop_drift` 默认开启。Mini 仅需专家负载时，使用 `MoEHealthConfig(enabled=True, loop_drift=False)`，跳过相邻轮次的缓冲和比较，保留全部有效 token 的负载统计。

## 比较各数据流的损失

预训练、CPT 或 SFT 可将 `train.logging.metrics` 设为
`MetricsConfig(stream_loss=True, interval=10)`。为每个数据流指定
`stream_id`，如 `books` 或 `code`，省略时取 `local` 的最后一级路径名。
训练集和验证集分别解析，各自内部的名称必须唯一。

Grain 要求标准主交叉熵和 `pp=tp=1`。符合固定形状要求的稠密文本训练
还可显式选择 `all_groups` 或 `per_group` 图回放。每组从图中返回各流计数和损失和，
只有成功提交的更新计入窗口。验证和带权样本使用即时执行。此选项不适用于
RL 或 TorchTitan NPU 路径。省略开关（`None`）时跳过单流，仅在已验证的多流路径
自动开启。目前请显式启用。设为 `stream_loss=False`、关闭标量或关闭日志均会
跳过采集。分块诊断另行控制。

已启用的 W&B、TensorBoard 和 Trackio 使用优化器更新步作为横轴。每个训练窗口
仅汇总成功更新，涵盖各微批及不同的数据和上下文分片。末尾不足一个窗口时
上报一次。仅计入移位后监督权重为正的有效主目标。普通文本权重为 1，
排除辅助损失和草稿预测。

| 数据流 `s` 的指标 | 含义 |
|---|---|
| `loss_stream/{s}` | 该流有效目标的未加权平均交叉熵。 |
| `tokens_stream/{s}` | 窗口内该流的有效目标数，未出现时为零。 |
| `ratio_stream/{s}` | 该流占全部有效目标的比例。 |
| `input_ratio_stream/{s}` | 该流在窗口内占全部非填充输入的比例，包括不计入损失的提示词。 |
| `data_epoch_stream/{s}` | 窗口结束时该流已提交的遍历进度。仅在可核实时上报，见[不同加载器的计数方式](data.md#混合与调度)。 |
| `loss_contribution_stream/{s}` | 该流的加权交叉熵之和除以窗口内全局主损失归一化分母之和，每次更新的分母只计一次。 |
| `eval_loss_stream/{s}` | 验证时该验证流的未加权平均交叉熵。 |

分母为零时省略相应指标。各流贡献相加可还原该窗口的加权主交叉熵。
核对时应使用相同窗口的汇总值，最后一步的数据配比可能不同。

## 控制主机诊断开销

在 `logging.diagnostics.resources` 设置 `ResourceMonitorConfig`。它按实际时间采样，队列有容量上限。GPU 分配独立使用 `RLConfig.resources`。

| 字段 | 默认值 | 含义 |
|---|---|---|
| `enabled` | `False` | 开启资源日志与采样。下列两个可选探针依赖此开关。 |
| `interval_seconds` | `5.0` | 正采样周期。若与加载器争用 CPU，可增大间隔。 |
| `queue_capacity` | `32` | 每个采样器容纳 1–1,024 条，超限后丢弃并计数。 |
| `training_memory` | `False` | 在训练阶段和前向边界进行无同步观测，可能错过瞬时峰值。 |
| `vllm_scrape` | `False` | 轮询管理范围内的副本获取指标和健康状态。普通 SFT 保持关闭。 |
| `scrape_timeout_seconds` | `0.5` | 单次请求超时时间，大于零且最多五秒。 |
| `scrape_max_bytes` | `262144` | 单次响应上限，范围 1,024–1,048,576 字节。 |

Grain 在 `logging.diagnostics.block_metrics` 使用 `BlockMetricsConfig`，默认 `enabled=False`、`loss=True`、`token_counts=True`，启用时至少选择一项测量。`accuracy` 和 `entropy` 只接受 `False`。RL 使用布尔值 `logging.rl.block_metrics`，默认关闭。性能分析窗口与轨迹路径见 [ProfilingConfig](config.md#profilingconfig)。

### 排查 RL 检查点保存耗时

保持 `train.logging.enabled=True`，将 `train.logging.diagnostics.resources`
设为 `ResourceMonitorConfig(enabled=True)`。沿用原有的
`train.logging.checkpoint` 保存计划即可。这个开关也会启动资源采样，
无需开启 vLLM 指标抓取或 GPU 性能分析。

在[本次运行的目录](#定位实验)内，打开 `resources/<host>/trainer-*.jsonl`，
查找 `checkpoint_timing` 事件。按 `policy_version` 和 `step_serial`
一起分组。没有有效更新的轮次也可能推进数据游标，策略版本则保持不变。

| 字段 | 读法 |
|---|---|
| `phases.dcp_save.seconds` | 比较最慢训练进程与其余进程的保存时间。各进程并行执行，耗时不可相加。 |
| `phases.integrity_scan.seconds` | 需要完整校验时，在 rank 0 的 `integrity_readback.shards` 中查看各分片大小、开始时间偏移和耗时。`integrity_workers` 记录正在校验的分片并发数，`integrity_prefetch_depth` 记录本次扫描配置的预取深度。 |
| `phases.sidecar_commit.seconds` | rank 0 提交恢复记录的耗时。出现 `integrity_reuse` 表示空轮复用了已验证的分片。 |

执行 RL 检查点完整校验时，`resources.checkpoint_hash_workers` 控制同时读取的分片数。
将 `resources.checkpoint_prefetch_depth` 设置为 1–4，可在每个活动的 `.distcp` 分片内
预读 8 MiB 块。这适用于保存时的完整性扫描、恢复点校验和恢复副本的校验复制。
默认值 0 表示分片内顺序读取。若有 4 个活动读取线程且深度为 3，预取数据的预算最多为
96 MiB，进程和文件系统的其他内存另计。SHA-256 校验范围和提交屏障保持不变。
调高任一选项前，先在实际使用的存储上对比扫描耗时和保存总耗时。

保存总开销以驱动进程记录的实际用时为准。某个阶段缺少记录时，
不要按零耗时统计。关闭监控后不再记录这些计时，计划内的保存和必要校验仍会执行。

## RL 记录与比对

[RL 诊断](rl.md#诊断边界)使用 `logging.rl` 下的 `RLDiagnosticsConfig`。下列开关默认均为 `False`。建议限步开启，并估算主机复制、驻留数据和输出大小。

- `record_rollouts` 写原始 JSONL，`rollout_parquet` 写列式样本。`rollout_parquet_prompt_mode="full"` 保留完整提示词，`"delta"` 使用增量。`rollout_parquet_queue_size=8` 限制待写队列。请按训练数据保护这些文件。
- `spec_decode_metrics` 为返回统计的每条 DSpark 生成请求记录摘要。保持日志开启，将 `generator.inkling2_dspark` 设为 `"factory"` 或 `"online"`，并至少开启一种轨迹导出。JSONL 中的 `spec_decode_metrics` 为 JSON 对象，Parquet 中为 JSON 字符串。字段、列或值缺失表示摘要不可用。显式记录的 `num_spec_steps=0` 表示零次投机步骤。`num_verified_draft_tokens` 可单独为未知。计算草稿接受率时先汇总计数，再用接受的草稿 token 数除以提出的草稿 token 数，分母为零时保留为未定义。接受直方图按每步接受的草稿 token 数计数，不含额外生成的 token。
- `metric_queue=None` 不显式配置可选的 RL 标量队列。`MetricQueueConfig` 对每个写入端（含正在写的任务）限制 `max_items=64` 批和 `max_bytes=1048576` 编码字节。`timeout_seconds=10.0` 限制入队或关闭等待。本地日志仍同步记录。
- `weight_ulp_sample_size=1024` 控制每个服务权重张量的采样预算。关闭可选监控后仍保留这项校验预算。
- 开启 `logprob_ulp` 后，从 logits 重算动作 token 的对数概率。[日常比对](rl.md#训练与采样精度)时，对同策略、同输入的有效动作跨 rank 汇总，以 MAE ≤ 0.1 为参考，同时报告绝对差超过 0.1 的频率和超出幅度。
- `parity` 使用 `RolloutParityConfig`，默认 `mode="off"`。`"native"` 对各 rank 的打包步检查 `max_ulp=1073741824.0`、`max_mean_abs_diff=0.05`，且超过 `abs_tolerance=0.1` 的比例不能高于 `max_exceed_fraction=0.1`。`"bitwise"` 忽略这些数值容差。
- `record_gae_evidence` 按 rank 保存每个已提交的 GAE 更新证据。`packed_extent_shadow` 在 TP=CP=PP=1 且不用 TIS 的 GRPO 上由主机观测填充，可能保留一个批次，训练宽度不变。
- 对确定性 Mini GRPO 加 MTP，`inkling2_forward_probe` 采集首个微批摘要。再加 `inkling2_router_probe` 获取首层完整路由输入，之后可加 `inkling2_mix_probe` 排查块混合。后两项依次依赖前一项。`inkling2_mtp_loss_probe` 需要 Mini MTP。抽样摘要不能证明张量整体相等。
- 两项 Muon 探针都要求确定性 Mini GRPO、MTP、专家回放，以及使用 BF16 NS 且关闭 gather 的 MuonAdamW。`inkling2_muon_expert_probe` 还依赖前向探针，采集本地专家更新摘要。`inkling2_muon_runtime_probe` 记录编译器选项，要求单 DP 副本、DP 分片与 EP 均为八、TP=CP=PP=1、`muon_ns_inductor_deterministic=False`。
