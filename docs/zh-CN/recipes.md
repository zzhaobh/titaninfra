# 用 Python 配置 Inkling-2-Mini 和 Kimi-VL 训练

[安装训练依赖](../../README.zh-CN.md#安装)后，选择一份配方，直接修改文件中的路径和 Pydantic 参数。下列 DistMuon 配方分别启动独立实验，仍待端到端 GPU 验证。表中学习率是调参起点，尚无据此判断提速或精度收益的实测结果。

| 配方 | GPU 分配 | 训练计划 | 矩阵组 `muon_lr` | AdamW 组 `lr` |
| --- | --- | --- | --- | --- |
| [Mini 预训练或继续预训练](../../recipes/inkling2_mini/pretrain.py) | 8 张训练卡 | 20 步，预热 5 步 | `1e-5` | `1e-5` |
| [Mini 图文 SFT](../../recipes/inkling2_mini/sft.py) | 8 张训练卡 | 15 步，预热 3 步 | `5e-6` | `5e-6` |
| [Mini 文本 GRPO](../../recipes/inkling2_mini/grpo.py) | 训练和生成共用 8 张卡 | 计划 2 步，无预热 | `5e-6` | `1e-6` |
| [Kimi-VL 图文 SFT](../../recipes/kimi_vl/sft_dist_muon.py) | 4 张训练卡 | 通过准入的数据训练一轮，无预热 | `5e-6` | `1e-6` |
| [Kimi-VL Geometry3K GRPO](../../examples/rl/kimi_geometry3k_dist_muon.py) | 4 张训练卡，另用 4 张生成卡 | 计划 2 步，无预热 | `5e-6` | `1e-6` |

将 `DistMuonConfig` 传给 `train.optimizer`，分别设置两个基础学习率。即使初值相同，修改其中一项也不会同步修改另一项。`muon_include_router=False` 时，可训练的路由器由 AdamW 更新。Mini 对匹配共享循环层的两组参数都使用 0.5 倍率。例如，Mini GRPO 这些层在调度前的两个学习率分别为 `2.5e-6` 和 `5e-7`。各阶段独立设置优化器和余弦调度器，训练时需查看调度后的实际组学习率。

## 在 CPU 上查看配置

所有配置类型都从 `titaninfra.config` 导入，可在 IDE 中补全字段并跳转到定义。启动时，数据流训练用 `from titaninfra import OfflineTrainer`，GRPO 用 `from titaninfra import RLTrainer`。调用 `.run()` 才会开始训练。导入配方只构造预览配置，不读取数据、加载权重或启动训练。

```python
from recipes.inkling2_mini.sft import train as mini
from recipes.kimi_vl.sft_dist_muon import train as kimi
from examples.rl.kimi_geometry3k_dist_muon import config

for train in (mini, kimi, config.train):
    print(train.optimizer.muon_lr, train.optimizer.lr, train.freeze_params)
```

## 启动

新配方省略 `train.data_loading`。普通训练默认使用 Grain，已有的 `"streaming"` 写法仍有效。GRPO 直接接收 rollout 批次。为每个实验设置全新的持久化输出目录，避免自动恢复其他实验的检查点。按上表分配资源后，在仓库根目录选择一条命令，每个 Pod 调用一次[统一启动器](../../scripts/tools/launch_multinode.sh)。Grain 由 torchrun 每卡启动一个进程。单机 GRPO 用 `--controller` 启动一个控制器，由 Monarch 分配训练与推理资源。

```bash
bash scripts/tools/launch_multinode.sh recipes/inkling2_mini/pretrain.py
bash scripts/tools/launch_multinode.sh recipes/inkling2_mini/sft.py
bash scripts/tools/launch_multinode.sh --controller recipes/inkling2_mini/grpo.py
bash scripts/tools/launch_multinode.sh recipes/kimi_vl/sft_dist_muon.py
bash scripts/tools/launch_multinode.sh --controller examples/rl/kimi_geometry3k_dist_muon.py
```

启动器的 `ELASTIC`、`DEBUG`、`CLEANUP_STALE` 只接受 `0` 或 `1`。使用 torchrun 时，默认值依次为 `1`、`0`、`0`。调试时设 `DEBUG=1`，同时将 `TORCHRUN_LOG_DIR` 指向持久化日志目录。仅在独占节点上启用整机清理。

## 数据与监督

### Mini

按[权重和数据准备说明](../../recipes/inkling2_mini/README.md#weights-and-inputs)将 `hf` 指向转换后的浮点权重。GRPO 还需同一版本的原始权重 `raw` 和缓存的 OpenMath 数据分片。三份配方按单机八卡 EP8 预览。Grain 还可使用两组四卡的 EP4 布局。GRPO 脚本只接受单机八卡。

保留 `freeze_params=["vision_encoder"]`、GPU 常驻参数、标准 EP 和按文档隔离的 FlexAttention。采用 BF16 计算、FP32 主权重和非编译的 BF16 Newton–Schulz。Grain 的优化器状态为 BF16，GRPO 为 FP32。

- **文本预训练**读取一条带 `text` 字段的本地 JSONL 流，每步严格消耗 16 × 2,048 个输入 token。默认从 HF 权重继续训练。若设 `initial_weights=None`，HF 只提供分词器，冻结的视觉模块没有经过训练。图文 SFT 需使用已有视觉预训练权重。
- **SFT** 从一条本地 Parquet 流读取含图像块的完整对话。纯文本 Parquet 可省略 `resolution_policy`。每步累计目标为 16 × 2,048 个输入 token，允许跨轮读取。两份 Grain 配方都固定专家选择偏置并关闭乱序。加载进程由 Grain 自动分配。详见[采样预算和恢复限制](data.md#选择训练数据加载方式)。
- **GRPO** 只接受文本 rollout。每步抽四题，每题生成四个回答。`hard_math` 的八道不同题目正好供两次抽样，增加步数前先更换 `environment.dataset`。每张卡的 vLLM 显存目标为 45%。抽样后可能没有可训练动作，需核对实际提交的策略更新数。详见 [RL 资源配置](rl-settings.md#5-资源)。

### Kimi-VL

将 `hf` 指向本地 Kimi-VL-A3B-Instruct 快照。Grain 使用其中的 `tiktoken.model`、`tokenization_moonshot.py` 和 `tokenizer_config.json`。四个训练进程采用 HSDP 2 × 2 和 EP2，TP、PP、CP 均为 1。两份配方固定专家选择偏置，并冻结包含投影层的 `vision_encoder`。保留标准 EP、原生 MLA、按文档隔离的 FlexAttention 和原生 QK-Clip，省略 `muon_qk_clip_tau`。主权重和优化器状态均为 FP32，Newton–Schulz 使用非编译的 BF16 实现。关闭 LoRA 和 CPU 卸载。

- **图文 SFT** 使用一条本地 Parquet 流。每行用户消息包含文字和 PNG 图像块，随后是助手文本回答。使用手动掩码、`full_sample` 和 `ResolutionPolicy()`，不额外添加 BOS/EOS。超长对话整条排除。采用 `repeat=1`、`cumulative` 和 `strict`，省略 `steps`，由 Grain 按每步 8 × 2,048 个输入 token 的目标推导步数。
- **Geometry3K GRPO** 将 `snapshot` 指向本地数据快照。每步抽四道训练题，每题四个回答。训练前及之后每两步评估 300 道验证题。保留同步单轮图文请求、整批 token 均值损失及 NCCL 权重发布。vLLM 休眠时保留视觉塔和投影层。关闭专家路由回放、TIS 和打包裁剪。

## 多机与弹性恢复

节点数量、序号和主节点地址优先读取 `PET_NNODES`、`PET_NODE_RANK`、`PET_MASTER_ADDR`，也支持 `NNODES`、`NODE_RANK`、`MASTER_ADDR`。各 Pod 保持相同的本地卡数，挂载相同的代码、数据和输出目录。启动器支持弹性分配，DistMuon 仍需通过布局校验。恢复原训练时保留原优化器、两组学习率、并行布局和完整调度器状态。切换优化器时，只加载模型权重，在新目录重新开始调度。

- Grain 优先读取当前输出目录下最新的完整检查点。要在新目录从指定步骤恢复，保持分词器、数据、计划总步数、预算和裁剪对齐参数不变，设置 `initial_load_path` 指向完整的 `checkpoints/step-N`，同时设置 `initial_load_in_hf=False` 和 `initial_load_model_only=False`。
- GRPO 在 `TrainConfig` 中设置 `resume_from`，指向带 RL 状态文件的已提交步骤。对照连续运行的下一次更新，核对样本、动作、学习率、损失和策略版本。

旧实验沿用对应入口。Mini 保留 [AdamW 预训练](../../recipes/inkling2_mini/pretrain_adamw.py)、[AdamW SFT](../../recipes/inkling2_mini/sft_adamw.py) 和 [MuonAdamW GRPO](../../recipes/inkling2_mini/grpo_muon_adamw.py)。Kimi-VL 示例包括[使用 Grain 的 AdamW SFT](../assets/kimi_vl/train_sft.py) 和[两张训练卡加一张生成卡的 AdamW Geometry3K](../../examples/rl/kimi_geometry3k.py)。旧入口的数据量或布局可能不同。对比时先对齐输入、实际监督量、硬件与保存频率，再分别报告质量和端到端吞吐。

## 日志、诊断与保存

Mini 预训练、SFT、GRPO 默认分别每 10、5、1 步保存。Kimi-VL SFT 每 10 步及结束时保存，GRPO 每步保存。单独调大 `steps` 不会改变保存频率。
长跑时可在 [sft.py](../../recipes/inkling2_mini/sft.py) 里直接修改 `logging`。
以下配置每步记录标量，每 50 步采样一次 MoE 健康度，每 500 步保存权重。

```python
from titaninfra.config import (
    CheckpointSchedule,
    LoggingConfig,
    MetricsConfig,
    MoEHealthConfig,
    PeriodicDiagnosticsConfig,
)

logging = LoggingConfig(
    metrics=MetricsConfig(interval=1),
    diagnostics=PeriodicDiagnosticsConfig(
        interval=50,
        moe_health=MoEHealthConfig(enabled=True),
    ),
    checkpoint=CheckpointSchedule(interval=500, keep_latest_k=2),
)
```

若需关闭可选监控、维持原有保存频率，在配方的 `LoggingConfig(...)` 中增加 `enabled=False`，保留 `checkpoint`。仅关闭保存时，使用 `checkpoint=CheckpointSchedule(enabled=False)`。
Mini GRPO 在 `logging.rl` 配置采样记录，在 `logging.diagnostics.resources` 采集资源占用。`config.resources` 负责 GPU 分配及运行预算。
