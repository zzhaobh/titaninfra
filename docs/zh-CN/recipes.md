# 用 Python 配置 Inkling-2-Mini 训练

[安装训练依赖](../../README.zh-CN.md#安装)后，选择一份配方，修改文件中的路径和 Pydantic 参数。每份配方从上到下展示本次实验的配置，文件末尾直接调用训练器。

| 配方 | 首先修改 | 默认训练 |
| --- | --- | --- |
| [pretrain.py](../../recipes/inkling2_mini/pretrain.py) | `hf`、`streams` 里的 `local`、`train` 里的 `dump_folder` | 继续预训练 20 步，AdamW，学习率 1e-5 |
| [sft.py](../../recipes/inkling2_mini/sft.py) | `hf`、对话数据路径和输出目录 | 完整对话 SFT 15 步，AdamW，学习率 5e-6 |
| [grpo.py](../../recipes/inkling2_mini/grpo.py) | `hf`、`raw`、`output`、`algorithm`、`rollout` | 数学 GRPO 2 步，每题采样 4 个回答 |

## 启动

按[权重和数据准备说明](../../recipes/inkling2_mini/README.md#weights-and-inputs)取得同一版本的原始权重与转换后的浮点权重。训练器读取 `hf`，GRPO 的 vLLM 还要读取 `raw` 和缓存的 OpenMath 数据。每个独立实验使用新的持久化输出目录，避免自动恢复到其他实验的检查点。

从仓库根目录选择一条命令，每个 Pod 调用一次[统一启动器](../../scripts/tools/launch_multinode.sh)。

```bash
bash scripts/tools/launch_multinode.sh recipes/inkling2_mini/pretrain.py
bash scripts/tools/launch_multinode.sh recipes/inkling2_mini/sft.py
bash scripts/tools/launch_multinode.sh --controller recipes/inkling2_mini/grpo.py
```

预训练和 SFT 由 torchrun 每卡启动一个进程。GRPO 当前支持单机 4 卡或 8 卡，`--controller` 只启动一个 Python 进程，由 Monarch 分配训练和推理资源。

## 在 CPU 上查看配置

```python
from recipes.inkling2_mini.sft import model, streams, logging, train
from recipes.inkling2_mini.grpo import config

print(model.name, streams[0].local, train.lr)
print(logging.metrics.interval, logging.checkpoint.interval)
print(config.algorithm.group_size, config.rollout.max_response_tokens)
```

导入时只构造配置，不读取数据、加载权重或启动训练。没有分配资源时，Grain 按单进程预览，GRPO 按四卡预览。实际启动时分别读取 torchrun 的进程数和单机可见 GPU 数。

## 数据与监督

继续预训练使用带有 `text` 字段的 JSONL，按精确输入预算读取。语料需要覆盖整个训练计划。SFT 每行是一段完整对话，按累计输入预算训练，可以跨轮读取。

```json
{"messages":[{"role":"user","content":"6 乘 7 是多少？"},{"role":"assistant","content":"42"}]}
```

图文 SFT 只需在 [sft.py](../../recipes/inkling2_mini/sft.py) 中替换 `streams`。

```python
from titaninfra import StreamConfig
from titaninfra.config.data import ResolutionPolicy

streams = [
    StreamConfig(
        local="/data/vision.parquet",
        data_type="messages",
        family="inkling2_loop",
        tokenizer_name="inkling2_loop",
        pack_strategy="full_sample",
        add_bos_eos=False,
        resolution_policy=ResolutionPolicy(min_pixels=1, max_pixels=4096**2),
    ),
]
```

图像使用带二进制图像块的 Parquet 或 Lance 数据。检查图像展开后的 token 数、助手标签和监督权重。SFT 默认冻结视觉编码器。

GRPO 默认的 `hard_math` 仅有 8 道不同的题，八卡运行两步就会用完。长跑前先在 `environment` 里换用更大的题集。检查同组奖励是否有差异、是否有有效动作，以及策略版本是否真正提交。

## 多机与弹性恢复

节点数量、序号和主节点地址优先读取 `PET_NNODES`、`PET_NODE_RANK`、`PET_MASTER_ADDR`，也支持 `NNODES`、`NODE_RANK`、`MASTER_ADDR`。各 Pod 保持相同的本地卡数，挂载相同的代码、数据和输出目录。弹性规模如 `2:4` 需要共享主节点地址、端口和本次任务唯一的 `JOB_ID` 或 `PET_RDZV_ID`。

- 分片宽度取本地进程数，副本数取全局进程数除以分片宽度。EP 取分片宽度和专家数的最大公约数。三台四卡机器对应 12 个数据进程、3 个副本和 EP4。计算全局输入量时无需再乘 EP。
- 新实验设置 `global_batch_size=-1` 时，每个数据进程贡献一行。弹性恢复沿用已保存的 token 预算。比较不同规模的吞吐时，可以显式设置固定的全局行数。
- Grain 优先读取当前输出目录下最新的完整检查点。要在新目录从指定步骤恢复，保持分词器、数据、计划总步数、预算和裁剪对齐参数不变，设置 `initial_load_path` 指向完整的 `checkpoints/step-N`，同时设置 `initial_load_in_hf=False` 和 `initial_load_model_only=False`。
- GRPO 在 `TrainConfig` 中设置 `resume_from`，指向带 RL 状态文件的已提交步骤。对照连续运行的下一次更新，核对样本、动作、学习率、损失和策略版本。

## 日志、诊断与保存

预训练、SFT、GRPO 默认分别每 10、5、1 步保存权重。单独调大 `steps` 不会改变保存频率。
长跑时可在 [sft.py](../../recipes/inkling2_mini/sft.py) 里直接修改 `logging`。
以下配置每步记录标量，每 50 步采样一次 MoE 健康度，每 500 步保存权重。

```python
from titaninfra.monitoring.config import (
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

快速验证时，可以写 `logging = LoggingConfig.preset("smoke")`，保留日志并关闭权重保存。
GRPO 的采样诊断由 `config.diagnostics` 控制，保存频率由 `logging.checkpoint` 单独控制。

评估 SFT 提速时，可单独设置 `grain_trim_alignment=128`，先检查样本坐标、标签和权重，再比较实际执行的 token 数和吞吐。GRPO 分别统计生成速度、训练速度和端到端有效更新速度，并注明保存频率。
