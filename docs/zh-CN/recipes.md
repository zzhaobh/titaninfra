# 从第一次数据检查到 Kubernetes 弹性训练

以 [Inkling-2-Mini](../../recipes/inkling2_mini/README.md) 为例。先读
[Bash 启动脚本](../../recipes/inkling2_mini/run.sh)，再看
[Python 入口](../../recipes/inkling2_mini/train.py) 和下面三份配置。
所有命令都从源码仓库根目录执行。下文用八卡演示性能对照，训练拓扑由运行环境和配置决定。

| 先看哪一层 | 训练参数 | 正确性检查 | 性能相关项 |
| --- | --- | --- | --- |
| [继续预训练配置](../../recipes/inkling2_mini/pretrain_config.py) | 从转换后的浮点权重启动，AdamW，学习率 1e-5，预热 5 步 | 原文、文档边界、每步精确输入预算 | 行宽、分片宽度、分块计算损失 |
| [SFT 配置](../../recipes/inkling2_mini/sft_config.py) | AdamW，学习率 5e-6，预热 3 步，余弦衰减，梯度裁剪 1.0 | 助手标签、权重、文档隔离、全局输入预算 | 尾部裁剪、激活重计算、分块计算损失 |
| [GRPO 配置](../../recipes/inkling2_mini/grpo_config.py) | MuonAdamW，两组基础学习率 1e-4 和 1e-6，温度 0.5，裁剪范围 0.2 | 行为策略版本、真实动作、奖励差异、专家路由、提交版本 | 训练与推理分时共卡、KV 容量、并发数、打包 |
| 三者共有 | 循环共享层学习率乘 0.5，检查优化器实际参数组 | 恢复时核对数据、调度和下一次更新 | EP8 和 EP4 对照，记录最慢 rank 和显存峰值 |

以上参数沿用短跑实验。增加训练步数时，要根据目标数据重新评估学习率、预热、检查点频率和留出集质量。

## 在申请 GPU 前核对规模

在仓库根目录用 Bash 和 Python 3.9 以上版本运行。离线 `plan` 只用标准库，输出每种初始规模的 JSON。
预训练和两种 SFT 复用[同一套分片规则](../../recipes/inkling2_mini/grain_config.py)。
可用 `bash recipes/inkling2_mini/run.sh sft --help` 离线查看参数。
请把操作名紧跟在阶段名后面，启动器据此在创建进程前为 `check` 隐藏 GPU。

```bash
R=recipes/inkling2_mini/run.sh
NNODES=2:4 NPROC_PER_NODE=8 bash "$R" pretrain plan --global-batch-size 48
NNODES=2:4 NPROC_PER_NODE=8 bash "$R" sft plan --global-batch-size 48
NPROC_PER_NODE=6 bash "$R" vision-sft plan --seq-len 32768 --trim
```

前两条命令按每个 Pod 8 卡计算。2、3、4 个 Pod 分别得到 16、24、32 个进程，EP 都是 8，
副本数分别为 2、3、4。每步目标均为 48 × 2,048 = 98,304 个输入 token。EP 复用这些数据并行进程，
计算吞吐时再乘 EP 会高估 8 倍。若改用 `--dp-shard 16`，首尾规模都能整除，中间的 24 个进程却分不了组。
离线规划和实际弹性启动都会检查整个区间。

这些 Grain 短跑配方的 `--seq-len` 默认取 2,048，需为 8 的倍数以便分块计算损失。
SFT 启用 `--trim` 后还需为 128 的倍数。行数固定时，增大行宽也会增大输入预算和显存需求。
请用相同参数执行 `plan`、`check`、`train`，分别核对布局、真实数据和训练峰值。GRPO 使用独立的
`grpo check` 和 `--long-context`。

## 准备权重和数据

按[安装说明](../../README.zh-CN.md#安装)准备训练环境，再按照
[固定版本下载和转换命令](../../recipes/inkling2_mini/README.md#1-prepare-a-matched-pair-of-checkpoints)
准备资产。首次转换在独立环境使用 `transformers==5.25.0`。推理读原厂量化目录，
训练读由同一版本转换的浮点目录。GRPO 还需要下载指定的 OpenMath 训练分片。
如果已经准备好，按实际位置修改下面的路径。

```bash
export ROOT="$HOME/mini-training"
export TITANINFRA_INKLING2_RAW="$ROOT/mini-raw"
export INKLING2_HF="$ROOT/mini-hf"
export RUNS="$ROOT/runs"
export HF_HUB_OFFLINE=1
R=recipes/inkling2_mini/run.sh
```

`run.sh` 复用项目的[标准启动脚本](../../scripts/tools/launch_multinode.sh)，通过 `torchrun` 调用 `train.py`。
预训练和 SFT 每卡一个进程。GRPO 只启动一个控制器，由 Monarch 分配训练和 vLLM 推理进程。
不要给脚本再套一层 `torchrun`。`check` 隐藏 GPU，`train` 要求新输出目录。
每次训练保存 `recipe.json`，另行记录代码版本、输入数据版本和运行环境。
训练日志可能包含完整对话，保留在受控目录中。

## Kubernetes 组网和弹性配置

每个 Pod 启动一次相同的 Bash 命令。各 Pod 使用一致的代码、模型、数据路径和共享输出目录，每个 Pod 的 GPU 数相同。
标准启动器在训练进程启动前设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，并统一管理 NCCL、节点本地编译缓存、调试模式和重启。
recipe 关闭宿主机范围的旧进程与缓存清理。根据集群配置覆盖 `NCCL_IB_HCA`、`NCCL_SOCKET_IFNAME` 和 `LOCAL_CACHE_ROOT`。

| 配置 | 说明 |
| --- | --- |
| `PET_NNODES`、`PET_NODE_RANK` | 优先读取平台注入值，再读 `NNODES`、`NODE_RANK`，最后兼容在启动脚本入口表示 Pod 数和 Pod 序号的 `WORLD_SIZE`、`RANK`。本地默认单机。 |
| `PET_NPROC_PER_NODE` | 后备顺序为 `CHOGORI_VGPU`、`NPROC_PER_NODE`、`GPUS_PER_NODE`、当前可见的 CUDA 设备数。无卡预检需指定模拟的每节点进程数。 |
| `PET_MASTER_ADDR`、`PET_MASTER_PORT` | 兼容 `MASTER_ADDR`、`MASTER_PORT`。多机必须提供可达的主节点地址。默认 c10d 使用 `RDZV_PORT`，默认值 29400。`ELASTIC=0` 使用静态组网和主端口。 |
| `JOB_ID` 或 `PET_RDZV_ID` | 同一次作业的所有 Pod 共用唯一标识。节点范围模式必须提供。多机未提供标识时关闭自动重试。 |

下面假设平台已分配主节点地址、固定模式的节点序号和可见 GPU。各 Pod 执行相同命令。若平台已注入 `PET_*`，对应值优先。

```bash
export SFT_DATA="$ROOT/chat.jsonl"
NNODES=3 JOB_ID=mini-preview-01 bash "$R" sft check --global-batch-size 48
NNODES=3 JOB_ID=mini-train-01 bash "$R" sft train --global-batch-size 48 --output "$RUNS/fixed"

PET_NNODES=2:4 JOB_ID=mini-scale-01 MAX_RESTARTS=3 bash "$R" sft train \
  --global-batch-size 48 --steps 1000 --output "$RUNS/elastic"
```

- **物理并行**。每次组网后，默认分片宽度等于 `LOCAL_WORLD_SIZE`，专家并行度取分片宽度和模型专家数的最大公约数，副本数等于 `WORLD_SIZE / dp_shard`。例如三个四卡 Pod 将得到 12 个进程、EP4 和三个副本。单独指定 `--ep` 时分片宽度跟随 EP，也可用 `--dp-shard` 独立设置。每种规模下分片宽度都必须整除全局进程数。
- **逻辑批量**。`--global-batch-size -1` 首次按全局 DP 数确定每步输入行数，恢复后使用 Grain 已保存的 token 预算。要在第一次保存前也维持固定批量，可显式指定行数。学习率和预热保持配置值。
- **重启与扩缩容**。Kubernetes 负责增加或减少 Pod。保持主节点可达，`torchrun` 重新组网并重启进程，Grain 选择最新完整检查点。保持作业标识、输出目录、数据和配置不变，仅允许副本数变化。未提交的工作可能重算，首次保存前会从初始权重重跑。
- **GRPO 边界**。当前 Monarch 只在一台主机分配进程，Mini 的公开配置支持单机 4 卡或 8 卡，`--saturated` 限 8 卡。多 Pod 请求会在启动前报错，避免每个 Pod 各自训练一份策略。

## 用原文继续预训练

准备本地 JSONL，每行一个文档，例如 `{"text":"一段完整的原文。"}`。配方加载原厂转换后的浮点权重。
分词器为每篇文档添加 BOS 和 EOS，长文可以跨打包行。Grain 使用 `exact + strict`，
语料不足时预检会报错。此时应增加可用文本或缩短训练步数。

```bash
export PRETRAIN_DATA="$ROOT/corpus.jsonl"
bash "$R" pretrain check
bash "$R" pretrain train --output "$RUNS/pretrain"
bash "$R" pretrain train --resume-step "$RUNS/pretrain/checkpoints/step-10" \
  --output "$RUNS/pretrain-resume"
```

默认 20 步，前 5 步预热，循环层按当步学习率的 0.5 倍更新。初始八卡、默认行宽时，
应看到 `inputs` 等于 8 × 2,048 × 20 = 327,680。再分别看 `labels` 和 `weight`。
恢复对照复用原来的 20 步总计划，比较第 11 步。这里的尾部裁剪只适用于 SFT。

## 先确认 SFT 学到了哪些位置

准备真实的对话 JSONL，每行形如下面的样本。累计预算允许跨轮读取，只有一条数据也可能被反复使用。

```json
{"messages":[{"role":"user","content":"What is 6 times 7?"},{"role":"assistant","content":"42"}]}
```

```bash
export SFT_DATA="$ROOT/chat.jsonl"
bash "$R" sft check
bash "$R" sft train --output "$RUNS/sft"
```

- 预检读取全部 15 步。检查 `dp` 与全局进程数一致，再看各 rank 的 `inputs` 和 `labels`，以及全局 `weight`。目标输入数等于每步全局行数乘序列长度乘步数。例如 8 × 2,048 × 15 = 245,760，累计误差应在 [−1,024, 1,024) 内。标签和有效权重只统计参与监督的部分。
- 图文使用[含二进制图像块的 Parquet 或 Lance](training.md)。确认 `images` 和 `image_tokens` 都大于零，图片展开后仍能放下回复。图像位置屏蔽损失与冻结视觉编码器是两个独立开关。还要检查视觉合并层实际是否参与更新。
- 打包时，固定目标样本，只改变前一条样本的内容，检查局部和全局注意力的文档边界、位置和标签。改变物理宽度后可能出现浮点差异，先比较相同形状下的重复运行。

```bash
export SFT_DATA="$ROOT/vision.parquet"
bash "$R" vision-sft check
bash "$R" vision-sft train --output "$RUNS/vision"
```

## 再确认 GRPO 产生了有效更新

这条数学训练从原厂配对资产独立开始。若要承接上面的 SFT，需要先导出并核对同一版本的训练和推理权重。

```bash
bash "$R" grpo check --record-routes
bash "$R" grpo train --record-routes --output "$RUNS/grpo"
```

预检确认配置、权重标志文件和不重复的题目数量。实际生成才能看到奖励和截断。
默认每两张卡每步分配 1 题，每题 4 个回答，八卡共 16 个回答。打开程序打印的 `manifest.json`，查看
`step_results` 中的 `optimizer_updated` 和 `committed_version`。全新两步训练应提交版本 1 和 2。
同目录的 `resolved_config.json` 和 `rollouts.jsonl` 用于追踪采样设置与动作。
默认开启专家路由回放，`--record-routes` 额外把路由写入磁盘，适合需要离线重放的小批次。

| 现象 | 之前排查得到的经验 | 下一步 |
| --- | --- | --- |
| 回答一直在推理 | 固定 8 题 × 4 个回答、温度 0.5、上限 4,096 时，effort 为 0 和 0.1 的两组都自然结束，都包含思考块，平均长度分别约 801 和 517 | 先统计长度、结束原因和有效答案。确认确实缺预算再加 `--long-context`，总窗 32K，含思考的回复上限 16K |
| 有生成却没有更新 | 长度截断的轨迹整条退出归一化，余下回答全对或全错时组内没有奖励差异 | 检查答案格式、有效动作和有奖励差异的组，再决定是否换题 |
| vLLM 启动就缺 KV | 一次八卡 vLLM 0.35 实验中，显存比例 0.40 时 KV 只有 4.75 GiB，单条 8K 要 7.52 GiB。0.45 时每卡约 11.74 GiB | 按每个引擎实报容量判断，检查加载、反向和唤醒峰值，32K 需重新测量 |
| 图文出现少数高误差 token | 先查模型版本、图像网格、动作 ID、位置、mask、采样支持集和 R3 路由 | 再看[平均绝对误差、K3、全局 ESS/N 和尾部比例](rl.md#训练与采样精度)。区分初始比率越界与真正改变目标的裁剪，保留首差和梯度证据 |
| 出现缓存相关的路由差异 | R3 需要兼容的前缀缓存和请求隔离 | 先固定同一批动作及调度，核对已提交 token 的路由。比较草稿解码时还要固定目标解码配置 |

## 从中间一步恢复

以下假设对应的完整中间检查点仍然保留。实际路径以训练输出为准。保持模型、数据、原始总步数、网格和其余参数一致，写到新目录。

```bash
export SFT_DATA="$ROOT/chat.jsonl"
bash "$R" sft train --resume-step "$RUNS/sft/checkpoints/step-10" --output "$RUNS/sft-resume"
bash "$R" grpo train --record-routes --resume-step "$RUNS/grpo/checkpoints/step-1" \
  --output "$RUNS/grpo-resume"
```

对照连续运行的下一步，依次核对样本 ID、标签或动作掩码、有效 token 数、学习率、损失、梯度范数和参数更新。RL 还要确认推理副本读回正确版本。重新生成可能改变动作，精度对照应固定动作和路由。

## 放大训练与性能对照

以下对照以单机八卡为例。

```bash
bash "$R" sft check --ep 4
bash "$R" sft train --ep 4 --output "$RUNS/sft-ep4"
bash "$R" grpo check --ep 4
bash "$R" grpo train --ep 4 --output "$RUNS/grpo-ep4"

bash "$R" sft check --trim
bash "$R" sft train --trim --output "$RUNS/sft-trim"
bash "$R" sft check --trim --steps 1000
bash "$R" sft train --trim --steps 1000 --output "$RUNS/sft-1000"

bash "$R" grpo check --saturated
bash "$R" grpo train --saturated --output "$RUNS/grpo-wide"
bash "$R" grpo check --saturated --steps 100
bash "$R" grpo train --saturated --steps 100 --output "$RUNS/grpo-100"
```

1. 在该示例中，EP4 对应分片数 4、副本数 2，保持全局预算不变。比较每组有效 token、尾部耗时和显存。
2. `--trim` 把每轮物理宽度向上对齐到 128，核对样本坐标、标签和权重不变，再比较 `planned_slots` 和 `executed_slots`。SFT 预检读取整个训练计划，长跑前先测短跑。
3. `--saturated` 同时改变题池、打包、并发和批量。每步 32 题 × 4 个回答，最多 64 个并发请求。100 步从 32,000 条候选中筛选 4,000 道不重复的题，筛选不足会报错。改变扫描量会改变洗牌顺序。长跑示例每 50 步 SFT 或 10 步 GRPO 保存一次，预留至少两份全量检查点和一份写入中的空间。
4. 做单因素性能对照时，固定版本、种子、题目、诊断和预热区间。分别报告生成 token / 采样秒、有效监督 token / 训练秒、有效更新 token / 端到端秒 / GPU 数。最后一个分母包含空更新和保存开销。单请求速度从该请求自己的时间戳计算，同时报告留出集质量。
