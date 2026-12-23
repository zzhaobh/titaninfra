# 训练与完整 recipe

[English](../en/training.md) · [README](../../README.zh-CN.md)

我们使用同一个 TorchTitan 引擎执行 Pretrain、SFT 和 CPT。训练阶段由数据流决定，因此你可以在不同 recipe 中共用模型与分布式配置。全部字段见[配置参考](config.md)。

### Grain 分块指标

Qwen3 Grain 消息训练及固定消息验证集通过 `TrainConfig.diagnostics` 启用分块指标，见 [DiagnosticsConfig 示例](config.md#diagnosticsconfig)。CPT 的预训练目标归入 `text`。

训练日志窗口及验证集分别按有效目标跨微批和 DP 求和。`loss_block/tool_use` 为未加权平均 CE，`tokens_block/tool_use` 和 `token_ratio/tool_use` 为数量和占比，`loss_contribution/tool_use` 为加权 CE 和除以窗口全部有效目标数。另有 `thinking`、`text`、`stop`。验证键加 `eval_`。空块省略 CE。

## Grain chunked CE

在仓库根目录复用 [稠密 Qwen3 SFT 配方](../../examples/sft.py)（Flex、纯 DP）。此离线示例在配置副本上启用分块交叉熵并执行完整校验，原脚本保留默认配方。`local_batch_size=1`、`seq_len=8192` 时分为 8 块，每块 1,024 个位置。

```python
from examples.sft import build_config
from titaninfra import TrainConfig

model, base, streams = build_config()
train = TrainConfig.model_validate(
    base.model_dump() | {"chunked_loss": True, "loss_num_chunks": 8}
)
```

TorchTitan 的 `ChunkedLossWrapper` 保留输出头，加权流由内部 `WeightedCELoss` 应用逐 token 权重。训练以本次更新的全局有效标签数为分母。验证跨批次、跨 rank 汇总交叉熵分子后，除以验证集有效标签总数。权重只缩放分子。

DCP 恢复须保持 `chunked_loss` 开关一致，启用时还须保持 `loss_num_chunks` 一致。该配方不支持 MoE/EP、Inkling 和图像。

## GPT-OSS 20B Grain 纯文本

`gpt_oss/20b_titaninfra` 使用双进程（`dp_shard=2`，`dp_replicate=tp=pp=cp=ep=1`）、Flex `block_causal`、BF16 参数与计算、全量激活重计算，关闭编译。MuonAdamW 设置 `muon_gather_mode=False`、`muon_include_router=False`。指定 `data_backend="grain"`、`grain_budget_policy="exact"`、`grain_end_policy="cycle"`，本地/全局批量 1/2，序列长 4096，30 步，打乱种子 42。`dump_folder` 与 HF 权重和输入分开存放。

单个本地 `text` 流指向原始 JSONL 或完整 RecordV1 包。使用权重附带的分词器，指定 `family=tokenizer_name="gpt_oss"`、`proportion=1.0`、`hard_truncate` 和 `add_bos_eos=True`。长文跨行时也只在文档首尾各加一次 BOS 和 EOS。实测范围为双进程 CPU/Gloo 数据路径。

## Grain CP SFT

常规 Grain 训练使用已注册的稠密 Qwen3 或 Qwen2.5、Flex 和纯 DP（`tp=pp=cp=ep=1`），支持 AdamW 或 MuonAdamW。打包用 `block_causal`，causal 需显式 `no_pack`。下表列出实验性 CP 对话微调的全部组合。CPU/Gloo 已验证小样本分片、计数和恢复；16 或 32 进程的 GPU 训练、DeepEP 通信和分布式断点恢复仍待验收。

用 `Trainer(model=model, train=train, streams=[stream], hf_ckpt_path=weights)` 启动。`StreamConfig.local` 指向一个[完整 RecordV1 包](data.md#recordv1)，设置 `data_type="messages"`、`pack_strategy="full_sample"`。`TrainConfig` 设置 `data_backend="grain"`、`grain_budget_policy="cumulative"` 和本地 `tokenizer_path`。`ModelConfig` 使用 `dp_shard=8`、`dp_replicate=1`、`tp=pp=1`、`attn_backend="flex"`、`attn_mask_type="block_causal"`。不使用媒体、验证流、LoRA、MTP、专家偏置调度或分块 CE。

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

八卡使用 `qwen3/30B-A3B_titaninfra`，设置 `dp_shard=8`、`dp_replicate=tp=pp=cp=1`、`ep=8`、`ep_backend="deepep"`、`compile=False`、`ac_mode="selective"`、`dtype="bf16"`、`param_dtype="fp32"` 和 Flex `block_causal`，保留默认 top-8 路由。使用 AdamW、`chunked_loss=False`、`seq_len=36096`、`global_batch_size=32`、`local_batch_size=1`，省略 `steps` 和验证流。

设置 `data_backend="grain"`、`grain_budget_policy="cumulative"`、`grain_end_policy="strict"` 和 `MoEBiasSchedule(calibration_steps=100)`。使用一个完整本地 `messages` 包，设置 `pack_strategy="full_sample"` 和 `repeat=3`。两个规划器内部校准步数均为零。独立 infinite 前缀执行 100 次零学习率更新，AdamW 动量继续更新。Qwen3 不启用专家偏置反馈。第 101 步开始独立的 strict 三轮配额及主训练预热。复用同一输出目录的双阶段 FULL 断点恢复两个游标和共享的优化器、调度器。

## Grain DCP

检查点中的 `weighted` 仅用于恢复训练，包括旧版加权纯文本训练。恢复前后，只有验证流中包含消息时，验证才使用加权损失。

完整恢复 Grain 检查点时保留旧版 `pad=0`；其他保存的填充 ID 必须与分词器一致。

本地文本和消息的 GrainLoader 数据状态绑定逐流有序摘要。同源切换使用完整 [RecordV1 目录](data.md#recordv1)，保持分区、流名、处理器与配方一致。缺少摘要的旧状态须使用原始源。验证游标独立。跨格式验证范围为 CPU 加载器，完整 GPU DCP 恢复另行验收。

先按[安装说明](../../README.zh-CN.md#elastic-grain)运行[四卡示例](data.md#elastic-grain输入预算)。除上述 CP 布局外，已注册的稠密 Qwen3 和 Qwen2.5 使用 Flex 和全局纯数据并行（`tp=pp=cp=ep=1`）。打包用 `block_causal`，causal 需显式 `no_pack`。不支持 MTP、图像、TorchTitan 自定义覆盖或分层学习率。冻结限制见[配置说明](config.md)。`optimizer_name` 可选 `"AdamW"` 或 `"MuonAdamW"`。

**实验性 MoE 文本预训练（P1）：`qwen3/30B-A3B_titaninfra`。** 双卡设置 `dp_shard=2`、`dp_replicate=1`，使用本地专家（`ep=1`）或标准分发（`ep=2`），使用 `tp=pp=cp=1` 和 Flex `block_causal`。显式设置正整数 `steps`，纯文本 `hard_truncate` 配合 `exact` 和 `cycle`，设置 `global_batch_size = 2 * local_batch_size`。EP2 要求 `local_batch_size=1` 和 `global_batch_size=2`。FULL 恢复时须保持 `ep` 不变。每步仅一轮满批微批，不填充、不掩蔽标签。使用 `MuonAdamW` 和 `muon_gather_mode=False`。不配置验证流、编译、LoRA、分块损失、辅助均衡、专家偏置调度或冻结，也不覆盖 top-k。

**八路数据并行的 MoE 文本对照。** `qwen3/30B-A3B_titaninfra` 使用 `dp_shard=8`、`dp_replicate=tp=pp=cp=1`、Flex `causal`、`dtype="bf16"`、`param_dtype="fp32"`、`ac_mode="selective"` 和 `compile=False`。本地专家用 `ep=1, ep_backend="standard"`，跨卡专家用 `ep=8, ep_backend="deepep"`。用不同的 `dump_folder` 启动两组训练，保持默认 top-8 路由、AdamW 和相同的数据设置：

- 使用单个本地 `text` 流，设置 `proportion=1.0`、`pack_strategy="hard_truncate"`、`add_bos_eos=True`。只在文档首尾添加词表提供的 BOS/EOS，切行时不重复添加。
- 设置 `data_backend="grain"`、`grain_budget_policy="exact"`、`grain_end_policy="cycle"`、`shuffle=False`、`shuffle_seed=42`、`seq_len=2048`、`local_batch_size=1`、`global_batch_size=8` 和 `steps=20`。每步全局有 16,384 个移位后的输入和有效标签。EP 在这八个进程内划分专家，数据量不再乘以 EP 度数。

训练和 `val_streams` 都按流独立绑定本地 Qwen3 快速分词器：文本使用底层编码器及配置的 BOS/EOS，消息需要聊天模板。设置正数 `eval_freq` 和 `eval_steps`。每次验证从头按源顺序重复读取至指定步数，不沿用训练配额或打乱顺序。检查日志中的输入、标签及权重总量。

- 设置 `async_checkpoint="disabled"`、`last_save_model_only=False`、`last_save_in_hf=False`，保持 `exclude_from_loading` 为空。用 `enable_first_step_checkpoint=True` 检查权限，`ckpt_interval` 定期保存。共享 POSIX 目标仅允许一个作业写入，各进程需要读取、遍历、创建及重命名权限。为完整模型、优化器、学习率、RNG、训练与加载器状态、临时副本和历史步预留空间；哈希校验与同步发布增加 I/O。
- 对支持 `hard_truncate` 的 Qwen3 八路数据并行文本配方，各进程和恢复前后必须使用相同的位置规则。`causal` 在整行内使用连续位置，EP8 还可用 `block_causal` 在文档边界归零。切换规则时，加载器和 FULL 恢复都会在取批前拒绝断点。旧断点无法区分这两种规则，按 `block_causal` 读取；若原作业使用连续位置，请在新目录中只加载权重，重新开始 `causal` 训练。
- `train.grain_checkpoint_hash_workers` 控制 Grain 完整断点校验的并发读取数。取值为 1–8 的整数，默认 4，实际并发数不超过分片数。对比时在同一份断点上交换两种并发数的先后顺序，避免把文件缓存收益当成并行收益。每次都校验全部分片。
- Grain MoE FULL 检查点在 `ep > 1` 时记录实际专家并行度，恢复时须保持相同度数。缺少 `expert_parallel_degree` 字段按 EP1 处理，因此缺少该字段的历史断点不能按 EP8 恢复。
- 从 Grain FULL 检查点恢复 `MuonAdamW` 时，`muon_gather_mode=False` 要求逻辑 DP 度不变。`muon_gather_mode=True` 时按完整二维矩阵更新，通过其余恢复检查后可改变 DP 度。CUDA 结果不保证逐字节一致。
- 中断后用同一 `dump_folder` 重启，自动选带 `.metadata` 的最新 `checkpoints/step-N`。保持逻辑配方、分词器、快照、总步数和移位后预算一致。调整 DP 或本地批量会改变布局和 GAS；`global_batch_size=-1` 复用已保存预算。显式预算冲突会失败；恢复原设置或新建目录只加载权重。
- 迁移用 `resume_from="/shared/old/checkpoints"` 和新的 `dump_folder`。即使传 `step-N` 也选同级最新步。目标已有检查点时必须与源一致或为其后代，优先使用目标。权限不足或校验失败时先修复，保留日志和谱系。
- 未选择续训检查点时，`initial_load_path` 优先于 `Trainer(..., hf_ckpt_path=...)`。HF 设 `initial_load_in_hf=True`；DCP 设 `False`，可传根目录或精确步。兼容旧权重用空目录和 `initial_load_model_only=True`；第零步仅作初始化。完整 Grain 恢复需要包含 `READY` 的完整事务。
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


## 1. 准备 Grain 输入

使用原始 JSONL、Parquet、Lance，或将 `local` 指向完整 RecordV1 包。按[数据指南](data.md)检查源记录和打包预算。

## 2. 完整 Pretrain recipe

通过命令行向 [examples/pretrain.py](../../examples/pretrain.py) 传入路径。`--model-dir` 同时提供 HF 初始权重和分词器。`build_config()` 返回 `(model, train, streams)`。

关键设置：

- 模型：`qwen3/8B`，`dp_shard=-1`，bf16 计算，fp32 master weight，flex + block-causal attention，选择性激活重计算。
- 优化器：AdamW，`lr=3e-4`，`beta1=0.9`，`beta2=0.95`，`eps=1e-8`，`weight_decay=0.1`，fp32 optimizer state。
- 调度：`steps=100_000`，`warmup_steps=2_000`，cosine decay，`min_lr_ratio=0.1`，`max_grad_norm=1.0`。
- 数据：`data_backend="grain"`，`HARD_TRUNCATE`，`seq_len=16_384`。各 rank 直接读取 `/data/general.jsonl` 和 `/data/code.parquet`。每条记录的 `text` 字符串应为未加首尾标记的原文。

两路输入均可分别使用本地原文记录或含 `manifest.json` 的完整 RecordV1 目录。原始输入依次使用 `general-text` 和 `code-text`；完整包沿用清单的 `stream_id` 和 `split`。同组流 ID 必须不同，两个 `default` 会冲突。相同种子和配方下要复现打乱顺序，转换时沿用原流 ID：

```bash
python -m titaninfra.data.grain_cli convert /data/general.jsonl /data/general.lance --stream-id general-text
python -m titaninfra.data.grain_cli convert /data/code.parquet /data/code.lance --stream-id code-text
```
- Checkpoint：每 1,000 步保存一次，保留最近三份。

文件显式设置了全部必填字段：

```text
Model: dtype, param_dtype, attn_backend, attn_mask_type, ac_mode, compile
Train: local_batch_size, global_batch_size, seq_len, optimizer_name,
       lr, beta1, beta2, eps, weight_decay, optimizer_state_dtype,
       warmup_steps, min_lr_ratio, lr_decay_type, max_grad_norm
```

本地或分布式启动：

```bash
python examples/pretrain.py
# 分布式示例；请按节点实际 GPU 数调整：
torchrun --standalone --nproc-per-node=8 examples/pretrain.py --data-a /data/general.jsonl --data-b /data/code.parquet --model-dir /models/Qwen3-8B --output /outputs/pretrain-qwen3-8b
```

`TrainConfig.tokenizer_path` 指向含 `tokenizer.json` 和 `tokenizer_config.json` 的本地 Qwen3 快速分词器。新训练由 `Trainer(hf_ckpt_path=...)` 提供 HF 初始权重；示例中两者都指向 `/models/Qwen3-8B`。`add_bos_eos=True` 要求有效的 EOS，每篇末尾追加一次。分词器定义了 BOS 时在篇首添加一次，未定义时只加 EOS。长文切口不补标记。`add_bos_eos=False` 省略两端标记。

`proportion=0.7/0.3` 是 `general-text` 和 `code-text` 打包后的行权重，不保证精确 token 比例，必须显式设置 `steps`。本例 `global_batch_size=-1`、本地批量为 1，每步移位后真实输入预算绑定为 `初始 DP × 16,384`。每步预算须恰好落在打包行边界上，短行可能导致无法精确命中。纯文本 `hard_truncate` 可用[逐流循环](data.md#逐流循环文本)跨轮补齐整行。新任务无需共同切点，须按[数据指南](data.md)保持训练配方一致，累计真实 token 差须在比较窗口事先约定的小幅范围内。完整 Grain 恢复在允许的 DP 变化后仍复用保存的预算，要求流身份、快照、分词器和配方匹配。详见上方 Grain DCP。

## 3. 完整 SFT recipe

打开 [examples/sft.py](../../examples/sft.py)。将 `local` 替换为各 rank 可读的 JSONL 文件（示例为 `/data/sft.jsonl`），每行一段完整对话，例如：

```json
{"messages":[{"role":"user","content":"2+2?"},{"role":"assistant","content":"4"}]}
```

可选：在仓库根目录用以下命令预检非空 `messages` 结构并导出。`/data/sft.jsonl` 是可直接读取的本地原始输入。第二条命令核对顺序、内容和来源身份。成功后只将 `examples/sft.py` 的 `local` 改为完整的 `/data/chat.parquet` 包目录。目标须为新路径。预检按零基 ordinal 报错，保留原始字段和消息表示；筛选、拆分或规范化应在导出前显式完成。训练时再按模型模板编码并检查监督。

```bash
python -m titaninfra.data.grain_cli convert /data/sft.jsonl /data/chat.parquet --check-messages --stream-id instruction-messages
python -m titaninfra.data.grain_cli inspect /data/chat.parquet --baseline /data/sft.jsonl --baseline-stream-id instruction-messages
```

`TrainConfig.tokenizer_path` 指向含 `tokenizer.json`、`tokenizer_config.json` 和聊天模板的本地 Qwen3 快速分词器。模板控制首尾，省略 `add_bos_eos`。`Trainer(hf_ckpt_path=...)` 提供 HF 初始权重，示例中两处均指向 `/models/Qwen3-8B`。

关键设置：

- 模型和精度设置与 Pretrain 相同。
- AdamW 使用 `lr=1e-5`，fp32 master weight 和 optimizer state。
- 序列长度 8,192，200 warmup steps，cosine decay。
- `data_backend="grain"` 从模型继承 Qwen3 家族。消息流设置 `data_type="messages"`、`repeat=3.0` 和 `FULL_SAMPLE`，省略 `steps`，由 Grain 按三轮实际打包长度规划步数。
- 每 500 步保存 checkpoint。

本三轮配方沿用默认的 `grain_budget_policy="exact"`。若允许单步输入量变化，参见[`repeat`、`choose` 或固定步数的累计预算示例](data.md#为自己的数据选择预算)。`global_batch_size=-1`、本地批量为 1 时，每步真实输入为 `T = 初始 DP × 8192`。每个含 `n` 个 token 的打包行计 `n - 1`，计入被遮蔽的提示词，排除填充。`exact` 要求每个目标 `T、2T、…` 都落在保留完整对话的打包行边界上。`grain_end_policy="strict"` 在数据耗尽时拒绝不足一步的尾批。仅总量整除不足以保证对齐。规划失败时调整预算或序长，重新核对全部三轮。在 `grain.jsonl` 核对排除项与计数。token 权重作用于损失分子，分母为有效标签数（`!= -100`）。

```bash
python examples/sft.py
# 或：
torchrun --nproc_per_node=8 examples/sft.py
```

`FULL_SAMPLE` 保护 chat template 和 assistant loss 边界。不要把 SFT 流改为 `HARD_TRUNCATE`，配置校验会拒绝该设置。

### Inkling 2 Mini

维护中的配方根据物理循环区间生成 `train.layer_lr_overrides`。第 6–17 层按各自优化器当步学习率的 0.5 倍更新，三次访问共用一组参数。可选的 `--router-lr-multiplier 0.3` 让循环外的门控使用 0.3 倍，循环内使用 0.15 倍。两个倍率都必须是有限正数。`--freeze-router` 优先，仅从优化器移除 MoE 的门控参数。专家选择偏置单独控制。复现旧配方时可用 `--legacy-unscaled-loop`，恢复 checkpoint 须使用原先的分组和冻结设置。

**纯文本 SFT 的实验性 DistMuon 配置**。在 Mini Grain 配方中使用一条纯文本 `messages` 流。用 `--dp-shard 4 --ep 4` 显式选择已验证的 HSDP 2×4 和 EP4。在已有的 `TrainConfig` 上同时设置下列字段。保持 QK 裁剪和 `vision_training` 未设置。示例将两种优化器的基准学习率设成相同值。

```python
candidate = {
    "optimizer_name": "DistMuon",
    "dist_muon_compile_ns": False,
    "freeze_params": ["vision_encoder"],
    "muon_lr": train.lr,
    "muon_momentum": 0.95,
    "muon_nesterov": True,
    "muon_ns_steps": 5,
    "muon_ns_dtype": "bf16",
    "muon_weight_decay": 0.01,
    "muon_min_ndim_size": 4096,
    "muon_scale_factor": 0.2,
    "muon_gather_mode": True,
    "muon_include_router": False,
}
train = train.model_copy(update=candidate)
```

显式设置 `False` 使用即时执行的 Newton–Schulz 迭代，设置 `True` 则启用编译。编译时可通过布尔值 `muon_ns_inductor_deterministic` 单独指定该内核的确定性选项。省略两个开关会保留原优化器选择。归一化、迭代和缩放都以完整逻辑矩阵为单位，各专家独立，W13 中的 gate 和 up 投影也独立，禁止按存储分片执行迭代。其余可训练参数使用 AdamW。续训须沿用原分组、配置及调度，不能直接加载 MuonAdamW 的优化器状态。本实验暂只支持纯文本 SFT。

在 Grain AdamW 图文 SFT 中，可用 `train.vision_training` 分别配置视觉主干与连接层。下面的 `vision-sft` 参数冻结视觉主干，让连接层按当步基准学习率的四分之一更新。

```shell
--vision-training '{"backbone":{"freeze":true},"connector":{"lr_multiplier":0.25}}'
```

Mini 的连接层位于视觉塔内部。模型声明也可以指定独立的 projector。SFT 中未指定的组默认可训练，倍率为 1。倍率须为有限正数。冻结优先，冻结组不参与更新、优化器状态和梯度裁剪。该配置与 `freeze_params` 分开使用，语言层学习率规则不能覆盖视觉组。完整 Grain 断点恢复要求原分组和原配置一致。切换分组时需从模型权重开始新的优化器调度。RL 继续冻结两组，权重发布通过验证前会拒绝解冻。

消息 SFT 可用 `--freeze-vision-encoder` 冻结整个视觉塔及 merger。此项默认关闭，开启后视觉塔仍参与前向计算。在 `vision-sft` 流上可按下例设置 `image_budget`。窗口要同时容纳正文、图像标记和回答。任何一张图无法保比例放入时，整条样本会被拒绝。

```python
from titaninfra.config.data import ResolutionPolicy, StreamConfig
from titaninfra.data.multimodal.inkling2_image_budget import Inkling2ImageBudgetConfig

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

`StreamConfig.image_budget` 为可选项，默认 `None`；保持不设置时，旧流的序列化与编码不变。
目前它要求 Inkling 2 Mini `messages`、非空 `resolution_policy`、`full_sample` 打包且不截断。
`Inkling2ImageBudgetConfig` 默认边长范围为 40–4096 像素、每图最多 1,024 个视觉 token、整条样本最多 2,048 个。
边长必须在 `[40, 4096]`，token 上限必须为正数。整条样本预算包括文本、图像标记、视觉网格和回答；
若图像无法保比例并放入回答预留空间以外的剩余 prompt 预算，整条样本会被拒绝。

[Mini 训练示例](../../examples/inkling2_loop.py)使用独立家族 `inkling2_loop/Mini`。[官方快照](https://huggingface.co/thinkingmachines/Inkling-2-Mini)有 24 个物理层，第 6–17 层共享权重并固定运行三轮。每轮从同一前缀开始，后两轮通过 Q、K、V 和 MLP 四路门读取上一轮的消息。每个 token 共访问 48 层；最后计算一次交叉熵，梯度贯通三轮。`thinking_intent.effort` 控制提示中的推理强度，循环次数由权重配置确定。

先用单独的 `transformers==5.25.0` 环境运行[转换脚本](../../scripts/tools/convert_inkling2_loop.py)。它保留原始 FP32 尺度，解码前 20 层 NVFP4 和后 4 层 MXFP8 专家，输出带视觉塔、词表、模板和处理器的浮点 HF 目录。`mtp.safetensors` 是独立的辅助预测权重。转换和导出都使用与源目录分开的新目录或空目录。

```bash
hf download thinkingmachines/Inkling-2-Mini --revision 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c --local-dir /models/mini-raw
python scripts/tools/convert_inkling2_loop.py /models/mini-raw /models/mini-hf
```

### Grain 数据只读预检

维护中的 Mini 配方在从头训练、继续预训练、文本 SFT、图文 SFT 和数据预检中默认使用
`train.seq_len=32768`。布局由 `torchrun` 的总进程数推导。八进程新任务在所有序列长度下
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

Grain 使用融合 AdamW 时，`train.adamw_moment_cpu_offload_fraction` 或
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

最终报告包含实际解析的 `dp`、`dp_shard` 和 `ep`。预检不启动 `Trainer`、不加载模型权重，也不恢复 DCP 检查点。GPU 训练和专家通信须另行验证。

规范文本对话和图文对话分别转换到新的 RecordV1 目录，再用四进程 Grain 预检。多模态 Parquet/Lance 消息使用二进制图片字节（`source.type="bytes"`，`source.data` 存原始字节）；JSONL 仅支持纯文本。

```bash
python -m titaninfra.data.grain_cli convert /data/chat.jsonl /data/chat.parquet --stream-id chat.jsonl
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py sft --check-data --hf-path /models/mini-hf --data /data/chat.parquet --grain-budget-policy cumulative
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 torchrun --standalone --nproc-per-node=4 examples/inkling2_loop.py vision-sft --check-data --hf-path /models/mini-hf --data /data/vision-chat.parquet --grain-budget-policy cumulative
```

`--check-data` 仅核验 Grain 输入与预算计数。训练布局与恢复条件见 [Grain DCP 指南](#grain-dcp)。

## 4. CPT：混合文本和消息

在仓库根目录运行 `python examples/api_tour.py` 默认预览配置。[API 示例](../../examples/api_tour.py) 的 `build_config()` 返回 `(model, train, streams)`。显式传入 `--train` 才启动 CPT。`--model-dir` 同时提供 HF 初始权重和分词器。

```bash
torchrun --standalone --nproc-per-node=4 examples/api_tour.py --train --text /data/raw/pretrain.jsonl --messages /data/raw/sft.parquet --model-dir /models/Qwen3-8B --output /outputs/cpt-qwen3-8b
```

`--text` 和 `--messages` 可分别使用原始文件或完整 RecordV1 目录，也可混用。原始流 ID 依次为 `text`、`messages`。Trainer 从各包清单继承 `stream_id` 和 `split`，包目录可更名。训练组内流 ID 须唯一。相同种子和配方下要复现原始打乱顺序，执行 `grain_cli convert` 时分别传入 `--stream-id text` 和 `--stream-id messages`。

此 Grain 示例使用稠密 Qwen3、Flex 和纯 DP。CPT 使用 `qwen3/8B`，从 `/models/Qwen3-8B` 加载 HF 权重。`tokenizer_path` 指向带有效 EOS 和聊天模板的兼容快速分词器，BOS 可选。

流 ID 固定为 `text` 和 `messages`。导出时按原始流核对内容与身份，不一致立即报错。切换到导出包时只需将两路 `local` 分别指向完整的 `text.parquet` 和 `messages.jsonl` 目录。

JSONL 的 `text` 每篇追加一次 EOS，有 BOS 时仅在篇首加一次，切口不补标记。Parquet 的 `messages` 存完整对话，首尾由原生模板控制，保留自动监督和消息权重。权重乘损失分子，分母计有效标签。`proportion=0.7/0.3` 按打包行混合，显式 `steps=1000`。每步需 `8 × 4096 = 32768` 个移位后真实输入，每个累计预算都须恰好落在合法行边界，短行可能导致失败。恢复须匹配配方、预算、分词器和数据身份。

显式设置 `steps` 混流时，Grain 按需探测。若实际抽中的正权重流在该 epoch 中经探测整流都没有可用记录，规划器会停止，并报告流名、epoch 和各原因的排除计数。可据此核对该流的样本格式和编码长度。个别记录被排除、曾产出有效记录的流正常耗尽或某流尚未被抽中，都不会触发此错误。

恢复时，若旧检查点的回放锚点显示正权重流在该轮尚未产出任何行就被禁用，Grain 会拒绝恢复。请核对排除计数、原始数据和分词器设置，保留原检查点，从排除发生前已核实的检查点恢复；若配方或数据已变更，请新建任务。换轮后该状态可能已重置，还需核查先前的运行日志。

另一个有限方案是文本 `repeat=2.0`、对话 `repeat=1.0`，两流均移除 `proportion`，构造新 `TrainConfig` 时省略 `steps`，按第 3 节复核切点。

不要在一次训练中混用 `proportion`、`repeat` 和 `choose`。

## 5. 分布式策略

`ModelConfig` 提供：

- `dp_replicate`：用于 HSDP 布局的数据复制。
- `dp_shard`：FSDP 分片，`-1` 根据 mesh 自动推导。
- `tp`：Tensor Parallelism。
- `cp`：用于长序列的 Context Parallelism。
- `ep`：用于 MoE 模型的 Expert Parallelism。

Pipeline Parallelism 不在当前支持范围内。存在某个配置字段或模型能力，不代表所有 GPU/模型组合都已验证。请先用 debug 模型验证目标拓扑、tokenizer 和 checkpoint 路径。

## 6. Checkpoint 恢复

Trainer 默认在 `dump_folder/ckpt_subdir` 下查找最新 DCP checkpoint。若要从其他 checkpoint 迁移，设置：

```python
train.resume_from = "/outputs/run/checkpoints/step-1000"
```

模型、优化器、调度器和 dataloader 状态可以一起恢复。只有在明确需要部分恢复时，才使用 `exclude_from_loading`。

## 7. 导出 Hugging Face 权重

训练后可将 DCP 转成 safetensors：

```python
from titaninfra import to_hf

to_hf(
    dcp_path="/outputs/run/checkpoints/step-1000",
    output_path="/exports/qwen3-8b",
    model_name="qwen3/8B",
    hf_assets_path="/models/Qwen3-8B",
    export_dtype="bfloat16",
    max_shard_size="5GB",
)
```

如果需要从 HF 权重以 DCP 形式开始训练，使用 `from_hf(...)`。详见 [API 参考](api.md)。

## 8. 原生 RL（GRPO 与 PPO）

原生 RL 是 `titaninfra.rl` 下的独立公开 API（`from titaninfra.rl import
RLConfig, RLTrainer, RLResult, GRPOConfig, PPOConfig`）。它复用
`ModelConfig`/`TrainConfig`，但运行自己以 message 为核心的
rollout/update 运行时：同步 GRPO 或 critic-free PPO、单轮或有界多轮环境、
指令遵循 gym、on-policy DCP-save 与 age-one 流水线调度，以及
committed-barrier DCP 恢复；支持矩阵固定（`kimi_k2_7/Kimi-VL-A3B`，
TP=PP=CP=1，FSDP 之上 EP=2/4，AdamW，fp32 master/state，`kl_coef=0`，
`token_mean`，受控采样）。actor-critic PPO、多轮 expert replay、PD 分离、
超过 1 的 policy age，以及其他模型/优化器都不在本 release。

[examples/rl/](../../examples/rl/) 下的 recipe——从
[kimi_math.py](../../examples/rl/kimi_math.py) 到
[kimi_ppo.py](../../examples/rl/kimi_ppo.py) 与
[kimi_if.py](../../examples/rl/kimi_if.py)——都可安全导入并在 CPU 上构造
冻结配置；CPU 上仅支持构造配置。完整契约见 [RL 指南](rl.md)。
