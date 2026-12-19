# API 参考

[English](../en/api.md) · [README](../../README.zh-CN.md) · [配置参考](config.md)

我们为 TitanInfra 提供统一的数据转换、模型配置、训练和 checkpoint 管理 API。Pretrain、SFT 和 CPT 共用 `Trainer`。原生 RL（GRPO 与 critic-free PPO，1.3.0；actor-critic PPO，1.4.0）是 `titaninfra.rl` 下的独立公开 API——见 [RL 指南](rl.md)。

`TrainConfig.data_backend` 默认且仅支持 `"grain"`。[安装](../../README.zh-CN.md#elastic-grain)后向 `Trainer` 传入[索引数据流](data.md#elastic-grain输入预算)：纯文本为预训练，纯消息为 SFT，混合为 CPT。详见[支持的布局](training.md#grain-dcp)。

[Grain CPT 示例](../../examples/api_tour.py) 直接读取 JSONL 和 Parquet。可选的 `convert_records(text, messages, output)` 用 `read`、`write`、`convert`、`inspect` 导出并核对两个 [RecordV1 包](data.md#recordv1)。输出父目录须已存在，目标须为新目录。`name`、`tokenization.name` 可省略，摘要由库管理。流 ID 固定为 `text` 和 `messages`。导出时按原始流核对内容与身份，不一致立即报错。切换到导出包时只需将两路 `local` 分别指向完整的 `text.parquet` 和 `messages.jsonl` 目录。

## 根导出

```python
from titaninfra import (
    ModelConfig, TrainConfig, StreamConfig, PackStrategy,
    Trainer, TrainResult,
    to_hf, from_hf,
    download_hf_assets, compare_losses, diagnose_hf_checkpoint,
    get_template, list_templates, register_template,
    MoEHealthPlugin, MoEBiasSchedule,
)
```

## ModelConfig

`ModelConfig(name="qwen3/8B", ...)` 选择 `<family>/<flavor>` 及其分布式策略。

### 必填算法字段

| 字段 | 常用值 | 含义 |
|---|---|---|
| `dtype` | `"bf16"` | 前向/反向计算精度。 |
| `param_dtype` | `"fp32"` | 参数/master weight 存储精度。 |
| `attn_backend` | `"flex"` | Flex Attention 后端，是当前唯一合法后端。 |
| `attn_mask_type` | `"block_causal"` 或 `"causal"` | 文档打包掩码或标准 causal 掩码。 |
| `ac_mode` | `"none"`、`"selective"`、`"full"`、`"memory_budget"` | 激活重计算策略。 |
| `compile` | `False` | 是否启用 `torch.compile`。 |

常用可选字段包括 `dp_shard=-1`、`dp_replicate=1`、`tp=1`、`cp=1`、`ep=1`、`cpu_offload=False` 和 `kernel_impls=[]`。配置模型中虽然存在 `pp`，但 Pipeline Parallelism 不在当前支持范围内。

推荐以 `dtype="bf16"`、`param_dtype="fp32"`、`optimizer_state_dtype="fp32"` 作为混合精度起点。纯 bf16 master weight 可能丢失很小的优化器更新。

## TrainConfig

`TrainConfig` 定义优化器、学习率调度、运行时和 checkpoint 行为。

### 必填字段

```text
local_batch_size, global_batch_size, seq_len,
optimizer_name, lr, beta1, beta2, eps, weight_decay,
optimizer_state_dtype, min_lr_ratio, lr_decay_type, max_grad_norm
```

还必须显式选择 `warmup_steps` 或 `warmup_ratio` 之一。`proportion` 调度必须显式设置 `steps`；`repeat` 和 `choose` 会从数据流推导总步数。

常用可选字段包括 `ckpt_interval`、`keep_latest_k`、`resume_from`、`dump_folder`、`task_name`、`log_interval`、`seed`、`last_save_model_only` 和 `last_save_in_hf`。

## StreamConfig

每个流独立声明 Grain 数据源、tokenizer、数据类型、packing 和混合方式。

```python
StreamConfig(
    local="/data/general.jsonl",
    tokenizer_name="qwen3",
    data_type="text",
    proportion=0.7,
    pack_strategy=PackStrategy.HARD_TRUNCATE,
)
```

- `local`（必填）：本地源或完整包；指定 `remote` 时为独立可写缓存目录。
- `tokenizer_name` 和 `family`：可省略，显式设置时须与模型家族一致。分词器资产由 `TrainConfig.tokenizer_path` 提供。
- `data_type`：`"text"`（默认）或 `"messages"`。
- `remote`：可选的远程 Parquet 或 Lance 源。
- `pack_strategy`：`HARD_TRUNCATE`、`SENTENCE_BOUNDARY`、`FULL_SAMPLE` 或 `NO_PACK`。
- `proportion`、`repeat`、`choose`：互斥的混合控制；同一次训练的所有流必须使用同一种模式。
- `history_policy`：可选的逐 block 类型 history `keep`/`drop`/family 支持的 `summarize` 和 `keep_last_n`；配置在流上，而不是 sample 上。`insert_summary=True` 会用上游提供的 summary block 替换 history，且不能与 `keep_last_n` 同用。
- `add_bos_eos`：仅文本运行时选项；不要在消息流上显式设置为 `True`。

消息流默认使用 `FULL_SAMPLE`；`HARD_TRUNCATE` 会被拒绝，因为它可能切断 chat template 与 loss mask 的边界。

## PackStrategy

| 值 | 行为 |
|---|---|
| `HARD_TRUNCATE` | 固定长度 token 窗口，利用率最高，仅用于文本。 |
| `SENTENCE_BOUNDARY` | 优先在标点或句子边界切分。 |
| `FULL_SAMPLE` | 尽可能保留完整样本，是常规 SFT 选择。 |
| `NO_PACK` | 每个序列只放一个样本，进行 padding/truncation。 |

## Trainer 与 TrainResult

```python
result = Trainer(
    model=model,
    train=train,
    streams=streams,
    hf_ckpt_path="/models/Qwen3-8B",  # 可选
    task_name="my-run",               # 可选
)
```

对于 `TrainConfig + list[StreamConfig]`，`Trainer` 先校验调度与精度兼容性，再调用 TorchTitan 训练引擎。纯文本流执行 Pretrain，消息流执行 SFT，文本/消息混合流执行 CPT。

`TrainResult` 字段：

- `stage: str`
- `ckpt_dir: str`
- `steps: int`
- `model_name: str`

## RL API

原生 RL 位于独立包中，需要显式导入；根命名空间
`titaninfra` 不会 re-export RL 名称：

```python
from titaninfra.rl import RLConfig, RLTrainer, RLResult, GRPOConfig, DAPOConfig, PPOConfig, CriticConfig
```

`RLConfig` 内嵌上文所述的同一份 `ModelConfig` 与 `TrainConfig`，外加冻结的
算法（`GRPOConfig`（可选 `normalize_advantage=False`）、`DAPOConfig(name="dapo")`
Clip-Higher、critic-free `PPOConfig`，或带共享 value head 与 token
级 GAE 的 actor-critic `PPOConfig(advantage_estimator="gae",
critic=CriticConfig(...))`）、环境（单轮函数环境、同步 GRPO 下可选
`CompactionConfig` / `PartialRolloutConfig` 的有界 N 轮消息环境、RLGym、IF gym
或可选 CPU 环境 actor）、rubric（函数或组合）、
GRPO/DAPO 与 critic-free PPO 可选解耦 `tis=TISConfig(...)`（支持成对 IcePop
`mask_low` / `mask_high` 双侧掩码）、
调度（`SyncConfig`、带 age-0 DCP-save / age-1 lookahead 重叠的
`PipelinedConfig`，或带 `wait`/`drop`/`correct` 的 `AsyncConfig` 有界 FIFO 异步）、
rollout 预算、Monarch 资源、vLLM generator、权重传输
（`nccl` 全量 BF16 或 `sparse_nccl` 分片本地 BF16 delta）与稳定性门等 section。`RLTrainer(config, hf_ckpt_path=...)` 构造时无副作用；
`run()` 执行配置的调度并返回 `RLResult`（`stage`、`ckpt_dir`、`steps`、
`model_name`、`run_dir`、`manifest_path`、`final_policy_version`）。

`EvaluationConfig.seed` 默认为 `None`（非配对采样），也可显式传入非负整数（严格类型）。
此时须设置 `generator.seed`，各策略版本对同一提示、同组样本索引和轮次共享随机数。

RL 要求 `train.ckpt_interval >= 1` 且 `train.async_checkpoint="disabled"`。策略版本达到间隔整数倍、
启用 `enable_first_step_checkpoint` 时的首步和末次提交更新均保存完整 DCP 与原子 sidecar。
恢复从最近完整的一对文件集读取游标并重放后续内存更新，与评估频率无关。

支持矩阵较窄（固定 `kimi_k2_7/Kimi-VL-A3B`，TP=PP=CP=1，FSDP 之上 EP=2/4，
同步 GRPO、critic-free PPO 或 actor-critic PPO，单轮或有界多轮环境，AdamW，
fp32 master/state，`kl_coef=0`，`token_mean`，受控采样，committed-barrier
checkpoint）。CPU 上唯一支持的操作是构造和校验配置。完整契约、recipe 与
诊断见 [RL 指南](rl.md)。

## Checkpoint 转换

```python
to_hf(
    dcp_path="/outputs/run/checkpoints/step-1000",
    output_path="/exports/qwen3-8b",
    model_name="qwen3/8B",
    hf_assets_path="/models/Qwen3-8B",
    export_dtype="float16",
    max_shard_size="5GB",
)

from_hf(
    hf_path="/models/Qwen3-8B",
    output_path="/outputs/qwen3-8b-dcp",
    model_name="qwen3/8B",
)
```

`to_hf` 必须提供 `hf_assets_path`，用于 tokenizer/config 资产以及 HF index 映射。

## 资产与诊断工具

- `download_hf_assets(repo_id, local_dir="./assets/hf", asset_types="tokenizer", download_all=False, hf_token=None, additional_patterns=None) -> str`
- `compare_losses(log_dirs, labels=None, metric="loss", output_path=None, show=True) -> dict`
- `diagnose_hf_checkpoint(hf_path, model_name=None, verbose=False) -> DiagnosisResult`

## 模板与监控

- `get_template`、`list_templates`、`register_template` 管理已注册的 prompt 模板。
- `MoEHealthPlugin` 提供 MoE 专家利用率监控 hook。
- `MoEBiasSchedule(calibration_steps=0, calibration_multiplier=50.0, freeze_after=None)` 配置 expert bias 校准和可选的末期冻结。

## Grain CLI and RecordV1 API

CLI 和 Python API 均支持本地 JSONL、Parquet、Lance 和 RecordV1 包。`--dst-format` 可选 `jsonl`、`parquet` 或 `lance`。目标须为新目录。

```bash
python -m titaninfra.data.grain_cli read chat.jsonl --start 0 --count 2 --preview-chars 80
python -m titaninfra.data.grain_cli write chat.jsonl chat-copy --dst-format jsonl
python -m titaninfra.data.grain_cli convert chat.jsonl chat-bundle --dst-format parquet --check-messages --stream-id chat
python -m titaninfra.data.grain_cli inspect chat-bundle --stats --baseline chat.jsonl --baseline-stream-id chat
```

`read` 从零基序号开始预览。`write` 导出完整源。`convert --check-messages` 在导出前检查非空、兼容 Qwen3 的消息结构。`inspect --stats` 汇总原始内容；`--baseline` 跨格式按顺序比较内容和来源，不一致时退出码为 1。

```python
from titaninfra.data.grain_records import read, write, convert, inspect

rows = read("chat.jsonl", stream_id="chat")
write(rows, "chat-lance", format="lance")
convert("chat.jsonl", "chat-parquet", dst_format="parquet", stream_id="chat",
        name="chat", tokenization={"name": "qwen3"})
report = inspect("chat-parquet", baseline=rows, stats=True)
assert report.same_content and report.same_identity
```

`read` 返回索引记录。`write` 发布前回读校验数据包；`convert` 组合读取和写入。`name` 和 `tokenization` 仅作可选标签，不绑定严格的分词器指纹。

## Message 格式转换 API

完整 schema、loss/history 规则、能力矩阵、RecordV1 契约和原生编码管线见
[Message 系统完整规范](message-system.md)。

以下函数位于 `titaninfra.data.sft.message_converter`，只转换消息结构，
不负责 tokenize 或写入 RecordV1。

### `normalize_to_hf_messages`

```python
from titaninfra.data.sft.message_converter import normalize_to_hf_messages

hf_messages, weights = normalize_to_hf_messages(
    messages=rich_messages,
    system="You are a helpful assistant.",
)
```

返回 `(hf_messages, weights)`。Text/thinking block 渲染为 HF `content`，
推理文本可保留到 `reasoning_content`，`tool_use` 转为 HF `tool_calls`，
工具结果 ID 使用 `tool_call_id`。`weights` 与返回消息逐条对齐；传入的
system 会插入第一条且权重为 0。这是兼容格式转换，不是最终逐 token loss mask。

### `to_ir_messages`

```python
from titaninfra.data.sft.message_converter import to_ir_messages

rich_messages = to_ir_messages(hf_messages)
```

将 HF 或宽松格式消息转回 TitanInfra `blocks` IR。已经是 IR 的消息会保持
不变；HF `tool_calls`、`tool_call_id`、`reasoning_content` 和文本 content
会转成对应 rich block。结果可放入 SFT sample 的 `messages` 字段，再交给
`tokenize_sample`。

完整 schema、block 表、loss weight 瀑布、history policy 和 tool-loop 示例见
[Message 系统与数据格式](data.md#message-系统-schema)。
