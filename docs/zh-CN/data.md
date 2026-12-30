# 弹性数据管道与格式

[English](../en/data.md) · [README](../../README.zh-CN.md) · [Message 系统完整规范](message-system.md)

## 选择训练数据加载方式

预训练、CPT、SFT 及配套验证使用默认的 Grain，省略 `train.data_loading` 即可。
已有的 `"streaming"` 写法仍然有效。所有训练流须使用[同一种调度模式](#混合与调度)。

| 设置 | 每个进程读什么 | 如何确定预算 |
|---|---|---|
| `data_loading="streaming"`（默认） | Grain 将索引记录整理为[统一的训练行](#训练行的准备方式)。Grain 为供数 rank 自动分配加载进程。`prefetch_depth` 默认为 `2`。 | `choose` 指定通过筛选的记录数。有限配额 `choose` 或 `repeat` 省略 `steps`，由 Grain 按打包结果推导。 |
| [RL](rl.md) | 省略 `train.data_loading`。直接接收 rollout 批次，不启动 Grain 加载器或进程池。 | `environment.dataset` 和 `dataset_kwargs` 选择任务，`dataset_mode` 决定如何遍历题目。 |

使用 `proportion` 或所有训练流都不设配额时，显式指定 `steps`。
详见 [Grain 预算](#为自己的数据选择预算)和 [Kimi-VL 示例](training.md)。
迁移旧配方时，先[核对原配额语义](#混合与调度)。重新打包会影响更新边界和尾批处理。

Grain 须使用可索引的数据源和[支持的训练布局](training.md#grain-dcp)。
Grain 可以为本地文件建立索引，也可读取完整的 RecordV1 包。
下文的工具可以独立检查 Kimi-VL 数据，完整模型训练另有布局要求。

**恢复时保持原输入方式。** 保留原始数据源、分词器和随机种子。
Grain 恢复已提交的计划和游标。RL 从已提交的任务游标恢复。
旧配方须[先核验归档再迁移](training-settings.md#读取旧清单)。

**历史 `full_preload` 检查点。** 旧加载器在每个 rank 重建打包行并重放抽样。保持数据顺序、流权重、`seq_len`、
每步全局行数和模型并行布局不变。完成一次更新后，从 v2 加载器检查点恢复时
可以调整 DP 规模和 `local_batch_size`。v1 必须沿用原 `local_batch_size`。
请在原版本[同时恢复加载器和训练状态](training.md#6-checkpoint-恢复)。更改加载器名称无法转换已存游标。
将续训迁到 Grain 前，须对照原实验核验下一次抽样和更新，再保存并恢复一次。
无法证明连续性时，保留原环境供恢复，或在新目录使用新游标另开实验。

归档核验按布局分别进行。单卡 v1/v2 洗牌回放支持单条文本流，也支持多条权重均为正的文本流。
两者都要求全监督、满宽的 `no_pack` 行，源记录合计不超过 1,024 条，并提供完整训练期的原始抽样轨迹。
打包对照还要检查原来的物理行顺序。
仅凭 token 总数相同无法证明能连续训练。这些限制只适用于相应的归档核验，不限制新建 Grain 数据集。

## 端到端流程

在 [Grain 环境](../../README.zh-CN.md#elastic-grain)中，从仓库根目录检查 AIME 验证集。`--stats` 统计记录、消息和角色数量，无需加载分词器。

```bash
src=tests/fixtures/datasets/aime/sft/eval/aime.jsonl
python -m titaninfra.data.grain_cli inspect "$src" --stats
```

支持的原始文件可以直接用于训练。若要更换存储格式，可在同一终端导出 [RecordV1 数据包](#recordv1-数据包)并与原始数据比对。需要复用模型输入时，另可选择[离线准备](#离线准备)。使用导出包时，`local` 指向包含清单的完整目录。原生输入可以是单个 JSONL 或 Parquet 文件、同格式平铺目录或 Lance 表。

```bash
out=$(mktemp -d)
python -m titaninfra.data.grain_cli convert "$src" "$out/chat.parquet" --stream-id messages
python -m titaninfra.data.grain_cli inspect "$out/chat.parquet" --baseline "$src" --baseline-stream-id messages
```

为 [Kimi-VL-A3B（16B MoE）](kimi-vl-5d.md) 准备两个小训练文件，预训练读取 `text` 列，SFT 读取 `messages` 列。上面的 AIME 夹具仅用于检查记录结构，其中的思考块需要其他编码器。本例只使用下文所示的用户和助手纯文本。

```python
from titaninfra.config import StreamConfig

# 本例按 70/30 混合两路输入，固定训练步数。
text = StreamConfig(
    local="/data/text.jsonl", stream_id="text", data_type="text",
    family="kimi_vl", tokenizer_name="kimi_vl", add_bos_eos=False,
    pack_strategy="hard_truncate", proportion=0.7,
)
chat = StreamConfig(
    local="/data/chat.jsonl", stream_id="messages", data_type="messages",
    family="kimi_vl", tokenizer_name="kimi_vl", sft_mask_mode="manual",
    pack_strategy="full_sample", add_bos_eos=False, proportion=0.3,
)
streams = [text, chat]
schedule = dict(steps=1000, grain_budget_policy="cumulative", grain_end_policy="infinite")
```

支持混合 CPT 的布局可在构造 `TrainConfig` 时传入 `**schedule`。新开训练时，目标是让 `text` 和 `messages` 分别提供 70% 和 30% 的非填充输入位置。若 `chat` 先读完，立即从该流下一遍继续取数。若希望按 0.7 和 0.3 的概率抽取打包行，请显式设置 [`mix_unit="row"`](#混合与调度)。只用一路时将其比例改为 1.0。更换分词器或打包策略后，重新检查长度。损失分母统计有效标签，输入预算统计移位后的位置。

这段代码仅定义输入。训练方法和五维并行见 [Kimi-VL 指南](kimi-vl-5d.md)。Grain 可在 CPU 上检查 Kimi 数据，其完整模型 `OfflineTrainer` 有独立的[模型与并行布局限制](training.md#grain-cp-sft)。已注册的稠密 Qwen3 和 Qwen2.5 支持 Flex、全局数据并行、PP=1、关闭 MTP 的文本和无图消息训练。实验性 CP 消息路径要求完整的本地 RecordV1 包。

## Pretrain 文本输入

将下列内容保存到 `/data/text.jsonl`。读取器默认使用 `text` 字段。

```json
{"text": "Language models learn statistical structure from data."}
```

使用 `add_bos_eos=False` 统计 Kimi 原文。开启该选项前，检查分词器是否定义了 BOS 和 EOS，开启后重新统计长度。

## SFT 消息输入

**我们的 Message 系统是为训练而生的。** 它承载原生 family encoder、loss
mask、history policy、精确 token 统计和 packing 所需的信息，而不只是聊天界面
中显示的文本。

将下列内容保存到 `/data/chat.jsonl`，每行放一条完整对话。

```jsonl
{"messages":[{"role":"user","blocks":[{"type":"text","text":"2+2?"}]},{"role":"assistant","blocks":[{"type":"text","text":"4"}]}]}
```

**用 Kimi-VL-A3B-Instruct 学习推理。** 在 [SFT 示例](../assets/kimi_vl/train_sft.py) 中，将 `hf_ckpt_path` 和 `tokenizer_path` 都指向同一份 Instruct 快照。单轮纯文本对话中，助手先给出不带标签的 [ThinkingBlock](message-system.md#thinkingblock)，再给出正文。消息流设置 `family="kimi_vl_thinking_2506"`、`tokenizer_name="kimi_vl"` 和 `sft_mask_mode="manual"`。`family` 选择消息格式，初始权重仍来自 Instruct。

本例使用二值监督。如果源数据已有独立的 `reasoning_content` 和 `content`，直接映射到[单轮示例中的两个块](message-system.md#kimi-vl-单轮推理-sft)。`scripts/data/prepare_sft.py` 的 `openai-thinking` 适配器要求 `content` 以 `<think>…</think>` 开头。使用该适配器时，在每条原始记录中覆盖 `loss_config.type_overrides.thinking` 的默认值 0.5。设为 1 以监督推理，设为 0 以屏蔽推理。先检查打包后的标签和样本排除记录，再单独验证端到端训练。

### Message 系统 schema

规范 schema 定义在 `titaninfra.data.schema`，通过 `decode_sample` /
`decode_jsonl` 校验。新数据集建议使用 `blocks`；旧 `content` 和 HF 风格
字段会在 normalize 阶段兼容转换，但 rich blocks 是稳定的训练表示。

| 字段 | 含义 |
|---|---|
| `messages` | 有序的 `Message`，包含 `role`、`blocks` 和可选 `weight`、`name`、`task`。 |
| `system` | 可选顶层 system prompt，默认不参与 loss。 |
| `tools` | 工具声明，字段为 `name`、`description` 和 JSON Schema `input_schema`。 |
| `loss_config.type_overrides` | 按 block 类型设置 loss 倍率。 |
| `thinking_intent` | 样本级 `mode: on/off` 和 `effort: low/medium/high`。 |

支持的 block：

| Block | 必需内容 | 默认 loss 行为 |
|---|---|---|
| `text` | `text` | Assistant 文本参与训练；system/user/tool 文本默认屏蔽。 |
| `thinking` | `text` | 推理内容，使用同一套 weight 瀑布。 |
| `tool_use` | `id`、`name`、`input` 对象 | 与后续 `tool_result.tool_use_id` 配对。 |
| `tool_result` | `tool_use_id`、`text`，可选 `is_error` | 工具输出默认不参与 loss。 |
| `image` | `source`，例如 Parquet/Lance 中的 `{type: bytes, data: ...}` | 图像 token 不参与 loss。 |
| `history_summary` | `text`，可选 `compressed_turn_count`、`style` | 上游提供的压缩历史；normalize 不会自行生成摘要。 |

完整 tool-loop 示例：

```json
{
  "tools": [{
    "name": "search",
    "description": "Search an index",
    "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}}
  }],
  "messages": [
    {"role": "user", "blocks": [{"type": "text", "text": "Find the answer."}]},
    {"role": "assistant", "blocks": [
      {"type": "tool_use", "id": "call_1", "name": "search", "input": {"query": "TitanInfra"}}
    ]},
    {"role": "tool", "blocks": [
      {"type": "tool_result", "tool_use_id": "call_1", "text": "TitanInfra documentation"}
    ]},
    {"role": "assistant", "blocks": [{"type": "text", "text": "Use the documentation."}]}
  ]
}
```

### Loss weight 与 history

使用二值监督时，需要监督的助手回复权重设为 1，需要屏蔽的设为 0。普通交叉熵忽略移位后标为 `-100` 的位置。流的混合比例（如 0.7 和 0.3）与这些 token 权重相互独立。

编码器在打包前应用所选策略。

- **`sft_mask_mode="auto"`（默认）：** assistant 消息权重为 1，其他 role
  为 0；显式 `weight: 0` 始终生效。非零的自定义 assistant 权重会归一化为 1。
- **`sft_mask_mode="manual"`：** 编码器保留消息权重。分数权重的处理见[独立编码检查](api.md#to_ir_messages)。
- **`loss_config.type_overrides`：** family encoder 可以缩放特定 block
  类型，例如 thinking 或 tool-call segment。是否支持取决于 family，不能把它
  当作适用于所有 block 的通用倍率。

同一条消息只使用 `content` 或 `blocks` 之一。`kimi_vl` 只使用文本块。不同家族的处理规则有所区别，Qwen3 会合并同一回复的正文块，要求各块有效权重一致。

Grain `kimi_vl` 多轮纯文本支持 `message_mask.history_scope` 的 `all_assistant`、`last_user_turn`
和 `last_assistant`。上下文保留全部轮次，选中回答及其 `<|im_end|>` 继承助手消息权重（包括 0）。
提示、范围外消息和零权重目标的标签为 `-100`。此路径要求正文块倍率为 1，拒绝工具和思考配置。

在 Grain 数据处理中，`inkling2_loop` 和单轮 Kimi 设置 `StreamConfig.message_mask` 后使用 manual 监督。
助手消息权重只乘一次倍率，依次取显式 `block.weight`（包括 0）、样本 `loss_config.type_overrides`、
流 `message_mask.type_overrides`、默认 1。显式权重在 [0, 1] 内，类型倍率可大于 1，须在 float32 有限范围内。
停符继承消息权重，输入和工具返回均屏蔽。Inkling 支持 `text`、`thinking`、`tool_use`，Kimi 支持 `text`，
Thinking-2506 还支持 `thinking`。`history_scope` 保留上下文，可监督全部助手消息（`all_assistant`）、
最后一个用户之后的所有助手消息（`last_user_turn`）或最后一条助手消息（`last_assistant`）。

`block.weight` 虽然存在于 schema，但不是原生训练路径的通用开关。只有明确
支持逐 block 权重的 family 才能使用它；其他 family 会警告并忽略。直接调用
`tokenize_sample` 时还可以传入 `train_on_inputs=True`，使所有消息权重为 1；
`StreamConfig` 不提供这个开关。

消息流的历史策略在配方中设置，省略 **`StreamConfig.history_policy`** 时沿用编码器默认行为。
要按类型过滤历史内容块，需同时指定 `keep_last_n`（最近保留的助手回复轮数，至少为 1）和非空的 `per_type`。
例如，`history_policy={"keep_last_n": 1, "per_type": {"thinking": {"action": "drop"}}}`
保留最近一轮助手回复的全部内容，删除更早的思考块。未列出的类型默认使用 `keep`。
内置编码器逐块只支持 `keep` 和 `drop`，请省略 `summary_template`，不要使用 `summarize`。
要用已有摘要替换历史，设置 `history_policy={"insert_summary": True}`，并省略
`keep_last_n` 和 `per_type`。在最后一次用户提问前提供且仅提供一个 `history_summary`
块（`HistorySummaryBlock`），`text` 不能为空或仅含空白。仅 `kimi_vl`（默认 `style="system_prefix"`）和
`deepseek_v4`（需设置 `style="latest_reminder"`）支持此选项。缺少摘要或样式不受支持时，校验会失败。

### 校验与直接使用

加载本地 Kimi-VL-A3B-Thinking 分词器之前，请先审查 `tokenization_moonshot.py`，并将它和配套的 `tokenizer_config.json`、`tiktoken.model` 放在同一目录。从上文的文件里取一条纯文本对话，确认回答带有监督标签。

```python
import json
from titaninfra.data.schema import decode_sample
from titaninfra.data.sft.dispatch import tokenize_sample
from titaninfra.data.sft_utils import load_tokenizer

with open("/data/chat.jsonl", encoding="utf-8") as source:
    raw = next(source)
decode_sample(raw)
# Change the tokenizer and encoder family together when switching models.
tokenizer = load_tokenizer(
    "/models/Kimi-VL-A3B-Thinking", local_files_only=True, trust_remote_code=True,
)
encoded = tokenize_sample(json.loads(raw), tokenizer, family="kimi_vl", sft_mask_mode="manual")
valid = [i for i, label in enumerate(encoded.labels) if label != -100]
assert valid and len(valid) < len(encoded.labels)
assert encoded.loss_weights is None  # This plain reply uses binary supervision.
print(len(encoded.input_ids), len(valid))
```

工具 ID 配对错误、不支持的 block 结构、空 assistant 内容都会明确失败，
不会静默生成零 loss 样本。`thinking_intent` 作用于整个样本：`mode` 控制
推理分支；`effort` 仅 GPT-OSS 使用，其他 family 会警告并忽略。


原生 family 包括 `kimi_vl`、`qwen3`、`qwen2_5`、`llama3`、`deepseek_v3`、`deepseek_v4`、`gpt_oss` 和 `gemma4`。Encoder 决定协议标记、assistant loss、thinking/tool block 和家族专属渲染；生产训练不会回退到 Jinja 渲染。

工具调用样本把 `tools` 放在样本顶层，`tool_use.id` 与 `tool_result.tool_use_id` 配对。可选 `loss_config.type_overrides` 可以缩放或屏蔽某类 block 的 loss。

## RecordV1 数据包

`grain_cli` 和 `grain_records` 统一读写 `.jsonl`、`.parquet`、`.lance` 和完整数据包。包内包含 `manifest.json` 和 `payload/data.{jsonl,parquet,lance}`。将 `local` 指向整个目录。以下示例将对话数据导出到新目录，并按顺序核对内容和来源身份：

```bash
python -m titaninfra.data.grain_cli convert /data/chat.jsonl chat-bundle --dst-format parquet --stream-id chat
python -m titaninfra.data.grain_cli inspect chat-bundle --stats --baseline /data/chat.jsonl --baseline-stream-id chat
```

用 `convert` 无损转换存储格式。先用 `inspect --baseline` 核对内容和记录身份，再更改 `local`。可选的 `name` 和 `tokenization` 仅作数据包标签，训练仍需本地分词器资产。

### 离线准备

**功能尚在验证。** 先用 `python -m titaninfra.data.grain_cli prepare --help` 检查当前安装版本。若尚无此命令，可直接用原始输入训练。`prepare` 和 `convert` 各自独立在 CPU 上执行，无需启动训练器，也不依赖对方的输出。

若需要多次复用确定性的分词结果，可以用 `prepare`。该命令读取可信的本地 JSON 配方。可使用配置匹配的离线训练任务的 `resolved_config.json`，也可以在启动前从已有的 `TrainConfig` 和训练流列表导出。以下示例直接使用[原始对话文件](#sft-消息输入)。其中 `train` 是已有的 Qwen3 Grain `TrainConfig`，明确指定 `steps`，保留 `shuffle=False`，并让 `train.tokenizer_path` 指向本地分词器目录。省略该路径时，JSON 需提供本地 `hf_ckpt_path`。省略 `model` 时，在流中明确指定 `family` 或 `tokenizer_name`。

```python
import json
from pathlib import Path
from titaninfra.config import StreamConfig

chat = StreamConfig(
    local="/data/chat.jsonl", stream_id="chat", data_type="messages",
    family="qwen3", tokenizer_name="qwen3", pack_strategy="full_sample",
)
recipe = {"train": train.model_dump(mode="json"), "streams": [chat.model_dump(mode="json")]}
Path("recipe.json").write_text(json.dumps(recipe, ensure_ascii=False), encoding="utf-8")
```

```bash
python -m titaninfra.data.grain_cli prepare /data/chat.jsonl --recipe recipe.json --stream-id chat --prepack
```

源路径须与选中流的 `local` 一致，相对路径按命令的工作目录解析。若源是 RecordV1 数据包，两处都填写完整包目录，沿用原始流 ID。多个流共用同一来源时，用 `--stream-id` 指定目标流。训练仍从原始 `local` 读取。

`prepare` 按物理顺序读取一遍，回读核验新分片后单独发布到 `${XDG_CACHE_HOME:-/var/tmp}/titaninfra-grain-<uid>/prepared-v1`。缓存根目录须使用数据集外的绝对路径，由运行训练的同一用户写入。JSON 输出包含清单路径、校验和、记录数、分片数和字节数。训练会在此查找兼容的产物，不会自行启动离线准备。

- **记录。** 纯文本或只需准备 SFT 词元、监督信息和排除记录时，省略 `--prepack`。进程内读取和工作进程均可复用采用受支持确定性编码器的本地纯文本和无图消息。源数据检查和窗口上限仍然生效。启用分块指标或回放历史打包行时沿用原始读取路径。
- **媒体。** 离线图像元数据可描述引用和网格。Grain 在运行时读取原图并进行动态变换。视频解码仅供独立检查，Grain 训练不接收视频。
- **训练行。** 仅对本地无图 SFT 消息使用 `--prepack`，需保留 `shuffle=False`，选择 `full_sample` 或 `no_pack`，省略 `resolution_policy` 且关闭模板对齐检查。复用要求上下文长度、打包规则和有序记录片段一致。打乱顺序后，Grain 仍可复用兼容的词元，重新打包受影响的行。配额、混合、rank 分配、[训练行交付](#训练行的准备方式)和已提交游标仍由训练计划管理。
- **缺失或不兼容。** Grain 可以直接处理已核验的原始数据。更换数据源、分词器、消息模板、掩码或处理器后，如需复用，可按匹配的配方重新执行 `prepare`。
- **完整性错误。** 已发布的产物损坏或不完整、分片损坏、源身份核验失败都会中止读取。使用带 `sha256` 字段的 `resolved_config.json` 时，请保留原文件和校验值。请保留原始数据，检查存储并核验来源，隔离损坏的缓存后再重新生成。离线准备无法修复检查点不匹配。

通过[各流缓存统计](#已编码记录的缓存)中的 `offline_records` 和 `offline_rows` 核实离线记录和训练行的实际复用次数。后续命中内存中的预制行另行计数。离线准备耗时和写入字节数与启动耗时、训练吞吐分别记录。

### 两层 packing

使用标准模型配方时，沿用配方提供的注意力掩码，设置数据、批量和上下文长度即可。需要调整文档间的可见性时再显式指定 `attn_mask_type`。

`pack_strategy` 决定原始记录能否拆分，`seq_len` 限制移位后的行容量。加大行宽不会自动启用打包，也无法保证样本隔离。多个文档共用一行时，每个文档内只能看到当前及之前的位置。Flex 掩码或 Varlen 偏移量，以及其他传递序列状态的算子，都要遵守同一组文档边界。

1. **全局计划**：Grain 逐流独立打包，再按整行混合，生成有序的更新计划。含 `n` 个 token 的行移位后贡献 `n - 1` 个真实输入。
2. **训练行交付。** Grain [预制或流式生成训练行](#训练行的准备方式)时使用相同的打包规则。纯文本默认使用 `hard_truncate` 连续切分。消息流默认使用 `full_sample` 保留完整对话，拒绝 `hard_truncate`。

SFT 在打包前检查渲染并分词后的完整对话。Grain 在 `full_sample` 和 `no_pack` 下都接受最多 `seq_len + 1` 个 token，最后一个仅作预测目标。设 `seq_len=4096` 时，4,097 个 token 刚好放下。更长的对话整条丢弃，即便多出的标签不计入损失。

移位后至少要有一个标签参与监督。只要最终回答仍计入损失，就可以屏蔽较早的回复。指定样本配额前，请检查 `overlength` 和 `no_supervision` 等排除计数。请从旧配方删除已停用的 `truncate_at_last_segment`。如果保留的样本集合发生变化，请使用新的数据游标。

### 混合与调度

**新开 Grain 训练。** 先决定要固定训练步数，还是固定每条流的记录用量。
假设 A、B 两条流经过筛选后分别有 10 条和 5 条有效记录。下表每一行是一套独立配方。

| 目标 | A 流 | B 流 | `train.steps` | 全局选取结果 |
|---|---|---|---|---|
| 给定步数，控制用量占比 | `proportion=0.7` | `proportion=0.3` | 显式填写 | 两条流都可用时，按 `train.mix_unit` 指定的单位以 70/30 为目标。 |
| 每条流取固定条数 | `choose=7` | `choose=3` | 省略 | 不放回地选取 7 条和 3 条。若 B 设置 `choose=6`，因只有 5 条有效记录而报错。 |
| 按各流有效记录数的倍数取样 | `repeat=1.5` | `repeat=0.5` | 省略 | 每条流按有效记录数 N 计算 `ceil(N × repeat)`。A 取完 10 条再取 5 条，B 取 3 条。 |

所有训练流必须选用同一字段。若全部流都省略这三个字段，则等概率抽取各流的打包行，仍须显式填写 `steps`。
使用 `"input_tokens"` 时，各流都须显式填写 `proportion`。

Grain 在**筛选后、打包前**应用 `choose` 或 `repeat`。所有 DP rank 共用一份配额。
即使多条对话打包成一行，每条对话也单独计数。开启打乱后，按种子确定的顺序选取记录。
`repeat` 先取完整的遍数，再取小数部分。省略 `steps`，由打包结果推导更新步数。

请提前检查 [Grain 更新边界](#为自己的数据选择预算)。使用 `exact` 时，`drop_last` 可丢弃不足一步的尾批。
核对覆盖率时分开看入选、实际训练和丢弃的条次。填充和占位行不计入记录数。若某次更新没有监督目标，则报错。

**恢复历史 `full_preload` 实验。** 保留原配方和检查点。核对保存的游标，运行清单中有 `preload_quota.mode` 时一并核对。

- 按权重抽样（`legacy_weighted`）时，`choose` 指定打包行抽样权重，`repeat` 按打包行池确定预算。
  保留原来的取整和回绕方式。例如，预算为三行、每步两行时，可能额外抽取第四行。
- 按记录设置有限配额（`finite_records`）时，使用 v5 游标。保留配额摘要、更新步数和尾批填充信息。
  切到 Grain 前，请[核对支持的回放布局](config.md#选择训练数据加载方式)。

恢复信息存在冲突或无法确定原规则时会报错。

**新开实验沿用旧抽样权重。** 若要保留旧配方 `choose=7` 和 `choose=3` 的按行抽样概率，
改用 `proportion=0.7` 和 `proportion=0.3`，设置 `mix_unit="row"` 并显式指定 `steps`。
旧 `repeat` 配方则将各流原打包行池大小乘以对应倍数，再归一化为比例。
这样只保留目标权重。若要接着上次抽样的位置继续训练，请恢复旧实验。

#### 按比例混合的计量单位

按比例混合时，显式设置 `steps`，为每条训练流指定 `proportion` 和稳定、互不重复的 `stream_id`。至少一路权重须为正，权重为零的流不参与抽样。

**新开训练。** 预训练、CPT、纯文本 SFT 和多模态 SFT 使用以下 Grain 默认规则。

| `train.mix_unit` | 选流方式 |
|---|---|
| 省略 | 多条训练流都设置了 `proportion` 时使用 `"input_tokens"`，其他情况使用 `"row"`。 |
| `"input_tokens"` | 按移位后的非填充输入位置配比，含不计损失的上下文。 |
| `"row"` | 按种子随机抽取打包行。从头复现旧配方的按行抽样时，显式指定此值。 |

Grain 先全局选取整行，再分配给 DP rank。使用 `"input_tokens"` 时，下一行取自累计缺口（`目标占比 × 总用量 − 本流用量`）最大的可用流，并列时按配置顺序选取。填充和占位行不计入用量。单步或单个 rank 的占比可能偏离目标。打包、输入预算、损失权重和验证顺序保持不变。RL 省略此项。

**监督量单独统计。** 例如，两路抽到相同行数，每行分别有 4,096 和 1,024 个输入位置，监督目标分别为 128 和 512 个。输入占比为 80/20，监督占比为 20/80。移位后标签非 `-100` 且权重为正的位置各计一次。只修改掩码时，若通过筛选的行及其长度不变，新开训练的抽样顺序也不变。

**恢复训练。** 省略 `train.mix_unit` 时继承已保存的单位。旧游标没有该字段时沿用 `"row"`。只有历史清单和游标可恢复 `"loss_tokens"`。原加载器会沿用原计数和下次抽样位置，并在再次保存时保留该单位。显式指定该值或恢复信息冲突时，读取数据前就会报错。更换单位需启用新游标。旧 `full_preload` 配方按输入混合时使用 v4 游标。恢复时保持流顺序、比例和打乱设置不变。

固定 `steps` 且多条训练流均设置 `proportion` 时，用 `grain_end_policy="infinite"` 持续维持目标配比。选中的流读完时，当次抽样直接续读该流下一遍，其他流保留位置。累计输入量跨遍次和更新保留，即使小流先读完多遍也可继续补足份额。启用打乱时，各流按自身遍次打乱。恢复时保持流 ID 和已保存的循环方式一致。

默认 `strict` 按剩余可用流重新计算占比。用 `choose` 或 `repeat` 时省略 `mix_unit`，按[预算规则](#选择训练数据加载方式)设置预算。Grain 在 `exact` / `strict` 下拒绝不足预算的尾批。支持有限纯文本配额的训练布局可用[累计预算](#elastic-grain尾批处理)保留尾批。

**Mini 使用 Grain 和 AdamW 时**，各路都用同一阶段的本地 `inkling2_loop` 数据。文本用 `hard_truncate`、`add_bos_eos=True`，配合 `exact` / `strict`。SFT 用 `messages`、`full_sample`、`add_bos_eos=False`。例如，变长行无法恰好填满输入预算时，可在支持的 SFT 布局上使用 `cumulative` / `infinite`。Mini 的 DistMuon 仍限单流。其他要求精确填满预算的 MoE 布局也保留这一限制。

**预览混合效果。** 调用 `titaninfra.data.mix_preview` 中的 `preview_grain(make_planner, steps=20, dp=8)`。传入新建规划器的工厂函数，和训练游标分开。在 `streams` 中，按输入混合时将 `requested_share` 与 `input_share` 比较，按行混合时与 `row_share` 比较。用 `loss_share` 单独查看实际监督占比，并核对耗尽、复用、`dummy_fraction` 和 `rank_inputs`。估计值仅覆盖已规划的前几步。

多流按比例混合时，`mix_deviation_pp` 表示实际占比减去归一化目标占比，单位为百分点。单流、缺少目标或计数以及按监督量混合的历史实验均无此值。

使用有限配额时，`requested_share` 为 `None`。先对照有效记录数 `admitted_records` 与入选条次 `selected_occurrences`，
再查看 `occurrences` 下的已训练 `trained`、待处理 `pending` 和丢弃 `dropped` 条次。
单独核对末步的占位数。

#### 每条流需要训练多少遍？

rank 0 在启动时和训练结束后各打印一张表。打开 `run.json`，查看 `stream_exposure.start` 和 `stream_exposure.finish`。每份报告的 `streams` 按 `stream_id` 列出各流数据，`warnings` 汇总警告。报告复用加载器已有信息，无需额外扫描全量数据、添加配置或启用 W&B。

例如，计划训练 1,000 亿个输入位置，其中一路占 5%，每遍有 1 亿个可用输入位置，则该流需要 **50 遍**。Grain 使用 `strict` 时这一路只能读一遍，耗尽后其余流可能分摊它的份额。各路都设置显式占比并使用 `infinite` 时，小流可以读满 50 遍，同时大流可能还在读第一遍。

| 核对项 | 各流字段的含义 |
|---|---|
| 目标 | 先看计量单位 `unit`。全程目标量 `planned` 除以每遍可用容量 `capacity`，得到所需遍数 `required_passes`。按比例混合时，`share` 是归一化后的权重。 |
| 可行性 | 对照 `required_passes` 与耗尽策略 `policy` 下可达到的遍数 `achievable_passes`。`first_exhaustion` 是首次耗尽的步号，从 1 开始。`expected_reuse` 是首遍之后预计重复使用的量，单位仍为 `unit`。 |
| 进度 | 续训时 `committed` 已包含恢复前的用量。剩余量 `remaining` 已扣除提交量和已知的丢弃量 `dropped`。`committed_passes` 表示有效训练遍数。预取、失败更新和占位行均不计入。 |

使用有限配额时，`unit` 为 `occurrences`。`capacity` 统计通过筛选的记录数，
`quota` 保留原始 `choose` 或 `repeat`，`planned` 统计取整后的所有入选条次，含被丢弃的尾批。
完整训练条次除以 `planned` 得到覆盖率 `coverage`，除以 `capacity` 得到有效遍数 `committed_passes`。
旧预加载实验的打包行池进度与记录覆盖率分开统计。

表中 `~` 标记估计值，按有限样本估算时可查 `sample_size`。`unknown`（JSON 中为 `null`）表示已有信息无法确定该值，不能按零计算。若无法推算可达到的遍数，`strict` 或 `drop_last` 下显示的 `at most 1` 仅表示上限。

启用[分流监控](training-settings.md#比较各数据流的损失)后，`input_ratio_stream/{s}` 和 `ratio_stream/{s}` 分别显示每个训练窗口的输入和监督占比。按比例抽样时，Grain 的 `data_epoch_stream/{s}` 和 `source_passes` 用跨轮累计完整处理的记录数（含被过滤的记录）除以原始记录数。使用有限配额 `choose` 或 `repeat` 时，`data_epoch_stream/{s}` 用已提交训练的记录条次除以准入后的可用记录数。被过滤的记录不计入分子或分母，尚未处理完整的记录和预取的行也不增加进度。旧预加载实验按权重抽样时，进度按打包行池的遍历情况统计。

### 分布式数据分片

一份已建索引的文件可供多个 rank 读取。所有读取进程使用同一快照，JSONL、Parquet 和 Lance 各自单独建流。文件或片段数与过滤后的可用行数和 token 数分开统计。

Grain 将全局计划中的行分组分配到各 DP rank，兼顾输入量和计算量。空槽用真实输入数和有效标签数均为零的占位行补齐。引擎逐 rank 核对实际计数与计划，只有确认更新后才推进已提交游标。

## Checkpoint 与恢复

DCP resume 可以恢复模型、优化器、LR scheduler、训练状态和 dataloader 状态。默认从 `dump_folder/ckpt_subdir` 查找最新 checkpoint；`resume_from` 可以选择其他路径用于迁移。只有在明确需要时，才通过 `exclude_from_loading` 排除受支持的状态类别。

## 测试夹具

公开分支不跟踪可下载的 tokenizer 文件。通过以下命令生成测试素材：

```bash
python tests/fixtures/tokenizers/download_all.py
# Or download just the Instruct tokenizer fixture:
python tests/fixtures/tokenizers/download_all.py kimi_vl
```

`kimi_vl` 测试夹具固定使用 **Instruct** 版本，[训练教程](training.md)使用 **Thinking** 检查点。即使两者都采用 `kimi_vl` 编码器，也要使用与训练或评测权重配套的分词器。

`HF_ENDPOINT` 可以覆盖下载端点。部分上游仓库需要访问授权或可能不可用，这些外部 fixture 是集成测试前提，不是随仓库分发的模型权重。单元测试需要的小型合成数据集保留在 `tests/fixtures/`。

## Elastic Grain：输入预算

Grain 的训练、验证和占位行使用本地分词器的 `pad_token_id`，未定义时回退到 0。

Kimi 分词统计开启首尾标记时要求同时提供 BOS 和 EOS。上文的原文流关闭了标记，统计时请传 `--no-bos-eos`。文档内部的切分点不算新的文档边界。

`shuffle_seed` 独立于训练用的 `seed`，在 `"row"` 模式下，即使 `shuffle=False`，也会控制打包行抽样顺序。对于有限的 `choose` 和 `repeat` 配方，Grain 按快照和配方探测原始文本或消息。rank 0 在单写者 POSIX 文件系统上原子发布 `<实际 dump_folder>/grain-metadata/<key>.jsonl`。该私有目录需与数据源、媒体和远程文件缓存分开。文件包含出现实例和业务 ID、长度、标签计数、切点、摘要和排除原因，每条描述符上限为 16 MiB。

启动和恢复仍需校验数据源完整性，完整重放选择和打包，并在内存中保留紧凑描述符。命中时规划阶段跳过全量分词。各 rank 仍会按计划核对分配到的记录，复用兼容的[离线输入](#离线准备)或按需编码。快照、分词器、处理代码、流配置、序列长度或打乱参数的变化可能导致未命中。文件缺失会自动重建；文件损坏时先停止任务、检查存储并移走对应 JSONL，再重试。I/O 错误会中止规划。该缓存可重建，独立于 DCP、DP 规模和工作进程数。显式步数的流式训练与验证各自有界读取，不生成此类文件。

Grain 读取本地 JSONL、Parquet 和 Lance。JSONL 仅承载纯文本上下文；配置 `resolution_policy` 的多模态流必须使用 Parquet 或 Lance 的二进制列（`images` 为 binary 或 `media.media_bytes` 为 binary，`messages` 图片块用二进制 `source.type="bytes"`）。JSONL 中含多模态媒体的行会在解码前被直接拒绝并给出可读诊断。[Mini 只读预检](training.md#inkling-2-mini) 通过 Parquet 或 Lance 读取多模态消息。训练前须核对模型[支持的 Grain 布局](training.md#grain-dcp)和图像处理规则。使用 Python 3.12+ 和 `grain==0.2.19`。恢复训练时需要能访问同一份数据快照、分词器和媒体文件。读取远程数据时，另设可写缓存目录。

按[安装说明](../../README.zh-CN.md#elastic-grain)准备独立环境。`local` 指向单个 `.jsonl` 或 `.parquet` 文件、同格式平铺目录或 `.lance` 表；可选 `split` 为单层子目录。`text_key` 指向字符串，`messages_key` 指向 JSON 字符串或含 `role` 的结构体列表，可保留 `id`、`system`、`tools`。Lance 适配器可处理 `text_segments`、`image_positions` 和 `images` 或 `image_refs`。远程源用 `remote` 和环境凭据，`local` 改为独立可写缓存，`cache_limit` 默认 1 GiB。保留原始文件及 Lance 版本；快照漂移或读取错误需修复后重试。

### 训练行的准备方式

Grain 共用一套取样计划、训练行构建和组批逻辑。两种交付方式提供相同的 token ID、标签、位置、掩码和损失权重。规划器负责行顺序、DP 分配和已提交的游标。运行时会按流选择交付方式，配方中无需选择。

**加载进程。** 启动时，负责供数的 rank 根据本地任务、分配到的 CPU 核心和可用主机内存，分别确定分词池和图像解码池的进程数。CPU 或内存不足时会缩小进程池，必要时改为在训练进程内加载。仅接收批次的 rank 不启动进程池。

启动后可在 `grain.physical.worker_pools[rank]` 查看各池的进程数、CPU 编号和分配原因。仅凭历史记录中的进程上限无法确定实际进程数。重启时重新核对资源，保留已提交的游标。

- **流式交付**按有界窗口生成训练行。独立进程加载、打乱顺序、远程文件、图像处理、验证和单遍训练通常走这条路径。
- **预制训练行**可将编码结果确定的本地 SFT 消息按原顺序准备一整遍，后续按索引复用。当前要求本机和加载器进程组均只有一个 rank，由 Grain 选用训练进程内加载，保留 `shuffle=False`，使用 `full_sample` 或 `no_pack`，无媒体输入和模板校验。启用分块指标或回放历史打包行时继续流式交付。训练计划还须表明有重复读取的需求，例如在 `strict` 下使用整数 `repeat >= 2`，或在 `infinite` 下该流的预计输入量超过按满宽计算的整遍容量。

单卡在训练进程内顺序读取单条本地文本流时，`infinite` 下的 `hard_truncate` 和 `sentence_boundary` 可以复用训练行。第一遍流式读取，第二遍随正常交付收集训练行，核验完整覆盖后才按索引复用，无需额外扫描。行内跨遍次、记录需实时处理或内存不足时继续流式交付。

消息流按每条记录最多一个填充后的完整行估算，并预留编码内容和元数据空间。长文本可占多行，文本流按计划的 token 预算设定上限。扣除在途任务占用后，再按主机与 cgroup 的可用内存核对每条流的预算和实际占用。预算下降时可释放预制行，游标保持不变。源数据完整性错误仍会中止读取。重启时重新判断能否预制，检查点不保存训练行缓存或交付方式。

内部规划窗口默认为 16 条记录。`prefetch_depth` 控制每个供数 rank 在单步内的并发窗口数，默认 2，范围为 1–64。解码池的大小与跨步预取由 Grain 分别确定。每个窗口单独限制字节数和像素数，加深预取可能压缩可复用的内存空间。[设备传输上限](config.md#验证数据加载与-checkpoint) `grain_device_memory_budget` 按每个 rank 每步计算。`cache_limit` 仅控制远程文件占用的本地磁盘缓存。

文本和消息训练中，如果所有 rank 的布局都支持跨步预取且工作进程池已启用，Grain 可以在训练当前步的同时准备下一步。条件不满足时同步供数。运行清单中的 `step_lookahead` 记录实际生效值（0 或 1）。断点只保存已提交的游标，恢复时会重新准备尚未提交的数据，避免跳过样本。

### 已编码记录的缓存

主机内存充足时，Grain 自动复用编码结果确定的本地纯文本和无图 SFT 消息。工作进程在共享预算内按需缓存，空间不足时淘汰旧记录。命中后仍会检查源数据完整性。远程数据、实时图像处理或模板校验可能需要重新编码。

使用 `choose` 或 `repeat <= 1` 时，工作进程跳过长期缓存。使用 `repeat > 1` 时，从第一遍起就可以保留符合条件的记录。固定步数的纯文本训练进入下一轮后才开始保留记录。符合条件的消息也可以在规划和交付时复用同一次编码。

在各 rank 上查看 `loader.worker_stats["cache"][stream_id]`。`coverage` 表示本地读取器当前对源记录的覆盖情况，分别为全部（`full`）、部分（`partial`）或没有保留（`none`）。对照缓存记录数 `records` 和源记录数 `source_records`，再看原因 `reason`、常驻字节数 `resident_bytes`、命中次数 `hits`、未命中次数 `misses` 和淘汰次数 `evictions`。预算下降时，`pending_eviction_bytes` 表示等待工作进程下次接收任务时释放的字节数。

另看训练行交付方式 `materialization`（`streaming` 或 `preload`）及原因 `materialization_reason`。`prepared_rows` 和 `prepared_bytes` 分别表示当前预制的行数和字节数。`row_hits` 和 `row_evictions` 记录训练行命中和淘汰次数。即使编码记录的 `coverage="none"`，也可能正在复用预制行。仅凭这些计数无法判断吞吐收益。

启用训练指标后，rank 0 在训练结束时记录一次 `DATA_PIPELINE_STATS`。有校准阶段时分别查看 `calibration` 和 `main`。日志只反映 rank 0 的本地读取情况。

缓存内容不影响抽样、打包、监督或已提交的游标。恢复时可以使用空缓存，仍须保留相同的数据快照和分词器。磁盘上的规划元数据和 RL rollout 交付独立运行。

### Kimi-VL 图像预处理

`kimi_vl` 和 `kimi_vl_thinking_2506` 图像流可设置 [`resolution_policy=ResolutionPolicy()`](config.md#嵌套数据流选项)。省略该配置时只读取文本。

- **默认网格。** 补齐前先统计完整的 14×14 像素图像块。超过 4,096 块时，使用双三次插值缩小 RGB 图像。然后在右侧和底部补齐，使宽高均为 28 像素的整数倍。网格每边须少于 512 块，补齐后的总块数可以超过 4,096。
- **可选图像预算。** 使用手动掩码的 `messages` 流可在默认网格下设置 [`image_budget`](config.md#嵌套数据流选项)。Grain 先为正文、标记和完整回答预留位置，再按补齐后的网格核算单图和整组视觉 token 数。图像顺序和宽高比保持不变，任一张图放不下时排除整条样本。
- **自定义限制。** 下例的 `min_pixels=1` 沿用原来的按面积缩放规则。在标准的 2×2 合并设置下，底层 `preprocess_image` 对自定义限制返回 `uint8`，默认网格则返回归一化的 FP32 数据。两种情况下，Grain 按 `(pixel / 255 - 0.5) / 0.5` 归一化，向模型提供 FP32 图像块。

**图像预处理变更后恢复训练。** 请重新计算图像 token 数并重新规划打包。Grain 的 Kimi-VL 图像流无论使用默认值还是自定义限制，都需重建游标。

历史 `full_preload` 实验按行抽样且没有有限记录配额时，只要包含采用默认网格的 Kimi-VL 图像流，
就要求 v3 游标中的数据流位置和网格规则匹配，更早的游标会被拒绝。仅使用自定义限制时仍采用 v2，但像素数值范围已有变化。
有限记录配额使用 v5 游标，也会核验图像预处理规则。打乱顺序的 v3 图像实验和包含填充的 Kimi-VL 图像行请在原版本续训。
详见[图像回放要求](config.md#选择训练数据加载方式)。

**Kimi-VL-A3B-Thinking-2506 CPU 数据验证。** 在 Grain 测试环境的仓库根目录执行下方命令，替换为包含 `tiktoken.model`、`tokenizer_config.json` 和 `tokenization_moonshot.py` 的受信本地目录（会执行其中的 Python 代码）。测试覆盖 JSONL、Parquet、Lance 转换、纯文本消息，以及底层 GrainLoader 的纯文本和交错 PNG 图文预训练跨格式恢复（外部 `image_refs` 包）。Grain 消息入口支持一轮用户 PNG 图像块（Parquet/Lance 中使用二进制 `source.type="bytes"`）与助手纯文本回复；独立 Kimi 编码器仍只接受文本。官方像素处理等价性与 Kimi 模型训练需独立验证。

[Thinking-2506](https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking-2506/tree/aa1730989e7558695b44ee493623e03bd325a994) 单轮 Grain 消息显式设置 `family="kimi_vl_thinking_2506"`、`full_sample` 和 `manual`。助手 `thinking`（可选）与 `text` 分块提供。思考内容及 `◁think▷…◁/think▷` 使用 `thinking_scale`，正文与结束标记权重为 1。设为 0 时，思考内容和标记保留在输入中，标签设为 -100，不计入损失分母。纯文本省略 `resolution_policy`。

以下 Thinking-2506 示例单独检查 Grain 数据处理。单轮 `manual` 模式下，助手消息权重默认 1，乘以显式块权重；思考块与标记缺省取 `thinking_scale`，正文块缺省取 1。`<|im_end|>` 继承消息权重。权重须在 [0,1]，零权重、提示和图片不计入分母。不同权重之间须有稳定的 token 边界。

使用 `messages` 中的 `user` 和 `assistant` 两条消息，均用 `blocks`。用户的 `text` 块可与二进制 `image` 块（`{"type":"image","source":{"type":"bytes","data":...}}`）交错；JSONL 仅承载纯文本，不能携带多模态行。助手使用一个 `text` 块，可在前面添加一个 `thinking` 块。底层配置示例：

```python
from titaninfra.config import ResolutionPolicy, StreamConfig
stream = StreamConfig(local="chat.parquet", stream_id="kimi",
                      family="kimi_vl_thinking_2506", thinking_scale=0.25,
                      data_type="messages", pack_strategy="full_sample", sft_mask_mode="manual",
                      resolution_policy=ResolutionPolicy(min_pixels=1))
```

```bash
KIMI_VL_TOKENIZER_DIR=/path/to/Kimi-VL-A3B-Thinking-2506 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_grain_kimi_pipeline.py
```

### Elastic Grain JSONL

做有限配额的数据检查时，将两路的 `proportion` 一起改为 `repeat=1.0`。下面沿用前文的两个文件，显式指定 Kimi 分词器和消息家族，便于复核长度。

```python
from titaninfra.config import StreamConfig

pretrain = StreamConfig(
    local="/data/text.jsonl", stream_id="text", family="kimi_vl", tokenizer_name="kimi_vl",
    data_type="text", pack_strategy="hard_truncate", add_bos_eos=False,
    repeat=1.0,
)
sft = StreamConfig(
    local="/data/chat.jsonl", stream_id="messages",
    family="kimi_vl", tokenizer_name="kimi_vl", sft_mask_mode="manual",
    data_type="messages", add_bos_eos=False,
    pack_strategy="full_sample",
    repeat=1.0,
)
```

在 Grain 支持的训练配方中，使用有限配额时省略 `steps`。按打包结果核对 `seq_len`、输入预算和[尾批策略](#elastic-grain尾批处理)。使用 `exact` 时，默认的 `strict` 要求尾批对齐。

- **本地只读**：省略 `remote`。`local` 指向一个 `.jsonl` 文件或按文件名排序的同格式平铺目录。也可用 `local="tests/fixtures/datasets/aime/sft", split="train"`。远端缓存仅支持 Parquet 和 Lance。
- **打开与恢复**：逐行校验并为每个文件重建绑定文件大小和 SHA-256 的内存索引（64 位字节偏移）。不在源目录写文件。读取前后检查快照漂移。每行须为一个 UTF-8 JSON 对象，含行尾最多 16 MiB。空行、任意层级重复键、非有限数和经 Python float 往返丢失精度的小数会报错。顶层字段名并集最多 65,536 个。
- **读取预算**：每个窗口最多请求 1,024 行。`max_bytes` 按投影前的完整行字节数计算，重复请求逐次计入，与训练的 token 预算分开。

### RecordV1

CPT 前用 `read`、`write`、`convert`、`inspect` 检查两路数据。保留各自的流 ID（`text` 和 `messages`），在现有目录下选择新的目标路径，同时比对内容与来源身份。转换后将 `local` 指向完整包目录。

[静态数学任务](rl.md#recordv1-rl)

从仓库根目录打开本地 JSONL 或 Parquet 单文件、同格式平铺目录或 `.lance` 表。省略 `format` 时自动识别。视图直接读取原始记录，不过滤或分词。`rows[i].payload` 保留字段顺序、缺失与 null 的区别和内嵌字节。支持 null、布尔、整数、有限浮点数、字符串、字节、列表和字符串键对象。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from titaninfra.data.grain_records import convert, inspect, read, write

rows = read("tests/fixtures/datasets/aime/sft", "jsonl", split="train", stream_id="aime")
assert [r.ordinal for r in rows.take([2, 0, 2])] == [2, 0, 2]
with TemporaryDirectory() as tmp:
    first = Path(tmp) / "first.parquet"
    second = Path(tmp) / "second"
    m = write(rows, first, batch_size=8, name="demo")
    n = convert(first, second, dst_format="lance")
    report = inspect(second, baseline=rows)
    assert report.same_identity and report.same_content
    assert n.name == m.name == report.name == "demo"
    print(n.count, n.accepted, n.written, n.read_back, n.excluded, n.pending)
```

`write` 接收 `read` 返回的完整非空视图，`convert` 也支持同格式重写。目标是新目录，父目录须已存在。用 `.jsonl`、`.parquet` 或 `.lance` 后缀指定格式，或为无后缀目录显式传入 `format`（转换用 `dst_format`）。先在同一文件系统分批写入，再独立逐条回读核对，最后在 Linux 或 macOS 上原子重命名，拒绝覆盖。保留整个目录（`manifest.json` 和 `payload/`），向 `read`、`inspect` 或 `convert` 传目录路径以保留原始身份。

`m.encoding == "native"` 时，符合训练字段约定的数据可用 `m.data_path` 接入 `IndexedSource`；直接读取内层文件会建立新身份。异构列使用有序键及可逆值列表，含字节的 JSONL 使用字符串转义和 Base64，均需通过目录解码。拒绝超出读取预算或 JSONL 行上限的输出。

`rows.batches()` 和 `inspect` 默认每个源每窗口 32 条、256 MiB（`max_bytes`，受底层分组限制）。`inspect` 按序扫描，身份还绑定首次导入的快照 ID、从零开始的序号、分区和流。不同路径独立导入的副本可出现 `same_content=True`、`same_identity=False`。比较不同分区或流时，传入两个视图。`ordinal` 和 `field` 优先定位首处字段或数量差异；内容一致时定位身份差异。

本地 Grain 文本与消息流将 `StreamConfig.local` 指向完整包目录时，训练、验证和恢复从 manifest 继承省略的 `stream_id` 和 `split`。显式值必须匹配。即使目录不同，组内 ID 也必须唯一。`convert` 默认 ID 为 `"default"`，转换多条流时请分别指定不同 ID。原始文件仍默认使用本地路径末段作为 ID。打开时逐批扫描并校验有序记录。

`read`、`write`、`convert`、`inspect` 可选传 `name="demo"` 和 `tokenization={"name": "moonshotai/Kimi-VL-A3B-Thinking"}`（CLI 用 `--name demo --tokenization moonshotai/Kimi-VL-A3B-Thinking`）。名称须为非空白字符串，逐项覆盖，省略则继承。读取和检查只影响视图或报告，写入和转换会保存到新目录。原始输入和旧 bundle 可缺省两项，转换不会猜测分词器。可编辑 `manifest.json` 顶层的这两个标签后重新打开目录，无需更新散列。标签不影响身份、比较结果或样本中的同名字段。

#### SFT 格式适配

已有规范 `messages` 时直接使用 [RecordV1 转换](#recordv1-cli)。原始格式使用 `prepare_sft.py` 并选择对应的适配器。两种方式均写入新的 `.jsonl`、`.parquet` 或 `.lance` 包目录。在仓库根目录运行：

```bash
set -e
work=$(mktemp -d)
printf '%s\n' '{"id":1,"messages":[{"role":"user","content":"2+2?"},{"role":"assistant","content":"<think>Add.</think>4","weight":0.75}],"loss_config":{"type_overrides":{"thinking":0}}}' > "$work/raw.jsonl"
python scripts/data/prepare_sft.py --format openai-thinking --input "$work/raw.jsonl" --output "$work/chat.parquet" --stream-id messages
python -m titaninfra.data.grain_cli inspect "$work/chat.parquet" --stats
```

- `alpaca`：`instruction` 或 `prompt`、可选上下文 `input` 和答案 `output`。
- `qa`：问题取 `question`/`input`/`prompt`/`instruction`，答案取 `answer`/`response`/`output`/`solution`。`qa-system` 还可前置 `system`/`context`/`system_prompt`。
- `sharegpt`：`conversations` 中使用 `from`/`value`（`human` → `user`，`gpt` → `assistant`）。`sharegpt-alt` 也接受成对的 `role`/`content`。
- `freetext`：从 `content` 解析 `Speaker: text` 段落，合并相邻同角色轮次。
- `openai-thinking`：`messages` 中使用 `role` 和字符串 `content`，原始轮次保存到 `source_messages`。助手若含思考标签，须以一段 `<think>…</think>` 开头并紧跟非空答案。适配器拆分思考块和回答块。已有 `loss_config.type_overrides` 按键优先于默认思考倍率 `0.5`。本例设零屏蔽思考。助手权重 `0.75` 仅演示格式转换保留字段，请勿把此记录放入普通 Kimi-VL 训练流。

ShareGPT 和 OpenAI 均保留 [0, 1] 内的逐消息权重。顶层 `weight`、非法损失设置、轮次格式错误或字段冲突（OpenAI 已有 `source_messages`，其他格式已有 `messages`）会导致命令失败。已有目标不会被覆盖。

未生成消息（`incomplete_dialogue`）或缺少用户或助手角色（`missing_role`）时排除该行。stderr 给出流 ID、从零开始的源记录序号和原因。全部排除时报错。检查 stdout 的 `reasons`、`excluded`、`pending`，对照 `accepted`、`written` 和 `read_back`。Grain 训练流的 `local` 指向完整 `chat.parquet` 目录，设置 `data_type="messages"` 和 `stream_id="messages"`。

#### MATH-500

在仓库根目录运行。默认读取 `tests/fixtures/datasets/math500.jsonl`，可用 `--input` 指定原始 JSONL。仅用于独立评测，勿混入常规训练流。保留所有原字段与顺序，`problem` 原样作为 user，`solution` 原样作为 assistant，不添加提示或思考。默认使用文本块；`--hf` 改用 `content` 字符串。两种模式的来源身份独立，同一快照和模式可导出到新的 `.jsonl`、`.parquet` 或 `.lance` 完整包目录。

```bash
python scripts/eval/convert_math500.py --output /data/math500.parquet --stream-id math500
python -m titaninfra.data.grain_cli inspect /data/math500.parquet --stats
```

#### UltraData Math

`scripts/ultradata/convert_math.py` 将 `content` 中的对话规范化为消息。例如先写 `Student: question`，空一行再写 `Tutor: answer`。说话人标签位于开头或 `\n\n` 之后，以 ASCII 大写字母开头，含一至四个单词，冒号后须有空白。解析器去除 `**…**` 加粗标记，去掉每轮正文两端的空白并跳过空轮次。

不同说话人按首次出现顺序依次分配 `user`、`assistant`、`user` 等角色，同一说话人的角色固定。相邻同角色轮次合并为一个文本块，正文以 `\n\n` 连接。

用 `--input` 和 `--output` 替代旧的两个位置参数。输入可为本地 JSONL、Parquet、Lance 或完整 RecordV1 包。目标须为源路径之外尚不存在的目录，后缀为 `.jsonl`、`.parquet` 或 `.lance`。在目标父目录为临时 JSONL 预留空间。

```bash
python scripts/ultradata/convert_math.py --input /data/math.parquet --output /data/dialogue.lance --stream-id math-dialogue
python -m titaninfra.data.grain_cli inspect /data/dialogue.lance --stats
```

按源顺序保留通过的行，新增 `messages`，保留原始 `content`、已有的 `uid` 和其他兼容 JSON 的业务列。若已有 `messages`、`content` 缺失或类型不是字符串，或保留字段无法序列化为严格 JSON，整次转换失败。

空白字符串（`empty_content`）、非空轮次不足两轮或合并后消息不足两条（`insufficient_dialogue`）会被排除。保存 stderr，按流 ID、从零开始的源记录 `ordinal` 和原因追溯。全部排除时命令失败。成功时 stdout 报告 `count`（输入行数）、`messages`、`accepted`、`written`、`read_back`、`excluded`、`pending`、`reasons` 和 `stream_id`。

规范化来源由原始快照和 `ultradata/math-dialogue-v1` 确定。使用同一快照和流 ID 分别导出三种格式，可跨包核对 `same_content` 和 `same_identity`。Grain 训练流设置 `local="/data/dialogue.lance"`、`stream_id="math-dialogue"`（CLI 默认值）和 `data_type="messages"`。

#### FSB v1 think

原始 JSONL 中的 `messages[].content` 为字符串时，使用下方的 `prepare_fsb.py`。如果消息已使用规范化的 `blocks`，直接运行 `python -m titaninfra.data.grain_cli convert /data/blocks.jsonl /data/fsb.parquet --stream-id fsb`。按输入格式二选一，输出到新包目录。

Grain 会检查 JSONL 的数值精度和行长。规范化身份由原始快照和 `fsb-v1-think/normalize-v1` 共同决定。跨格式对照时使用同一来源。对于含有思考块的单轮用户和助手 FSB 对话，保留这些块，另用 `kimi_vl_thinking_2506` 和配套分词器。

在仓库根目录将原始 UTF-8 JSONL 规范化为新包。每行 `messages` 中的消息只含 `role` 和字符串 `content`（system/user/assistant），须含用户提问且以助手正文结束。脚本清除已知异模型标记，将助手开头的 `<think>...</think>` 和后续正文拆成块，保留顶层字段。错误按流和零基行号报告。已分块数据直接使用下方无损转换。

```bash
python scripts/data/prepare_fsb.py --input /data/fsb_v1_think.jsonl --output /data/fsb.parquet --stream-id fsb
python -m titaninfra.data.grain_cli inspect /data/fsb.parquet --stats
```

给临时规范化 JSONL 预留空间。读取整个包目录，才能从清单中继承 `stream_id` 和 `split`。将下方 Thinking-2506 命令的输入换为 `/data/fsb.parquet`，核对接收和排除的数量。不含思考块的纯文本对话可跳过这一步。

#### Grain 文档分词统计

`inspect --stats` 只统计原始结构。以下命令使用本地分词器与原生 Grain 文档路径，只读扫描 JSONL、Parquet、Lance 或完整包。仅对已审查的 Kimi 分词器使用 `--trust-local-code`。

```bash
# Keep the text marker policy aligned with add_bos_eos=False.
tok=/models/Kimi-VL-A3B-Thinking
python -m titaninfra.data.grain_token_stats /data/text.jsonl --family kimi_vl \
  --tokenizer "$tok" --trust-local-code --seq-len 4096 --no-bos-eos
# When changing seq_len, check the exclusion reasons for complete replies.
python -m titaninfra.data.grain_token_stats /data/chat.jsonl --family kimi_vl \
  --tokenizer "$tok" --trust-local-code --seq-len 4096 --data-type messages --sft-mask-mode manual
# Optional reasoning and vision checks require their own assets.
python -m titaninfra.data.grain_token_stats /data/chat.parquet --data-type messages --family kimi_vl_thinking_2506 --tokenizer /models/Kimi-VL-A3B-Thinking-2506 --trust-local-code --seq-len 4096 --message-mask '{"history_scope":"all_assistant","type_overrides":{}}'
python -m titaninfra.data.grain_token_stats /data/chat.jsonl --family inkling2_loop --tokenizer /models/Mini --seq-len 4096 --data-type messages --vision
```

Kimi-VL Thinking 的前两条命令共用分词器目录。修改 `--seq-len` 后，查看 `reasons` 中有多少完整对话因超长而被排除。最后两条可选命令使用不同的模型和输入。

Mini（`--family inkling2_loop`）纯文本无 BOS，每篇追加一次 EOS（200006）。`--no-bos-eos` 统计原文。Mini 和 Kimi-VL 图文消息使用 `--data-type messages --vision`。可用 `--image-budget` 传入 JSON 预算，再用 `--image-budget-audit` 指定新的 JSONL 文件，记录已接收样本的图像处理结果。仅 Mini 图文模式汇总 `images` 和 `image_tokens`。移位前有效标签数与实际 batch 移位后的标签数、损失权重之和是不同口径。

Thinking-2506 消息的 Grain 训练和统计共用 `StreamConfig` 默认值 `manual` 和 `message_mask={}`，只显式指定 `manual` 也适用。样本 `loss_config.type_overrides` 优先于流默认值。显式 `auto` 会报错。显式 `thinking_scale`（包括 0）选择无 mask 的旧 manual 路径，与显式 mask 互斥；此时非空 `loss_config` 的样本按 `invalid_messages` 排除。报告列出解析后的 `message_mask`、`sft_mask_mode` 和 `thinking_scale`。

消息使用 `full_sample` 保留完整对话。核对 `count = accepted + excluded + pending`。`encoded_tokens`、`valid_labels`（标签非 -100）和 `max_length` 在打包、移位和填充前统计接收的文档。`--batch-size` 与 `--max-bytes` 限制读取窗口，不改变优化器批量。

#### RecordV1 CLI

只读概览：`python -m titaninfra.data.grain_cli inspect /data/chat.jsonl --stats` 或 `inspect(path, stats=True).stats`。支持原始 JSONL、Parquet、Lance 和完整转换包。外部图片使用 `--media-root`。`count` 为总行数；`text_rows` 为纯文本行，`message_rows` 为对话行，`messages`、`roles`、`user_turns` 分别统计消息、角色和 user 消息。`image_rows` 可与对话行重叠；`images` 按图片块或顶层图片列表计次，重复引用逐次计入。`other_rows` 统计其余自定义行。只统计主输入，沿用窗口预算；结构错误报告流和零基序号。统计不分词、不解码图片。

用 `read --count` 抽查记录，用 `inspect --stats` 汇总全源统计。省略 `--preview-chars` 即显示完整载荷。

```bash
python -m titaninfra.data.grain_cli read tests/fixtures/datasets/math_tools_multiturn.jsonl --start 0 --count 1 --preview-chars 80
src=tests/fixtures/datasets/aime/sft
out=$(mktemp -d)
python -m titaninfra.data.grain_cli write "$src" "$out/a.parquet" --split eval --stream-id aime
python -m titaninfra.data.grain_cli convert "$out/a.parquet" "$out/b.lance" --batch-size 8
python -m titaninfra.data.grain_cli inspect "$out/b.lance" --baseline "$src" --baseline-split eval --baseline-stream-id aime
```

`read` 从零基非负序号 `--start`（默认 0）开始，最多返回 `--count` 条（1–1024，默认 3），到末尾即止。打开源时仍会校验快照。完整输出将字节值编码为 `~b` 加 Base64，字符串值开头的 `~` 加倍转义。标准输出为一个 JSON 值，诊断写到标准错误。

`--preview-chars N` 要求正整数。载荷中每个超长字符串显示为 `{preview, length, truncated}`，包含前 N 个字符和原长度。长度不超过 32 个字符的 `role` 和 `type` 保持完整。上限按值计算，整条记录的输出可超过 N。`digest` 对应预览前的原始 RecordV1 身份和完整载荷。

预览隐藏字节值、含 `data:image/` 的字符串，以及 `media`、`media_bytes`、`images`、`image`、`image_url`、`image_base64`、`base64`、`data`、`video`、`audio` 键下的字符串（匹配不区分大小写）。字符串形式的 `messages` 和 `source_messages` 按列表解析并递归预览，无法解析为列表时隐藏。自定义字段仍可能显示原文或编码内容，分享前请检查输出。

`write` 和 `convert` 处理完整源，目标必须是新目录。用 `--src-format` 或 `--dst-format` 指定格式。`--max-bytes` 是每个源窗口的正整数预算（默认 268435456 字节）；`read` 先读取一个窗口再截断字符串。`write`、`convert` 和 `inspect` 可用 `--batch-size`（默认 32）。原始根目录用 `--split`、`--stream-id`；基准单独用 `--baseline-format`、`--baseline-split`、`--baseline-stream-id`。任一侧为 bundle 时传整个目录，省略该侧分区和流参数以继承身份。退出码 0 表示成功；1 表示基准内容、数量或身份不一致，检查报告的 `ordinal` 和 `field`；2 表示参数、格式、数据或 I/O 错误。

#### RecordV1 图片引用

原始 `image_refs` 需显式指定受信的本地平铺目录：`read(src, media_root=assets)`、`convert(src, dst, media_root=assets)` 或 `inspect(dst, baseline=src, baseline_media_root=assets)`。`write` 使用已打开的视图。每个引用是单个普通文件名，禁止路径、符号链接及硬链接。`image_positions` 与引用等长，按非降序排列，范围为 0 到 `len(text_segments)`。保留重复项及顺序，读取时在 `payload["images"]` 返回原始字节。每个文件最多 64 MiB，窗口内媒体按每次引用累计计入独立的 `max_bytes` 上限。

打开时扫描引用并固定 SHA-256，转换只复制用到的文件。为每个唯一文件预留一份磁盘空间，整个清单上限 1 MiB。将 `media/`、`payload/` 和 `manifest.json` 一起移动，重新打开 bundle 时省略媒体根。目标须在原始媒体目录之外。

```bash
work=$(mktemp -d)
mkdir "$work/assets"
python - "$work" <<'PYMEDIA'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
for name, color in [('a.ppm', b'\xff\x00\x00'), ('b.ppm', b'\x00\x00\xff')]:
    (root / 'assets' / name).write_bytes(b'P6\n1 1\n255\n' + color)
row = dict(text_segments=['q', 'a'], image_positions=[0, 1, 1], image_refs=['b.ppm', 'a.ppm', 'b.ppm'])
(root / 'raw.jsonl').write_text(json.dumps(row) + '\n')
PYMEDIA
python -m titaninfra.data.grain_cli convert "$work/raw.jsonl" "$work/a.parquet" --media-root "$work/assets"
python -m titaninfra.data.grain_cli convert "$work/a.parquet" "$work/b.lance"
python -m titaninfra.data.grain_cli inspect "$work/b.lance" --baseline "$work/raw.jsonl" --baseline-media-root "$work/assets"
```

### 运行四卡示例

先在 CPU 上为四个数据并行 rank 分配打包行。以下数字仅用于演算。实际使用时，每一对数字应取自一个打包行移位后的真实输入数和有效标签数，不能直接填入 `grain_token_stats` 的移位前统计。16B MoE 模型的启动方法见 [Kimi-VL 指南](kimi-vl-5d.md)。

```python
from titaninfra.data.elastic_plan import PackedRow, build_step_plan, place_rows

counts = [(600, 150), (700, 220), (900, 650), (400, 230), (500, 200)]
rows = [
    PackedRow(i, "chat", f"row-{i}", inputs, labels, trajectories=1)
    for i, (inputs, labels) in enumerate(counts)
]
# Keep the input target fixed while comparing DP layouts.
plan = build_step_plan(rows, step=0, target=sum(n for n, _ in counts), finite=True)
grid = place_rows(plan, dp=4, local_batch_size=1)
slots = [slot for rank in grid for wave in rank for slot in wave]
print(plan.global_input_tokens, plan.global_loss_tokens, len(grid[0]), slots.count(None))
```

预期得到 3,100 个输入和 1,450 个有效标签。`dp=4`、本地批量为 1 时，五行需要两轮，八个位置中有三个空位。把 `dp` 改成 5，核对是否一轮即可完成，且两项 token 数均不变。即使张量、上下文或流水线并行增加了 GPU 总数，这里仍填数据并行度。

### 为自己的数据选择预算

**确定预算。** 设 `S = seq_len`。当 `global_batch_size` 为正数时，每次更新的真实输入预算为 `T = global_batch_size × S`。设为 `-1` 时，预算按初始数据并行度 × `local_batch_size` × 每个累积组的流水线微批数 × `S` 计算。例如，数据并行度为 4，每卡 1 行，流水线微批数为 1，`S = 4096`，则 `T = 16384`。扩缩容后恢复训练时沿用保存的预算。

**打包后计数。** 一个含 `n` 个 token 的打包行提供 `n - 1` 个输入。即使一行包含多段对话，整行也只做一次因果移位。被遮蔽的提示词和展开的视觉位置都计入输入；填充位置和空行贡献为零。损失分母是整步所有卡、所有微批中标签不为 `-100` 的位置总数。逐 token 权重作用于损失分子。

使用 [Grain 分块交叉熵](training.md#grain-chunked-ce) 时，按本地含填充的位置数（`local_batch_size * seq_len`）检查整除条件。全局损失分母只计有效标签。

**从历史任务迁移时核对损失。** 输入张量一致，优化目标仍可能不同。在冻结的基线 `29bdbc11` 上，一组 AIME SFT 对照实验使用稠密模型和非分块交叉熵。仅样本设置 `loss_config.type_overrides`、所有流均未指定 `thinking_scale` 时，损失函数收到了 `loss_weights` 却忽略了它。首批有 5,601 个有效标签，权重和为 2,815.5，未加权损失为 `12.590210914611816`。对同一首批显式设置流级 `thinking_scale=0.5` 后，加权损失为 `6.3280229568481445`。两次均除以 5,601。该系数仅用于这组对照。

**检查 GPU 分配。** 本例中三条完整对话各占一行，每行容量为 4,096。输出三列依次为数据并行度、每卡微批轮数和空行总数。

```python
from titaninfra.data.elastic_plan import PackedRow, build_step_plan, place_rows

counts = [(3000, 600), (3000, 300), (2192, 124)]
rows = [
    PackedRow(i, "sft", f"demo-{i}", inputs, labels, trajectories=1)
    for i, (inputs, labels) in enumerate(counts)
]
plan = build_step_plan(rows, step=0, target=8192, finite=True)
assert (plan.global_input_tokens, plan.global_loss_tokens) == (8192, 1024)
for dp in (2, 3, 4):
    grid = place_rows(plan, dp=dp, local_batch_size=1)
    slots = [slot for rank in grid for wave in rank for slot in wave]
    print(dp, len(grid[0]), slots.count(None))
```

```text
2 2 1
3 1 0
4 1 1
```

使用四张 GPU 时，其中一张以全填充行参与计算。16,384 个物理位置包括 8,192 个真实输入、4,096 个行内填充位置和 4,096 个空行位置。三种分配方式都有 1,024 个有效标签。

**在 `exact` 下检查每一步的边界。** `choose` 指定通过准入检查的样本次数；`repeat = r` 从 `N` 条合格记录中选取 `ceil(N × r)` 次。各流按顺序打包后再混合。顺序固定时，直到最后一次更新，每个 `T` 的整数倍都必须恰好落在某一行的末尾。

假设两个完整行分别提供 5,826 和 5,368 个输入，累计数从 5,826 跳到 11,194。目标 8,192 落在第二行内部。调整预算后重新预检，增加 rank 或设置 `drop_last` 都不能移动该边界。

**省略 `grain_budget_policy`。** 新训练中，若所有训练流均为 `messages` 且使用 `full_sample`，所有流统一设置 `repeat` 或统一设置 `choose`，省略 `steps` 并保留默认耗尽策略 `strict`，Grain 就会自动采用 `cumulative`。例如，单个对话流设置 `repeat=1` 即可将每条合格对话训练一次。仅加载模型权重也会开启新的取样计划。

其他新训练的默认值为 `exact`，要求每步恰好消费 `T` 个真实输入。下文支持累计预算的 `no_pack`、纯文本或固定步数场景需显式设置 `cumulative`。显式选择的策略保持不变。采用 `cumulative` 时，要求 `T >= S`，且每个规划器内部校准步数为零，包括[双阶段配置](training.md#双阶段-grain-sftcp1)。验证独立执行。

**恢复训练。** 沿用已保存的预算、耗尽策略、打包方式和已提交的游标。完整恢复时跳过新训推导。若检查点保存了 `cumulative`，恢复配方也应明确使用该策略。未保存预算策略的旧检查点按 `exact` 恢复。

**每步固定对话条数。** 使用单个 `messages` 流，设置 `pack_strategy="no_pack"`，用 `choose` 或 `repeat` 指定配额。训练设置 `grain_budget_policy="cumulative"`、`grain_end_policy="strict"`、`shuffle=False`，使用 PP=1，关闭校准并省略 `steps`。将 `global_batch_size` 设为 `DP × local_batch_size` 的正整数倍。每组中，每个 rank 按顺序分到一个微批的完整记录，支持的图文流随记录交付图片。倍数就是每步累积的组数。

所有遍次合计的入选记录条次必须能被 `global_batch_size` 整除。配额内允许跨遍组批，最终尾批不足时在规划期报错，不回绕补样。以 1,392 条有效对话为例，设置 `repeat=4`、DP=8、`local_batch_size=2`，每组共 16 条。设 `global_batch_size=32`，每步累积两组（GAS=2），共更新 `1,392 × 4 / 32 = 174` 步。第 44 步使用第一遍的最后 16 条和第二遍的前 16 条。

行容量是输入位置上限，损失按本步所有组实际的全局监督 token 总数归一化。断点绑定记录批量，切换为按容量装填时需要新游标。

**有限配额的 `no_pack` 纯文本。** 单条无权重的纯文本流使用 `data_type="text"`、`pack_strategy="no_pack"`，设置 `choose` 或 `repeat`，显式指定 `grain_budget_policy="cumulative"`，保留 `grain_end_policy="strict"`，省略 `steps`。每条入选记录编码后须恰好有 `S + 1` 个 token，含实际添加的 BOS/EOS。移位后每行须有 `S` 个输入和 `S` 个有效标签。行过短、过长或只有部分标签参与监督时，规划报错。目标预算 `T` 须为 `S` 的正整数倍。允许打乱顺序。该训练布局不支持媒体、MTP 或校准。

例如，3 条合格记录设置 `repeat=1.5` 后共入选 5 条次。取 `S=4`、`global_batch_size=2`、DP=2、每卡一行，三步分别提交 **2、2、1** 行真实数据。末步一张卡处理真实行，另一张卡用全掩码占位行保持同步。8 个物理位置仅贡献 4 个真实输入和 4 个有效标签。占位行的标签全为 `-100`，不计入损失分母或记录条次，Grain 不会额外取样补齐。默认的 `exact` / `strict` 会拒绝这个不足一批的末步。只要每步都能恰好达到 `T`，该默认策略仍允许短记录。恢复时沿用已保存的策略。

**固定步数，每行一条记录。** 单个无图文本流或对话流可设置 `pack_strategy="no_pack"`、`steps`、`grain_budget_policy="cumulative"` 和 `grain_end_policy="infinite"`，省略 `proportion`、`choose`、`repeat`。要求 PP=1，不启用校准或 MTP。将 `global_batch_size` 设为 `local_batch_size × DP` 的正整数倍。例如 DP=2、每卡每微批两条、全局批量为八条时，先在两卡间分配第 1–4 条，再分配第 5–8 条。每次更新按两个微批的全局有效监督 token 总数归一化。Grain 支持跨轮打乱。纯文本在标签移位前最多保留前 `seq_len + 1` 个 token，超长对话整条排除。续训要保留原游标，仅使用相同种子无法保证复现历史加载器的取样顺序。

**按容量装填。** 使用累计预算时，可用 `messages` 配合 `full_sample`，或用有限配额的纯文本 `text` 配合 `hard_truncate`。固定步数的混合 CPT 可以组合这两种格式，每个流都要设置正的 `proportion`。如需按句子边界切分，所有流都用纯文本 `text` 和 `sentence_boundary`，使用单 token 边界，设置 `grain_end_policy="infinite"`，省略有限配额。有限配额纯文本和按句切分均不支持媒体输入或 MTP。原本要求 `exact` 的模型布局仍保留该限制。

**连续图文预训练或 CPT。** 在支持的布局上，新训练可切分交错图文 `text` 流的超长文档。图文流使用 `resolution_policy` 和 `full_sample`，训练设置 `steps`、`grain_end_policy="infinite"` 和 `grain_budget_policy="cumulative"`，省略 `choose`、`repeat` 和 MTP。同一训练中的纯文本流使用 `hard_truncate`。

Grain 只在图像块外切分，保留图片在正文中的位置，起止标记、像素和网格一起交付。若空行也容不下一个完整图像块，Grain 在交付首段前排除整篇文档。SFT 和验证保留完整记录。旧游标沿用原有的超长文档处理规则。

[固定步数的打包训练](#elastic-grain尾批处理)需显式设置正整数 `steps`，使用 `proportion` 或不设配额。`grain_end_policy="strict"` 在输入不足时报错，`"infinite"` 允许跨轮续读。

- **按整组取数。** 在支持 `infinite` 和 `cumulative` 的打包布局上，每组有 `R = DP × local_batch_size × model.num_pp_microbatches` 行。若 `R > 1` 且 `T >= R × S`，Grain 在给各 rank 分配行之前自动按整组取数。第 `g` 步（从 1 开始）的目标为 `g × T` 减去已提交的累计输入数。按顺序至少取一组，使移位后的真实输入数最接近目标，等距时取较短前缀。未选行按原顺序留给下一步。只有成功提交后，超出或欠缺的输入量才结转到下一步。损失按当步实际的全局有效标签数归一化。
- **累计误差。** 设每组容量为 `C = R × S`，第 `g` 步提交后的累计输入为 `A`，则 `-C <= 2 × (A - g × T) < C`。例如，`S=10`、`R=2`、`T=20`，每行有 8 个真实输入，前四步依次取 2、2、4、2 行。第 2 步累计输入 32 和 48 离目标 40 一样近，因此累计提交 32 个输入，第 3 步的目标为 28 个输入。
- **其他布局与恢复。** 固定步数的打包训练若使用 `strict`，或 `R=1`、`T < R × S`，仍按整行取数，误差界取 `C = S`。恢复时按保存的分组维度重放相同的逻辑前缀。未保存分组维度的旧游标沿用整行规则。在支持的 DP 变更下，重新分配时可能要补入所有标签均被屏蔽的占位行。`exact`、按记录计数的 `no_pack` 和校准前缀保留原规则。

**纯文本或消息流的有限配额。** 所有训练流统一使用 `repeat` 或统一使用 `choose`，省略 `steps`，使用 `cumulative` 和 `strict`。设打包后共有 `N` 个真实行，移位后真实输入总数为 `U`，最长行有 `L` 个真实输入。均衡计划在 `1 <= K <= floor(U/L)` 内取最接近 `U/T` 的整数步数 `K`，等距取小。

- **有限配额下的整组取数。** 新训练的所有流均使用 `full_sample`，且 `K > 1`、`R > 1`、`N > (K − 1) × R` 时，Grain 自动按整组取数。更新总步数、学习率调度、行内容和顺序不变，每步包含的行可能改变。
- **给后续更新预留行。** 在第 `k` 步（`1 <= k < K`），为后续每个非末步至少留 `R` 行，并为末步至少留 1 个真实行。在满足预留条件的非空整组前缀中，选择使累计真实输入最接近 `k × U / K` 的前缀，等距取短。预留可能使累计误差超过半组容量。第 `K` 步一次用完所有剩余行，只有最后一组不足时才补入无监督的占位行。每步损失按当步实际的全局有效标签数归一化。
- **恢复训练。** Grain 保存逻辑分组维度和总行数。在支持的 DP 变更下，先按原规则重放前缀，再分配到新的 rank，物理占位行可能增加。旧游标和不满足整组条件的布局保留原计划。按整行均衡取数时，累计输入 `A` 满足 `-L <= 2 × (A - k × U / K) < L`。两种均衡计划的末步累计输入都恰好为 `U`。
- **满宽纯文本。** 纯文本使用 `hard_truncate` 且每行都占满上下文时，若目标能容纳整数行，先按目标完成各个满批，剩余行单独更新一次。例如每步 16 行时，17 行分为 16 行和 1 行。不会回绕取样，也不会追加一轮全填充微批。没有尾批标记的旧 `hard_truncate` 断点继续按原计划均衡分配。

**比较固定步数和有限配额。** 用同一个 Kimi-VL 纯文本对话文件定义两种备选流，每次只将一种交给数据规划器。以下设置仅用于理解 Grain 输入预算。

```python
from titaninfra.config import StreamConfig

# 这个固定步数的示例使用 proportion，在训练配置中明确指定 steps。
fixed = StreamConfig(
    local="/data/chat.jsonl", stream_id="chat", family="kimi_vl", tokenizer_name="kimi_vl",
    data_type="messages", pack_strategy="full_sample", sft_mask_mode="manual", add_bos_eos=False,
    proportion=1.0,
)
# 使用有限配额时去掉 proportion 并省略 steps。repeat 和 choose 二选一。
finite = StreamConfig(
    local="/data/chat.jsonl", stream_id="chat", family="kimi_vl", tokenizer_name="kimi_vl",
    data_type="messages", pack_strategy="full_sample", sft_mask_mode="manual", add_bos_eos=False,
    repeat=3.0,
)
```

采用 `cumulative` 时，若 `S = 2048`、`T = 8192`，设置 `global_batch_size=4`。使用 `fixed` 时可指定四步，允许跨轮补齐时选 `infinite`。使用 `finite` 时选 `strict`，省略 `steps`。如果只需两个合格样本，把 `repeat=3.0` 换成 `choose=2`，再核对准入结果。样本过少仍可能无法组成更新。

**将新实验与历史基线比较。** 单独保存历史结果。核对数据源、每流约定的覆盖范围和配额、分词策略（包括长文切分和 BOS/EOS）、完整对话、监督掩码与权重、有效标签分母、模型、优化器、学习率计划和验证规则，确保配方一致。精确对照张量、参数和损失有助于排查独立实验间的差异。接续历史实验时，请遵守[检查点回放要求](config.md#选择训练数据加载方式)。

事先约定对齐的更新窗口和小幅偏差范围，无默认阈值。每步更新后记录从窗口起点累计的真实输入 token 差（Grain 减基线，移位后计数，排除填充），并报告窗口内的最大绝对差和带符号的末值。范围内允许行与微批划分、调度顺序和更新切点略有不同。分别核查缺失、重复的样本实例和监督语义变化。丢样、意外重复或目标改变均不能用调度偏差抵消。

**排查损失。** 用同一份 logits 在有效标签上分别复算 `sum(CE) / N` 和 `sum(w * CE) / N`，与实际损失比较。Grain 使用后者，需核对样本和流配置共同决定的生效权重 `w`、加权分子和整步有效标签数 `N`。

**固定实际抽取顺序。** 按抽取顺序保存记录 ID，并保存预读记录和打包余量。仅对齐分片和设置 `shuffle=False` 不足以复现。

**单独核对逐字节复现。** 记录硬件、PyTorch/CUDA 版本、数据计划和张量摘要。在同一张卡上使用相同的 Grain 第 1 步完整 DCP、种子和三份微批，换用独立编译缓存后，损失相同，但受测梯度和最终参数的摘要不同。使用原运行的受信编译和选核缓存副本，可逐字节复现该次更新。缓存需与 DCP 分开保存，不保证跨环境兼容。

## Elastic Grain：尾批处理

**纯文本有限配额示例。** 在 `TrainConfig` 中设置 `grain_budget_policy="cumulative"` 和 `grain_end_policy="strict"`，省略 `steps`。为了保留示例顺序，这里设置 `shuffle=False`。假设一个 `text` 流采用 `pack_strategy="hard_truncate"`、`choose=3`，入选的三条记录编码后分别有 7、14、7 个 token。

设置 `seq_len=4`、`global_batch_size=2`，Grain 将 28 个 token 打包成六行，前五行各 5 个，末行 3 个。移位后各行输入数为 `[4, 4, 4, 4, 4, 2]`。[累计预算规则](#为自己的数据选择预算)给出三次更新，真实输入数分别为 **8、8、6**。末步损失的分母为 6 个有效标签，行内填充和占位行都不计入。对同一批记录使用 `exact` / `strict` 时，末步不足 8 个输入，规划失败。

一条记录跨越多行时，只有最后一个片段所在的更新提交后，才计入已训练记录数。上例第一步提交后，游标记录第一条已完成，第二条已消费 3 个 token。恢复时从该偏移量继续。Grain 不会为凑满尾批而额外取数。如果某个流最后只剩 1 个 token 需要单独成行，移位后没有可监督的标签，规划会报错。

以 `grain_budget_policy="exact"` 为例，`T=8`，打包后各行长度为 `[3, 3, 2, 3]`。第一步消费前 8 个 token，剩下的 3 个由全局策略处理：

- `strict`（默认）：报告末尾不足一步。
- `drop_last`：完成至少一次更新后，只丢弃这一个全局尾批，按顺序记录行标识、内容摘要和流标识，按流统计输入 token 数、有效标签数和轨迹数。整个数据集不足一步时会报错。
- `infinite`：保留长度为 3 的整行，跨 epoch 续读。如果下一轮以 `[3, 2]` 开始，第二步正好消费 8 个 token。训练在指定步数结束。

单个 worker 的队列暂时为空时继续取数，只有确认全局读完才能丢尾。在 `exact` 下，下一整行会超出 `T` 时，调度器报告边界冲突。读取异常时保留上次已提交的游标。

每步目标为 768 时，801 行各含 256 个输入，正好完成 267 次更新。若余下三行共含 621 个输入，`strict` 拒绝计划，`drop_last` 记录丢弃的三行，已训练输入数为 205,056。

### 逐流循环文本

单路或多路纯文本采用 `hard_truncate` 并显式指定正整数 `steps` 时，使用 `grain_end_policy="infinite"`。在 `exact` 下，Grain 可用同一流的下一遍补齐 `S + 1` 个位置，再移位得到 `S` 个输入。行内文档的中间切点不额外添加 BOS 或 EOS。完整样本保留边界，仍须满足所选预算。

各流都省略 `proportion` 时按打包行等概率抽样。若需按非填充输入量配比，请在每条流设置 `proportion` 并省略 `mix_unit`。有限配额沿用 `choose` 或 `repeat`。

对比同一文本的不同格式时保持 `stream_id` 一致，修改 ID 可能改变打乱顺序。从仓库根目录出发，使用同一套 Kimi-VL 分词器检查原始文件和新包。

```bash
out=$(mktemp -d)
python -m titaninfra.data.grain_cli convert /data/text.jsonl "$out/text.parquet" --stream-id corpus
python -m titaninfra.data.grain_cli inspect "$out/text.parquet" --baseline /data/text.jsonl --baseline-stream-id corpus
for source in /data/text.jsonl "$out/text.parquet"; do
  python -m titaninfra.data.grain_token_stats "$source" --stream-id corpus --family kimi_vl \
    --tokenizer /models/Kimi-VL-A3B-Thinking --trust-local-code --no-bos-eos --seq-len 256
done
```

先确认 `same_content` 和 `same_identity`，再核对分词统计。从原始文件切换到包时启动新任务。跨格式 Grain DCP 恢复要求使用完整包，且快照、流身份和配方一致。

### 两步文本预训练

在仓库根目录运行一次，生成新文件：

```bash
python - <<'PY'
import pyarrow as pa
import pyarrow.parquet as pq
with open("grain-text.parquet", "xb") as out:
    pq.write_table(pa.table({"text": ["hello" + " hello" * 256] * 8}), out)
PY
```

规划两次更新前先核对实际分词长度。不同模型家族的分词器对重复文本可能采用不同切法。

```bash
python -m titaninfra.data.grain_token_stats grain-text.parquet --family kimi_vl \
  --tokenizer /models/Kimi-VL-A3B-Thinking --trust-local-code --no-bos-eos --seq-len 256
```

八篇相同文档全部通过后，将 `encoded_tokens` 除以八。若每篇恰好占满一行 257 个 token，移位后每行有 256 个输入。每步四行时，每步有 1,024 个输入，两步共 2,048 个。若长度不同，修改文本重复次数再检查。模型配置见 [Kimi-VL 训练](kimi-vl-5d.md)。
