# 弹性数据管道与格式

[English](../en/data.md) · [README](../../README.zh-CN.md) · [Message 系统完整规范](message-system.md)

`TrainConfig.data_backend` 默认为 `"grain"`，也是唯一支持的后端。可直接读取 JSONL、Parquet 或 Lance 记录，或导出 RecordV1 数据包以固定数据快照。

## 端到端流程

在 [Grain 环境](../../README.zh-CN.md#elastic-grain)中，从仓库根目录检查 AIME 验证集。`--stats` 统计记录、消息和角色数量，无需加载分词器。

```bash
src=tests/fixtures/datasets/aime/sft/eval/aime.jsonl
python -m titaninfra.data.grain_cli inspect "$src" --stats
```

可选：在同一终端导出 [RecordV1 包](#recordv1)并与原始数据比对。使用导出包时，`local` 指向包含清单的完整目录。原生输入可以是单个 JSONL 或 Parquet 文件、同格式平铺目录或 Lance 表。

```bash
out=$(mktemp -d)
python -m titaninfra.data.grain_cli convert "$src" "$out/chat.parquet" --stream-id messages
python -m titaninfra.data.grain_cli inspect "$out/chat.parquet" --baseline "$src" --baseline-stream-id messages
```

下面用训练集定义数据流。向 `Trainer` 传入 `[text]` 做预训练、`[chat]` 做 SFT、两者一起做 CPT。使用 `proportion` 时显式设置 `steps`。参见[完整 CPT 配方](../../examples/api_tour.py)。

```python
from titaninfra import StreamConfig

root = "tests/fixtures/datasets/aime"
text = StreamConfig(local=f"{root}/pretrain/train/aime.jsonl", stream_id="text",
                    data_type="text", add_bos_eos=False, proportion=0.7)
chat = StreamConfig(local=f"{root}/sft/train/aime.jsonl", stream_id="messages",
                    data_type="messages", pack_strategy="full_sample", proportion=0.3)
streams = [text, chat]
```

公开的 Grain `Trainer` 支持已注册的稠密 Qwen3 和 Qwen2.5、Flex 注意力和全局纯数据并行（PP=1，不启用 MTP），输入为文本或无图消息。将 `TrainConfig.tokenizer_path` 指向本地资产；省略流的 `family` 和 `tokenizer_name` 时继承模型家族。消息需要聊天模板。按完整对话及其监督掩码核算预算：`global_batch_size × seq_len` 统计移位后的输入，损失分母统计有效标签。训练前核对[打包与尾批](#elastic-grain尾批处理)。

Qwen3-30B-A3B 的双卡纯文本预训练使用 `hard_truncate`、显式正整数 `steps` 和 `exact` + `cycle`。[实验性 CP 消息微调](training.md#grain-cp-sft)要求单个本地完整 RecordV1 包，按整条对话规划；支持的模型、布局和预算组合见训练指南。

Qwen2.5 使用 `qwen2_5/7B-Instruct_titaninfra` 或 `qwen2_5/32B-Instruct_titaninfra`，将 `tokenizer_path` 指向配套的本地 `qwen2_5` 分词器。读取单个文件时省略 `split`。开启 `add_bos_eos=True` 且词表无 BOS 时，`text` 仅在每篇文档末尾追加一次 EOS，切分处不补标记。`messages` 仅使用纯文本 ChatML 对话。

## Pretrain 文本输入

JSONL 文本记录默认包含 `text` 字段：

```json
{"text": "Language models learn statistical structure from data."}
```

此例用 `add_bos_eos=False` 省略两端标记。启用时，仓库的 Qwen3 分词器未定义 BOS，因此每篇只追加 EOS。

## SFT 消息输入

**我们的 Message 系统是为训练而生的。** 它承载原生 family encoder、loss
mask、history policy、精确 token 统计和 packing 所需的信息，而不只是聊天界面
中显示的文本。

消息使用富 block，而不是把所有内容塞进单个字符串：

```json
{
  "system": "You are a helpful assistant.",
  "messages": [
    {
      "role": "user",
      "blocks": [{"type": "text", "text": "Solve 2+2."}]
    },
    {
      "role": "assistant",
      "blocks": [
        {"type": "thinking", "text": "I should add the numbers."},
        {"type": "text", "text": "4"}
      ]
    }
  ]
}
```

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

原生训练路径分两层应用 loss policy：

- **`sft_mask_mode="auto"`（默认）：** assistant 消息权重为 1，其他 role
  为 0；显式 `weight: 0` 始终生效。非零的自定义 assistant 权重会归一化为 1。
- **`sft_mask_mode="manual"`：** 逐消息权重原样保留，因此 `0.5` 等连续值
  可以缩放该消息的 loss 贡献。
- **`loss_config.type_overrides`：** family encoder 可以缩放特定 block
  类型，例如 thinking 或 tool-call segment。是否支持取决于 family，不能把它
  当作适用于所有 block 的通用倍率。

Grain `qwen3` 的 `assistant` 消息推荐使用 `blocks`。旧版 `content` 列表只接受 `text` 和 `thinking`，含思考块或显式块权重时按 `blocks` 解析。同一条消息不能同时提供 `content` 和 `blocks`。
`loss_config.type_overrides.thinking=0.5` 只将思考内容的监督权重减半；块上显式设置 `weight=0` 可关闭该块监督。Qwen3 会合并同一回复中的多个 `text` 块，因此它们的有效权重必须一致。

Grain `kimi_vl` 多轮纯文本支持 `message_mask.history_scope` 的 `all_assistant`、`last_user_turn`
和 `last_assistant`。上下文保留全部轮次，选中回答及其 `<|im_end|>` 继承助手消息权重（包括 0）。
提示、范围外消息和零权重目标的标签为 `-100`。此路径要求正文块倍率为 1，拒绝工具和思考配置。

`inkling2_loop` 和 Grain 单轮 Kimi 设置 `StreamConfig.message_mask` 后使用 manual 监督。
助手消息权重只乘一次倍率，依次取显式 `block.weight`（包括 0）、样本 `loss_config.type_overrides`、
流 `message_mask.type_overrides`、默认 1。显式权重在 [0, 1] 内，类型倍率可大于 1，须在 float32 有限范围内。
停符继承消息权重，输入和工具返回均屏蔽。Inkling 支持 `text`、`thinking`、`tool_use`，Kimi 支持 `text`，
Thinking-2506 还支持 `thinking`。`history_scope` 保留上下文，可监督全部助手消息（`all_assistant`）、
最后一个用户之后的所有助手消息（`last_user_turn`）或最后一条助手消息（`last_assistant`）。

`block.weight` 虽然存在于 schema，但不是原生训练路径的通用开关。只有明确
支持逐 block 权重的 family 才能使用它；其他 family 会警告并忽略。直接调用
`tokenize_sample` 时还可以传入 `train_on_inputs=True`，使所有消息权重为 1；
`StreamConfig` 不提供这个开关。

History policy 属于 **`StreamConfig`**，不是落盘 sample。可在 recipe 中配置
`per_type` 动作（`keep`、`drop`，或 family 支持的 `summarize`）和
`keep_last_n`。未显式配置时，Qwen3、GPT-OSS 和 Gemma4 默认丢弃历史
thinking，其他原生 family 默认保留。Current-turn block 不受修改。
`insert_summary=True` 会将整个 history 区域替换为上游提供的
`HistorySummaryBlock` 内容，不能与 `keep_last_n` 同用；该路径不消费
`per_type`。如果没有 summary block，history 区域会被丢弃。

### 校验与直接使用

```python
import json
from titaninfra.data.schema import decode_sample
from titaninfra.data.sft.dispatch import tokenize_sample
from transformers import AutoTokenizer

raw = open("/data/raw/one_sft_record.json").read()
decode_sample(raw)  # schema 校验
encoded = tokenize_sample(
    json.loads(raw),
    tokenizer=AutoTokenizer.from_pretrained("/models/Qwen3-8B"),
    family="qwen3",
)
```

工具 ID 配对错误、不支持的 block 结构、空 assistant 内容都会明确失败，
不会静默生成零 loss 样本。`thinking_intent` 作用于整个样本：`mode` 控制
推理分支；`effort` 仅 GPT-OSS 使用，其他 family 会警告并忽略。


原生 family 包括 `qwen3`、`qwen2_5`、`llama3`、`deepseek_v3`、`deepseek_v4`、`gpt_oss` 和 `gemma4`。Encoder 决定协议标记、assistant loss、thinking/tool block 和家族专属渲染；生产训练不会回退到 Jinja 渲染。

工具调用样本把 `tools` 放在样本顶层，`tool_use.id` 与 `tool_result.tool_use_id` 配对。可选 `loss_config.type_overrides` 可以缩放或屏蔽某类 block 的 loss。

## RecordV1 数据包

`grain_cli` 和 `grain_records` 统一读写 `.jsonl`、`.parquet`、`.lance` 和完整数据包。包内包含 `manifest.json` 和 `payload/data.{jsonl,parquet,lance}`。将 `local` 指向整个目录。以下示例将对话数据导出到新目录，并按顺序核对内容和来源身份：

```bash
python -m titaninfra.data.grain_cli convert chat.jsonl chat-bundle --dst-format parquet --check-messages --stream-id chat
python -m titaninfra.data.grain_cli inspect chat-bundle --stats --baseline chat.jsonl --baseline-stream-id chat
```

可选的 `name` 和 `tokenization={"name": "qwen3"}` 仅作标签，不绑定严格的分词器指纹。训练使用本地分词器资产。

### 两层 packing

1. **全局计划**：Grain 逐流独立打包，再按整行混合，生成有序的更新计划。含 `n` 个 token 的行移位后贡献 `n - 1` 个真实输入。
2. **运行时 packing**：执行端按相同规则从源记录重建分配到的行。连续文本可用 `HARD_TRUNCATE`，完整对话用 `FULL_SAMPLE`。消息流拒绝 `HARD_TRUNCATE`。

### 混合与调度

所有训练流使用同一种模式。`proportion` 按打包行加权，须显式设置 `steps`，实际 token 占比可能不同。有限配额用 `choose`（记录数）或 `repeat`（遍数倍数），省略 `steps`。Grain 根据实际打包结果、输入预算和尾批策略推导更新步数。默认 `exact` 要求整行恰好命中每步预算，`strict` 拒绝不足预算的尾批。

### 分布式数据分片

Grain 将全局计划中的行分组分配到各 DP rank，兼顾输入量和计算量。空槽用真实输入数和有效标签数均为零的占位行补齐。引擎逐 rank 核对实际计数与计划，只有确认更新后才推进已提交游标。

## Checkpoint 与恢复

DCP resume 可以恢复模型、优化器、LR scheduler、训练状态和 dataloader 状态。默认从 `dump_folder/ckpt_subdir` 查找最新 checkpoint；`resume_from` 可以选择其他路径用于迁移。只有在明确需要时，才通过 `exclude_from_loading` 排除受支持的状态类别。

## 测试夹具

公开分支不跟踪可下载的 tokenizer 文件。通过以下命令生成测试素材：

```bash
python tests/fixtures/tokenizers/download_all.py
# 或只下载指定家族：
python tests/fixtures/tokenizers/download_all.py qwen3 qwen2_5
```

`HF_ENDPOINT` 可以覆盖下载端点。部分上游仓库需要访问授权或可能不可用，这些外部 fixture 是集成测试前提，不是随仓库分发的模型权重。单元测试需要的小型合成数据集保留在 `tests/fixtures/`。

## Elastic Grain：输入预算

Grain Trainer 的训练、验证和占位行使用本地分词器的 `pad_token_id`，未定义时回退到 0。

下方 AIME 示例对 Qwen3 原文启用 `add_bos_eos=True`。分词器须有有效的 `eos_token_id`。每篇末尾追加一次 EOS，篇首仅在词表定义了 BOS 时添加一次 BOS。`hard_truncate` 和 `sentence_boundary` 都不会在长文切口补标记。设为 `False` 时两端都不加。

`shuffle_seed` 独立于训练用的 `seed`，即使 `shuffle=False`，也会控制打包后的行混合顺序。对于有限的 `choose` 和 `repeat` 配方，Grain Trainer 按快照和配方探测原始文本或消息。rank 0 在单写者 POSIX 文件系统上原子发布 `<实际 dump_folder>/grain-metadata/<key>.jsonl`。该私有目录需与数据源、媒体和远程文件缓存分开。文件包含出现实例和业务 ID、长度、标签计数、切点、摘要和排除原因，每条描述符上限为 16 MiB。

启动和恢复仍需校验数据源完整性，完整重放选择和打包，并在内存中保留紧凑描述符。命中时跳过全量分词，各 rank 仍会对分配到的记录实际编码并核对计划。快照、分词器、处理代码、流配置、序列长度或打乱参数的变化可能导致未命中。文件缺失会自动重建；文件损坏时先停止任务、检查存储并移走对应 JSONL，再重试。I/O 错误会中止规划。该缓存可重建，独立于 DCP、DP 规模和工作进程数。显式步数的流式训练与验证各自有界读取，不生成此类文件。

实验性调度器读取本地 JSONL、Parquet 和 Lance。JSONL 仅承载纯文本上下文；配置 `resolution_policy` 的多模态流必须使用 Parquet 或 Lance 的二进制列（`images` 为 binary 或 `media.media_bytes` 为 binary，`messages` 图片块用二进制 `source.type="bytes"`）。JSONL 中含多模态媒体的行会在解码前被直接拒绝并给出可读诊断。[Mini 只读预检](training.md#inkling-2-mini) 通过 Parquet 或 Lance 读取多模态消息。此例外不涵盖任意原始图像字节或多模态 Trainer 训练。使用 Python 3.11+ 和 `grain==0.2.19`。恢复训练时需要能访问同一份数据快照、分词器和媒体文件。读取远程数据时，另设可写缓存目录。

按[安装说明](../../README.zh-CN.md#elastic-grain)准备独立环境。`local` 指向单个 `.jsonl` 或 `.parquet` 文件、同格式平铺目录或 `.lance` 表；可选 `split` 为单层子目录。`text_key` 指向字符串，`messages_key` 指向 JSON 字符串或含 `role` 的结构体列表，可保留 `id`、`system`、`tools`。Lance 适配器可处理 `text_segments`、`image_positions` 和 `images` 或 `image_refs`；[Trainer](training.md#grain-dcp) 只支持无图文本与消息，禁止 `resolution_policy`。远程源用 `remote` 和环境凭据，`local` 改为独立可写缓存，`cache_limit` 默认 1 GiB。保留原始文件及 Lance 版本；快照漂移或读取错误需修复后重试。

**Kimi-VL-A3B-Thinking-2506 CPU 数据验证。** 在 Grain 测试环境的仓库根目录执行下方命令，替换为包含 `tiktoken.model`、`tokenizer_config.json` 和 `tokenization_moonshot.py` 的受信本地目录（会执行其中的 Python 代码）。测试覆盖 JSONL、Parquet、Lance 转换、纯文本消息，以及底层 GrainLoader 的纯文本和交错 PNG 图文预训练跨格式恢复（外部 `image_refs` 包）。Grain 消息入口支持一轮用户 PNG 图像块（Parquet/Lance 中使用二进制 `source.type="bytes"`）与助手纯文本回复；独立 Kimi 编码器仍只接受文本。官方像素处理等价性与 Kimi 模型训练需独立验证。

[Thinking-2506](https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking-2506/tree/aa1730989e7558695b44ee493623e03bd325a994) 单轮 Grain 消息显式设置 `family="kimi_vl_thinking_2506"`、`full_sample` 和 `manual`。助手 `thinking`（可选）与 `text` 分块提供。思考内容及 `◁think▷…◁/think▷` 使用 `thinking_scale`，正文与结束标记权重为 1。设为 0 时，思考内容和标记保留在输入中，标签设为 -100，不计入损失分母。纯文本省略 `resolution_policy`。

单轮 `manual`：助手消息权重默认 1，乘以显式块权重；思考块与标记缺省取 `thinking_scale`，正文块缺省取 1。`<|im_end|>` 继承消息权重。权重须在 [0,1]，零权重、提示和图片不计入分母。不同权重之间须有稳定的 token 边界。

仅在底层 Grain 的 Kimi-VL 纯文本对话流中，设置 `pack_strategy="full_sample"` 且 `truncate_at_last_segment=False` 时，完整对话编码后最多可有 `seq_len + 1` 个 token。最后一个只作预测目标。例如 `seq_len=4096` 时，4097 个 token 移位后得到 4096 个输入。

使用 `messages` 中的 `user` 和 `assistant` 两条消息，均用 `blocks`。用户的 `text` 块可与二进制 `image` 块（`{"type":"image","source":{"type":"bytes","data":...}}`）交错；JSONL 仅承载纯文本，不能携带多模态行。助手使用一个 `text` 块，可在前面添加一个 `thinking` 块。底层配置示例：

```python
from titaninfra.config.data import ResolutionPolicy, StreamConfig
stream = StreamConfig(local="chat.parquet", stream_id="kimi",
                      family="kimi_vl_thinking_2506", thinking_scale=0.25,
                      data_type="messages", pack_strategy="full_sample", sft_mask_mode="manual",
                      resolution_policy=ResolutionPolicy(min_pixels=1))
```

```bash
KIMI_VL_TOKENIZER_DIR=/path/to/Kimi-VL-A3B-Thinking-2506 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_grain_kimi_pipeline.py
```

### Elastic Grain JSONL

Qwen3 的训练流和验证流均可省略 `tokenizer_name` 和 `family`。模型家族决定短名，`tokenizer_path` 提供实际资产。新任务的四种写法使用同一身份。续训时，若逐流重算的指纹按原顺序完全匹配，也可恢复旧版省略 `family` 的计划。

在仓库根目录用 Grain 环境运行以下代码，分别构造预训练和 SFT 数据流。默认字段 `text` 为字符串，`messages` 可直接使用带 `role` 的结构化消息列表，无需转成字符串。

```python
from titaninfra import StreamConfig

pretrain = StreamConfig(
    local="tests/fixtures/datasets/aime/pretrain/train/aime.jsonl",
    stream_id="aime_text",
    data_type="text",
    add_bos_eos=True,
    repeat=1.0,
)
sft = StreamConfig(
    local="tests/fixtures/datasets/aime/sft/train/aime.jsonl",
    stream_id="aime_sft",
    data_type="messages",
    pack_strategy="full_sample",
    repeat=1.0,
)
```

在下方 Qwen3 示例的 `TrainConfig` 中设置 `data_backend="grain"`（默认值）和本地 `tokenizer_path`，向 `Trainer` 传入 `[pretrain]` 或 `[sft]`。示例只构造数据流。`repeat=1.0` 时省略 `steps`，按实际分词长度和打包结果重新核算 `seq_len`、每步输入 token 预算和[尾批策略](#elastic-grain尾批处理)。默认 `strict` 要求尾批对齐，下方九条对话的预算不能直接套用到整个分片。

- **本地只读**：省略 `remote`。`local` 指向一个 `.jsonl` 文件或按文件名排序的同格式平铺目录。也可用 `local="tests/fixtures/datasets/aime/sft", split="train"`。远端缓存仅支持 Parquet 和 Lance。
- **打开与恢复**：逐行校验并为每个文件重建绑定文件大小和 SHA-256 的内存索引（64 位字节偏移）。不在源目录写文件。读取前后检查快照漂移。每行须为一个 UTF-8 JSON 对象，含行尾最多 16 MiB。空行、任意层级重复键、非有限数和经 Python float 往返丢失精度的小数会报错。顶层字段名并集最多 65,536 个。
- **读取预算**：每个窗口最多请求 1,024 行。`max_bytes` 按投影前的完整行字节数计算，重复请求逐次计入，与训练的 token 预算分开。

### RecordV1

[Grain CPT 示例](../../examples/api_tour.py) 直接读取 JSONL 和 Parquet。可选的 `convert_records(text, messages, output)` 用 `read`、`write`、`convert`、`inspect` 导出并核对两个 [RecordV1 包](#recordv1)。输出父目录须已存在，目标须为新目录。`name`、`tokenization.name` 可省略，摘要由库管理。流 ID 固定为 `text` 和 `messages`。导出时按原始流核对内容与身份，不一致立即报错。切换到导出包时只需将两路 `local` 分别指向完整的 `text.parquet` 和 `messages.jsonl` 目录。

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

`read`、`write`、`convert`、`inspect` 可选传 `name="demo"` 和 `tokenization={"name": "Qwen/Qwen3-8B"}`（CLI 用 `--name demo --tokenization Qwen/Qwen3-8B`）。名称须为非空白字符串，逐项覆盖，省略则继承。读取和检查只影响视图或报告，写入和转换会保存到新目录。原始输入和旧 bundle 可缺省两项，转换不会猜测分词器。可编辑 `manifest.json` 顶层的这两个标签后重新打开目录，无需更新散列。标签不影响身份、比较结果或样本中的同名字段。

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
- `openai-thinking`：`messages` 中使用 `role` 和字符串 `content`，原始轮次保存到 `source_messages`。助手若含思考标签，须以一段 `<think>…</think>` 开头并紧跟非空答案。适配器拆分思考块和回答块。已有 `loss_config.type_overrides` 按键优先于默认思考倍率 `0.5`。本例显式设零屏蔽思考，选用支持该倍率的编码器和 manual 模式以保留助手权重 `0.75`。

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

Grain 严格读取原始 JSONL（含数值精度和行长检查）。规范化来源身份由原始快照和 `fsb-v1-think/normalize-v1` 派生，同源独立导出三种格式可核对身份。独立 `thinking` 块需要支持它的编码器（如原配方 Qwen3）。单轮 user/assistant FSB 可选 Grain 的 `family="kimi_vl_thinking_2506"`，保留思考块。

在仓库根目录将原始 UTF-8 JSONL 规范化为新包。每行 `messages` 中的消息只含 `role` 和字符串 `content`（system/user/assistant），须含用户提问且以助手正文结束。脚本清除已知异模型标记，将助手开头的 `<think>...</think>` 和后续正文拆成块，保留顶层字段。错误按流和零基行号报告。已分块数据直接使用下方无损转换。

```bash
python scripts/data/prepare_fsb.py --input /data/fsb_v1_think.jsonl --output /data/fsb.parquet --stream-id fsb
python -m titaninfra.data.grain_cli inspect /data/fsb.parquet --stats
```

预留临时规范化 JSONL 空间。将完整包目录（`.parquet`、`.jsonl` 或 `.lance`）传给稠密 Qwen3-8B SFT 示例。`Trainer` 从 manifest 继承 `stream_id` 和 `split`，显式冲突会报错。普通文件沿用 `instruction-messages`。使用本地 HF 权重和分词器以及新的输出目录。此配方与 30B-A3B MoE 任务（EP=8、CP=2）独立。

```bash
torchrun --standalone --nproc-per-node=8 examples/sft.py --data /data/fsb.parquet --model-dir /models/Qwen3-8B --output /outputs/fsb-8b
```

训练前核对打包结果：默认 `exact` 下，`repeat=3`、`full_sample` 和 `strict` 要求完整对话（按 `seq_len=8192` 检查分词长度），每步恰好有 `8192 × DP` 个移位后的真实输入 token（此处为 65536）。打包行跨越更新边界或尾批不足都会导致预检失败。准备成功的小包也可能无法对齐。

#### Grain 文档分词统计

`inspect --stats` 只统计原始结构。以下命令使用本地分词器与原生 Grain 文档路径，只读扫描 JSONL、Parquet、Lance 或完整包。仅对已审查的 Kimi 分词器使用 `--trust-local-code`。

```bash
python -m titaninfra.data.grain_token_stats /data/chat.parquet --data-type messages --family kimi_vl_thinking_2506 --tokenizer /models/Kimi-VL-A3B-Thinking-2506 --trust-local-code --seq-len 4096 --message-mask '{"history_scope":"all_assistant","type_overrides":{}}'
python -m titaninfra.data.grain_token_stats /data/text.jsonl --family qwen2_5 --tokenizer /models/Qwen2.5-Instruct --seq-len 32768
python -m titaninfra.data.grain_token_stats /data/chat.jsonl --data-type messages --family qwen2_5 --tokenizer /models/Qwen2.5-Instruct --seq-len 32768
python -m titaninfra.data.grain_token_stats /data/text.jsonl --family qwen3 --tokenizer /models/Qwen3-8B --seq-len 4096 --no-bos-eos
python -m titaninfra.data.grain_token_stats /data/chat.jsonl --family inkling2_loop --tokenizer /models/Mini --seq-len 4096 --data-type messages --vision
```

Qwen2.5 纯文本统计（默认或 `--data-type text`）仅在词表定义 BOS 时添加篇首标记，每篇追加一次 EOS，跨打包行不重复添加。`--no-bos-eos` 统计原文。此选项仅用于数据处理。`--data-type messages`（`full_sample`）仅支持纯文本 ChatML 系统、用户和助手消息，不支持结构化思考块、工具调用和媒体。

Mini（`--family inkling2_loop`）纯文本无 BOS，每篇追加一次 EOS（200006）；`--no-bos-eos` 统计原文。文本对话用 `--data-type messages`，图文混合对话再加 `--vision`，采用 `vision-sft` 分辨率策略，允许无图对话。仅此模式报告 `images` 和 `image_tokens`（图像占位符数）。移位前有效标签数与实际 batch 移位后的标签数、损失权重之和是不同口径。

Thinking-2506 消息的 Grain 训练和统计共用 `StreamConfig` 默认值 `manual` 和 `message_mask={}`，只显式指定 `manual` 也适用。样本 `loss_config.type_overrides` 优先于流默认值。显式 `auto` 会报错。显式 `thinking_scale`（包括 0）选择无 mask 的旧 manual 路径，与显式 mask 互斥；此时非空 `loss_config` 的样本按 `invalid_messages` 排除。报告列出解析后的 `message_mask`、`sft_mask_mode` 和 `thinking_scale`。

Qwen3 文本统计与训练一致：默认每篇追加一次有效 EOS，有 BOS 时在篇首添加一次。`--no-bos-eos` 省略两端标记。消息按 `full_sample` 准入。`count = accepted + excluded + pending`，`reasons` 按原因汇总排除数。`encoded_tokens`、`valid_labels`（标签非 -100）和 `max_length` 仅统计已接纳文档，在打包、移位和填充之前计算，不能用于推算实际训练步数。可用 `--batch-size` 和 `--max-bytes` 限制读取窗口。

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

`write` 和 `convert` 处理完整源，目标必须是新目录。用 `--src-format` 或 `--dst-format` 指定格式。`--max-bytes` 是每个源窗口的正整数预算（默认 268435456 字节）；`read` 先读取一个窗口再截断字符串，其余命令用 `--batch-size`（默认 32）。原始根目录用 `--split`、`--stream-id`；基准单独用 `--baseline-format`、`--baseline-split`、`--baseline-stream-id`。任一侧为 bundle 时传整个目录，省略该侧分区和流参数以继承身份。退出码 0 表示成功；1 表示基准内容、数量或身份不一致，检查报告的 `ordinal` 和 `field`；2 表示参数、格式、数据或 I/O 错误。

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

在仓库根目录使用 Grain 训练环境和上文准备的 Qwen3 分词器运行 [Qwen3 示例](../../examples/elastic_grain.py)。示例从头初始化 0.6B 模型。`prepare` 会将九条完整的 AIME 对话写入新的 Parquet 分区；如果 `train` 目录已存在，命令会停止以保护原数据。

```bash
demo=$(mktemp -d)
python examples/elastic_grain.py prepare "$demo/data"
torchrun --standalone --nproc-per-node=4 examples/elastic_grain.py train "$demo/data" \
    --tokenizer tests/fixtures/tokenizers/qwen3 --output "$demo/run"
```

配方设置 `data_backend="grain"`、`grain_end_policy="strict"`、`seq_len=896`、`global_batch_size=3` 和 `local_batch_size=1`，用 `full_sample` 保留完整对话。设置 `repeat=2` 并关闭打乱后，调度器会推导出四次更新。这种有限配方省略 `steps`。

在同一个终端读取本次运行的日志。五列依次是从零开始的步号、每卡微批轮数（`gas`）、完整对话数、真实输入数和有效标签数。

```bash
python - "$demo/run" <<'PY'
import json
import sys
from pathlib import Path

log, = Path(sys.argv[1]).glob("logs/sft/*/attempt-*/grain.jsonl")
with log.open(encoding="utf-8") as events:
    for line in events:
        event = json.loads(line)
        print(event["step"], event["gas"], event["global_trajectories"],
              event["global_input_tokens"], event["global_loss_tokens"])
PY
```

```text
0 1 4 2688 2281
1 2 5 2688 2197
2 1 4 2688 2281
3 2 5 2688 2197
```

前四条对话分配给四张卡，一轮即可完成。接下来的五条对话需要两轮，第二轮含三个空行。两次更新各消费 2,688 个真实输入。九条对话各训练两遍，累计 10,752 个输入和 8,956 个有效标签。行边界取决于样本顺序和分词器。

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

例如，按 AIME SFT 训练样本的历史顺序，使用 Qwen3、`full_sample` 和 `S = 8192` 时，前两行分别提供 5,826 和 5,368 个输入。累计数从 5,826 跳到 11,194，跨过 `T = 8192`。遇到这种**边界冲突**，需要调整配方并重新预检。增加卡数或设置 `drop_last` 都无法让这一步恰好达到预算。

**选择 `TrainConfig.grain_budget_policy`。** 默认 `exact` 要求每步恰好消费 `T` 个真实输入。若允许单步输入量变化，可在 Grain 中显式设为 `cumulative`。要求 `T >= S`、每个规划器内部校准步数为零（包括[双阶段配置](training.md#双阶段-grain-sftcp1)），且所有训练流均使用 `data_type="messages"` 和 `pack_strategy="full_sample"`。验证独立。恢复时沿用相同策略；旧检查点按 `exact` 恢复。

第 `g` 步（从 1 开始）按原顺序选择最接近累计目标的整行前缀，等距时取较短前缀。损失仍按该步实际的全局有效标签数归一化。累计目标与[耗尽策略](#elastic-grain尾批处理)配合使用：

- **固定步数。** 显式设置正整数 `steps`，使用 `proportion` 或不设配额。`grain_end_policy` 可选 `"strict"`（不足时报错）或 `"infinite"`（跨轮读取）。实际累计输入 `A` 满足 `-S <= 2 * (A - g*T) < S`。
- **有限配额。** 所有训练流统一使用 `repeat` 或统一使用 `choose`。必须省略 `steps`，仅允许 `grain_end_policy="strict"`。打包后，设真实输入总数为 `N`，最长行的真实输入数为 `L`。在 `1 <= K <= floor(N/L)` 内取最接近 `N/T` 的整数步数 `K`，等距取小。各步满足 `-L <= 2 * (A - g*N/K) < L`。末步累计输入恰好为 `N`，所有入选轨迹均参与训练，零丢弃。

**稠密 Qwen3 SFT（`T = 8192`）。** 下例构造配置。将 `local` 指向含 `train` 划分的数据集，`tokenizer_path` 指向本地 Qwen3 分词器。启动训练时，按四卡示例将 `model, config, [stream]` 传给 `titaninfra.Trainer`。

```python
from titaninfra import ModelConfig, StreamConfig, TrainConfig

model = ModelConfig(
    name="qwen3/0.6B", dtype="bf16", param_dtype="fp32", ac_mode="none",
    compile=False, attn_backend="flex", attn_mask_type="block_causal",
)
stream = StreamConfig(
    local="./grain-data", split="train", stream_id="sft", proportion=1.0,
    data_type="messages", pack_strategy="full_sample",
)
config = TrainConfig(
    data_backend="grain", grain_budget_policy="cumulative", grain_end_policy="infinite",
    tokenizer_path="./tokenizer", dump_folder="./runs/grain-sft",
    steps=4, global_batch_size=4, local_batch_size=1, seq_len=2048,
    shuffle=True, shuffle_seed=42, num_workers=0,
    optimizer_name="AdamW", optimizer_state_dtype="fp32", lr=1e-4,
    beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.01, max_grad_norm=1.0,
    warmup_steps=1, min_lr_ratio=0.1, lr_decay_type="cosine",
    log_interval=1, ckpt_interval=4,
)
```

**有限配额 Qwen3 SFT。** 新建配置并省略 `steps`。若要选取两条合格样本而非训练三轮，将 `repeat=3.0` 替换为 `choose=2`。

```python
from titaninfra import ModelConfig, StreamConfig, TrainConfig

model = ModelConfig(
    name="qwen3/0.6B", dtype="bf16", param_dtype="fp32", ac_mode="none",
    compile=False, attn_backend="flex", attn_mask_type="block_causal",
)
stream = StreamConfig(
    local="./grain-data", split="train", stream_id="sft", repeat=3.0,
    data_type="messages", pack_strategy="full_sample",
)
config = TrainConfig(
    data_backend="grain", grain_budget_policy="cumulative", grain_end_policy="strict",
    tokenizer_path="./tokenizer", dump_folder="./runs/grain-finite",
    global_batch_size=4, local_batch_size=1, seq_len=2048,
    shuffle=True, shuffle_seed=42, num_workers=0,
    optimizer_name="AdamW", optimizer_state_dtype="fp32", lr=1e-4,
    beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.01, max_grad_norm=1.0,
    warmup_steps=0, min_lr_ratio=0.1, lr_decay_type="cosine",
    log_interval=1, ckpt_interval=4,
)
```

**从历史任务迁移到新的训练任务。** 单独保存历史结果。核对数据源、每流约定的覆盖范围和配额、分词策略（包括长文切分和 BOS/EOS）、完整对话、监督掩码与权重、有效标签分母、模型、优化器、学习率计划和验证规则，确保配方一致。张量、参数和损失数值的精确对照用于排查，跨后端迁移不要求逐项相等。

事先约定对齐的更新窗口和小幅偏差范围，无默认阈值。每步更新后记录从窗口起点累计的真实输入 token 差（Grain 减基线，移位后计数，排除填充），并报告窗口内的最大绝对差和带符号的末值。范围内允许行与微批划分、调度顺序和更新切点略有不同。分别核查缺失、重复的样本实例和监督语义变化。丢样、意外重复或目标改变均不能用调度偏差抵消。

**排查损失。** 用同一份 logits 在有效标签上分别复算 `sum(CE) / N` 和 `sum(w * CE) / N`，与实际损失比较。Grain 使用后者，需核对样本和流配置共同决定的生效权重 `w`、加权分子和整步有效标签数 `N`。

**固定实际抽取顺序。** 按抽取顺序保存记录 ID，并保存预读记录和打包余量。仅对齐分片和设置 `shuffle=False` 不足以复现。

**单独核对逐字节复现。** 记录硬件、PyTorch/CUDA 版本、数据计划和张量摘要。在同一张卡上使用相同的 Grain 第 1 步完整 DCP、种子和三份微批，换用独立编译缓存后，损失相同，但受测梯度和最终参数的摘要不同。使用原运行的受信编译和选核缓存副本，可逐字节复现该次更新。缓存需与 DCP 分开保存，不保证跨环境兼容。

## Elastic Grain：尾批处理

以 `grain_budget_policy="exact"` 为例，`T=8`，打包后各行长度为 `[3, 3, 2, 3]`。第一步消费前 8 个 token，剩下的 3 个由全局策略处理：

- `strict`（默认）：报告末尾不足一步。
- `drop_last`：完成至少一次更新后，只丢弃这一个全局尾批，按顺序记录行标识、内容摘要和流标识，按流统计输入 token 数、有效标签数和轨迹数。整个数据集不足一步时会报错。
- `infinite`：保留长度为 3 的整行，跨 epoch 续读。如果下一轮以 `[3, 2]` 开始，第二步正好消费 8 个 token。训练在指定步数结束。

单个 worker 的队列暂时为空时继续取数，只有确认全局读完才能丢尾。在 `exact` 下，下一整行会超出 `T` 时，调度器报告边界冲突。读取异常时保留上次已提交的游标。

以 AIME 预训练样本为例，按源文件顺序使用 Qwen3、`hard_truncate` 和 `S = 256`，不额外添加 BOS/EOS，96 条训练记录会产生 804 行。设 `T = 768`，前 801 行恰好组成 267 次更新，共 205,056 个输入。最后 3 行只剩 621 个输入。`strict` 会在预检时拒绝该有限计划；`drop_last` 记录这 3 行，已训练输入数为 205,056。

### 逐流循环文本

`infinite` 在全局轮次之间保留整行，短行仍可能跨过 `exact` 更新边界。设置 `grain_end_policy="cycle"` 后，每个流独立从头续读。Grain 用同一流的下一轮补齐 `S + 1` 个位置，再移位得到 `S` 个输入。短尾不会移除该流或改变其混合权重。打乱按各流自己的轮次进行，行内文档的中间切点不额外添加 BOS 或 EOS。

`cycle` 仅限 Grain，须显式设置正整数 `steps`，使用 `exact`，配合 `proportion` 或不设配额。所有训练流须为 `text` 和 `hard_truncate`，不支持多模态、SFT、`choose`、`repeat` 或 `cumulative`。

稠密 Qwen3 示例需导出环境变量 `GRAIN_TEXT`（含 `text` 字段的本地 JSONL 文件或对应的 RecordV1 包目录）、`QWEN3_TOKENIZER`（本地分词器目录）和 `GRAIN_RUN`（新输出路径）。单文件或无分区的包省略 `split`；有分区时使用实际分区名。原始文件与包统一使用 `stream_id="corpus"`，因为流标识变化会影响打乱顺序。转包示例：`python -m titaninfra.data.grain_cli convert tiny.jsonl tiny.parquet --stream-id corpus`。

从原始文件切换到新包时，请启动新任务。跨格式恢复 DCP 要求使用同源的完整 JSONL、Parquet 或 Lance 包，且快照、流身份和配方一致。保存为 `cycle_text.py` 后运行 `torchrun --standalone --nproc-per-node=4 cycle_text.py`。

```python
import os
from titaninfra import ModelConfig, StreamConfig, TrainConfig, Trainer

model = ModelConfig(
    name="qwen3/0.6B", dtype="bf16", param_dtype="fp32", ac_mode="none",
    compile=False, attn_backend="flex", attn_mask_type="block_causal",
)
stream = StreamConfig(
    local=os.environ["GRAIN_TEXT"], stream_id="corpus",
    data_type="text", pack_strategy="hard_truncate", add_bos_eos=True, proportion=1.0,
)
config = TrainConfig(
    data_backend="grain", grain_budget_policy="exact", grain_end_policy="cycle",
    tokenizer_path=os.environ["QWEN3_TOKENIZER"], dump_folder=os.environ["GRAIN_RUN"],
    steps=2, global_batch_size=4, local_batch_size=1, seq_len=256,
    shuffle=True, shuffle_seed=42, num_workers=0,
    optimizer_name="AdamW", optimizer_state_dtype="fp32", lr=1e-4,
    beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.01, max_grad_norm=1.0,
    warmup_steps=1, min_lr_ratio=0.1, lr_decay_type="cosine",
    log_interval=1, ckpt_interval=2,
)
if __name__ == "__main__":
    Trainer(model, config, [stream])
```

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

复制 `examples/elastic_grain.py` 到同目录的 `examples/grain_text.py`，在 `train` 中替换 `stream` 定义：

```python
stream = StreamConfig(local=str(data.resolve()), stream_id="demo", data_type="text",
                      tokenizer_name="qwen3", family="qwen3", add_bos_eos=False,
                      pack_strategy="no_pack", proportion=1.0)
```

将 `TrainConfig` 改为 `steps=2, seq_len=256, global_batch_size=4, ckpt_interval=2`，保留其他参数。每条 257 个 token，移位后 256 个输入和标签，每步 1,024 个，共 2,048 个。

```bash
torchrun --standalone --nproc-per-node=4 examples/grain_text.py train grain-text.parquet \
    --tokenizer tests/fixtures/tokenizers/qwen3 --output "$(mktemp -d)/run"
```
