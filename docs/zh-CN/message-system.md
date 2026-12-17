# TitanInfra Message 系统规范

[English guide](../en/message-system.md) · [README](../../README.md) · [API 参考](api.md) · [数据管道](data.md)

**我们的 Message 系统是为训练而生的。** 它是 SFT 和 Pretrain+SFT 混合训练的
规范表示，不仅承载文本，还承载推理、工具、图像、loss policy 和 history
语义。

本文完整描述当前公开的 Message IR、原生编码路径和 MDS 集成。函数签名也可
在 API 参考文档中查阅。

## 1. 范围与设计原则

Message 系统覆盖：

- 规范的 `SFTSample` 与 `Message` schema；
- text、thinking、tool、image 和 history-summary blocks；
- assistant loss mask，以及受支持的逐消息/逐 block 权重；
- `thinking_intent`、history policy 和 turn 截断；
- 原生 per-family 编码与能力检查；
- MDS 转换、直接 tokenize、packing 和校验。

生产训练路径使用原生 Python encoder。Jinja 不作为训练渲染器，只在适用的
测试路径中作为 oracle。原生 RL（GRPO/PPO）的 prompt 渲染——包括有界多轮
对话——同样走原生 encoder；RL `renderer` 使用 family-aware parser 与 stop policy，
不存在独立的 RL message schema；RL 语义沿用本规范定义的消息结构。

核心不变量是：

> **Token 与其 loss 语义必须在同一条路径中共同生成。**

不要先渲染字符串，再通过字符串匹配反推 assistant mask。

## 2. 规范对象模型

### `SFTSample`

```python
SFTSample(
    messages=[...],                 # 必填，有序 Message 列表
    system="You are helpful.",     # 可选顶层 system prompt
    tools=[...],                    # 可选工具声明
    loss_config=LossConfig(...),    # 可选 block 类型覆盖
    thinking_intent=ThinkingIntent(...),
)
```

| 字段 | 类型 | 含义 |
|---|---|---|
| `messages` | `list[Message]` | 有序对话轮次，必填且非空。 |
| `system` | `str | None` | 顶层 system prompt，默认不参与 loss。 |
| `tools` | `list[Tool] | None` | 由原生 family encoder 渲染的工具声明。 |
| `loss_config` | `LossConfig` | 通过 `type_overrides` 设置 block 类型 loss 覆盖。 |
| `thinking_intent` | `ThinkingIntent | None` | 样本级推理 mode 和 effort。 |

`history_policy` 刻意配置在 **`StreamConfig`**，而不是每条 sample 上。这样
同一份落盘数据可以在不同 recipe 中复用。

### `Message`

```python
Message(
    role="assistant",
    blocks=[...],
    weight=1.0,       # 可选
    name=None,        # 可选兼容字段
    task=None,        # DSv4 专用 action/task 转换标记
)
```

| 字段 | 类型 | 含义 |
|---|---|---|
| `role` | `str` | 通常是 `system`、`user`、`assistant` 或 `tool`；DSv4 内部还建模 `developer` 和 `latest_reminder`。 |
| `blocks` | `list[Block]` | 有序富内容 blocks。 |
| `weight` | `float | None` | 可选消息级权重；规范 normalized message 契约要求其归一化到 `[0, 1]`。 |
| `name` | `str | None` | 可选兼容名称字段。 |
| `task` | `str | None` | DSv4 专用 task 标签，例如 `action`。 |

新数据集应使用 `blocks`。旧 `content` 和 HF 风格字段仍由 normalize 和转换
路径兼容处理，但 rich blocks 是稳定的训练表示。

## 3. Block 类型

### `TextBlock`

```json
{"type": "text", "text": "Solve 2+2.", "weight": null}
```

普通文本。Assistant 文本通常参与训练，system/user/tool 文本通常被屏蔽。

### `ThinkingBlock`

```json
{"type": "thinking", "text": "Add the numbers.", "weight": null}
```

推理内容，根据最终 policy 和 family 支持决定是否参与 loss。不要在 `text`
中自行加入 `<think>` 标签，wire envelope 由原生 encoder 负责。

### `ToolUseBlock`

```json
{
  "type": "tool_use",
  "id": "call_1",
  "name": "search",
  "input": {"query": "TitanInfra"},
  "weight": null
}
```

Assistant 发起的工具调用。`id` 与后续 tool result 配对；`input` 是字典，
不是 JSON 字符串。

### `ToolResultBlock`

```json
{
  "type": "tool_result",
  "tool_use_id": "call_1",
  "text": "TitanInfra documentation",
  "is_error": false,
  "weight": null
}
```

工具返回结果，默认不参与 loss。`tool_use_id` 必须匹配此前的
`ToolUseBlock.id`。

### `ImageBlock`

```json
{
  "type": "image",
  "source": {"type": "base64", "data": "<base64-encoded image>"},
  "weight": null
}
```

SFT 接受 `base64` 或 `bytes` 来源，JSONL 推荐使用 base64。Qwen3.5 和
Inkling 2 Mini 均支持 user 图像，图像 token 不参与 loss。Mini 还支持关联唯一调用 ID 的
tool 图像，以及将并行调用的结果分成多条 tool 消息。

### `HistorySummaryBlock`

```json
{
  "type": "history_summary",
  "text": "Earlier turns established the task constraints.",
  "compressed_turn_count": 3,
  "style": "system_prefix",
  "weight": null
}
```

上游生成的历史摘要。`normalize` 不会自行创造摘要文本。`style` 可取
`latest_reminder`、`system_prefix` 或 `ephemeral_block`，是否生效取决于
family。`compressed_turn_count` 记录摘要替代的历史轮数。

### Block weight 不是通用能力

Block schema 中虽然存在 `weight`，但它不是原生训练路径的通用开关。只有
目标 family 明确声明 per-block loss 支持时才能使用；否则 dispatch 会警告，
encoder 可能忽略它。文档推荐的训练路径使用 message weight、
`sft_mask_mode` 和受支持的 `type_overrides`。

## 4. Loss 与 mask 语义

### `sft_mask_mode="auto"`

默认行为：

- assistant 消息权重为 1；
- system、user、tool 消息权重为 0；
- 显式 `weight: 0` 始终生效；
- 非零自定义 assistant 权重会归一化为 1。

因此 auto 是 assistant-only 二值 loss，唯一例外是显式屏蔽。

### `sft_mask_mode="manual"`

逐消息权重原样保留。`0.5` 等连续值可以缩放消息贡献。规范 normalized
message 契约要求权重位于 `[0, 1]`。

### `train_on_inputs=True`

直接调用 `tokenize_sample` 和底层工具路径时，可以把包括 prompt 在内的所有
消息权重设为 1。`StreamConfig` 不提供这个开关。

### `loss_config.type_overrides`

Family encoder 可以应用 block 类型倍率，例如：

```json
{"loss_config": {"type_overrides": {"thinking": 0.5, "tool_use": 0.0}}}
```

是否支持取决于 family。不能假设所有 block 类型或所有 family 都支持相同
override。

### Labels 与 positions

最终 `EncodedSample` 包含：

- `input_ids`：token ID；
- `labels`：参与 loss 的位置为 token ID，否则为 `IGNORE_INDEX = -100`；
- `positions`：每个文档开头为 `0`，文档内递增；
- 可选 `loss_weights`：当前 policy 提供的逐 token 倍率；
- 可选 `pixel_values` 和 `grid_thw`：多模态输入。

Padding 属于 packer/dataloader，使用 `-1` position，encoder 不做 padding。
FlexAttention 文档 mask 由下游根据 `positions == 0` 推导，而不是使用
BOS/EOS 作为文档边界。

## 5. Thinking intent

```json
{
  "thinking_intent": {"mode": "on", "effort": "high"},
  "messages": [...]
}
```

| 字段 | 取值 | 语义 |
|---|---|---|
| `mode` | `on`、`off` 或省略 | 在 family 支持时控制样本推理分支开关。 |
| `effort` | `low`、`medium`、`high` 或省略；Mini 还支持 `none`、`minimal`、`xhigh`、`max` 和 `[0, 0.99]` 内的数值 | GPT-OSS 和 Inkling 2 Mini 渲染推理强度提示。其他家族会警告并忽略标准取值。 |

该 intent 作用于整个样本，而不是单条 message。这与推理时选择下一次回答
的推理行为相符，而不是逐条修改历史消息。

## 6. History policy

在 `StreamConfig(history_policy=...)` 上配置：

```python
history_policy = {
    "keep_last_n": 1,
    "per_type": {
        "thinking": {"action": "drop"},
        "tool_result": {"action": "drop"},
    },
}
```

### 字段

| 字段 | 含义 |
|---|---|
| `per_type` | 将 block 类型映射到 `HistoryAction` (`keep`, `drop`, `summarize`)；未声明类型默认 keep。 |
| `keep_last_n` | 将最近 N 个 assistant 回合保留为 current，更早轮次为 history。 |
| `insert_summary` | 用上游提供的 `HistorySummaryBlock` 内容替换整个 history 区域。 |

`NormalizedMessage.turn_role` 描述上下文位置，与说话者角色独立。未指定窗口时，
最后一条 user 之前为 `history`，其余为 `current`。指定 `keep_last_n` 后，从后数 N 条
assistant，并纳入前导 user/system，遇到 tool 或 assistant 停止；若全部能放下则全为
current。普通显式策略要求在 `StreamConfig` 同时提供 N ≥ 1 和非空 `per_type`。
归一化将历史消息权重置零，删除块后可能保留空消息壳。无策略时，history 标签本身
不会屏蔽消息。Dispatch 不自动套用 `DEFAULT_HISTORY_POLICY`。

逐块 `summarize` 用 `summary_template` 格式化文本。另一条路径 `insert_summary=True`
与 `keep_last_n` 互斥，忽略 `per_type`；若上游摘要块到达归一化层，用标为 `summary`
的零权重 system 轮替换历史。没有摘要块时历史会消失。**这些 encoder 仅建议使用
keep/drop**。符合 schema 不保证摘要会被渲染，各摘要样式均无保底回退。

## 7. Tool 声明与转换

### Tool schema

```python
Tool(
    name="search",
    description="Search an index",
    input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
)
```

字段名是 `input_schema`，不是 `parameters`。原生 encoder 会将其投影到该
family 所需的声明位置和格式。

### Rich → HF messages

```python
from titaninfra.data.sft.message_converter import normalize_to_hf_messages

hf_messages, weights = normalize_to_hf_messages(
    rich_messages,
    system="You are a helpful assistant.",
)
```

返回 `(hf_messages, weights)`。Text/thinking block 渲染为 HF content，推理
内容可保留在 `reasoning_content`，tool call 转为 HF `tool_calls`，tool
result 使用 `tool_call_id`。返回的 weights 与消息逐条对齐，不是最终逐 token
mask。

### HF messages → rich IR

```python
from titaninfra.data.sft.message_converter import to_ir_messages

rich_messages = to_ir_messages(hf_messages)
```

HF text、`reasoning_content`、`tool_calls` 和 `tool_call_id` 会转换为 rich
blocks。反向转换保留普通 `thinking + text` 的顺序和内容，不会将其合并成
单个 text block。

这些函数只转换消息结构，不负责 tokenize 或写 MDS。

## 8. 原生 encoder family 与能力边界

十个 SFT encoder 均声明文本、system、多轮、消息权重与 `FEATURE_HISTORY_POLICY_DROP`。Y 表示声明，— 表示未声明。工具包括声明、调用和结果。思考包括当前轮、历史轮与 mode；`gpt_oss` 和 `inkling2_loop` 声明 effort。Stop/parser 列标记支持 RL 消息协议的九个家族。

| 家族 | 工具 | 并行调用 | 思考 | 图像 | History | 摘要 block/style | Stop/parser |
|---|---|---|---|---|---|---|---|
| `qwen3` | Y | Y | Y | — | drop | — | Y |
| `qwen3_5` | Y | Y | Y | Y | drop | — | Y；Qwen3 bare header trailer |
| `qwen2_5` | — | — | — | — | drop | — | Y |
| `llama3` | — | — | — | — | drop | — | Y |
| `deepseek_v3` | Y | Y | — | — | drop | — | Y |
| `deepseek_v4` | Y | — | Y | — | drop | `latest_reminder` | Y |
| `gpt_oss` | Y | Y | Y | — | drop | — | Y |
| `gemma4` | Y | Y | Y | — | drop | — | Y |
| `kimi_vl` | — | — | — | — | drop | — | Y |
| `inkling2_loop` | Y | Y | Y | Y | drop | — | — |

[Inkling 2 Mini](training.md#inkling-2-mini) 在文本和图文 SFT 中使用原生消息编码。`mode="off"` 渲染 effort 0，默认值为 0.9。每个 assistant 轮次有一个受监督的 EOS，图片位置与填充不参与损失。网络固定循环三轮，与 effort 独立。

DeepSeek V4 和 Kimi-VL 均声明 `FEATURE_HISTORY_SUMMARY_BLOCK`，分别支持
`FEATURE_HISTORY_SUMMARY_LATEST_REMINDER` 和 `FEATURE_HISTORY_SUMMARY_SYSTEM_PREFIX`。
其他家族拒绝摘要。所有家族均拒绝逐类型 `summarize` 和 `ephemeral_block`。
`require_normalized_history`
在 SFT dispatch 与 RL prompt 构造中归一化后校验策略能力。不支持的 block 产生结构化
`capability_mismatch` 告警并裁剪；assistant 内容全部丢失时可抛 `EmptyAssistantError`。
不支持的摘要操作会抛 `ValueError`。

## 9. 运行时编码管线

```text
raw sample dict
  → dispatch.tokenize_sample
      → block/feature 能力检查
      → normalize 为 NormalizedSample
      → LossPolicy.resolve_weights
      → 原生 family router/encoder
      → Segment 列表
      → Assembler
  → EncodedSample
```

### Normalized 结构

`NormalizedSample` 携带规范化消息、system、tools、thinking intent 和
history policy。`NormalizedMessage` 携带 role、blocks、解析后的 weight、
turn role 和可选 task。这些结构不可变，使非法 encoder 输出在边界处失败。

### Segment 与 token class

`Segment` 描述一个 wire-level 单元，包括：

- text 或预编码 token IDs；
- kind：`MARKER`、`STOP_MARKER`、`CONTENT`、`THINKING`、`TOOL_CALL`、
  `TOOL_RESULT`、`SYSTEM`、`TOOLS_HEADER` 或 `IMAGE`；
- role、generation flag 和 token class（`PROTOCOL`、`DECODED`、`METADATA`）；
- scale factor 和派生的 `loss_scale`。

结构性 base mask 只训练模型自行解码的 assistant content、thinking、tool
call 和 stop marker。Protocol framing、tool result、system 文本和图像被
屏蔽。Metadata 与 protocol token 不同，不能静默当作可训练内容。

Assembler 在 tokenize 前合并兼容的相邻 text segments，以保留 BPE 边界，
然后输出对齐的 IDs、labels、positions 和可选权重。除非调用方显式允许
segment 对齐截断，否则截断会明确失败。

### RL 提示与文档边界

预训练文本绕过对话编码。CPT 的消息流沿用 SFT 规则。RL 复用归一化、路由、家族分段与组装，
为以 user 结尾的提示设置生成边界。`titaninfra.data.sft.renderer.render_prompt` 返回
`RenderedPrompt`，包含 `token_ids`、`stop_policy`、`token_spans` 中的半开 `TokenSpan`
区间，以及记录家族、encoder、renderer、可用 tokenizer 元数据、生成尾缀与选项的
`RenderReceipt`。`FamilyMessageRenderer(tokenizer, family)` 提供 family-aware 渲染与 parser bridge；
`KimiVLRenderer` 是 Kimi 专用子类。九个家族均提供 CPU `stop_policy` 和原生 ID-level
`parse_completion`。ChatML/DSv3、Harmony/Gemma4、Kimi 与 DSv4 parser 均按对应 wire grammar
校验结束标记。Qwen3.5 的 RL trailer 使用 Qwen3 bare assistant header，其 SFT empty-thinking
envelope 属 class-C recipe difference。Gemma4 的 RL trailer 同样为 bare `<|turn>model\n`，模板
channel framing 属 class-C formatting。仅 DeepSeek V4 接受
`HistorySummaryBlock(style="latest_reminder")`，并支持多轮 RL 摘要压缩：逐 token 保持 system 前导与
保留轮次不变，摘要 span 零损失（在实现旧摘要组合前，重复摘要压缩会 fail closed）。
`tests/sft/test_golden_token_matrix.py` 检查 SFT mask/stop、RL prefix、spans、receipt
与摘要 admission，九个家族的多轮 SFT/RL prompt 均满足精确前缀一致。GPT-OSS 遵循官方 Harmony
`loop.last` 规则：历史 `final` 轮以 `<|end|>` 收尾，仅会话最后一条消息使用 `<|return|>`，因此
`bridge` 对采样 `<|return|>` 被历史重写为 `<|end|>` 的情况拒绝 `EXTEND`，需显式 `FULL_RENDER`。
`HistoryPolicy.insert_summary` 要求 `FEATURE_HISTORY_SUMMARY_BLOCK` 及对应 style 能力位；同一样本
混入冲突摘要 style 或多个摘要块会抛出 `ValueError`。CPU protocol、tokenizer fixture 和 engine evidence
分层；仅 Kimi 有真实 vLLM 0.33 stop-retention 证据，DeepSeek V4 的
`retains_stop_token` 未知。

`EXTEND` 要求采到停止标记，且新提示精确以前一提示和采样结果开头。保留原始采样 IDs 和
行为 logprobs，屏蔽环境增量。可选的消息压缩按 token 预算从最旧的完整交互开始删除。
`HistoryWindow` 固定 `HistoryPolicy` 选中的交互区间，RL 检查摘要能力。`CompactionEvent` 记录替换区间与保留后缀。`FULL_RENDER` 开启新的轨迹 `Segment`，
使用独立训练文档和 `cache_salt` 隔离 KV，各文档共享同一 sibling 的优势。压缩仅支持
同步 GRPO，排除 R3、TIS 和 MTP。`weight_version_spans` 追踪采样 token，默认拒绝混合版本。
审计计数不开放异步中断轨迹的训练准入。

### 摘要、恢复与图文轨迹

- Kimi-VL 将非空 `HistorySummaryBlock(style="system_prefix")` 放在首条 user 之前，作为独立的零损失 system 轮。SFT 与 RL 在归一化后共用 `require_normalized_history`，同时检查摘要块和样式能力，拒绝不匹配的组合。
- `MessageEnvironmentConfig.compaction` 的 `policy=PolicyCompactionConfig(enabled=True)` 让当前策略把旧记忆与被替换交互合并为摘要（默认上限 128 token，并在请求层硬限制 `max_tokens`）。默认关闭；仅 `train_summary_tokens=True` 时，将采样摘要及其行为概率投影为独立辅助文档，沿用该 episode 的 GRPO 优势。`stop` 摘要屏蔽 EOS，`length` 截断摘要训练全部上限内内容 token；后续提示中的摘要始终零损失。版本或权重区间不符始终响亮失败；空摘要或超限摘要由 `on_invalid_summary` 控制（默认 `"drop_oldest"` 降级为裁剪最旧交互或沿用已有记忆且不训练新摘要，`"fail"` 直接报错）。
- `turn_ledger` 指向本次运行共享的 SQLite 文件。恢复时 `TurnLedger` 核对检查点身份，复用已完成结果；续轮从已提交边界调用环境的 `resume_turn`，无法恢复则排除。中断的 `in_flight` 轮按基础设施错误排除，避免重复执行工具。
- `TrajectoryTree` 在同一分支追加（`CLEAN`）、从父段分叉（`FORK`），或在显式 `max_realign_tokens` 预算内替换父段末次响应的后缀（`REALIGN`）。导出训练文档默认只监督一次共享前缀，独立采样得到的相同 token 仍分别计入。
- 单轮 Kimi-VL 消息 GRPO 显式开启 `generator.image_inputs=True`（默认关闭；`max_turns=1`、`cp=1`、关闭专家回放）。RL 在文本编码前把 user 的 `ImageBlock` 转成带 SHA-256 的 RGB PNG 和网格占位符。vLLM 收到每图一个占位 token 和 `content_parts` 后展开；训练端 `KimiImageBatcher` 校验处理器网格与展开位置，视觉编码器和投影层冻结。该适配独立于 SFT encoder 的原生图像能力声明。

## 10. MDS 转换

`convert_messages_to_mds` 使用与运行时训练相同的原生 encoder 写入 rich
messages，保证 token 统计与 loss mask 共用同一实现。

```python
from titaninfra.data.converter import convert_messages_to_mds

stats = convert_messages_to_mds(
    source="/data/raw/sft.jsonl",
    output="/data/mds/sft/train",
    tokenizer_path="/models/Qwen3-8B",
    tokenizer_name="qwen3",
    family="qwen3",
    messages_key="messages",
    num_shards=16,
    overwrite=True,
)
```

必填参数为 `source`、`output`、`tokenizer_path` 和 `family`。
`tokenizer_name` 应显式设置为与 `StreamConfig.tokenizer_name` 一致。

MDS 列：

| 列 | 内容 |
|---|---|
| `messages` | JSON 消息负载 |
| `stream_id` | 数据流 ID |
| `token_count` | 原生 token 数 |
| `loss_config` | 序列化 loss 覆盖 |
| `system` | 序列化 system prompt |
| `tools` | 序列化工具声明 |

返回字典包含 sample/token/shard 统计，同样的数据写入
`stream_stats.json`，供调度使用。

## 11. 直接 tokenize_sample API

```python
tokenize_sample(
    sample_json,
    tokenizer,
    family,
    *,
    max_length=None,
    loss_config=None,
    truncate_at_last_segment=False,
    sft_mask_mode="auto",
    train_on_inputs=False,
    history_policy=None,
    resolution_policy=None,
    spatial_merge_size=None,
    decoded_images=None,
) -> EncodedSample
```

`sample_json` 是原始字典，不是已解码的 `SFTSample` 对象。需要直接 tokenize
时，先用 `decode_sample` 做 schema 校验，再把 `json.loads(raw)` 传给
`tokenize_sample`。

## 12. 校验与失败行为

系统会拒绝或报告非法输入，不会静默生成零 loss 样本：

- schema 或 block 字段错误会在 decode 时失败；
- 不支持的 block 按能力规则警告并裁剪；
- 裁剪后所有 assistant 内容为空时抛出 `EmptyAssistantError`；
- 非法 tool ID 配对会失败；
- 未显式启用 segment 对齐截断时，超长 segment 会失败；
- 首个 segment 超过 `max_length` 时抛出 `TruncatedToEmptyError`，由 streaming
  调用方警告并跳过。

不要通过在原生管线之外渲染字符串绕过这些检查。

## 13. 完整示例

### 推理 SFT

```json
{
  "system": "You are a careful assistant.",
  "thinking_intent": {"mode": "on", "effort": "high"},
  "messages": [
    {"role": "user", "blocks": [{"type": "text", "text": "Solve 2+2."}]},
    {"role": "assistant", "blocks": [
      {"type": "thinking", "text": "Add the numbers."},
      {"type": "text", "text": "4"}
    ]}
  ]
}
```

`effort` 调节 GPT-OSS 与 Inkling 2 Mini 的推理强度提示。除 Mini 外，九个家族的 SFT 与 RL prompt 入口都拒绝 Mini 专用的 effort 取值。

### Tool loop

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

### 图文交错消息

```json
{
  "role": "user",
  "blocks": [
    {"type": "text", "text": "Compare these images."},
    {"type": "image", "source": {"type": "path", "data": "/data/first.jpg"}},
    {"type": "text", "text": "Then describe the second."},
    {"type": "image", "source": {"type": "path", "data": "/data/second.jpg"}}
  ]
}
```

## 14. 兼容与扩展规则

- 新字段以追加方式加入，不改变既有字段含义。
- Family 专属 wire 行为保留在该 family encoder 内。
- 新能力必须显式声明，并为每种行为添加测试。
- 按 token position 保持 `input_ids`、`labels`、`positions` 和可选
  `loss_weights` 对齐。
- 保证转换时统计与运行时原生编码一致。
- 跨环境比较行为时，固定同一 TitanInfra 和 TorchTitan revision。

更多使用说明见数据格式、API 参考和训练 recipe 文档。

### Kimi-VL 图文会话

`image_inputs=True` 支持 Kimi-VL-A3B GRPO 的 1–8 轮消息，要求 `cp=1`，关闭专家回放与压缩。每轮按序提交全部图片。EXTEND 核对原始采样前缀和历史图片身份，仅训练助手采样位置。可选异步 `score_session(session_id, policy_version)` 在关闭前返回模型不可见的 `SessionScore`。`require_session_score=True` 时缺失回执会排除轨迹；身份、轮数错配或分数非有限值也会排除轨迹。
