# TitanInfra Message 系统规范

[English guide](../en/message-system.md) · [README](../../README.md) · [API 参考](api.md) · [数据管道](data.md)

**我们的 Message 系统是为训练而生的。** 它是 SFT 和 Pretrain+SFT 混合训练的
规范表示，不仅承载文本，还承载推理、工具、图像、loss policy 和 history
语义。

本文完整描述当前公开的 Message IR、原生编码路径和 RecordV1 集成。函数签名也可
在 API 参考文档中查阅。

**Kimi-VL-A3B（16B MoE）** 的纯文本对话采用 `data_type="messages"`、`family="kimi_vl"`、`sft_mask_mode="manual"` 和 `pack_strategy="full_sample"`。本例使用二值消息权重。模型执行见 [Kimi-VL 训练与并行](kimi-vl-5d.md)。

Grain 处理 SFT 数据时，打包前先检查完整对话的编码长度。最后一个 token 只作预测目标，因此 `full_sample` 和 `no_pack` 都能容纳 `seq_len + 1` 个 token。超过此长度就整条跳过。消息流禁止使用 `hard_truncate` 和 `sentence_boundary`。

## 1. 范围与设计原则

Message 系统覆盖：

- 规范的 `SFTSample` 与 `Message` schema；
- text、thinking、tool、image 和 history-summary blocks；
- assistant loss mask，以及受支持的逐消息/逐 block 权重；
- `thinking_intent`、history policy 和 turn 截断；
- 原生 per-family 编码与能力检查；
- RecordV1 转换、直接 tokenize、packing 和校验。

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
    messages=[...],                 # required, ordered Message list
    system="You are helpful.",     # optional top-level system prompt
    tools=[...],                    # optional tool declarations
    loss_config=LossConfig(...),    # optional block-type overrides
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

`titaninfra.data.schema.LossConfig` 是保存在单条样本里的 `msgspec.Struct`。
要设置数据流的监督规则，请从 `titaninfra.config` 导入 `MessageMaskConfig`。

SFT 在 `StreamConfig` 上配置 `history_policy`，RL 在 `MessageEnvironmentConfig`
上配置。这样不同配方可以复用同一份落盘样本。

### `Message`

```python
Message(
    role="assistant",
    blocks=[...],
    weight=1.0,       # optional
    name=None,        # optional compatibility field
    task=None,        # DSv4-specific action/task transition tag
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

### `ActionBlock` 和可选的动作后训练 recipe

[动作后训练模块](../../titaninfra/recipes/action/README.md) 集中说明词表准备、导出和新增模型的接入步骤。

动作是带语义的 assistant 文本。数据只存动作内容，边界符由模型自己的编码器插入。

```json
{"role":"assistant","blocks":[{"type":"action","text":"1,2;","weight":0},{"type":"action","text":"3,4"}]}
```

相邻动作块只生成一组边界符。这里第一段是已执行动作，作为上下文保留。若改变权重的位置
会切开一个 token，样本会被拒绝。默认的 `supervise_only=["action"]` 只监督动作内容和
新增的动作专用标记。开始标记跟随第一段权重，结束标记跟随最后一段权重。原生角色、
消息结束符、EOS、图片、思考、工具和普通文本都不参与此项损失。块内的显式权重无法重新启用
白名单外的监督。

```python
from titaninfra.recipes import ActionRecipe

recipe = ActionRecipe(family="inkling2_loop", reserved_ids={"<|content_action|>": 200007})
model = recipe.prepare("/models/mini-float", "/models/mini-action")
# In each worker, use model = recipe.attach("/models/mini-action").
# Merge model.train_options into a fresh TrainConfig and model.stream_options into StreamConfig.
# For RL, use str(model.path) as the HF model path and model.rollout_options in RolloutConfig.
center = model.message_center(reasoning_effort="none")
prompt = center.render([{"role": "user", "content": "Move the gripper."}])
# After training, run model.export(checkpoint, output, model_name="inkling2_loop/Mini").
```

准备阶段只执行一次，输入是转换后的浮点 HF 模型。训练进程用
`recipe.attach("/models/mini-action")` 打开准备好的目录。首次 SFT 使用
`TrainConfig(**model.train_options, ...)` 和 `StreamConfig(**model.stream_options, ...)`，
图文数据另传 `resolution_policy`。RL 使用同一个 `str(model.path)` 和
`RolloutConfig(**model.rollout_options, ...)`。普通训练无需引入 recipe。

- Inkling-2-Mini 使用 `<|content_action|>` 和原生消息结束符。示例显式复用原版 Mini 的
  200007 空槽。切换版本应重新核对。200054 是图片占位符，禁止复用。省略空槽映射时追加
  ID，新增行按原分词结果求均值初始化。当前打包版 Mini vLLM 需要原始矩阵大小，RL 请用空槽。
- Qwen3 在 assistant 末尾用 `<action>` 和 `</action>` 包住一段动作，同轮不能混合工具调用。
  尚未适配的模型明确拒绝该 recipe。带权重的 RL 不支持同时开启专家路由回放。
- 完整 DCP 保留续训状态和词表版本。准备好的模型和 `to_hf` 导出的 safetensors 目录
  带有扩展词表、`vocab_override.json` 和独立的 `encoding/` 包。训练后可调用
  `model.export(checkpoint, output, model_name="inkling2_loop/Mini")`。检查代码后可在模型目录运行以下代码。

```python
from encoding import load_encoder

encoder = load_encoder(reasoning_effort="none")
ids = encoder.encode_messages([{"role": "user", "content": "Move the gripper."}])
# Only newly sampled IDs, including the actual stop token, belong in decode_completion.
# result = encoder.decode_completion(new_ids, finish_reason="stop")
```

解码只传新采样的 ID，保留真实停止 token。图文输入用 `encoder.render` 获取图片和占位符。
`encoder.apply_chat_template` 提供单对话兼容入口。动作模型移除原 Jinja，普通
`AutoTokenizer` 不会自动执行模型目录里的 Python。连接使用同一权重和词表的 vLLM
token 接口时，可用 `await center.generate(messages, config=client_config,
request_id="case-1", verify_action=True)` 对照原始采样 ID、停止位置与原生 SFT 动作标签。
训练和推理的 thinking effort 必须一致。Inkling 的单轮轨迹回放还核对图片与监督权重。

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

SFT 接受 `base64` 或 `bytes` 来源。Parquet/Lance 消息使用二进制 `bytes`；JSONL 仅承载纯文本，携带多模态媒体会被拒绝。Qwen3.5 和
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

在 manual 模式下用 `message.weight` 控制整条消息。给助手设置 `block.weight` 前，请核对下方原生监督能力表。

## 4. Loss 与 mask 语义

### `sft_mask_mode="auto"`

默认行为：

- assistant 消息权重为 1；
- system、user、tool 消息权重为 0；
- 显式 `weight: 0` 始终生效；
- 非零自定义 assistant 权重会归一化为 1。

因此 auto 是 assistant-only 二值 loss，唯一例外是显式屏蔽。

### `sft_mask_mode="manual"`

编码器会保留 `[0, 1]` 范围内的逐消息权重。使用二值监督时，用 0 屏蔽回复，用 1 监督回复。检查移位后的标签时忽略 `-100`。[独立编码示例](api.md#to_ir_messages)可在训练之外检查分数权重。

### `train_on_inputs=True`

直接调用 `tokenize_sample` 和底层工具路径时，可以把包括 prompt 在内的所有
消息权重设为 1。`StreamConfig` 不提供这个开关。

### `loss_config.type_overrides`

Qwen3 的 `message_mask` 使用原生 `tokenize_sample` 校验思考参数、历史策略和编码能力。历史范围仅限制监督；样本的 `loss_config.type_overrides` 按键覆盖流级倍率，显式块权重优先。

Qwen3 助手正文、思考正文及每个完整工具调用按生效消息权重乘块倍率。显式 `weight`（0–1）优先，否则使用 `type_overrides.text`、`.thinking` 或 `.tool_use`（默认 1，支持 3 等非负有限倍率）。`manual` 保留消息权重，`auto` 按角色解析。零权重屏蔽标签。思考协议标记与停符沿用消息权重；合并的同类正文块不能使用不同倍率。

**仅用于检查 Grain 数据处理。** 在 Grain 的 `kimi_vl` 单轮流上设置 `sft_mask_mode="manual"` 和 `message_mask={}`，使样本的倍率生效。下例中，助手消息权重 0.5 乘以文本倍率 0.5，得到正文权重 0.25，停止标记仍为 0.5。此例使用 Grain 专用回复处理。直接调用 `tokenize_sample` 和处理多轮 Kimi 文本时，文本倍率须为 1。

```json
{
  "messages": [
    {"role": "user", "blocks": [{"type": "text", "text": "2+2?"}]},
    {"role": "assistant", "weight": 0.5, "blocks": [{"type": "text", "text": "4"}]}
  ],
  "loss_config": {"type_overrides": {"text": 0.5}}
}
```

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

```text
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

在 `data_type="messages"` 的 `StreamConfig` 上设置 `history_policy`。
下例删除历史中的思考块和工具结果，保留最近一轮助手回复的完整内容。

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
| `keep_last_n` | 从后向前数 N 条助手消息，并纳入其前面的提示，遇到上一条助手或工具消息时停止。助手回复不超过 N 条时，整条样本都视为当前上下文。 |
| `per_type` | 为历史中的各类块指定操作。内置编码器可用 `keep` 或 `drop`，未指定的类型默认 `keep`。 |
| `insert_summary` | 用上游提供的摘要替换历史，默认为 `False`。 |

**默认行为。** 当 `history_policy=None` 时，最后一次用户提问之前的消息标为
`turn_role="history"`。`user_query=False` 的用户观察消息不改变这条边界。
没有提问时，所有消息都属于当前上下文。历史标签本身不会屏蔽损失，分发器也不会
自动应用 `DEFAULT_HISTORY_POLICY`。

**逐块筛选。** 同时设置 `keep_last_n >= 1` 和非空的 `per_type`。归一化时，
历史消息的权重统一置零，保留的块也不参与损失。删除全部块后可能留下空消息。

**当前没有内置编码器支持逐块 `summarize`。** `msgspec` 消息结构和
`StreamConfig` 都能解析该操作。归一化时，每个匹配的块会替换为按
`summary_template` 生成的 `TextBlock`，省略模板时使用 `[history block summarized]`。
模板仅可用于 `summarize`，提供时不得为空白。编码时会因历史能力校验失败而报错。

**插入已有摘要。** 设置 `history_policy={"insert_summary": True}`，省略
`keep_last_n` 和 `per_type`。配方会拒绝指定的窗口或非空操作表。在最后一次用户
提问之前提供且仅提供一个正文非空白的 `HistorySummaryBlock`。摘要不参与损失。
Kimi-VL 将默认样式 `system_prefix` 渲染为系统消息，DeepSeek V4 要求显式使用
`latest_reminder`。缺少摘要或样式不受支持都会报错。当前没有内置编码器支持
`ephemeral_block`。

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

这些函数只转换消息结构，不负责 tokenize 或写 RecordV1。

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
| `kimi_vl` | — | — | — | — | drop | `system_prefix` | Y |
| `inkling2_loop` | Y | Y | Y | Y | drop | — | — |

[Inkling 2 Mini](training.md#inkling-2-mini) 在文本和图文 SFT 中使用原生消息编码。`mode="off"` 渲染 effort 0，默认值为 0.9。每个 assistant 轮次有一个受监督的 EOS，图片位置与填充不参与损失。网络固定循环三轮，与 effort 独立。

DeepSeek V4 和 Kimi-VL 均声明 `FEATURE_HISTORY_SUMMARY_BLOCK`，分别支持
`FEATURE_HISTORY_SUMMARY_LATEST_REMINDER` 和 `FEATURE_HISTORY_SUMMARY_SYSTEM_PREFIX`。
其他家族拒绝摘要。所有家族均拒绝逐类型 `summarize` 和 `ephemeral_block`。
`require_normalized_history`
在 SFT dispatch 与 RL prompt 构造中归一化后校验策略能力。不支持的 block 产生结构化
`capability_mismatch` 告警并裁剪；assistant 内容全部丢失时可抛 `EmptyAssistantError`。
不支持的摘要操作会抛 `ValueError`。

### 原生监督能力

`titaninfra.data.sft.encoders` 中的 `supervision_types(family)` 返回两项声明。破折号表示没有可独立调整的类型。工具渲染与消息权重分别有自己的能力声明。

| 原生编码器 | 类型默认倍率 | 助手显式 `block.weight` |
|---|---|---|
| `qwen3`, `inkling2_loop` | `text`, `action`, `thinking`, `tool_use` | `text`, `action`, `thinking`, `tool_use` |
| `qwen3_5`, `gemma4`, `gpt_oss`, `deepseek_v4` | `thinking` | — |
| `qwen2_5`, `llama3`, `deepseek_v3`, `kimi_vl` | — | — |

`tokenize_sample` 对不支持的权重变更抛出 `ValueError`。建议省略不支持的键：中性倍率或与类型默认值相等的块权重可能只是冗余设置。倍率应为有限、非负的 float32 数值，显式权重范围为 [0, 1]。`MessageMaskConfig` 拒绝未知键和非有限值；`image`、`tool_result`、`history_summary` 只能设为零。

Grain 的 Kimi 专用回复路径单独解析文本块，Thinking-2506 还可处理思考块。回复权重乘以显式块权重（包括零），未指定块权重时才乘类型默认倍率。表中 `kimi_vl` 一行适用于直接调用原生编码器。

### 数据流与重放边界

预训练使用文本目标，CPT 保留各流的训练目标。SFT 消息流由 `history_policy` 控制上下文。`message_mask.history_scope` 可选择监督全部助手回复（`all_assistant`）、最后一条用户消息之后的助手回复（`last_user_turn`）或最后一条助手回复（`last_assistant`）。单独改变监督范围会保留输入 token。

`StreamConfig` 调用 `message_stream_options` 解析家族默认值。`tokenize_sample` 通过 `get_capabilities` 查询与 `get_encoder` 共用的注册表。上表列出编码器声明，使用时还需核对文档处理路径：

- Grain 的 `kimi_vl_thinking_2506` 使用 manual 掩码。未指定 `message_mask` 和旧参数 `thinking_scale` 时，默认使用空的 `MessageMaskConfig`。显式 `auto` 或同时指定上述两种权重设置会被拒绝。仅接受一对用户与助手消息。助手按块提供 `text` 或依次提供 `thinking`、`text`，正文省略包裹标记。用 `message_mask.type_overrides.thinking` 调整思考倍率。
- RL 的 `last_user_turn` 取最后一次采样的 `Turn.query_start`。以 `user` 角色包装纯文本观察时设 `EnvStep.user_query=False`，沿用查询边界并屏蔽观察本身。共享掩码定位最后一次查询时会跳过带 `user_query=False` 的用户消息。终止反馈不会改变此前监督。
- `kimi_vl` 多轮纯文本掩码使用消息权重，文本类型倍率保持为 1。RL 可监督采样的助手 token，环境输入和工具结果保持屏蔽。解析出终止符仍需核实服务端是否保留了它。[严格回流 SFT](rl.md) 对照 Grain 核验行为策略原始 ID、实际保留的终止符、标签和有效权重。连续多轮要求 `EXTEND` 前缀精确匹配，初始历史助手显式设为零权重。回流拒绝 `length`、结构化工具块、媒体与压缩；Thinking-2506 仅支持单轮回流。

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
然后输出对齐的 IDs、labels、positions 和可选权重。直接调用时，可以将
`max_length` 设在片段边界。SFT 加载器在打包前检查整条对话。

### RL 提示与文档边界

预训练文本绕过对话编码。CPT 的消息流沿用 SFT 规则。RL 复用归一化、路由、家族分段与组装，
为以 user 结尾的提示设置生成边界。Qwen3 也接受恰好三条消息的
`user → assistant(tool_use) → tool(tool_result)`，要求唯一回执与调用 ID 匹配。
`titaninfra.data.sft.renderer.render_prompt` 返回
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

`RenderReceipt.options` 记录 `max_length`、首个生成位置 `generation_start`、`prompt_end_role`（Qwen3 直接工具续写为 `tool`）和顶层系统指令存在标记 `has_system`。可选 `requested_thinking_intent` 记录归一化的 mode/effort 请求，实际效果由编码器决定。`history_window` 使用消息索引左闭右开区间，`history_policy` 记录保留数、摘要开关与各类型动作。复现时需配合原输入、系统指令和摘要模板。

`EXTEND` 要求采到停止标记，且新提示精确以前一提示和采样结果开头。保留原始采样 IDs 和
行为 logprobs，屏蔽环境增量。

同一消息环境只能选用一种历史处理方式。

- 使用 `history_policy` 时，把工具观察和纠错提示标为 `user_query=False`，保留当前问题的历史边界。
  RL 省略 `keep_last_n` 时可按最近一次真实提问划界。只有换题时才能触发策略改写。
  若前缀改变，`HistoryRewriteProof` 必须匹配采样历史、新提示和策略。将新输入按观察重新渲染时，
  还必须逐 token 复现原采样前缀。
- 使用 `compaction` 时，按 token 预算从最旧的完整交互开始删除。`HistoryWindow` 固定交互区间，
  `CompactionEvent` 记录替换范围与保留后缀。压缩后更换 `cache_salt` 隔离 KV。
  压缩仅支持同步 GRPO，排除 R3、TIS 和 MTP。

每次通过校验的 `FULL_RENDER` 都开启独立训练文档，同一回答各段共享优势。
SQLite 轮次账本保留问题边界、待续轮的改写凭证和待纠错状态。
`weight_version_spans` 追踪采样 token，默认拒绝混合版本。
审计计数不开放异步中断轨迹的训练准入。

### 摘要、恢复与图文轨迹

- Kimi-VL 将非空 `HistorySummaryBlock(style="system_prefix")` 放在首条 user 之前，作为独立的零损失 system 轮。SFT 与 RL 在归一化后共用 `require_normalized_history`，同时检查摘要块和样式能力，拒绝不匹配的组合。
- `MessageEnvironmentConfig.compaction` 的 `policy=PolicyCompactionConfig(enabled=True)` 让当前策略把旧记忆与被替换交互合并为摘要（默认上限 128 token，并在请求层硬限制 `max_tokens`）。默认关闭；仅 `train_summary_tokens=True` 时，将采样摘要及其行为概率投影为独立辅助文档，沿用该 episode 的 GRPO 优势。`stop` 摘要屏蔽 EOS，`length` 截断摘要训练全部上限内内容 token；后续提示中的摘要始终零损失。版本或权重区间不符始终响亮失败；空摘要或超限摘要由 `on_invalid_summary` 控制（默认 `"drop_oldest"` 降级为裁剪最旧交互或沿用已有记忆且不训练新摘要，`"fail"` 直接报错）。
- `turn_ledger` 指向本次运行共享的 SQLite 文件。账本无法保存专家路由，使用时请显式关闭 R3。恢复时 `TurnLedger` 核对检查点身份，复用已完成结果；续轮从已提交边界调用环境的 `resume_turn`，无法恢复则排除。中断的 `in_flight` 轮按基础设施错误排除，避免重复执行工具。
- `TrajectoryTree` 在同一分支追加（`CLEAN`）、从父段分叉（`FORK`），或在显式 `max_realign_tokens` 预算内替换父段末次响应的后缀（`REALIGN`）。导出训练文档默认只监督一次共享前缀，独立采样得到的相同 token 仍分别计入。
- 单轮 Kimi-VL 消息 GRPO 显式开启 `generator.image_inputs=True`（默认关闭；`max_turns=1`、`cp=1`、关闭专家回放）。RL 在文本编码前把 user 的 `ImageBlock` 转成带 SHA-256 的 RGB PNG 和网格占位符。vLLM 收到每图一个占位 token 和 `content_parts` 后展开；训练端 `KimiImageBatcher` 校验处理器网格与展开位置，视觉编码器和投影层冻结。该适配独立于 SFT encoder 的原生图像能力声明。

## 10. RecordV1 导出

Grain 直接读取原始 `messages`。如需校验消息结构并保存可移植副本，可导出到新目录：

```bash
python -m titaninfra.data.grain_cli convert chat.jsonl chat-bundle --dst-format parquet --stream-id chat
python -m titaninfra.data.grain_cli inspect chat-bundle --baseline chat.jsonl --baseline-stream-id chat
```

Kimi-VL 导出后可用[原生分词统计](data.md#grain-文档分词统计)检查数据。可选的 `--check-messages` 按 Qwen3 规则检查结构，无法校验 Kimi-VL 标签。详见 [RecordV1 API](api.md#grain-cli-and-recordv1-api)。

## 11. 直接 tokenize_sample API

```python
def tokenize_sample(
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
) -> EncodedSample: ...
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
- 直接调用 `tokenize_sample` 时，若 `max_length` 落在片段内部，默认抛出 `ValueError`。在 SFT 模式下显式传入 `truncate_at_last_segment=True` 可仅保留完整片段，连首个片段都放不下时抛出 `TruncatedToEmptyError`。该参数供底层接口使用，配方的 `StreamConfig` 中请省略。

不要通过在原生管线之外渲染字符串绕过这些检查。

## 13. 完整示例

### Kimi-VL 纯文本

这条单轮对话使用 `family="kimi_vl"` 和手动掩码。助手消息权重 1 表示监督该回答。

```json
{"messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4", "weight": 1.0}]}
```

### Kimi-VL 单轮推理 SFT

助手依次提供 `ThinkingBlock` 和 `TextBlock`。只填内容。数据流会自动加上 `◁think▷…◁/think▷`，预先写入这些标记或 `<think>…</think>` 会导致整条样本被拒绝。

```json
{
  "messages": [
    {"role": "user", "content": "Solve 2+2."},
    {"role": "assistant", "blocks": [
      {"type": "thinking", "text": "Two pairs make four."},
      {"type": "text", "text": "\\boxed{4}"}
    ]}
  ]
}
```

逐条检查时，在 `StreamConfig` 中设置 `data_type="messages"`、`family="kimi_vl_thinking_2506"`、`tokenizer_name="kimi_vl"`、`pack_strategy="no_pack"`、`sft_mask_mode="manual"`、`message_mask={}` 和 `add_bos_eos=False`。Grain 通过 [`process_window` 和 `_kimi_chat`](../../titaninfra/data/grain_documents.py) 编码。

训练只接受二值掩码。本例屏蔽用户提示和助手角色前缀，监督思考、正文和一个 `<|im_end|>`。改用 `message_mask={"type_overrides": {"thinking": 0}}` 可保留思考及其标记作为输入，并屏蔽相应标签。

`family` 选择消息格式，`hf_ckpt_path` 选择初始权重。从 `Kimi-VL-A3B-Instruct` 开始训练推理格式仍属实验。后续 GRPO 使用 `kimi_vl` 渲染提示，保留原始采样 ID 和逐 token 行为 logprob。只在判分时提取最终答案。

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
- 使用训练分词器核对原生编码与监督掩码。
- 跨环境比较行为时，固定同一 TitanInfra 和 TorchTitan revision。

更多使用说明见数据格式、API 参考和训练 recipe 文档。

### Kimi-VL 图文会话

`image_inputs=True` 支持 Kimi-VL-A3B GRPO 的 1–8 轮消息，要求 `cp=1`，关闭专家回放与压缩。每轮按序提交全部图片。EXTEND 核对原始采样前缀和历史图片身份，仅训练助手采样位置。可选异步 `score_session(session_id, policy_version)` 在关闭前返回模型不可见的 `SessionScore`。`require_session_score=True` 时缺失回执会排除轨迹；身份、轮数错配或分数非有限值也会排除轨迹。

`user_query` 仅允许在 `user` 消息上填写 JSON 布尔值。省略或 `true` 开始新查询；`false` 表示观察，保留其上下文且不移动默认历史或 `last_user_turn` 的边界。观察本身屏蔽，前序动作和最终回答仍在监督范围内。结构化往返保留显式布尔值，缺省时省略该键。

Qwen3 严格回流：`verified_sft_record` 支持单次用户提问、助手工具调用、配对工具结果、可选的 `Observation:` 环境观察、助手文本回复（可含显式思考）。使用 manual SFT 和相同的 `MessageMaskConfig`，仅允许覆盖 `tool_use` 倍率。LocalToolEnv 五消息形式要求两轮 `query_start=0` 且 EXTEND 提示逐 ID 一致；保存的 user 观察必须带 `user_query=false`，始终屏蔽。Grain 按四条或五条消息重新编码，屏蔽首次 stop 后的换行，去除末尾分隔换行，普通回答省去模板注入的空思考包络。两轮 `rl_replay` 证据须与原消息一起保留。

## 共享提示的偏好编码

传入包含共享 messages、system、tools 和 thinking_intent 的 SFTSample 或字典，再传入两组 Message 序列。Qwen3 与 Inkling Mini 支持文本和顺序配对的工具交互。返回的起点为未移位提示长度；两支 EncodedSample 使用 manual 权重，提示历史和工具回执均屏蔽。前缀漂移、两支输入或有效监督 token 序列相同（包括仅工具回执或屏蔽内容不同）、任一分支缺少正权重的助手内容或工具调用或超长时整对拒绝。

`tokenize_preference` 仅接受上述两个家族。Kimi-VL 可用[直接分词](data.md#校验与直接使用)逐条核对纯文本回复的标签。逐条检查不会生成偏好对。
