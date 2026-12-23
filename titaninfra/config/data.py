"""Stream-level data-source, packing, and mixing configuration.

Each StreamConfig declares one text or message source. TrainConfig.data_backend
selects the reader and scheduler, while family selects the native SFT encoder."""


from enum import Enum
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from titaninfra.config.train import TrainConfig

from pydantic import BaseModel, Field, model_serializer, model_validator

from titaninfra.config.message_mask import MessageMaskConfig
from titaninfra.data.message_family import message_stream_options
from titaninfra.data.multimodal.image_budget import ImageBudgetConfig
from titaninfra.data.schema import HistoryPolicy

# ============================================================================
# ============================================================================


class ResolutionPolicy(BaseModel):
    """Resolution policy configuration and behavior."""

    min_pixels: int = Field(default=65536, ge=1, description="最小像素预算（低于则放大）")
    max_pixels: int = Field(default=16777216, ge=1, description="最大像素预算（高于则缩小）")

    @model_validator(mode="after")
    def _check_order(self) -> "ResolutionPolicy":
        if self.min_pixels > self.max_pixels:
            raise ValueError(
                f"min_pixels({self.min_pixels}) 不能大于 max_pixels({self.max_pixels})"
            )
        return self


class PackStrategy(str, Enum):  # noqa: UP042 - Preserve the public str() representation.
    """Pack strategy configuration and behavior."""

    NO_PACK = "no_pack"
    FULL_SAMPLE = "full_sample"
    SENTENCE_BOUNDARY = "sentence_boundary"
    HARD_TRUNCATE = "hard_truncate"


# ============================================================================
# ============================================================================


class StreamConfig(BaseModel):
    """One Grain source with its packing and sampling policy.

    Choose one mixing mode across training streams: proportion, repeat or choose.
    Message streams default to full_sample and reject hard truncation.
    """

    model_config = {"arbitrary_types_allowed": True}

    local: str = Field(description="Local data or a dedicated writable cache for a remote Grain source.")
    remote: str | None = Field(default=None, description="Grain 远程数据源路径")
    split: str | None = Field(default=None, description="数据集分片名称")
    cache_limit: str | None = Field(
        default=None,
        description=(
            "Grain：每流远程源文件的 local 缓存上限，默认 1 GiB；不含训练输出目录下的元数据。"
        ),
    )
    resolution_policy: ResolutionPolicy | None = Field(
        default=None,
        description=(
            "启用图文 pretrain / messages 解码和混批，须配 full_sample。None 为纯文本。\n"
            "Qwen 按 min/max pixels 缩放；inkling2_loop 保持原尺寸并补齐 40×40 网格。"
        ),
    )

    image_budget: ImageBudgetConfig | None = Field(
        default=None,
        description="可选的图像尺寸、单图和整条样本视觉 token 预算；目前仅支持启用图像的 Mini messages。",
    )

    data_type: Literal["text", "messages"] = Field(
        default="text",
        description=(
            "数据类型。\n"
            "- 'text': 从 text_key 读取纯文本，移位前 label=input。\n"
            "- 'messages': 从 messages_key 读取对话，由原生编码器生成角色掩码。"
            "Grain 支持 JSON 字符串和结构化消息列表。"
        ),
    )
    text_key: str = Field(default="text", description="text 模式下的文本字段名")
    messages_key: str = Field(default="messages", description="messages 模式下的对话字段名")

    family: str | None = Field(
        default=None,
        description=(
            "数据编码家族名（如 Kimi-VL 的 'kimi_vl'），区别于模型注册名。\n"
            "决定 SFT pipeline 路由到哪一个 segment encoder（titaninfra/data/sft/encoders/）。\n"
            "None 时回退到 tokenizer_name。两者都为 None 时 fail-loud。"
        ),
    )
    thinking_scale: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "<think>...</think> 内部 token 的 loss 权重缩放因子 (0.0~1.0)。\n"
            "None = 不缩放（thinking 和 answer 同等权重）。\n"
            "0.3 = thinking token loss 乘以 0.3。\n"
            "0.0 = thinking token 完全不参与 loss。\n"
            "覆盖 per-sample loss_config.type_overrides.thinking（StreamConfig 级优先）。\n\n"
            "⚠ 多轮对话注意事项（Qwen3）：HF Jinja 模板只保留最后一轮的 <think>，\n"
            "历史轮次的 reasoning_content 会被静默丢弃。因此 thinking_scale 仅作用于\n"
            "最后一轮 assistant 的 thinking 内容，历史轮次不受影响。\n"
            "thinking marker 从 ChatTemplate.thought_words 自动解析，支持 DeepSeek R1 等不同词表。"
        ),
    )
    thinking_mode: Literal["on", "off"] | None = Field(
        default=None,
        description=(
            "覆盖 per-sample thinking_intent.mode（StreamConfig 级优先）。\n"
            "None=用 per-sample 或 family 默认；on/off=强制整个 stream 的 thinking 分支。\n"
            "仅 data_type='messages' 有效。effort 维度不在 StreamConfig 暴露（per-sample only，\n"
            "gpt_oss 和 inkling2_loop 在模板中渲染 effort）。\n"
            "优先级与 thinking_scale 一致：StreamConfig > per-sample。"
        ),
    )
    validate_template_alignment: bool = Field(
        default=False,
        description=(
            "数据管道层对齐检查：前 N 个样本验证 titaninfra tokenize 结果与 HF "
            "apply_chat_template(tokenize=True) 完全一致。\n"
            "True = 启用（推荐在 GPU test case 中使用）。\n"
            "False = 关闭（生产训练无需开启，已有离线测试覆盖）。"
        ),
    )

    message_mask: MessageMaskConfig | None = None
    sft_mask_mode: Literal["auto", "manual"] = Field(
        default="auto",
        description=(
            "SFT loss mask 模式。\n"
            "- auto: 所有 assistant 轮次算 loss，非 assistant 不算（默认）\n"
            "- manual: 完全使用数据中的 message.weight 标注"
        ),
    )
    max_turns: int | None = Field(
        default=None,
        ge=1,
        description=(
            "最大对话轮数（None=不限制）。超过时从头部整轮丢弃，system 永远保留。\n"
            "截断按轮次粒度，不在消息中间硬切。"
        ),
    )
    truncate_at_last_segment: bool = Field(
        default=False,
        description=(
            "SFT-style segment-aligned truncation（仅 data_type='messages' 有效）。\n"
            "False（默认）：样本超过 max_length 时 fail-loud（ValueError），\n"
            "  推荐模式 — 超长样本应在离线转换阶段过滤。\n"
            "True：在最后一个完整 segment 边界处截断，并 emit warnings.warn。\n"
            "  适用于无法离线预过滤的数据，或需要强制适配固定 seq_len 的场景。\n"
            "  注意：截断会丢弃超长部分的 assistant 内容，影响 loss 分布。"
        ),
    )

    # === Pretrain special tokens ===
    add_bos_eos: bool = Field(
        default=True,
        description=(
            "Runtime pretrain tokenize 时是否在每条样本首尾分别插入 BOS / EOS token（仅 data_type='text' 有效）。\n"
            "False：token 流为 [t1, ..., tN]，不注入任何特殊 token。\n"
            "True（默认）：词表定义 BOS 时在篇首加一次 BOS，篇末追加一次 EOS；超长语料中间截断不补标记。\n\n"
            "重要不变量（两种模式均成立）：\n"
            "  - 文档边界**始终**仅由 positions==0 信号传递给 FlexInnerAttention，与 BOS/EOS **无关**。\n"
            "  - Packer / mask / loss 不识别 BOS / EOS 作为任何特殊标记。\n"
            "  - SFT (data_type='messages') 由 chat template / segment encoder 控制特殊 token，\n"
            "    此字段对 messages 流无效，设置非 False 会 fail-loud。"
        ),
    )

    # === Packing ===
    pack_strategy: PackStrategy = Field(
        default=PackStrategy.HARD_TRUNCATE,
        description=(
            "打包策略。\n"
            "- hard_truncate: 固定长度硬切（默认，最高效）\n"
            "- sentence_boundary: 标点/句子边界切分\n"
            "- full_sample: 保留完整样本，超长跨 batch（推荐 COT）\n"
            "- no_pack: 不打包，每个样本独立 pad/truncate（必须用 sdpa+causal）"
        ),
    )
    sentence_end_tokens: list[str] = Field(
        default_factory=list,
        description=(
            "句子边界 token 字符串列表（仅 sentence_boundary 策略使用）。\n"
            "示例：['。', '\\n', '.', '！', '？']"
        ),
    )

    proportion: float | None = Field(
        default=None, ge=0.0, le=1.0,
        description="比例权重（与 repeat/choose 互斥）",
    )
    repeat: float | None = Field(
        default=None, gt=0.0,
        description="绝对倍数（与 proportion/choose 互斥）",
    )
    choose: int | None = Field(
        default=None, gt=0,
        description="Grain record quota. For in_memory, a sampling weight requiring explicit steps.",
    )

    stream_id: str | None = Field(
        default=None,
        description="数据流 ID（metrics/日志用）。None 时从 local 路径推断。",
    )
    tokenizer_name: str | None = Field(
        default=None,
        description=(
            "分词器身份标签。Grain Trainer 省略时使用模型家族和本地 tokenizer_path；\n"
            "显式设置时须与训练分词器一致。"
        ),
    )

    history_policy: HistoryPolicy | None = Field(
        default=None,
        description=(
            "历史轮（最后一个 user turn / keep_last_n 之前）的处理策略。\n"
            "None（默认）：走 family native 默认（qwen3/gpt_oss/gemma4 drop 历史\n"
            "  thinking 对齐推理；qwen2_5/dsv3/llama3 keep）。\n"
            "设置时：keep_last_n（保留最近 N 个 assistant 回合为 current）与\n"
            "  per_type（每类 block keep/drop）必须一起给（全或无防呆）。\n"
            "推荐压缩配置：{keep_last_n:1, per_type:{thinking:keep, tool_use:drop,\n"
            "  tool_result:drop}} — think 已含 tool 语义，丢 tool JSON 省 token。"
        ),
    )

    @model_serializer(mode="wrap")
    def _serialize_recipe(self, handler):
        values = handler(self)
        if self.image_budget is None:
            values.pop("image_budget", None)
        if self.message_mask is None:
            values.pop("message_mask", None)
        if "add_bos_eos" not in self.model_fields_set:
            values.pop("add_bos_eos", None)
        return values

    def replay_options(self, **kwargs):
        """Include resolved defaults in Grain replay fingerprints."""
        return self.model_copy(update={"add_bos_eos": self.add_bos_eos}).model_dump(**kwargs)

    @model_validator(mode="before")
    @classmethod
    def _resolve_message_options(cls, data):
        """Resolve family defaults before validating explicit message options."""
        if isinstance(data, dict):
            if "epoch_size_margin" in data:
                raise ValueError("retired data option is not supported: epoch_size_margin")
            data = message_stream_options(data)
            if data.get("message_mask") is not None:
                if data.get("data_type") != "messages":
                    raise ValueError("message_mask requires data_type='messages'")
                if data.get("sft_mask_mode") == "auto":
                    raise ValueError("message_mask conflicts with explicit sft_mask_mode='auto'")
                if data.get("thinking_scale") is not None:
                    raise ValueError("use message_mask.type_overrides.thinking instead of thinking_scale")
                data = {"sft_mask_mode": "manual", **data}
            hp = data.get("history_policy")
            if isinstance(hp, dict):
                import msgspec
                data = {**data, "history_policy": msgspec.convert(hp, type=HistoryPolicy)}
        return data

    @model_validator(mode="after")
    def _validate_image_budget(self) -> "StreamConfig":
        if self.image_budget is None:
            return self
        if (
            (self.family or self.tokenizer_name) != "inkling2_loop"
            or self.data_type != "messages"
            or self.resolution_policy is None
            or self.pack_strategy != PackStrategy.FULL_SAMPLE
            or self.truncate_at_last_segment
        ):
            raise ValueError(
                "image_budget requires Inkling messages, resolution_policy and untruncated full_sample packing"
            )
        if self.validate_template_alignment:
            raise ValueError("image_budget is incompatible with tokenizer-only validate_template_alignment")
        from titaninfra.data.multimodal.inkling2_image_budget import Inkling2ImageBudgetConfig

        Inkling2ImageBudgetConfig.model_validate(self.image_budget.model_dump())
        return self

    @model_validator(mode="after")
    def _validate_block_selection(self) -> "StreamConfig":
        mask = self.message_mask
        if mask and (mask.supervise_only is not None or "action" in mask.type_overrides):
            if (self.family or self.tokenizer_name) not in (None, "inkling2_loop", "qwen3"):
                raise ValueError("action and supervise_only require inkling2_loop or qwen3 messages")
        return self

    @model_validator(mode="after")
    def _validate_history_policy(self) -> "StreamConfig":
        """Validate the supplied configuration."""
        hp = self.history_policy
        if hp is None:
            return self
        errs: list[str] = []
        # insert_summary replaces the entire history region using the last-user
        # boundary. It does not use keep_last_n or per_type, but conflicts with
        # keep_last_n because their history boundaries differ.
        if hp.insert_summary:
            if hp.keep_last_n is not None:
                errs.append("keep_last_n 与 insert_summary 不能同时设置（边界语义冲突）")
            if errs:
                raise ValueError("StreamConfig.history_policy 配置非法:\n  - " + "\n  - ".join(errs))
            return self
        if hp.keep_last_n is None:
            errs.append("缺 keep_last_n；keep_last_n 与 per_type 必须一起给（防呆）")
        elif hp.keep_last_n < 1:
            errs.append(f"keep_last_n 必须 >=1，得到 {hp.keep_last_n}")
        if not hp.per_type:
            errs.append("缺 per_type；keep_last_n 与 per_type 必须一起给（防呆）")
        if errs:
            raise ValueError(
                "StreamConfig.history_policy 配置非法:\n  - " + "\n  - ".join(errs)
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def _default_pack_strategy_for_sft(cls, data):
        """Default pack strategy for sft."""
        if isinstance(data, dict):
            if data.get("data_type") == "messages" and "pack_strategy" not in data:
                data = {**data, "pack_strategy": PackStrategy.FULL_SAMPLE}
        return data

    @model_validator(mode="after")
    def _validate_mixing_mode(self) -> "StreamConfig":
        """Validate the supplied configuration."""
        set_fields = [
            f for f in ("proportion", "repeat", "choose")
            if getattr(self, f) is not None
        ]
        if len(set_fields) > 1:
            raise ValueError(
                f"proportion/repeat/choose 互斥，不能同时设置: {set_fields}"
            )
        return self

    @model_validator(mode="after")
    def _validate_sentence_tokens(self) -> "StreamConfig":
        """Validate the supplied configuration."""
        if (
            self.sentence_end_tokens
            and self.pack_strategy != PackStrategy.SENTENCE_BOUNDARY
        ):
            raise ValueError(
                f"sentence_end_tokens 仅在 pack_strategy='sentence_boundary' 下有效，"
                f"当前 pack_strategy='{self.pack_strategy.value}'"
            )
        return self

    @model_validator(mode="after")
    def _forbid_hard_truncate_for_sft(self) -> "StreamConfig":
        """Forbid hard truncate for sft."""
        if (
            self.data_type == "messages"
            and self.pack_strategy == PackStrategy.HARD_TRUNCATE
        ):
            raise ValueError(
                "SFT 数据 (data_type='messages') 不能使用 "
                "pack_strategy='hard_truncate'：会切坏 chat template 边界。"
                "请改用 pack_strategy='full_sample'（超长样本会被 skip）。"
            )
        return self

    @model_validator(mode="after")
    def _forbid_truncate_at_last_segment_for_text(self) -> "StreamConfig":
        """Forbid truncate at last segment for text."""
        if self.truncate_at_last_segment and self.data_type != "messages":
            raise ValueError(
                "truncate_at_last_segment=True 只对 data_type='messages' 有效，"
                f"当前 data_type='{self.data_type}'。"
            )
        return self

    @model_validator(mode="after")
    def _forbid_add_bos_eos_for_messages(self) -> "StreamConfig":
        """Forbid add bos eos for messages."""
        if (
            "add_bos_eos" in self.model_fields_set
            and self.add_bos_eos
            and self.data_type != "text"
        ):
            raise ValueError(
                "add_bos_eos=True 仅对 data_type='text' 有效，"
                f"当前 data_type='{self.data_type}'。\n"
                "SFT (messages) 流的特殊 token 由 segment encoder 管理，"
                "请在数据转换或 chat template 层处理。"
            )
        return self

    def resolve_stream_id(self) -> str:
        """Resolve stream id."""
        if self.stream_id:
            return self.stream_id
        parts = self.local.rstrip("/").split("/")
        return parts[-1] if parts else "unknown"


def _mode_of(s: "StreamConfig") -> str:
    if s.proportion is not None:
        return "proportion"
    if s.repeat is not None:
        return "repeat"
    if s.choose is not None:
        return "choose"
    return "none"


def validate_streams_mixing_mode(streams: list["StreamConfig"]) -> None:
    """Validate the supplied configuration."""
    if len(streams) <= 1:
        return

    modes = {_mode_of(s) for s in streams}
    if len(modes) > 1:
        detail = ", ".join(
            f"{s.resolve_stream_id()}={_mode_of(s)}" for s in streams
        )
        raise ValueError(
            f"所有数据流必须使用同一种混合模式（proportion / repeat / choose / 全部不设）。\n"
            f"当前配置混用了多种模式: {detail}\n"
            f"原因：不同模式的权重量纲不同，混用导致归一化后权重失真。"
        )


def validate_scheduling_combination(
    streams: list["StreamConfig"],
    train_config: "TrainConfig",
) -> None:
    """Validate the supplied configuration."""
    if getattr(train_config, "data_backend", None) == "grain":
        if getattr(train_config, "grain_end_policy", None) == "cycle" and any(
            s.data_type != "text" or s.pack_strategy != PackStrategy.HARD_TRUNCATE
            or s.resolution_policy is not None or s.choose is not None or s.repeat is not None for s in streams
        ):
            raise ValueError("cycle requires hard_truncate text streams without media or quotas")
        if getattr(train_config, "grain_budget_policy", "exact") == "cumulative":
            validate_streams_mixing_mode(streams)
            if any(s.choose is not None or s.repeat is not None for s in streams):
                if "steps" in train_config.model_fields_set:
                    raise ValueError("cumulative choose/repeat requires automatic steps")
                if train_config.grain_end_policy != "strict":
                    raise ValueError("cumulative choose/repeat requires strict grain_end_policy")
            if not streams or any(
                s.data_type != "messages" or s.pack_strategy != PackStrategy.FULL_SAMPLE for s in streams
            ):
                raise ValueError("cumulative requires all training streams to use messages and full_sample")
        for group in (streams, train_config.val_streams or []):
            if len({s.resolve_stream_id() for s in group}) != len(group):
                raise ValueError("duplicate Grain stream identity")
    modes = {_mode_of(s) for s in streams}
    mixing = modes.pop() if len(modes) == 1 else "none"
    if mixing == "none":
        mixing = "proportion"

    if train_config.data_backend == "in_memory" and mixing != "repeat":
        if "steps" not in train_config.model_fields_set:
            raise ValueError(
                "data_backend='in_memory' needs explicit steps for weighted draws "
                "(proportion or choose). Use Grain on a supported model for exact record quotas."
            )
        return
    if mixing in ("choose", "repeat"):
        return

    if "steps" not in train_config.model_fields_set:
        raise ValueError(
            f"非法配置组合：proportion 模式未显式设置 steps。\n"
            f"当前 steps={train_config.steps}（默认值），系统无法确定训练长度。\n"
            "修复（任选其一）：\n"
            "  - 设置 steps=<总步数>（推荐预训练场景）\n"
            "  - 改用 repeat=N 让系统自动推导 total_steps\n"
            "  - 改用 choose=K 指定每流精确样本数\n\n"
            "合法组合：\n"
            "  choose + auto       → 每流精确 K 条（SFT）\n"
            "  repeat + auto       → 每流精确 R 遍（CPT）\n"
            "  proportion + steps  → 按 token 比例混合（Pretrain）"
        )
