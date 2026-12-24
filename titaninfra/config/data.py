"""Stream-level data-source, packing, and mixing configuration.

Each StreamConfig declares one text or message source. TrainConfig.data_loading
selects the reader and scheduler, while family selects the native SFT encoder."""


import re
from enum import Enum
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Annotated, Literal
from urllib.parse import urlsplit

import msgspec
from pydantic import (
    Field,
    ValidationInfo,
    WithJsonSchema,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

from titaninfra.config._base import ConfigModel
from titaninfra.config.image_budget import ImageBudgetConfig, Inkling2ImageBudgetConfig
from titaninfra.config.message_mask import MessageMaskConfig
from titaninfra.data.message_family import message_stream_options
from titaninfra.data.schema import HistoryAction, HistoryPolicy

if TYPE_CHECKING:
    from titaninfra.config.train import TrainConfig

_REPLAY_CONTEXT = object()
_HISTORY_BLOCK_TYPES = ("text", "action", "thinking", "image", "tool_use", "tool_result", "history_summary")


def _history_policy_schema() -> dict:
    """Embed the two msgspec objects without leaking references into Pydantic's $defs."""
    _, definitions = msgspec.json.schema_components((HistoryPolicy,))
    policy = definitions[HistoryPolicy.__name__]
    action = definitions[HistoryAction.__name__]
    # Recipes reject unknown keys even though the dataset reader ignores them.
    policy["additionalProperties"] = action["additionalProperties"] = False
    action["properties"]["summary_template"]["pattern"] = r"\S"
    action["if"] = {"properties": {"action": {"enum": ["keep", "drop"]}}}
    action["then"] = {"properties": {"summary_template": {"type": "null"}}}
    policy["properties"]["per_type"].update(
        additionalProperties=action, propertyNames={"enum": list(_HISTORY_BLOCK_TYPES)}
    )
    # Full replays include null and empty defaults even if the user omitted them.
    policy["if"] = {"required": ["insert_summary"], "properties": {"insert_summary": {"const": True}}}
    policy["then"] = {"properties": {"keep_last_n": {"type": "null"}, "per_type": {"maxProperties": 0}}}
    policy["else"] = {
        "required": ["keep_last_n", "per_type"],
        "properties": {"keep_last_n": {"type": "integer", "minimum": 1}, "per_type": {"minProperties": 1}},
    }
    return policy


_HistoryPolicyJSON = Annotated[dict, WithJsonSchema(_history_policy_schema())]


class ResolutionPolicy(ConfigModel):
    """Resolution policy configuration and behavior."""

    min_pixels: int = Field(default=65536, ge=1, description="Minimum area in pixels for image resizing.")
    max_pixels: int = Field(default=16777216, ge=1, description="Maximum area in pixels for image resizing.")

    @model_validator(mode="after")
    def _check_order(self) -> "ResolutionPolicy":
        if self.min_pixels > self.max_pixels:
            raise ValueError(f"min_pixels={self.min_pixels} must not exceed max_pixels={self.max_pixels}")
        return self


class PackStrategy(str, Enum):  # noqa: UP042 - Preserve the public str() representation.
    """Pack strategy configuration and behavior."""

    NO_PACK = "no_pack"
    FULL_SAMPLE = "full_sample"
    SENTENCE_BOUNDARY = "sentence_boundary"
    HARD_TRUNCATE = "hard_truncate"


class StreamConfig(ConfigModel):
    """One Grain source with its packing and sampling policy.

    Choose one mixing mode across training streams: proportion, repeat or choose.
    Messages and streams with a resolution policy default to full_sample.
    Media require full_sample. Plain messages can also use no_pack.
    """

    model_config = {"arbitrary_types_allowed": True}

    local: str = Field(description="Local data or a dedicated writable cache for a remote Grain source.")
    remote: str | None = Field(default=None, description="Remote path to the Grain data source.")
    split: str | None = Field(default=None, description="Dataset split name.")
    cache_limit: str | None = Field(
        default=None,
        description=(
            "Local cache limit per remote Grain stream. Defaults to 1 GiB and excludes metadata in the training "
            "output directory."
        ),
    )
    resolution_policy: ResolutionPolicy | None = Field(
        default=None,
        description=(
            "Enable image decoding and mixed batches for pretraining or messages. Requires full_sample. None "
            "selects text only. Qwen resizes images within the pixel limits. inkling2_loop preserves the "
            "original size and pads to a grid of 40-by-40-pixel patches."
        ),
    )

    image_budget: ImageBudgetConfig | None = Field(
        default=None,
        description=(
            "Optional limits on image dimensions and visual tokens per image and per sample. Supported only for "
            "Mini message streams with images enabled."
        ),
    )

    data_type: Literal["text", "messages"] = Field(
        default="text",
        description=(
            "Use 'text' to read text_key and copy input tokens to labels before shifting. Use 'messages' to "
            "read messages_key and derive role masks with the native encoder. Grain accepts JSON strings and "
            "structured message lists."
        ),
    )
    text_key: str = Field(default="text", description="Field containing plain text for text streams.")
    messages_key: str = Field(default="messages", description="Field containing conversations for message streams.")

    family: str | None = Field(
        default=None,
        description=(
            "Encoding family used to select the SFT segment encoder, such as 'kimi_vl' for Kimi-VL. This is "
            "separate from the model registry name. Falls back to tokenizer_name. Supply at least one of the "
            "two."
        ),
    )
    thinking_scale: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Scale loss on tokens inside the reasoning markers defined by ChatTemplate.thought_words. None "
            "gives reasoning and answer tokens equal weight, 0 excludes reasoning and 0.3 gives it 30% weight. "
            "Overrides the sample's loss_config.type_overrides.thinking. For Qwen3 multi-turn templates that "
            "discard earlier reasoning_content, only the last assistant turn is affected."
        ),
    )
    thinking_mode: Literal["on", "off"] | None = Field(
        default=None,
        description=(
            "Override thinking_intent.mode for all messages in this stream. Use 'on' or 'off' to force a "
            "branch, or None to inherit the sample or family default. Reasoning effort stays per sample for "
            "gpt_oss and inkling2_loop."
        ),
    )
    validate_template_alignment: bool = Field(
        default=False,
        description=(
            "Check the first N samples for exact token agreement with Hugging Face "
            "apply_chat_template(tokenize=True). Useful for GPU tests. Leave disabled during production "
            "training when offline tests cover alignment."
        ),
    )

    message_mask: MessageMaskConfig | None = None
    sft_mask_mode: Literal["auto", "manual"] = Field(
        default="auto",
        description=(
            "In 'auto' mode, compute loss on all assistant turns only. In 'manual' mode, use the message.weight "
            "annotations from the data."
        ),
    )
    max_turns: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Maximum conversation turns to retain. None keeps all turns. Drop the oldest complete turns first "
            "and always keep the system message."
        ),
    )
    truncate_at_last_segment: bool = Field(
        default=False,
        description=(
            "For messages exceeding max_length, raise ValueError by default so overlong samples can be filtered "
            "offline. Enable to warn and truncate at the last complete segment. Discarding assistant tokens "
            "changes the loss distribution."
        ),
    )

    # === Pretrain special tokens ===
    add_bos_eos: bool = Field(
        default=True,
        description=(
            "For text, add BOS when defined and EOS at each document end by default. Splitting a long document "
            "adds no extra markers. False leaves the token stream unchanged. FlexInnerAttention uses positions "
            "== 0 for document boundaries. Packing, masking and loss give BOS and EOS no special treatment. "
            "Message encoders manage their own markers, so message streams reject explicit True."
        ),
    )

    # === Packing ===
    pack_strategy: PackStrategy = Field(
        default=PackStrategy.HARD_TRUNCATE,
        description=(
            "Use hard_truncate for fixed-length chunks, sentence_boundary to split at punctuation, full_sample "
            "to preserve complete examples across batches, or no_pack to pad or truncate each sample separately "
            "with SDPA and a causal mask."
        ),
    )
    sentence_end_tokens: list[str] = Field(
        default_factory=list,
        description=(
            "Token strings marking sentence boundaries for sentence_boundary packing, such as a period, a "
            "newline or a question mark."
        ),
    )

    proportion: float | None = Field(
        default=None, ge=0.0, le=1.0,
        description="Relative sampling weight. Mutually exclusive with repeat and choose.",
    )
    repeat: float | None = Field(
        default=None, gt=0.0,
        description="Number of passes through this stream. Mutually exclusive with proportion and choose.",
    )
    choose: int | None = Field(
        default=None, gt=0,
        description="Grain record quota. For full_preload, a sampling weight requiring explicit steps.",
    )

    stream_id: str | None = Field(
        default=None,
        description="Stream identifier for metrics and logs. Defaults to the last component of the local path.",
    )
    tokenizer_name: str | None = Field(
        default=None,
        description=(
            "Tokenizer identity. Grain uses the model family and local tokenizer_path when omitted. An explicit "
            "name must match the training tokenizer."
        ),
    )

    history_policy: HistoryPolicy | None = Field(
        default=None,
        description=(
            "Control blocks in earlier turns. By default qwen3, gpt_oss and gemma4 drop historical reasoning to "
            "match inference, while qwen2_5, dsv3 and llama3 keep it. Set keep_last_n and per_type together. "
            "For example, retain the latest assistant turn and keep earlier reasoning while dropping tool_use "
            "and tool_result blocks to save tokens."
        ),
    )

    @field_validator("local", "remote", "split", "stream_id", "family", "tokenizer_name", "text_key", "messages_key")
    @classmethod
    def _nonempty_name(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is not None and (not value.strip() or "\x00" in value):
            raise ValueError(f"{info.field_name} must be nonblank and contain no NUL characters")
        return value

    @field_validator("local")
    @classmethod
    def _local_path(cls, value: str) -> str:
        if "://" in value and urlsplit(value).scheme:
            raise ValueError("local requires a filesystem path. Use remote for an origin URI and local for its cache.")
        return value

    @field_validator("remote")
    @classmethod
    def _remote_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        uri = urlsplit(value)
        if uri.scheme not in {"", "file", "s3", "gs", "gcs", "hdfs", "abfs", "abfss"}:
            raise ValueError(f"unsupported remote scheme {uri.scheme!r}")
        if uri.scheme in {"s3", "gs", "gcs", "abfs", "abfss"} and not uri.netloc:
            raise ValueError("remote requires a bucket or container in the origin URI")
        if uri.query or uri.fragment or "@" in uri.netloc or ".." in PurePosixPath(uri.path).parts:
            raise ValueError("remote must omit credentials, queries, fragments and parent directory components")
        if uri.path.rstrip("/").endswith(".jsonl"):
            raise ValueError("JSONL requires local input. Set local to the file and omit remote.")
        return value

    @field_validator("split")
    @classmethod
    def _split_name(cls, value: str | None) -> str | None:
        if value is not None and (value in (".", "..") or "/" in value or "\\" in value):
            raise ValueError("split must name one child of the source directory")
        return value

    @field_validator("cache_limit")
    @classmethod
    def _cache_size(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not re.fullmatch(r"0*[1-9][0-9]*\s*(?:[kmgt]i?b?|b)?", value, re.IGNORECASE):
            raise ValueError("cache_limit requires positive bytes or a binary size such as '1 GiB'")
        return value

    @field_serializer("history_policy", when_used="json-unless-none")
    def _serialize_history(self, value: HistoryPolicy) -> _HistoryPolicyJSON | None:
        return msgspec.to_builtins(value)

    @model_serializer(mode="wrap")
    def _serialize_recipe(self, handler, info):
        values = handler(self)
        if self.image_budget is None:
            values.pop("image_budget", None)
        if self.message_mask is None:
            values.pop("message_mask", None)
        if "add_bos_eos" not in self.model_fields_set and info.context is not _REPLAY_CONTEXT:
            values.pop("add_bos_eos", None)
        return values

    def replay_options(self, **kwargs):
        """Include resolved defaults in Grain replay fingerprints."""
        return self.model_dump(context=_REPLAY_CONTEXT, **kwargs)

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
        return data

    @field_validator("image_budget")
    @classmethod
    def _validate_minimum_image(cls, value: ImageBudgetConfig | None) -> ImageBudgetConfig | None:
        if value is not None:
            Inkling2ImageBudgetConfig.model_validate(value.model_dump())
        return value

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
        return self

    @model_validator(mode="after")
    def _validate_block_selection(self) -> "StreamConfig":
        mask = self.message_mask
        if mask and (mask.supervise_only is not None or "action" in mask.type_overrides):
            if (self.family or self.tokenizer_name) not in (None, "inkling2_loop", "qwen3"):
                raise ValueError("action and supervise_only require inkling2_loop or qwen3 messages")
        return self

    @field_validator("history_policy", mode="before", json_schema_input_type=_HistoryPolicyJSON | None)
    @classmethod
    def _validate_history_policy(cls, value) -> HistoryPolicy | None:
        if value is None:
            return None
        if isinstance(value, HistoryPolicy):
            value = msgspec.to_builtins(value)
        # msgspec ignores unknown wire fields by default. A recipe typo must
        # fail before it changes the selected history or its supervision.
        if isinstance(value, dict):
            unknown = value.keys() - set(HistoryPolicy.__struct_fields__)
            if unknown:
                raise ValueError(f"unknown history_policy fields {unknown}")
            actions = value.get("per_type")
            if isinstance(actions, dict):
                for kind, action in actions.items():
                    if isinstance(action, dict) and (extra := action.keys() - set(HistoryAction.__struct_fields__)):
                        raise ValueError(f"unknown history_policy.per_type.{kind} fields {extra}")
        policy = msgspec.convert(value, type=HistoryPolicy)
        if policy.insert_summary:
            if policy.keep_last_n is not None or policy.per_type:
                raise ValueError("insert_summary=True replaces all history. Omit keep_last_n and per_type.")
        elif not policy.per_type or policy.keep_last_n is None or policy.keep_last_n < 1:
            raise ValueError("history_policy requires keep_last_n >= 1 and a nonempty per_type mapping")
        for kind, action in policy.per_type.items():
            if kind not in _HISTORY_BLOCK_TYPES:
                raise ValueError(f"unknown history_policy.per_type block type {kind!r}")
            if action.summary_template is not None and (
                action.action != "summarize" or not action.summary_template.strip()
            ):
                raise ValueError(f"per_type.{kind}.summary_template must be nonblank and requires action='summarize'")
        return policy

    @model_validator(mode="before")
    @classmethod
    def _default_pack_strategy(cls, data):
        """Preserve complete trajectories and image grids when packing is omitted."""
        if isinstance(data, dict) and "pack_strategy" not in data:
            if data.get("data_type") == "messages" or data.get("resolution_policy") is not None:
                data = {**data, "pack_strategy": PackStrategy.FULL_SAMPLE}
        return data

    @model_validator(mode="after")
    def _validate_source_options(self) -> "StreamConfig":
        if self.cache_limit is not None and self.remote is None:
            raise ValueError("cache_limit applies only to remote sources. Set remote or omit cache_limit.")
        if self.remote == self.local:
            raise ValueError("local must be a dedicated cache directory separate from the remote source")
        if self.resolution_policy is not None and self.pack_strategy != PackStrategy.FULL_SAMPLE:
            raise ValueError(
                f"resolution_policy requires pack_strategy='full_sample', got {self.pack_strategy.value!r}"
            )
        if self.data_type == "messages":
            if self.text_key != "text":
                raise ValueError("text_key only applies to data_type='text'. Use messages_key for messages.")
            if self.pack_strategy == PackStrategy.SENTENCE_BOUNDARY:
                raise ValueError("data_type='messages' cannot use sentence_boundary. Choose full_sample or no_pack.")
        else:
            for name in (
                "messages_key", "sft_mask_mode", "thinking_scale", "thinking_mode",
                "max_turns", "validate_template_alignment", "history_policy",
            ):
                if getattr(self, name) != type(self).model_fields[name].default:
                    raise ValueError(f"{name} requires data_type='messages'. Omit {name} for text streams.")
        return self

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
        if self.pack_strategy == PackStrategy.SENTENCE_BOUNDARY:
            if not self.sentence_end_tokens or "" in self.sentence_end_tokens:
                raise ValueError("pack_strategy='sentence_boundary' requires nonempty sentence_end_tokens")
        elif self.sentence_end_tokens:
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
    if streams and all(s.proportion == 0 for s in streams):
        raise ValueError("at least one stream must have proportion > 0")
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
    if getattr(train_config, "uses_grain", False):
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

    if train_config.data_loading == "full_preload" and mixing != "repeat":
        if "steps" not in train_config.model_fields_set:
            raise ValueError(
                "data_loading='full_preload' needs explicit steps for weighted draws "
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
