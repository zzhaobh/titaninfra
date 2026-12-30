"""Stream-level data-source, packing, and mixing configuration.

Each StreamConfig declares one text or message source. Grain plans its
packing and exposure. The family selects the native SFT encoder."""


import re
import warnings
from collections.abc import Mapping
from enum import Enum
from itertools import chain
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Annotated, Literal
from urllib.parse import urlsplit

import msgspec
from pydantic import (
    Field,
    ValidationError,
    ValidationInfo,
    WithJsonSchema,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

from titaninfra.config._base import ConfigModel
from titaninfra.config._history import history_policy_schema, parse_history_policy
from titaninfra.config.image_budget import ImageBudgetConfig, Inkling2ImageBudgetConfig
from titaninfra.config.message_mask import MessageMaskConfig
from titaninfra.data.message_family import message_stream_options
from titaninfra.data.schema import HistoryPolicy

if TYPE_CHECKING:
    from titaninfra.config.train import TrainConfig

_REPLAY_CONTEXT = object()
_HistoryPolicyJSON = Annotated[dict, WithJsonSchema(history_policy_schema(stream=True))]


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
    """One data source with its packing and sampling policy.

    Set the same one of proportion, choose or repeat on every training stream,
    or omit all three for uniform packed-row draws with explicit steps.
    Only proportion supports token mixing. Both loaders apply choose and
    repeat to admitted records before packing on fresh runs.
    Messages and streams with a resolution policy default to full_sample.
    Image messages can use no_pack for ordered finite Grain record batches.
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
            "Enable image decoding and mixed batches for pretraining or messages. Use full_sample or a "
            "single no_pack message stream with choose/repeat and strict cumulative Grain training. None "
            "selects text only. Qwen resizes images within the pixel limits. Kimi-VL defaults to its "
            "4096-patch resize threshold and right/bottom padding. Non-default pixel limits select "
            "the previous area-based resize for Kimi-VL. inkling2_loop preserves the "
            "original size and pads to a grid of 40-by-40-pixel patches."
        ),
    )

    image_budget: ImageBudgetConfig | None = Field(
        default=None,
        description=(
            "Optional limits on image dimensions and visual tokens per image and per sample for "
            "Mini or native-grid Kimi-VL image messages."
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
            "Keep the last N user queries and their complete exchanges, including tool calls and replies. "
            "Keep system messages. None keeps all turns."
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
            "Controls how source records may be split. Plain text defaults to hard_truncate for fixed-width "
            "chunks. Use sentence_boundary to split "
            "at sentence_end_tokens. Messages and streams with resolution_policy default to full_sample, "
            "which keeps SFT examples whole. no_pack gives each record its own row. Both SFT "
            "strategies drop conversations that exceed seq_len after the next-token shift. An ordered "
            "no_pack message stream with choose/repeat and strict cumulative budgeting requires full "
            "record batches, including the last batch. One update can accumulate multiple complete "
            "groups of DP * local_batch_size records."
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
        description=(
            "Relative weight among available streams. Set proportion on every stream and specify train.steps. "
            "Fresh multi-stream runs target nonpadding input token shares unless train.mix_unit is row. "
            "Set train.grain_end_policy='infinite' to keep each stream's share across passes. "
            "Use choose or repeat instead for finite record quotas."
        ),
    )
    repeat: float | None = Field(
        default=None, gt=0.0,
        description=(
            "Select ceil(admitted records * repeat) occurrences before packing. Complete whole passes "
            "before taking a fractional pass. Use repeat on every stream and omit train.steps and train.mix_unit."
        ),
    )
    choose: int | None = Field(
        default=None, gt=0,
        description=(
            "Select this many admitted records without replacement before packing. Use choose on every "
            "stream and omit train.steps and train.mix_unit. Grain infers the update count from packing."
        ),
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
        options = self.model_dump(context=_REPLAY_CONTEXT, **kwargs)
        if self.data_type == "text":
            # Preserve the fingerprint of unchanged pretraining streams.
            options["truncate_at_last_segment"] = False
        return options

    @model_validator(mode="before")
    @classmethod
    def _resolve_message_options(cls, data):
        """Resolve family defaults before validating explicit message options."""
        if isinstance(data, Mapping) and "cache_policy" in data:
            raise ValueError("Remove StreamConfig.cache_policy from the recipe. Grain manages caching automatically.")
        if isinstance(data, dict):
            if "epoch_size_margin" in data:
                raise ValueError("retired data option is not supported: epoch_size_margin")
            if "truncate_at_last_segment" in data:
                data = dict(data)
                legacy = data.pop("truncate_at_last_segment")
                if type(legacy) is not bool:
                    raise ValueError("remove the retired truncate_at_last_segment option")
                if legacy:
                    if data.get("data_type") != "messages":
                        raise ValueError("truncate_at_last_segment is not supported for text")
                    if data.get("image_budget") is not None:
                        raise ValueError("image_budget requires complete image messages without truncation")
                    warnings.warn(
                        "truncate_at_last_segment is retired. Remove it from StreamConfig. "
                        "SFT now drops overlong conversations in full.",
                        FutureWarning,
                        stacklevel=2,
                    )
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

    @model_validator(mode="after")
    def _validate_image_budget(self) -> "StreamConfig":
        if self.image_budget is None:
            return self
        from titaninfra.data.multimodal.image_processor import uses_kimi_grid

        policy = self.resolution_policy
        family = self.family or self.tokenizer_name
        if self.data_type != "messages" or policy is None:
            raise ValueError("image_budget requires complete image messages with resolution_policy")
        if family == "inkling2_loop":
            try:
                Inkling2ImageBudgetConfig.model_validate(self.image_budget.model_dump())
            except ValidationError as exc:
                # The family is resolved after field validation. Keep the
                # same path as errors raised directly by the nested budget.
                errors = [dict(item, loc=("image_budget", *item["loc"])) for item in exc.errors(include_url=False)]
                raise ValidationError.from_exception_data(type(self).__name__, errors) from exc
        elif not uses_kimi_grid(family, policy.min_pixels, policy.max_pixels):
            raise ValueError("image_budget requires complete image messages with Mini or native Kimi-VL grid")
        elif self.sft_mask_mode != "manual":
            raise ValueError("Kimi-VL image_budget requires manual masking and a complete trajectory")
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
        return parse_history_policy(value, stream=True)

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
        if (
            self.resolution_policy is not None
            and self.pack_strategy != PackStrategy.FULL_SAMPLE
            and not is_finite_record_stream(self)
        ):
            raise ValueError(
                "resolution_policy requires pack_strategy='full_sample' or finite no_pack messages "
                f"with choose/repeat, got {self.pack_strategy.value!r}"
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


def supports_prepack(stream: StreamConfig) -> bool:
    """Only deterministic whole-message layouts can reuse a complete packed row."""
    return (
        stream.data_type == "messages"
        and stream.resolution_policy is None
        and not stream.validate_template_alignment
        and stream.pack_strategy in (PackStrategy.NO_PACK, PackStrategy.FULL_SAMPLE)
    )


def is_finite_record_stream(stream: StreamConfig) -> bool:
    """Recognize the stream side of ordered record batches, independent of loader and mesh."""
    return (
        stream.data_type == "messages"
        and stream.pack_strategy == PackStrategy.NO_PACK
        and (stream.choose is not None or stream.repeat is not None)
    )


def is_repeating_record_stream(stream: StreamConfig) -> bool:
    """An unweighted source of individual records for an explicit infinite schedule."""
    return (
        stream.data_type in ("text", "messages")
        and stream.pack_strategy == PackStrategy.NO_PACK
        and stream.resolution_policy is None
        and stream.proportion is None
        and stream.choose is None
        and stream.repeat is None
    )


def is_finite_text_quota(streams: list[StreamConfig]) -> bool:
    """Plain text that can use the finite whole-row cumulative budget after selection."""
    return bool(streams) and all(
        s.data_type == "text"
        and (
            s.pack_strategy == PackStrategy.HARD_TRUNCATE
            or (len(streams) == 1 and s.pack_strategy == PackStrategy.NO_PACK)
        )
        and s.resolution_policy is None
        and (s.choose is not None or s.repeat is not None)
        for s in streams
    )


def is_sentence_schedule(streams: list[StreamConfig], mode: str) -> bool:
    """Variable sentence cuts can cross an update budget but never a media boundary."""
    return mode == "infinite" and bool(streams) and all(
        s.data_type == "text"
        and s.pack_strategy == PackStrategy.SENTENCE_BOUNDARY
        and s.resolution_policy is None
        and s.choose is None and s.repeat is None
        for s in streams
    )


def is_mixed_cpt(streams: list[StreamConfig]) -> bool:
    """Fixed-horizon text rows and whole conversations sharing the same cumulative budget."""
    return {s.data_type for s in streams} == {"text", "messages"} and all(
        s.proportion is not None and s.proportion > 0 and s.choose is None and s.repeat is None
        and (
            (s.data_type == "text" and s.pack_strategy == PackStrategy.HARD_TRUNCATE and s.resolution_policy is None)
            or (s.data_type == "messages" and s.pack_strategy == PackStrategy.FULL_SAMPLE)
        )
        for s in streams
    )


def supports_cumulative_rows(streams: list[StreamConfig], mode: str) -> bool:
    """Check packed row boundaries. Ordered no_pack batches have their own geometry."""
    if not streams:
        return False
    if is_finite_text_quota(streams) or is_sentence_schedule(streams, mode) or is_mixed_cpt(streams):
        return True
    if all(s.data_type == "messages" and s.pack_strategy == PackStrategy.FULL_SAMPLE for s in streams):
        return True
    # Continuous image text keeps each media span intact. Both it and the
    # plain-text peer contribute real input positions to the same budget.
    return (
        mode == "infinite"
        and any(s.resolution_policy is not None for s in streams)
        and all(
            s.data_type == "text" and s.choose is None and s.repeat is None
            and s.pack_strategy == (
                PackStrategy.FULL_SAMPLE if s.resolution_policy is not None else PackStrategy.HARD_TRUNCATE
            )
            for s in streams
        )
    )


def _mode_of(s: "StreamConfig") -> str:
    if s.proportion is not None:
        return "proportion"
    if s.repeat is not None:
        return "repeat"
    if s.choose is not None:
        return "choose"
    return "none"


def validate_streams_mixing_mode(streams: list["StreamConfig"], *, include_ids: bool = True) -> None:
    """Keep all streams in the same mode, including when every quota is omitted."""
    if streams and all(s.proportion == 0 for s in streams):
        raise ValueError("at least one stream must have a positive proportion")
    if len(streams) <= 1:
        return

    modes = {_mode_of(s) for s in streams}
    if len(modes) > 1:
        detail = ", ".join(
            f"{s.resolve_stream_id()}={_mode_of(s)}" if include_ids else _mode_of(s) for s in streams
        )
        raise ValueError(
            f"所有数据流必须使用同一种混合模式（proportion / repeat / choose / 全部不设）。\n"
            f"当前配置混用了多种模式: {detail}\n"
            f"原因：不同模式的权重量纲不同，混用导致归一化后权重失真。"
        )


def _check_mix_request(requested: str | None) -> None:
    if requested == "loss_tokens":
        raise ValueError(
            "train.mix_unit='loss_tokens' is only available when resuming a saved cursor. "
            "Omit mix_unit for default input mixing or select 'row' for packed-row sampling."
        )


def _validate_resolved_mix(streams: list[StreamConfig], mix_unit: str, *, check_stream_ids: bool = True) -> None:
    if mix_unit == "row":
        return
    if mix_unit not in ("input_tokens", "loss_tokens"):
        raise ValueError(f"unknown train.mix_unit={mix_unit!r}")
    if not streams or any(s.proportion is None for s in streams):
        raise ValueError(
            f"train.mix_unit={mix_unit!r} requires explicit proportion on every stream. "
            "Omit mix_unit for choose or repeat."
        )
    if not any(s.proportion for s in streams):
        raise ValueError("train.mix_unit requires at least one positive proportion")
    ids = _known_ids(streams, check_stream_ids)
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("train.mix_unit requires distinct nonempty stream IDs")


def validate_mix_unit(streams: list[StreamConfig], mix_unit: str) -> None:
    """Check explicit requests independently of any saved cursor."""
    _check_mix_request(mix_unit)
    _validate_resolved_mix(streams, mix_unit)


def saved_preload_mix_unit(version: object, cursor: object) -> str:
    """Read the historical sampler unit without importing the original loader or its checkpointer."""
    if type(version) is not int or version not in (1, 2, 3, 4, 5):
        raise ValueError("Unsupported full_preload token_loader_version")
    if version != 4:
        return "row"
    if (
        not isinstance(cursor, tuple) or len(cursor) != 6
        or not isinstance(cursor[5], tuple) or len(cursor[5]) != 4
        or cursor[5][0] not in ("input_tokens", "loss_tokens")
    ):
        raise ValueError("Invalid full_preload v4 mix_unit cursor")
    return cursor[5][0]


def saved_preload_v2(data: Mapping[str, object], planner: Mapping[str, object]) -> bool:
    """Only an explicitly paired migration cursor preserves the advancing row RNG."""
    if "preload_v2" not in data and "preload_v2" not in planner:
        return False
    if any(part.get("preload_v2") is not True or part.get("mix_unit", "row") != "row" for part in (data, planner)):
        raise ValueError("Grain preload_v2 requires matching row sampler identities in the cursor and planner")
    return True


def saved_packed_trace(data: Mapping[str, object]) -> str | None:
    """Pin the physical order of a verified, single-rank historical packed replay."""
    if "packed_trace" not in data:
        return None
    pin = data["packed_trace"]
    if not isinstance(pin, str) or len(pin) != 64 or any(c not in "0123456789abcdef" for c in pin):
        raise ValueError("Invalid Grain packed_trace receipt")
    return pin


def check_grain_mix_cursor(train: "TrainConfig", unit: str | None) -> None:
    """Keep an archived recipe tied to its main cursor, including during calibration."""
    if getattr(train, "requires_loss_token_cursor", False) and unit != "loss_tokens":
        raise ValueError("Historical train.mix_unit requires the matching Grain loss_tokens cursor.")


def _known_ids(streams, bound):
    # A RecordV1 manifest can replace a directory basename during binding.
    if bound:
        return [s.resolve_stream_id() for s in streams]
    return [s.stream_id for s in streams if s.stream_id is not None]


def is_proportional_mix(streams: list[StreamConfig]) -> bool:
    """Only explicit multi-stream shares select token compensation by default."""
    return len(streams) > 1 and all(s.proportion is not None for s in streams)


def grain_full_row_layout(streams: list[StreamConfig], mode: str, budget_policy: str) -> bool:
    """A looping source can fill its last row across passes only for plain hard-truncated text."""
    return (
        mode == "infinite" and budget_policy == "exact" and bool(streams)
        and all(
            s.data_type == "text" and s.pack_strategy == PackStrategy.HARD_TRUNCATE
            and s.resolution_policy is None and s.choose is None and s.repeat is None for s in streams
        )
    )


def resolve_mix_unit(
    streams: list[StreamConfig], requested: str | None, *, saved: str | None = None, check_stream_ids: bool = True
) -> str:
    """Resolve training draws. A legacy cursor supplies saved='row', a fresh run supplies None."""
    _check_mix_request(requested)
    if saved is not None and requested is not None and requested != saved:
        raise ValueError(
            f"train.mix_unit={requested!r} conflicts with saved mix_unit={saved!r}. "
            "Start with a fresh cursor to switch units."
        )
    unit = saved if saved is not None else requested
    if unit is None:
        unit = "input_tokens" if is_proportional_mix(streams) else "row"
    _validate_resolved_mix(streams, unit, check_stream_ids=check_stream_ids)
    return unit


def resolve_preload_streams(streams: list[StreamConfig]) -> list[StreamConfig]:
    """Preserve full preload's positional identity for streams without an explicit name."""
    effective = [
        stream if stream.stream_id is not None
        else stream.model_copy(update={"stream_id": f"stream_{i}_{stream.resolve_stream_id()}"})
        for i, stream in enumerate(streams)
    ]
    if len({s.stream_id for s in effective}) != len(effective):
        raise ValueError("full_preload requires distinct stream IDs")
    return effective


def validate_scheduling_combination(
    streams: list["StreamConfig"],
    train_config: "TrainConfig",
    *,
    saved_mix_unit: str | None = None,
    check_stream_ids: bool = True,
) -> None:
    """Validate the schedule. Before source binding, check only explicitly known IDs."""
    validate_streams_mixing_mode(streams, include_ids=check_stream_ids)
    # Before opening a cursor, an omitted unit may still inherit legacy row
    # sampling. Only the loader can validate the fresh default at that point.
    effective = streams
    validation = getattr(train_config, "val_streams", None) or ()
    if train_config.data_loading == "full_preload":
        effective = resolve_preload_streams(streams)
    if train_config.mix_unit is not None or saved_mix_unit is not None:
        resolve_mix_unit(effective, train_config.mix_unit, saved=saved_mix_unit, check_stream_ids=check_stream_ids)
    grain = getattr(train_config, "uses_grain", False)
    cumulative = grain and getattr(train_config, "grain_budget_policy", "exact") == "cumulative"
    records = cumulative and len(streams) == 1 and is_finite_record_stream(streams[0])
    # A stream alone cannot distinguish an ordered Grain batch from an exact,
    # validation or legacy preload reader. Keep those media paths unchanged.
    for stream in chain(() if records else streams, validation):
        if stream.resolution_policy is not None and stream.pack_strategy == PackStrategy.NO_PACK:
            raise ValueError("image no_pack requires one cumulative Grain training stream with choose/repeat")
    if grain:
        if cumulative:
            if any(s.choose is not None or s.repeat is not None for s in streams):
                if "steps" in train_config.model_fields_set:
                    raise ValueError("cumulative choose/repeat requires automatic steps")
                if train_config.grain_end_policy != "strict":
                    raise ValueError("cumulative choose/repeat requires strict grain_end_policy")
            repeating = (
                len(streams) == 1 and is_repeating_record_stream(streams[0])
                and train_config.grain_end_policy == "infinite"
            )
            if records or repeating:
                if records and (train_config.shuffle or train_config.grain_phased):
                    raise ValueError("cumulative no_pack requires shuffle=False and no calibration")
                if repeating and (train_config.mtp is not None or train_config.grain_phased):
                    raise ValueError("fixed-step no_pack requires ordinary training without MTP or calibration")
                rows = train_config.global_batch_size
                if rows <= 0 or rows % train_config.local_batch_size:
                    raise ValueError(
                        "cumulative no_pack requires global_batch_size to be a positive multiple of local_batch_size"
                    )
            elif not supports_cumulative_rows(streams, train_config.grain_end_policy):
                raise ValueError(
                    "cumulative requires all training streams to use messages and full_sample, "
                    "a proportion mix of full_sample messages and hard_truncate text, "
                    "one no_pack message stream with choose/repeat, one no_pack text or message stream "
                    "or sentence_boundary text with explicit steps and infinite, interleaved full_sample "
                    "text with infinite and optional hard_truncate text, "
                    "or finite hard_truncate text or a single full-width no_pack text stream with choose/repeat"
                )
            elif train_config.mtp is not None:
                if is_finite_text_quota(streams):
                    raise ValueError("cumulative finite text does not support MTP")
                if is_sentence_schedule(streams, train_config.grain_end_policy):
                    raise ValueError("cumulative sentence_boundary text does not support MTP")
                if any(s.data_type == "text" and s.resolution_policy is not None for s in streams):
                    raise ValueError("cumulative interleaved text does not support MTP")
        for group in (streams, validation):
            ids = _known_ids(group, check_stream_ids)
            if len(set(ids)) != len(ids):
                raise ValueError("duplicate Grain stream identity")
    if streams and _mode_of(streams[0]) in ("choose", "repeat"):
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
            "  proportion + steps  → 多流新训练默认按有效输入 token 混合，显式 mix_unit='row' 按打包行抽样"
        )
