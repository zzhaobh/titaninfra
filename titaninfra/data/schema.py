"""SFT message schemas and JSON decoding.

Msgspec block types define text, thinking, tools, images, and history summaries
with cascading loss weights and history policies.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import msgspec


class InvalidSampleError(ValueError):
    """Data error limited to a single input row."""


def sample_identity(record: dict) -> str:
    import hashlib

    for key in ("id", "sample_id"):
        if record.get(key) is not None:
            return str(record[key])
    return hashlib.sha256(json.dumps(record, default=str, sort_keys=True).encode()).hexdigest()[:16]


# Block types.

class TextBlock(msgspec.Struct, tag="text", tag_field="type"):
    """Plain text content."""
    text: str
    weight: float | None = None


class ActionBlock(msgspec.Struct, tag="action", tag_field="type"):
    """Assistant action serialized as ordinary text, with its own loss weight."""
    text: str
    weight: float | None = None

    def __post_init__(self):
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("action requires nonempty text")


class ThinkingBlock(msgspec.Struct, tag="thinking", tag_field="type"):
    """Reasoning content (chain of thought)."""
    text: str
    weight: float | None = None


class ToolUseBlock(msgspec.Struct, tag="tool_use", tag_field="type"):
    """Tool invocation content."""
    id: str
    name: str
    input: dict
    weight: float | None = None


class ToolResultBlock(msgspec.Struct, tag="tool_result", tag_field="type"):
    """Tool response content."""
    tool_use_id: str
    text: str
    is_error: bool = False
    weight: float | None = None


class ImageBlock(msgspec.Struct, tag="image", tag_field="type"):
    """Image source with type path, bytes, base64, or PIL."""
    source: dict  # Example: {"type": "base64", "data": "..."}
    weight: float | None = None


class HistorySummaryBlock(msgspec.Struct, tag="history_summary", tag_field="type"):
    """First-class compressed-history block.

    text is supplied by an upstream summarizer or human; normalize never
    generates it. compressed_turn_count records replaced turns. style selects
    DSv4 latest_reminder, system_prefix, or Gemma4 ephemeral_block rendering.
    """
    text: str
    compressed_turn_count: int = 0
    style: Literal["latest_reminder", "system_prefix", "ephemeral_block"] = "system_prefix"
    weight: float | None = None


Block = (
    TextBlock
    | ActionBlock
    | ThinkingBlock
    | ToolUseBlock
    | ToolResultBlock
    | ImageBlock
    | HistorySummaryBlock
)


# HistoryPolicy with per-block-type granularity.

class HistoryAction(msgspec.Struct):
    """Action applied to one block type in historical turns.

    A historical turn occurs strictly before the last user turn. Current-turn
    blocks are never modified. Use keep or drop with the built-in encoders.
    The normalizer also accepts summarize with an optional nonblank
    summary_template. Rendering requires encoder support.
    """
    action: Literal["keep", "drop", "summarize"]
    summary_template: str | None = None


class HistoryPolicy(msgspec.Struct):
    """Per-block-type policy for turns before the last user turn.

    StreamConfig owns this recipe-level choice, not SFTSample. per_type maps
    block tags to HistoryAction and defaults to keep. keep_last_n retains the
    latest N assistant turns as current. insert_summary replaces the entire
    history region with supplied summary blocks and is mutually exclusive with
    keep_last_n; per_type is not used on that path.
    """
    per_type: dict[str, HistoryAction] = msgspec.field(default_factory=dict)
    insert_summary: bool = False
    keep_last_n: int | None = None


# Native family defaults used when StreamConfig.history_policy is unset.
# Qwen3, GPT-OSS, and Gemma4 drop historical thinking to match inference;
# other families keep history by default.
DEFAULT_HISTORY_POLICY: dict[str, HistoryPolicy] = {
    "qwen3":       HistoryPolicy(per_type={"thinking": HistoryAction(action="drop")}),
    "gpt_oss":     HistoryPolicy(per_type={"thinking": HistoryAction(action="drop")}),
    "gemma4":      HistoryPolicy(per_type={"thinking": HistoryAction(action="drop")}),
    "qwen2_5":     HistoryPolicy(),
    "deepseek_v3": HistoryPolicy(),
    "llama3":      HistoryPolicy(),
    "deepseek_v4": HistoryPolicy(),
}


# LossConfig.

class LossConfig(msgspec.Struct):
    """Per-sample, per-block-type loss-weight overrides."""
    type_overrides: dict[str, float] = msgspec.field(default_factory=dict)
    # Example: {"thinking": 0.5, "tool_use": 0, "image": 0}


# Tool definitions.

class Tool(msgspec.Struct):
    """Tool definition using JSON Schema-style fields."""
    name: str
    description: str
    input_schema: dict = msgspec.field(default_factory=dict)


# Message.

def is_user_query(role, user_query=msgspec.UNSET) -> bool:
    if user_query is not msgspec.UNSET and (role != "user" or type(user_query) is not bool):
        raise ValueError("user_query requires a boolean on a user message")
    return role == "user" and user_query is not False


class Message(msgspec.Struct):
    """One message with role, blocks, and optional weight/name/task."""
    role: str
    blocks: list[Block]
    weight: float | None = None
    name: str | None = None
    task: str | None = None  # DSv4 action tag inserts task-transition tokens
    tool_call_id: str | None = None
    # The legacy decoder is lax; validate the original JSON type before coercion.
    user_query: object = msgspec.UNSET

    def __post_init__(self):
        is_user_query(self.role, self.user_query)


# Family-agnostic ThinkingIntent.

class ThinkingIntent(msgspec.Struct):
    """Sample-level thinking intent shared by all messages in a sample.

    mode controls thinking; effort is projected by the target encoder.
    """
    mode: Literal["on", "off"] | None = None
    effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | float | None = None


# Top-level SFTSample.

class SFTSample(msgspec.Struct):
    """One SFT training sample."""
    messages: list[Message]
    system: str | None = None
    tools: list[Tool] | None = None
    loss_config: LossConfig = msgspec.field(default_factory=LossConfig)
    thinking_intent: ThinkingIntent | None = None
    # history_policy belongs to StreamConfig, not SFTSample. Legacy on-disk
    # fields are ignored for backward compatibility; dispatch injects the
    # effective policy into NormalizedSample before encoding.


# JSON decoding ignores _comment, _scenario, and other unknown fields.
_decoder = msgspec.json.Decoder(SFTSample, strict=False)


def decode_sample(data: bytes | str) -> SFTSample:
    """Decode one JSON object into SFTSample."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    return _decoder.decode(data)


def decode_jsonl(path: str | Path) -> list[SFTSample]:
    """Decode one SFTSample per JSONL line."""
    samples = []
    with open(path, "rb") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(_decoder.decode(line))
    return samples


def decode_json_array(path: str | Path) -> list[SFTSample]:
    """Decode a JSON array of SFTSample records."""
    with open(path, "rb") as f:
        raw_list = json.load(f)
    return [decode_sample(json.dumps(item).encode()) for item in raw_list]
