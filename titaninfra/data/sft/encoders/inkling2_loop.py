import json

from titaninfra.config.message_mask import block_multiplier
from titaninfra.data.inkling2_base import EOS as BASE_EOS
from titaninfra.data.inkling2_base import base_sft_segments, uses_base_sft_template
from titaninfra.data.inkling2_effort import INKLING_EFFORTS
from titaninfra.data.schema import (
    ActionBlock,
    ImageBlock,
    InvalidSampleError,
    Message,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from titaninfra.data.sft.assembler import assemble
from titaninfra.data.sft.encoders import register
from titaninfra.data.sft.loss_policy import training_segments
from titaninfra.data.sft.message_converter import to_ir_messages
from titaninfra.data.sft.normalize import from_sft_sample
from titaninfra.data.sft.segment import SegKind, Segment, TokenClass
from titaninfra.data.sft.types import NormalizedSample, ParsedCompletion, StopPolicy
from titaninfra.data.templates.definition import _INKLING2
from titaninfra.recipes.action.protocol import action_enabled

SUPPORTED_BLOCKS = frozenset({ActionBlock, ImageBlock, TextBlock, ThinkingBlock, ToolResultBlock, ToolUseBlock})
SUPPORTED_FEATURES = frozenset(
    {
        "system",
        "multi_turn",
        "tools_declaration",
        "tool_call",
        "tool_result",
        "parallel_tool_calls",
        "thinking_current_turn",
        "thinking_history",
        "thinking_intent_mode",
        "thinking_intent_effort",
        "history_policy_drop",
        "image",
        "loss_weight_per_block",
        "loss_weight_per_message",
        "type_overrides",
    }
)
_ROLE = {
    "user": "<|message_user|>",
    "assistant": "<|message_model|>",
    "system": "<|message_system|>",
    "tool": "<|message_tool|>",
}
_END = "<|end_message|>"


def _effort(intent):
    value = intent.effort if intent else None
    if value is None:
        value = 0.9
    if isinstance(value, str):
        value = INKLING_EFFORTS.get(value.strip())
    if type(value) not in (int, float) or not 0 <= value <= 0.99:
        raise InvalidSampleError("reasoning_effort must be a known name or in [0, 0.99]")
    return 0 if intent and intent.mode == "off" else value or 0


def tool_spec(tool: dict) -> dict:
    if not isinstance(tool, dict) or not isinstance(tool.get("function", tool), dict):
        raise InvalidSampleError("invalid tool definition")
    fn = tool.get("function", tool)
    if not isinstance(fn.get("name"), str) or not fn["name"]:
        raise InvalidSampleError("missing tool name")
    return {
        "name": fn["name"],
        "description": fn.get("description") or "",
        "parameters": fn.get("parameters", fn.get("input_schema")) or {},
        "type": tool.get("type") or "function",
    }


def _json(obj, *, sort=False):
    try:
        return json.dumps(obj, sort_keys=sort, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise InvalidSampleError(f"invalid tool JSON: {exc}") from exc


def _system(content, kind=SegKind.SYSTEM):
    return Segment(_ROLE["system"] + content + _END, None, kind, "system", False, TokenClass.METADATA)


SUPPORTED_TYPE_OVERRIDES = frozenset({"text", "action", "thinking", "tool_use"})
SUPPORTED_BLOCK_WEIGHTS = SUPPORTED_TYPE_OVERRIDES


@register("inkling2_loop")
class Inkling2Encoder:
    name = "inkling2_loop"

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self._base_sft = uses_base_sft_template(tokenizer)
        self.supports_supervise_only = not self._base_sft

    def generation_transition(self, sample):
        return ""

    def stop_policy(self):
        if self._base_sft:
            return StopPolicy(self.name, (BASE_EOS,), BASE_EOS)
        ids = tuple(self.tokenizer.encode(_INKLING2.eos_token, add_special_tokens=False))
        eos = getattr(self.tokenizer, "eos_token_id", None)
        if ids != (200006,) or eos not in (None, 200006):
            raise ValueError("inkling2_loop requires EOS 200006")
        return StopPolicy(self.name, ids, eos)

    def parse_completion(self, token_ids, *, finish_reason, context=None):
        if self._base_sft:
            raise ValueError("Mini Base SFT does not support rollout parsing")
        if action_enabled(self.tokenizer):
            from titaninfra.recipes.action.parsing import parse_inkling_action

            return parse_inkling_action(self.tokenizer, token_ids, finish_reason)
        stop = 200006 if token_ids and token_ids[-1] == 200006 else None
        text = self.tokenizer.decode(list(token_ids[:-1] if stop else token_ids))
        blocks = []
        for part in text.split(_END):
            if not part:
                continue
            body = part.removeprefix(_ROLE["assistant"])
            if body.startswith("<|content_thinking|>"):
                blocks.append(ThinkingBlock(body.removeprefix("<|content_thinking|>")))
            else:
                blocks.append(TextBlock(body.removeprefix("<|content_text|>")))
        content = "".join(block.text for block in blocks if isinstance(block, TextBlock))
        return ParsedCompletion(Message("assistant", blocks), content, stop, finish_reason)

    def encode_segments(self, sample: NormalizedSample, *, type_overrides=None) -> list[Segment]:
        if self._base_sft:
            return base_sft_segments(self.tokenizer, sample, type_overrides=type_overrides)
        segments = []
        if sample.tools:
            specs = [tool_spec(tool) for tool in sample.tools]
            segments.append(_system("tool_declare<|content_xml|>" + _json(specs, sort=True), SegKind.TOOLS_HEADER))
        if sample.system:
            segments.append(_system("<|content_text|>" + sample.system))
        effort = _system(f"<|content_text|>Thinking effort level: {_effort(sample.thinking_intent)}")
        calls = {}
        for i, msg in enumerate(sample.messages):
            role = msg.role
            if role not in _ROLE:
                raise InvalidSampleError(f"unsupported role: {role}")
            if role != "system" and effort is not None:
                segments.append(effort)
                effort = None
            assistant = role == "assistant"
            header = _ROLE[role] + (msg.name or "" if assistant else "")
            blocks = sorted(
                msg.blocks, key=lambda b: -1 if isinstance(b, ThinkingBlock) else int(isinstance(b, ToolUseBlock))
            )
            for j, block in enumerate(blocks):
                if isinstance(block, ActionBlock):
                    if not assistant:
                        raise InvalidSampleError("action requires assistant role")
                    if j and isinstance(blocks[j - 1], ActionBlock):
                        continue
                    end = j + 1
                    while end < len(blocks) and isinstance(blocks[end], ActionBlock):
                        end += 1
                    from titaninfra.recipes.action.segments import action_segments

                    segments.extend(action_segments(
                        blocks[j:end], family=self.name, index=i, generation=True,
                        weight=msg.weight, overrides=type_overrides, header=header,
                    ))
                    continue
                if role == "tool":
                    ref = block.tool_use_id if isinstance(block, ToolResultBlock) else msg.tool_call_id
                    header = _ROLE[role] + (msg.name or calls.get(ref, ""))
                if isinstance(block, ImageBlock):
                    if role not in ("tool", "user"):
                        raise InvalidSampleError("images require user or tool role")
                    segments.append(
                        Segment(
                            None,
                            None,
                            SegKind.IMAGE,
                            role,
                            False,
                            TokenClass.METADATA,
                            i,
                            image_source=block.source,
                            image_parts=(header + "<|content_image|>", _INKLING2.image_token, _END),
                        )
                    )
                    continue
                if isinstance(block, ToolUseBlock):
                    if (
                        not assistant
                        or not isinstance(block.name, str)
                        or not block.name
                        or (msg.name and msg.name != block.name)
                    ):
                        raise InvalidSampleError("invalid tool call name or assistant name mismatch")
                    if not isinstance(block.input, dict):
                        raise InvalidSampleError("tool call arguments must be an object")
                    if block.id:
                        calls[block.id] = block.name
                    args = dict(sorted(block.input.items()))
                    text = (
                        _ROLE[role]
                        + block.name
                        + "<|content_invoke_tool_json|>"
                        + _json({"name": block.name, "args": args})
                    )
                    kind, tag = SegKind.TOOL_CALL, "tool_use"
                elif isinstance(block, ThinkingBlock):
                    text = header + "<|content_thinking|>" + block.text
                    kind, tag = SegKind.THINKING, "thinking"
                else:
                    text = header + "<|content_text|>" + block.text
                    kind, tag = SegKind.CONTENT, "text"
                scale = msg.weight * block_multiplier(tag, block.weight, type_overrides) if assistant else 0.0
                target = isinstance(block, ToolUseBlock) or bool(block.text)
                segments.append(
                    Segment(text + _END, None, kind, role, assistant, TokenClass.DECODED, i, scale, has_target=target)
                )
            if assistant:
                segments.append(
                    Segment(
                        _INKLING2.eos_token,
                        None,
                        SegKind.STOP_MARKER,
                        role,
                        True,
                        TokenClass.PROTOCOL,
                        i,
                        msg.weight,
                        has_target=False,
                    )
                )
        if effort is not None:
            segments.append(effort)
        return segments

    def encode(
        self,
        sample,
        *,
        max_length=None,
        loss_config=None,
        truncate_at_last_segment=False,
        decoded_images=None,
        spatial_merge_size=None,
    ):
        segments = training_segments(self, sample, loss_config)
        return assemble(
            segments,
            self.tokenizer,
            max_length=max_length,
            decoded_images=decoded_images,
            reserved_image_id=200054,
            truncate_at_last_segment=truncate_at_last_segment,
        )


def render_turns(messages, tools, effort, default_system):
    sample = from_sft_sample(
        {
            "messages": to_ir_messages(messages, family=Inkling2Encoder.name),
            "tools": tools,
            "system": None if any(m["role"] == "system" for m in messages) else default_system,
            "thinking_intent": {"effort": effort},
        }
    )
    return [
        ("".join(s.image_parts) if s.image_parts else s.text, bool(s.loss_scale))
        for s in Inkling2Encoder(None).encode_segments(sample)
    ]
