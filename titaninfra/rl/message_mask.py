"""Resolve supervision against the original sampled stream before segmentation."""

from collections.abc import Mapping
from dataclasses import replace

from titaninfra.config import MessageMaskConfig
from titaninfra.config.message_mask import block_multiplier
from titaninfra.data.sft.loss_policy import SUPERVISION_KINDS as _KINDS
from titaninfra.data.sft.types import SegKind, TokenClass
from titaninfra.rl.types import Rollout


def _scales(c, renderer, overrides, only=None):
    if c.message.get("role") != "assistant":
        raise ValueError("expected sampled assistant role")
    blocks = c.message.get("blocks") or c.message.get("content")
    explicit = []
    if isinstance(blocks, (tuple, list)):
        for b in blocks:
            tag = (
                b.get("type")
                if isinstance(b, Mapping)
                else {
                    "TextBlock": "text", "ActionBlock": "action",
                    "ThinkingBlock": "thinking", "ToolUseBlock": "tool_use",
                }.get(type(b).__name__)
            )
            w = b.get("weight") if isinstance(b, Mapping) else getattr(b, "weight", None)
            if tag not in _KINDS.values():
                raise ValueError(f"unsupported assistant block {tag!r} cannot receive policy gradients")
            block_multiplier(tag, w, overrides)
            explicit.append((tag, w))
    weighted = any(w is not None for _, w in explicit)
    if only is None and not explicit and not c.message.get("tool_calls") and all(
        overrides.get(k, 1) == 1 for k in _KINDS.values()
    ):
        return (1.0,) * len(c.token_ids)
    parser = getattr(renderer, "parse_completion", None)
    if parser is None:
        raise ValueError("message_mask requires renderer sampled token spans")
    parsed = parser(c.token_ids, c.finish_reason)
    spans = getattr(parsed, "token_spans", ())
    if hasattr(renderer, "supervision_spans"):
        spans = renderer.supervision_spans(c.token_ids, parsed)
    if getattr(getattr(parsed, "message", None), "role", "assistant") != "assistant":
        raise ValueError("unexpected parsed role")
    stop = getattr(parsed, "stop_token_id", None)
    if c.finish_reason == "stop" and (stop is None or not spans or spans[-1].kind != SegKind.STOP_MARKER):
        raise ValueError("missing sampled stop span")
    expected = [_KINDS[s.kind] for s in spans if s.kind in _KINDS]
    if c.message.get("tool_calls") and "tool_use" not in expected:
        raise ValueError("missing sampled tool call spans")
    if explicit and [tag for tag, _ in explicit] != expected:
        raise ValueError("block weights require one matching sampled token span per block")
    scales = []
    index = 0
    for span in spans:
        if (
            span.start != len(scales)
            or span.end <= span.start
            or span.token_class != TokenClass.DECODED
            or span.end > len(c.token_ids)
            or span.role != "assistant"
            or not span.is_generation
        ):
            raise ValueError(f"invalid sampled token span [{span.start},{span.end})")
        weight = 1.0
        if span.kind in _KINDS:
            value = explicit[index][1] if weighted else None
            weight = block_multiplier(_KINDS[span.kind], value, overrides)
            index += 1
        elif span.kind == SegKind.STOP_MARKER:
            allowed = set(getattr(renderer, "stop_token_ids", (stop,)))
            allowed.add(getattr(getattr(renderer, "stop_policy", None), "server_eos_token_id", None))
            if (
                c.finish_reason != "stop"
                or span.end != len(c.token_ids)
                or c.token_ids[span.start] != stop
                or not set(c.token_ids[span.start :]).issubset(allowed)
            ):
                raise ValueError("invalid sampled stop span")
        elif span.kind != SegKind.MARKER:
            raise ValueError(f"unmapped sampled span {span.kind} [{span.start},{span.end})")
        if only is not None and _KINDS.get(span.kind) not in only:
            weight = 0.0
        scales.extend([weight] * (span.end - span.start))
    if len(scales) != len(c.token_ids):
        raise ValueError(f"missing sampled token spans [{len(scales)},{len(c.token_ids)})")
    return tuple(scales)


def apply_message_mask(rollout: Rollout, renderer, config: MessageMaskConfig | None, user_start=None) -> Rollout:
    for t in rollout.turns:
        c = t.completion
        if (
            c.finish_reason == "stop"
            and isinstance(c.stop_reason, int)
            and (not c.token_ids or c.stop_reason != c.token_ids[-1])
        ):
            raise ValueError("stop reason disagrees with sampled tail")
    if config is None or not rollout.status.is_trainable or rollout.has_length_finish:
        return rollout
    boundary = rollout.turns[-1].query_start if rollout.turns else None
    if boundary is not None:
        previous = 0
        for i, turn in enumerate(rollout.turns):
            if turn.query_start not in (previous, i):
                raise ValueError("inconsistent query_start evidence")
            previous = turn.query_start
        if user_start is not None and user_start != boundary:
            raise ValueError("conflicting query_start evidence")
        user_start = boundary
    elif any(t.query_start is not None for t in rollout.turns):
        raise ValueError("incomplete query_start evidence")
    elif user_start is None:
        if len(rollout.turns) > 1 and config.history_scope == "last_user_turn":
            raise ValueError("ambiguous last_user_turn: missing query_start evidence")
        user_start = 0
    if type(user_start) is not int or not 0 <= user_start < max(1, len(rollout.turns)):
        raise ValueError("invalid query_start")
    start = {"last_user_turn": user_start, "last_assistant": len(rollout.turns) - 1, "all_assistant": 0}[
        config.history_scope
    ]
    turns = []
    for i, t in enumerate(rollout.turns):
        scales = (
            _scales(t.completion, renderer, config.type_overrides, config.supervise_only)
            if i >= start
            else (0.0,) * len(t.completion.token_ids)
        )
        turns.append(
            replace(
                t,
                message_mask_json=config.model_dump_json(),
                token_scales=scales,
                query_start=t.query_start if boundary is not None else (user_start if i >= user_start else 0),
            )
        )
    return replace(rollout, turns=tuple(turns))
