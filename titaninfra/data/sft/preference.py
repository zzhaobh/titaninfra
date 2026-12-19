"""Native paired encoding with one independently rendered generation boundary."""

from collections.abc import Sequence
from dataclasses import replace

import msgspec

from titaninfra.config.message_mask import block_multiplier
from titaninfra.data.schema import Message, SFTSample
from titaninfra.data.sft.dispatch import tokenize_sample
from titaninfra.data.sft.renderer import render_prompt
from titaninfra.data.sft.types import EncodedSample


def _candidate(messages):
    if not messages or messages[0].get("role") != "assistant" or messages[-1].get("role") != "assistant":
        raise ValueError("candidate must start and end with an assistant action")
    pending = None
    seen = set()
    for m in messages:
        if set(m) - {"role", "content", "blocks", "weight", "tool_call_id"} or ("content" in m and "blocks" in m):
            raise ValueError("unsupported candidate fields")
        if "content" in m and not isinstance(m["content"], str):
            raise ValueError("expected text content or structured blocks")
        blocks = m.get("blocks", [])
        if pending is not None:
            if (
                m.get("role") != "tool"
                or m.get("tool_call_id", pending) != pending
                or len(blocks) != 1
                or blocks[0].get("type") != "tool_result"
                or blocks[0].get("tool_use_id") != pending
            ):
                raise ValueError("expected paired tool result")
            m["weight"] = 0.0
            pending = None
        else:
            if m.get("role") != "assistant" or any(
                b.get("type") not in ("text", "thinking", "tool_use") for b in blocks
            ):
                raise ValueError("expected assistant text, thinking or tool call")
            calls = [b for b in blocks if b.get("type") == "tool_use"]
            if calls:
                pending = calls[0].get("id")
                if len(calls) != 1 or not isinstance(pending, str) or not pending.strip() or pending in seen:
                    raise ValueError("expected one named tool call")
                seen.add(pending)
    if pending:
        raise ValueError("missing tool result")


def tokenize_preference(
    prompt: SFTSample | dict,
    chosen: Sequence[Message | dict],
    rejected: Sequence[Message | dict],
    tokenizer,
    family: str,
    *,
    max_length: int | None = None,
) -> tuple[int, EncodedSample, EncodedSample]:
    """Return (generation_start, chosen, rejected); all arrays are unshifted."""
    if family not in ("qwen3", "inkling2_loop"):
        raise ValueError("unsupported preference family")
    if max_length is not None and (type(max_length) is not int or max_length < 1):
        raise ValueError("invalid max_length")
    shared = msgspec.to_builtins(prompt)
    if set(shared) - {"messages", "system", "tools", "thinking_intent", "loss_config"}:
        raise ValueError("unsupported prompt fields")
    prefix = render_prompt(shared, tokenizer, family).token_ids
    start = len(prefix)

    def encode(candidate):
        tail = msgspec.to_builtins(list(candidate))
        if any(not isinstance(m, dict) for m in tail):
            raise ValueError("expected candidate messages")
        for message in tail:
            for field in ("name", "task", "tool_call_id", "weight"):
                if message.get(field) is None:
                    message.pop(field, None)
        _candidate(tail)
        overrides = (shared.get("loss_config") or {}).get("type_overrides")
        if not any(
            (block.get("text") or block["type"] == "tool_use")
            and block_multiplier(block["type"], block.get("weight"), overrides) > 0
            for message in tail
            if message["role"] == "assistant" and message.get("weight", 1) != 0
            for block in message.get("blocks", [{"type": "text", "text": message.get("content")}])
        ):
            raise ValueError("no effective target")
        sample = dict(shared, messages=[*shared["messages"], *tail])
        encoded = tokenize_sample(
            sample, tokenizer, family=family, sft_mask_mode="manual", loss_config=shared.get("loss_config")
        )
        if max_length is not None and len(encoded.input_ids) > max_length:
            raise ValueError("candidate exceeds max_length")
        if tuple(encoded.input_ids[:start]) != tuple(prefix):
            raise ValueError("candidate changes prompt prefix")
        labels = (-100,) * start + tuple(encoded.labels[start:])
        weights = encoded.loss_weights
        if weights is not None:
            weights = (0.0,) * start + tuple(weights[start:])
        if not any(label != -100 for label in labels):
            raise ValueError("no effective target")
        return replace(encoded, labels=labels, loss_weights=weights)

    a, b = encode(chosen), encode(rejected)

    def targets(branch):
        return [label for label in branch.labels[start:] if label != -100]

    if a.input_ids == b.input_ids or targets(a) == targets(b):
        raise ValueError("equivalent candidates")
    return start, a, b
