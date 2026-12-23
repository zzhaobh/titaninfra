"""Convert rich TitanInfra messages to Hugging Face message dictionaries.

Text and thinking blocks are rendered into content, tool_use blocks become HF
tool_calls, and message weights are returned alongside the converted messages.
Image blocks are ignored by this text-only compatibility path.
"""

import json
import logging
import re

from titaninfra.data.schema import InvalidSampleError

logger = logging.getLogger(__name__)


def _render_block(block: dict) -> str:
    """Render one content block to text, returning an empty string if unknown."""
    block_type = block.get("type", "text")

    if block_type in ("text", "action"):
        return block.get("text", "")

    if block_type == "thinking":
        think_text = block.get("text", "")
        return f"<think>\n{think_text}\n</think>\n\n" if think_text else ""

    if block_type == "tool_use":
        tool_call = {
            "name": block.get("name", ""),
            "arguments": block.get("input", {}),
        }
        if "id" in block:
            tool_call["id"] = block["id"]
        return json.dumps(tool_call, ensure_ascii=False)

    if block_type == "tool_result":
        return block.get("text", "")

    if block_type == "image":
        logger.debug("Skipping image block in text-only conversion mode")
        return ""

    logger.warning(f"未知 content block 类型: {block_type}，跳过")
    return ""


def _build_tool_calls_from_blocks(blocks: list[dict]) -> list[dict]:
    """Extract tool_use blocks and build HF-standard tool_calls list."""
    tool_calls = []
    for block in blocks:
        if not isinstance(block, dict) or block.get("type") != "tool_use":
            continue
        entry = {
            "id": block.get("id", ""),
            "type": "function",
            "function": {
                "name": block.get("name", ""),
                "arguments": json.dumps(block.get("input", {}), ensure_ascii=False),
            },
        }
        tool_calls.append(entry)
    return tool_calls


def _extract_non_tool_content(blocks: list[dict]) -> tuple[str, str | None]:
    """Render text/thinking blocks (excluding tool_use), return (content, reasoning_content)."""
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    for block in blocks:
        if not isinstance(block, dict):
            text_parts.append(str(block))
            continue
        btype = block.get("type", "text")
        if btype in ("text", "action"):
            text_parts.append(block.get("text", ""))
        elif btype == "thinking":
            thinking_parts.append(block.get("text", ""))
    content = "".join(text_parts)
    reasoning = "\n".join(thinking_parts) if thinking_parts else None
    return content, reasoning


def normalize_content(content) -> str:
    """Normalize a string or list of content blocks into plain text.

    Thinking blocks are wrapped in <think> tags, tool_use blocks become JSON,
    and images are skipped by this text-only conversion.
    """
    if isinstance(content, str):
        return content

    if not isinstance(content, list):
        logger.warning(f"未知 content 类型: {type(content)}，转为 str")
        return str(content)

    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            parts.append(str(block))
        else:
            parts.append(_render_block(block))

    return "".join(parts)


def normalize_to_hf_messages(
    messages: list[dict],
    system: str | None = None,
) -> tuple[list[dict[str, str]], list[float]]:
    """Convert rich messages and return (hf_messages, weights).

    An optional system prompt is inserted first with weight zero. Other weights
    default to 1 for assistant messages and 0 for non-assistant roles.
    """
    hf_messages: list[dict[str, str]] = []
    weights: list[float] = []

    # Prepend the optional system prompt.
    if system:
        hf_messages.append({"role": "system", "content": system})
        weights.append(0.0)  # System prompts never contribute to loss.

    for msg in messages:
        role = msg.get("role", "user")
        # Rich messages may use either content or blocks keys.
        content = msg.get("content") or msg.get("blocks", "")
        weight = float(msg.get("weight", 1.0 if role == "assistant" else 0.0))

        hf_msg: dict = {"role": role}

        # Synthesize HF tool_calls from tool_use blocks on assistant messages.
        has_blocks = isinstance(content, list)
        has_tool_use_blocks = (
            has_blocks
            and any(isinstance(b, dict) and b.get("type") == "tool_use" for b in content)
        )

        if role == "assistant" and has_tool_use_blocks and "tool_calls" not in msg:
            # Build HF tool_calls while preserving text/reasoning content.
            # Family-specific null-content rewrites belong to their adapters.
            hf_msg["tool_calls"] = _build_tool_calls_from_blocks(content)
            text_content, reasoning = _extract_non_tool_content(content)
            hf_msg["content"] = text_content
            if reasoning:
                hf_msg["reasoning_content"] = reasoning
        else:
            hf_msg["content"] = normalize_content(content)

        # Preserve standard HF fields consumed by family templates.
        if role == "assistant":
            # Reasoning models read thinking content from reasoning_content.
            if "reasoning_content" in msg and "reasoning_content" not in hf_msg:
                hf_msg["reasoning_content"] = msg["reasoning_content"]
            # Function-calling samples may already carry tool_calls.
            if "tool_calls" in msg and "tool_calls" not in hf_msg:
                hf_msg["tool_calls"] = msg["tool_calls"]
        if role == "tool":
            # Extract tool_result content and call IDs from blocks.
            if has_blocks and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        hf_msg["content"] = block.get("text", "")
                        if "tool_use_id" in block:
                            hf_msg["tool_call_id"] = block["tool_use_id"]
                        break
            # Prefer the HF-standard tool_call_id over legacy tool_use_id.
            if "tool_call_id" in msg and "tool_call_id" not in hf_msg:
                hf_msg["tool_call_id"] = msg["tool_call_id"]
            elif "tool_use_id" in msg and "tool_call_id" not in hf_msg:
                hf_msg["tool_call_id"] = msg["tool_use_id"]
            if "name" in msg:
                hf_msg["name"] = msg["name"]

        hf_messages.append(hf_msg)
        weights.append(weight)

    return hf_messages, weights


# ─────────────────────────────────────────────────────────────────────────
# HF / loose-shape to TitanInfra IR (`blocks`)
# ─────────────────────────────────────────────────────────────────────────
#
# Reverse of ``normalize_to_hf_messages``. The converter G1 strict
# validator (``titaninfra.data.validator``) decodes via msgspec against
# ``schema.Message`` which REQUIRES a non-empty ``blocks`` list. Most
# real-world JSONL fixtures (and historical data) ship HF-style
# ``{role, content}`` rows; this function is the single place that
# adapts them up to IR, so converter callers don't need to know the
# shape difference.
#
# Idempotency: a message that already has ``blocks`` (titaninfra IR) is
# passed through with only role/weight/extras preserved — never
# re-wrapped. This makes the converter call site safe for mixed inputs.


_THINK_TAG_RE = re.compile(r"<think>\n?(.*?)\n?</think>(?:\n\n)?", re.DOTALL)


def _text_to_blocks(content: str) -> list[dict]:
    """Split text and <think> envelopes into ordered IR blocks."""
    blocks: list[dict] = []
    cursor = 0
    for match in _THINK_TAG_RE.finditer(content):
        if match.start() > cursor:
            blocks.append({"type": "text", "text": content[cursor:match.start()]})
        blocks.append({"type": "thinking", "text": match.group(1)})
        cursor = match.end()
    if cursor < len(content):
        blocks.append({"type": "text", "text": content[cursor:]})
    return blocks


def _content_to_blocks(content) -> list[dict]:
    """Adapt an HF ``content`` value (str or list) into IR ``blocks``.

    String content preserves text and <think> envelopes in their original order.
    List entries pass through if already typed; plain strings become text blocks.
    Anything else is stringified into a text block without dropping data.
    """
    if isinstance(content, str):
        return _text_to_blocks(content)

    if isinstance(content, list):
        out: list[dict] = []
        for item in content:
            if isinstance(item, dict) and "type" in item:
                out.append(item)
            elif isinstance(item, str):
                if item:
                    out.append({"type": "text", "text": item})
            else:
                out.append({"type": "text", "text": str(item)})
        return out

    if content is None:
        return []
    return [{"type": "text", "text": str(content)}]


def _hf_tool_calls_to_blocks(tool_calls: list, *, strict: bool = False) -> list[dict]:
    """HF-standard ``tool_calls`` list → titaninfra ``tool_use`` blocks.

    HF entry shape: ``{"id", "type": "function", "function": {"name", "arguments": str|dict}}``.
    IR ``tool_use`` block: ``{"type": "tool_use", "id", "name", "input": dict}``.
    Arguments are JSON-decoded when they arrive as strings so the schema
    invariant (``input`` is dict) holds.
    """
    blocks: list[dict] = []
    for entry in tool_calls or []:
        if strict and (not isinstance(entry, dict) or not isinstance(entry.get("function", entry), dict)):
            raise InvalidSampleError("invalid tool call")
        if not isinstance(entry, dict):
            continue
        fn = entry.get("function", entry)
        name = fn.get("name", "")
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (ValueError, TypeError):
                if strict:
                    raise InvalidSampleError("invalid tool call arguments") from None
                args = {"_raw": args}
        if not isinstance(args, dict):
            if strict:
                raise InvalidSampleError("tool call arguments must be an object")
            args = {"_raw": args}
        blocks.append({
            "type": "tool_use",
            "id": entry.get("id", ""),
            "name": name,
            "input": args,
        })
    return blocks


def _to_ir_one_message(msg: dict, *, strict: bool = False) -> dict:
    """Adapt one HF/loose message dict to a strict titaninfra IR message."""
    if not isinstance(msg, dict):
        raise TypeError(f"message must be a dict, got {type(msg).__name__}")

    role = msg.get("role", "user")

    if "user_query" in msg:
        from titaninfra.data.schema import is_user_query

        is_user_query(msg.get("role"), msg["user_query"])
    content_parts = msg.get("content")
    if role != "assistant" and isinstance(content_parts, list) and any(
        isinstance(part, dict) and part.get("type") == "action" for part in content_parts
    ):
        raise InvalidSampleError("action requires assistant role")
    if strict:
        content = msg.get("content")
        calls = msg.get("tool_calls")
        reasoning = msg.get("reasoning_content")
        if content is not None and not isinstance(content, (str, list)):
            raise InvalidSampleError("content must be a string or list")
        if calls is not None and not isinstance(calls, list):
            raise InvalidSampleError("tool_calls must be a list")
        if reasoning is not None and not isinstance(reasoning, str):
            raise InvalidSampleError("reasoning_content must be a string")
        if role != "assistant" and (calls or reasoning):
            raise InvalidSampleError("tool_calls and reasoning_content require assistant role")
        if role == "tool" and "tool_use_id" in msg and (
            msg.get("tool_call_id", msg["tool_use_id"]) != msg["tool_use_id"]
        ):
            raise InvalidSampleError("conflicting tool_call_id and tool_use_id")
        if msg.get("blocks") is not None:
            if content or calls or reasoning:
                raise InvalidSampleError("ambiguous blocks with content, tool_calls or reasoning_content")
            return msg
        if isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    continue
                if not isinstance(part, dict) or not isinstance(part.get("type"), str):
                    raise InvalidSampleError("invalid content part")
                if (part["type"] == "thinking" and reasoning) or (part["type"] == "tool_use" and calls):
                    raise InvalidSampleError("duplicate reasoning or tool call representation")

    # Preserve messages already in IR form verbatim.
    if msg.get("blocks") is not None and msg.get("content") is None:
        return msg

    # Promote tool-role content and tool_call_id into a tool_result block.
    if role == "tool":
        tool_call_id = msg.get("tool_call_id") or msg.get("tool_use_id") or ""
        content = msg.get("content")
        if not strict:
            text = content if isinstance(content, str) else ""
            return {"role": "tool", "blocks": [{"type": "tool_result", "tool_use_id": tool_call_id, "text": text}]}
        parts = _content_to_blocks(content) if isinstance(content, list) else [{"type": "text", "text": content or ""}]
        blocks = [
            {**b, "type": "tool_result", "tool_use_id": tool_call_id} if b["type"] == "text" else b
            for b in parts
        ]
        out = {"role": "tool", "blocks": blocks}
        if msg.get("name"):
            out["name"] = msg["name"]
        if tool_call_id and any(b["type"] == "image" for b in blocks):
            out["tool_call_id"] = tool_call_id
        return out

    blocks: list[dict] = []
    if strict and isinstance(msg.get("content"), str):
        if msg["content"] or not (msg.get("reasoning_content") or msg.get("tool_calls")):
            blocks.append({"type": "text", "text": msg["content"]})
    else:
        blocks.extend(_content_to_blocks(msg.get("content")))

    if role == "assistant" and isinstance(msg.get("tool_calls"), list):
        blocks.extend(_hf_tool_calls_to_blocks(msg["tool_calls"], strict=strict))

    if role == "assistant":
        reasoning = msg.get("reasoning_content")
        has_thinking = any(b.get("type") == "thinking" for b in blocks)
        if isinstance(reasoning, str) and reasoning and not has_thinking:
            blocks.insert(0, {"type": "thinking", "text": reasoning})

    if not blocks:
        # Preserve an empty text block so strict validation reports a useful
        # empty-blocks error with full message context.
        blocks = [{"type": "text", "text": ""}]

    out: dict = {"role": role, "blocks": blocks}
    for passthrough in ("weight", "name", "task", "user_query"):
        if passthrough in msg and msg[passthrough] is not None:
            out[passthrough] = msg[passthrough]
    return out


def to_ir_messages(messages: list, *, family: str | None = None) -> list[dict]:
    """Adapt a list of HF / loose-shape messages to titaninfra IR.

    Single chokepoint called from the converter before strict
    ``validate_or_raise``. Already-IR rows are preserved unchanged so
    mixing IR and HF-style fixtures in one source is safe.
    """
    if not isinstance(messages, list):
        if family == "inkling2_loop":
            raise InvalidSampleError("messages must be a list")
        raise TypeError(
            f"messages must be a list, got {type(messages).__name__}"
        )
    strict = family == "inkling2_loop"
    if strict and any(
        not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "system", "tool") for m in messages
    ):
        raise InvalidSampleError("invalid message or missing role")
    result = [_to_ir_one_message(m, strict=strict) for m in messages]
    if strict:
        seen = set()
        for i, msg in enumerate(result):
            if not isinstance(msg["blocks"], list):
                raise InvalidSampleError("blocks must be a list")
            if msg.get("tool_call_id") is not None and not isinstance(msg["tool_call_id"], str):
                raise InvalidSampleError("invalid tool_call_id")
            refs = set()
            for block in msg["blocks"]:
                if not isinstance(block, dict) or block.get("type") not in (
                    "text", "action", "thinking", "tool_use", "tool_result", "image",
                ):
                    raise InvalidSampleError("unsupported content block type")
                if block["type"] == "action":
                    if msg["role"] != "assistant":
                        raise InvalidSampleError("action requires assistant role")
                    if not isinstance(block.get("text"), str) or not block["text"].strip():
                        raise InvalidSampleError("action requires nonempty text")
                if block["type"] == "tool_use":
                    if not isinstance(block.get("input", {}), dict):
                        raise InvalidSampleError("tool call arguments must be an object")
                    ref = block.get("id", "")
                    if not isinstance(ref, str) or (not ref.strip() and i != len(result) - 1):
                        raise InvalidSampleError("nonterminal tool call requires a nonempty id")
                    if ref in seen:
                        raise InvalidSampleError(f"duplicate tool id={ref!r}")
                    seen.add(ref)
                if block["type"] == "tool_result":
                    ref = block.get("tool_use_id")
                    if not isinstance(ref, str) or not ref.strip() or msg.get("tool_call_id", ref) != ref:
                        raise InvalidSampleError("missing or conflicting tool result id")
                    refs.add(ref)
            if msg["role"] == "tool" and any(b["type"] == "image" for b in msg["blocks"]):
                if msg.get("tool_call_id"):
                    refs.add(msg["tool_call_id"])
                if len(refs) != 1:
                    raise InvalidSampleError("tool image requires one unambiguous tool id")
    return result


def resolve_tool_names(messages: list[dict], history: list[dict]) -> list[dict]:
    """Restore names on retained tool replies even if the caller was truncated."""
    names = {
        b["id"]: b["name"] for msg in history if msg["role"] == "assistant"
        for b in msg.get("blocks", ()) if b.get("type") == "tool_use" and b.get("id")
    }
    resolved = []
    for msg in messages:
        if msg["role"] != "tool" or msg.get("name"):
            resolved.append(msg)
            continue
        blocks = msg["blocks"]
        ref = msg.get("tool_call_id") or next((b["tool_use_id"] for b in blocks if b["type"] == "tool_result"), None)
        for block in blocks:
            name = names.get(block.get("tool_use_id", ref))
            resolved.append({**msg, "blocks": [block], "name": name, "tool_call_id": block.get("tool_use_id", ref)})
    return resolved
