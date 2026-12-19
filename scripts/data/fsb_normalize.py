"""Shared FSB v1 think text and message normalization."""

import logging
import re

logger = logging.getLogger(__name__)

# Cross-model special tokens that should never appear in training text content.
# These are BOS/EOS/header tokens from LLaMA3, LLaMA2, Mistral, Gemma, DeepSeek, etc.
# When training data is sourced from models using these templates, their special tokens
# can leak into the text content and poison gradient updates on the target model (Qwen3).
_FOREIGN_SPECIAL_TOKENS = re.compile(
    r"<\|begin_of_text\|>"  # LLaMA3 BOS
    r"|<\|end_of_text\|>"  # LLaMA3 EOS
    r"|<\|eot_id\|>"  # LLaMA3 end-of-turn
    r"|<\|start_header_id\|>.*?<\|end_header_id\|>"  # LLaMA3 role headers
    r"|<\|python_tag\|>"  # LLaMA3 code tag
    r"|\[INST\]|\[/INST\]"  # LLaMA2 / Mistral
    r"|<<SYS>>|<</SYS>>"  # LLaMA2 system block
    r"|<start_of_turn>|<end_of_turn>"  # Gemma
    r"|<｜begin▁of▁sentence｜>|<｜end▁of▁sentence｜>",  # DeepSeek V3
    re.DOTALL,
)

_contamination_count = 0


def _sanitize_text(text: str, label: str = "") -> str:
    """Strip cross-model special tokens from plain text content."""
    global _contamination_count
    cleaned, n = _FOREIGN_SPECIAL_TOKENS.subn("", text)
    if n:
        _contamination_count += 1
        logger.warning(f"Stripped {n} foreign special token(s) from {label or 'text'}")
    return cleaned


THINK_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def _parse_assistant_blocks(content: str) -> list[dict]:
    """Parse assistant content into ThinkingBlock + TextBlock list.

    Extracts pure text inside <think>...</think> as ThinkingBlock (without tags).
    The template will wrap it with <think>\\n...\\n</think>\\n\\n at runtime.
    """
    blocks = []
    match = THINK_PATTERN.search(content)

    if match:
        think_text = _sanitize_text(match.group(1).strip(), label="thinking block")
        rest_text = _sanitize_text(content[match.end() :].strip(), label="text block")

        if think_text:
            blocks.append({"type": "thinking", "text": think_text})
        if rest_text:
            blocks.append({"type": "text", "text": rest_text})
    else:
        blocks.append({"type": "text", "text": _sanitize_text(content.strip(), label="text block")})

    return blocks


def _convert_row(messages: list[dict]) -> dict | None:
    """Single record → titaninfra messages dict."""
    converted = []

    for msg in messages:
        role = msg.get("role")
        content = msg.get("content", "")

        if role == "system":
            converted.append({"role": "system", "content": _sanitize_text(content.strip(), label="system")})
        elif role == "user":
            user_text = _sanitize_text(content.strip(), label="user")
            converted.append({"role": "user", "blocks": [{"type": "text", "text": user_text}]})
        elif role == "assistant":
            blocks = _parse_assistant_blocks(content)
            if blocks:
                converted.append({"role": "assistant", "blocks": blocks})
        else:
            logger.warning(f"Unknown role: {role}, skipping")

    if len(converted) < 2:
        return None

    return {"messages": converted}
