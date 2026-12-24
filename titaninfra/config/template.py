"""Role and block delimiters for token-boundary templates."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BlockTag:
    """Start and end tags for one block type."""
    start: str = ""
    end: str = ""


@dataclass(frozen=True, slots=True)
class RoleTag:
    """Start and end tags for one message role."""
    start: str = ""
    end: str = ""


@dataclass(frozen=True)
class TemplateConfig:
    """Immutable template configuration for one model family."""
    name: str
    roles: dict[str, RoleTag]
    blocks: dict[str, BlockTag]
    bos: str = ""
    eos: str = ""
    image_placeholder: str = ""
    image_token_id: int | None = None
    default_image_tokens: int = 576
