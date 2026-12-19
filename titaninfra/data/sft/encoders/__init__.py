"""Resolve tokenizer-bound encoders and their capabilities from one registry."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any, TypeVar

from titaninfra.data.sft.encoders.base import SFTEncoder
from titaninfra.data.sft.types import IGNORE_INDEX

Factory = Callable[[Any], SFTEncoder]
_F = TypeVar("_F", bound=Factory)
_REGISTRY: dict[str, Factory] = {}


def register(name: str) -> Callable[[_F], _F]:
    """Decorator: register ``cls`` as the encoder for ``name``.

    Example::

        @register("qwen3")
        class Qwen3Encoder:
            name = "qwen3"
            def __init__(self, tokenizer): ...
            def encode(self, sample, *, max_length=None): ...

    Re-registering an existing name is a programmer error (two
    encoders shadowing one family); raises ``ValueError`` immediately
    so the conflict surfaces at import time, not at the first batch.
    """

    def _decorator(cls: _F) -> _F:
        if name in _REGISTRY:
            existing = _REGISTRY[name]
            raise ValueError(
                f"Encoder name {name!r} already registered to {existing!r}; "
                f"cannot re-register {cls!r}. Pick a unique name or call "
                f"unregister({name!r}) first."
            )
        _REGISTRY[name] = cls
        return cls

    return _decorator


def unregister(name: str) -> None:
    """Remove ``name`` from the registry. Tests use this to isolate.

    No-op if ``name`` is absent; raising would force every teardown to
    guard with ``in _REGISTRY`` and offers no defensive value here.
    """
    _REGISTRY.pop(name, None)


def list_encoders() -> list[str]:
    """Return all registered family names. Used by diagnostics / CLIs."""
    return sorted(_REGISTRY)


def _factory(encoder_name: str) -> Factory:
    if encoder_name in _REGISTRY:
        return _REGISTRY[encoder_name]

    if encoder_name == "qwen3":
        from titaninfra.data.sft.encoders import qwen3  # noqa: F401
    elif encoder_name == "inkling2_loop":
        from titaninfra.data.sft.encoders import inkling2_loop  # noqa: F401
    elif encoder_name == "qwen3_5":
        from titaninfra.data.sft.encoders import qwen3_5  # noqa: F401
    elif encoder_name == "qwen2_5":
        from titaninfra.data.sft.encoders import qwen2_5  # noqa: F401
    elif encoder_name == "llama3":
        from titaninfra.data.sft.encoders import llama3  # noqa: F401
    elif encoder_name == "gemma4":
        from titaninfra.data.sft.encoders import gemma4  # noqa: F401
    elif encoder_name == "deepseek_v3":
        from titaninfra.data.sft.encoders import deepseek_v3  # noqa: F401
    elif encoder_name == "deepseek_v4":
        from titaninfra.data.sft.encoders import deepseek_v4  # noqa: F401
    elif encoder_name == "gpt_oss":
        from titaninfra.data.sft.encoders import gpt_oss  # noqa: F401
    elif encoder_name == "kimi_vl":
        from titaninfra.data.sft.encoders import kimi_vl  # noqa: F401
    if encoder_name in _REGISTRY:
        return _REGISTRY[encoder_name]

    available = sorted(
        {
            *_REGISTRY,
            "inkling2_loop",
            "qwen3",
            "qwen3_5",
            "qwen2_5",
            "llama3",
            "gemma4",
            "deepseek_v3",
            "deepseek_v4",
            "gpt_oss",
            "kimi_vl",
        }
    )
    raise ValueError(f"Unknown encoder: {encoder_name!r}. Available: {available!r}")


def get_encoder(encoder_name: str, tokenizer: Any) -> SFTEncoder:
    return _factory(encoder_name)(tokenizer)


def _declaration(name: str, attribute: str) -> frozenset | None:
    factory = _factory(name)
    module = sys.modules.get(getattr(factory, "__module__", ""))
    return getattr(factory, attribute, getattr(module, attribute, None))


def get_capabilities(name: str) -> tuple[frozenset[type] | None, frozenset[str] | None]:
    """Prefer factory attributes, then declarations in the defining module."""
    return _declaration(name, "SUPPORTED_BLOCKS"), _declaration(name, "SUPPORTED_FEATURES")


def supervision_types(name: str) -> tuple[frozenset[str] | None, frozenset[str] | None]:
    """Return type multipliers and per-instance weights separately."""
    return _declaration(name, "SUPPORTED_TYPE_OVERRIDES"), _declaration(name, "SUPPORTED_BLOCK_WEIGHTS")


__all__ = [
    "get_capabilities",
    "IGNORE_INDEX",
    "SFTEncoder",
    "register",
    "unregister",
    "list_encoders",
    "get_encoder",
]
