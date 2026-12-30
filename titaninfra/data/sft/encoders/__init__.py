"""Resolve tokenizer-bound encoders and their capabilities from one registry."""

from __future__ import annotations

import sys
from collections.abc import Callable
from importlib import import_module
from typing import Any, TypeVar

from titaninfra.data.sft.encoders.base import SFTEncoder
from titaninfra.data.sft.types import IGNORE_INDEX

Factory = Callable[[Any], SFTEncoder]
_F = TypeVar("_F", bound=Factory)
# A pending entry names a built-in module. Its decorator publishes the
# factory on first use. Only these declared names can trigger an import.
_REGISTRY: dict[str, Factory | None] = dict.fromkeys(
    (
        "deepseek_v3",
        "deepseek_v4",
        "gemma4",
        "gpt_oss",
        "inkling2_loop",
        "kimi_vl",
        "llama3",
        "qwen2_5",
        "qwen3",
        "qwen3_5",
    )
)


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
        if (existing := _REGISTRY.get(name)) is not None:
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
    """List available built-ins and registered extensions without importing encoders."""
    return sorted(_REGISTRY)


def _factory(encoder_name: str) -> Factory:
    if encoder_name not in _REGISTRY:
        raise ValueError(f"Unknown encoder: {encoder_name!r}. Available: {list_encoders()!r}")
    factory = _REGISTRY[encoder_name]
    if factory is None:
        import_module(f"{__name__}.{encoder_name}")
        factory = _REGISTRY[encoder_name]
        if factory is None:
            raise RuntimeError(f"Encoder module {encoder_name!r} did not register its factory")
    return factory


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
