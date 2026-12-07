"""Health-monitoring utilities for TitanInfra training runs."""

from importlib import import_module

__all__ = ["MoEHealthPlugin", "SVEntropyPlugin"]

_LAZY_EXPORTS = {"MoEHealthPlugin": "moe_health", "SVEntropyPlugin": "sv_entropy"}


def __getattr__(name):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{_LAZY_EXPORTS[name]}"), name)
    globals()[name] = value
    return value
