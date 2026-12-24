"""Health-monitoring utilities for TitanInfra training runs."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from titaninfra.monitoring.moe_health import MoEHealthPlugin
    from titaninfra.monitoring.sv_entropy import SVEntropyPlugin

_LAZY_EXPORTS = {
    "MoEHealthPlugin": "titaninfra.monitoring.moe_health",
    "SVEntropyPlugin": "titaninfra.monitoring.sv_entropy",
}

__all__ = [
    "MoEHealthPlugin",
    "SVEntropyPlugin",
]


def __getattr__(name: str):
    try:
        module_name = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
