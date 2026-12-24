"""TitanInfra RL domain package.

Domain records and runtime entry points for RL training. Domain modules
must not import Monarch, vLLM, TorchStore, torch or any external RL
framework. Public names load lazily so importing a lightweight submodule
does not import the full stack.
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from titaninfra.rl.expert_replay import RoutedExpertsArtifact, decode_routed_experts
    from titaninfra.rl.trainer import RLResult, RLTrainer

_LAZY_EXPORTS = {
    "RoutedExpertsArtifact": "titaninfra.rl.expert_replay",
    "decode_routed_experts": "titaninfra.rl.expert_replay",
    "RLResult": "titaninfra.rl.trainer",
    "RLTrainer": "titaninfra.rl.trainer",
}

__all__ = [
    "RLResult",
    "RLTrainer",
    "RoutedExpertsArtifact",
    "decode_routed_experts",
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
