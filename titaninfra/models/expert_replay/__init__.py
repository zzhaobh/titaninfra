"""Load the R3 adapter only when its RL export is requested."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from titaninfra.models.expert_replay.router import ExpertReplayRouter

__all__ = ["ExpertReplayRouter"]


def __getattr__(name: str):
    if name != "ExpertReplayRouter":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from titaninfra.models.expert_replay.router import ExpertReplayRouter

    globals()[name] = ExpertReplayRouter
    return ExpertReplayRouter


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
