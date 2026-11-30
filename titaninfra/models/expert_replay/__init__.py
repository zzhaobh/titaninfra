"""Expert-replay model adapters for TitanInfra MoE models (R3).

Only the config-owned router substitution lives here; replay state and the
config transformation live under ``titaninfra.rl.expert_replay``.
"""

from titaninfra.models.expert_replay.router import ExpertReplayRouter

__all__ = ["ExpertReplayRouter"]
