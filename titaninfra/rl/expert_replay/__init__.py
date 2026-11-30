"""MoE expert replay (R3): typed configuration and strict wire artifacts.

The config and artifact modules are pure Python plus NumPy; no Monarch, vLLM,
TorchStore, torch or external-RL-framework import lives here.
``ExpertReplayConfig`` is defined
in this package ``__init__`` so the RL config layer can nest it without a
circular import; ``artifact`` only needs the spec's attributes at runtime.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from titaninfra.rl.expert_replay.artifact import (
    RoutedExpertsArtifact,
    decode_routed_experts,
)

__all__ = [
    "ExpertReplayConfig",
    "RoutedExpertsArtifact",
    "decode_routed_experts",
]


class ExpertReplayConfig(BaseModel):
    """Algorithm-owned switch for MoE routed-expert capture (R3).

    ``enabled=False`` (the default) preserves the legacy behavior exactly:
    no server flag is derived and responses are parsed without the
    ``routed_experts`` field. When enabled, the pinned Kimi-VL-A3B topology is
    recorded explicitly — 27 hidden layers (dense layer 0 retained in the
    wire shape), top-k 6, 64 logical experts — and the runtime derives the
    vLLM ``--enable-return-routed-experts`` flag from this single source of
    truth (no second public engine switch can disagree with it).

    ``record_artifacts`` gates retention of the full base64 artifact in raw
    rollout JSONL, independently of the always-on lightweight counts/digests.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = Field(default=False, strict=True)
    num_hidden_layers: int = Field(default=27, strict=True, ge=1)
    top_k: int = Field(default=6, strict=True, ge=1)
    num_experts: int = Field(default=64, strict=True, ge=1)
    record_artifacts: bool = Field(default=False, strict=True)
