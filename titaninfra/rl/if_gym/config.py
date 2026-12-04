"""Typed instruction-following gym settings and pinned provenance constants.

The constants pin the external datasets to immutable revisions — IFEval
(Apache-2.0) and Multi-IF (CC-BY-NC-2.0) — and name the trusted import paths
the typed :class:`~titaninfra.rl.config.IFEnvironmentConfig` serializes into
the recipe. Built-in fixtures are original TitanInfra content under the
project license; no Multi-IF data is ever vendored into the repository.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

IFEVAL_DATASET = "google/IFEval"
# Pinned ``main`` revision of ``google/IFEval`` (541 rows, Apache-2.0); never
# a floating ``main`` reference.
IFEVAL_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
IFEVAL_LICENSE = "Apache-2.0"
MULTI_IF_DATASET = "facebook/Multi-IF"
# Pinned ``main`` revision of ``facebook/Multi-IF`` (4501 rows, CC-BY-NC-2.0).
MULTI_IF_REVISION = "0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa"
MULTI_IF_LICENSE = "CC-BY-NC-2.0"
BUILTIN_SOURCE_DATASET = "titaninfra.if_gym"
BUILTIN_LICENSE = "BSD-3-Clause"
IF_DATASET_PATH = "titaninfra.rl.if_gym:if_gym_dataset"
IF_FACTORY_PATH = "titaninfra.rl.if_gym:make_environment"
IF_GROUP_REWARD_PATH = "titaninfra.rl.if_gym:if_turn_rewards"
IF_GYM_VERSION = "1"

# Single-turn sources carry one user instruction and no follow-ups; multi-turn
# sources carry a turn budget of three assistant turns with up to two follow-up
# user messages. The budget is an upper bound, not a per-sample guarantee: the
# pinned Multi-IF revision publishes two-turn rows (null turn-3 fields) that
# complete at turn 2 under the same budget.
SOURCE_MAX_TURNS = {
    "builtin_single": 1,
    "ifeval": 1,
    "builtin_multi": 3,
    "multi_if": 3,
}


class IFGymConfig(BaseModel):
    """One source/split/size/seed selection of instruction-following tasks.

    ``size`` and ``seed`` are strict integers (bool, float and string inputs
    are validation errors, never lax-coerced); ``size`` must be positive and
    is bounded above by the selected source/split pool at dataset build time.
    ``max_turns`` is derived from ``source`` — never set independently — so a
    recipe cannot pair a three-turn dataset with a single-turn budget.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: Literal["builtin_single", "builtin_multi", "ifeval", "multi_if"] = "builtin_single"
    split: Literal["train", "heldout"] = "train"
    size: int = Field(default=4, strict=True, ge=1)
    seed: int = Field(default=0, strict=True, ge=0)

    @property
    def max_turns(self) -> int:
        """Turn budget of the selected source (1 or 3); an upper bound — a
        per-sample conversation (e.g. a published two-turn Multi-IF row) may
        complete earlier under the same budget."""
        return SOURCE_MAX_TURNS[self.source]


__all__ = [
    "BUILTIN_LICENSE",
    "BUILTIN_SOURCE_DATASET",
    "IFEVAL_DATASET",
    "IFEVAL_LICENSE",
    "IFEVAL_REVISION",
    "IF_DATASET_PATH",
    "IF_FACTORY_PATH",
    "IF_GROUP_REWARD_PATH",
    "IF_GYM_VERSION",
    "MULTI_IF_DATASET",
    "MULTI_IF_LICENSE",
    "MULTI_IF_REVISION",
    "SOURCE_MAX_TURNS",
    "IFGymConfig",
]
