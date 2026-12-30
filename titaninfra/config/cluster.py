"""Offline checks for one proposed allocation or a set of elastic sizes."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

from pydantic import ConfigDict, Field

from ._base import ConfigModel

if TYPE_CHECKING:
    from titaninfra.config import ModelConfig, RLConfig, StreamConfig, TrainConfig
    from titaninfra.planning.plan import PreflightPlan


class ClusterConfig(ConfigModel):
    """Homogeneous GPU allocation offered by the scheduler. Device IDs are logical."""

    model_config = ConfigDict(frozen=True)

    nodes: int = Field(default=1, strict=True, ge=1, description="Number of hosts in the proposed allocation.")
    gpus_per_node: int = Field(strict=True, ge=1, description="GPUs granted to the job per host, including generators.")
    gpu_memory_gb: float | None = Field(
        default=None, strict=True, gt=0, description="Optional nominal capacity per GPU in decimal GB."
    )


def preflight(
    *,
    cluster: ClusterConfig,
    model: ModelConfig | None = None,
    train: TrainConfig | None = None,
    streams: list[StreamConfig] | None = None,
    rl: RLConfig | None = None,
    node_counts: Iterable[int] | None = None,
    saved_target: int | None = None,
    checkpoint: Mapping[str, object] | None = None,
    next_step: Mapping[str, object] | None = None,
    analyze_shapes: bool = False,
) -> PreflightPlan:
    """Check a recipe without querying the host, reading assets or starting workers.

    Supply either a model and train pair or one complete RL config. By default
    only `cluster.nodes` is checked. An explicit sweep tests exactly the supplied
    sizes. Pass finite SFT streams to resolve an omitted input budget.
    Call `require_valid` before starting a job on a selected allocation.
    """
    from titaninfra.planning.plan import build_plan

    return build_plan(
        cluster=cluster,
        model=model,
        train=train,
        streams=streams,
        rl=rl,
        node_counts=node_counts,
        saved_target=saved_target,
        checkpoint=checkpoint,
        next_step=next_step,
        analyze_shapes=analyze_shapes,
    )
