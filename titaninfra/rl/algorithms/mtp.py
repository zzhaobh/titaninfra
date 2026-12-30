"""Add teacher-forced MTP to GRPO without replacing or rescoring policy actions."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from titaninfra.engine.train_step import TrainingEngine


def bind_grpo_mtp(engine: TrainingEngine, *, mtp_scale: float, collect_metrics: bool) -> None:
    """Install after wrapping the original GRPO loss with any logprob observer."""
    from titaninfra.engine.mtp_objective import bind_objective
    from titaninfra.rl.services.supervision import GRPOMTPObjective

    objective = bind_objective(engine, objective_type=GRPOMTPObjective, mtp_scale=mtp_scale, supervised=False)
    objective.monitor_builtin_mtp = collect_metrics
    engine.builtin_mtp_metrics = {}
