"""Project weighted pools and reconcile finite quotas at completed optimizer steps."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from titaninfra.data.stream_exposure import StreamExposure

if TYPE_CHECKING:
    from titaninfra.data.token_dataloader import TokenTextDataLoader


def _planned_total(loader: TokenTextDataLoader, steps: int | None) -> float | None:
    """Translate the fixed global row budget into units using each pool's mean cost."""
    if steps is None:
        steps = loader.config.training_steps
    if loader._max_microbatches is not None:
        finite = loader._max_microbatches // loader.config.gas
        steps = finite if steps is None else min(finite, steps)
    if steps is None:
        return None
    slots = steps * loader.config.gas * loader.local_bs * loader.dp_world_size
    if loader.mix_unit == "row":
        return slots
    # A share p of the total unit budget consumes p / mean_cost packed
    # rows per unit. Rounding, shuffling and re-packing affect actual draws.
    rates = []
    for weight, rows, capacity in zip(loader._row_weights, loader._pool_rows, loader._capacity, strict=True):
        if not weight:
            continue
        if not capacity:
            return None
        rates.append(weight * rows / capacity)
    return slots / math.fsum(rates)


def preload_exposure(
    loader: TokenTextDataLoader, *, completed_steps: int, steps: int | None
) -> list[StreamExposure]:
    """Use the committed boundary, including any draws replayed from an earlier attempt."""
    if type(completed_steps) is not int or completed_steps < 0:
        raise ValueError("full_preload requires a nonnegative completed step")
    if steps is not None and (type(steps) is not int or steps < completed_steps):
        raise ValueError("full_preload exposure requires a horizon covering the completed steps")
    streams = loader.config.streams
    names = [s.resolve_stream_id() for s in streams]
    if len(set(names)) != len(names):
        names = [s.resolve_stream_id() for s in loader.streams_eff]

    boundary = next((b for b in loader._exposure_history if b.step == completed_steps), None)
    initial = None if completed_steps else 0
    if loader.quota_plan is not None:
        plan = loader.quota_plan
        if (steps is not None and steps != plan.steps) or completed_steps > plan.steps:
            raise ValueError("full_preload exposure does not match the quota horizon")
        records = []
        for i, source in enumerate(plan.streams):
            kind = "choose" if streams[i].choose is not None else "repeat"
            notes = [kind]
            if completed_steps and boundary is None:
                notes.append("committed boundary unavailable")
            records.append(StreamExposure(
                sid=names[i],
                unit="occurrences",
                policy="quota",
                capacity=len(source.admitted),
                quota=getattr(streams[i], kind),
                planned=len(source.selected),
                first_exhaustion=source.first_exhaustion,
                committed=boundary.consumed[i] if boundary else initial,
                dropped=0,
                notes=tuple(notes),
            ))
        return records
    total = _planned_total(loader, steps)
    sample = None
    if loader.mix_unit != "row" and total is not None:
        sample = sum(n for n, p in zip(loader._pool_rows, loader._row_weights, strict=True) if p)
    inputs = boundary.input_tokens if boundary else None
    losses = boundary.loss_tokens if boundary else None
    result = []
    for i, stream in enumerate(streams):
        share = loader._row_weights[i]
        notes = ["legacy packed pool" if loader.config.legacy_quotas else "initial packed pool"]
        if stream.choose is not None:
            notes.append(f"choose={stream.choose} weights row draws")
        if stream.repeat is not None:
            notes.append(f"repeat={stream.repeat:g} scales pool weight and global budget")
        if sample is not None:
            notes.append("estimated from mean packed row costs")
        if completed_steps and boundary is None:
            notes.append("committed boundary unavailable")
        committed = boundary.consumed[i] if boundary else initial
        result.append(StreamExposure(
            sid=names[i],
            unit=loader.mix_unit,
            policy="preload",
            capacity=loader._capacity[i],
            share=share,
            planned=total * share if total is not None else None,
            sample_size=sample,
            first_exhaustion=boundary.first_exhaustion[i] if boundary else None,
            committed=committed,
            notes=tuple(notes),
            proportional=stream.proportion is not None,
            input_tokens=committed if loader.mix_unit == "input_tokens" else (inputs[i] if inputs else None),
            loss_tokens=committed if loader.mix_unit == "loss_tokens" else (losses[i] if losses else None),
        ))
    return result
