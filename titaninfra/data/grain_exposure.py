"""Read rank-zero Grain exposure without drawing rows or opening a source."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

from titaninfra.data.elastic_plan import Counts
from titaninfra.data.grain_packing import digest
from titaninfra.data.stream_exposure import StreamExposure

if TYPE_CHECKING:
    from titaninfra.data.grain_plan import Planner


def _committed(planner: Planner, snapshot: bytes | None) -> tuple[dict, dict]:
    if snapshot is None:
        # snapshot() rejects unfinished lazy restore. terminal_audit would
        # advance a finite loader and must never be called here.
        return planner.snapshot(), planner.occurrences
    payload = json.loads(snapshot)
    checksum = payload.pop("checksum")
    if digest(payload) != checksum or payload["planner"]["key"] != planner.key:
        raise ValueError("Grain exposure snapshot does not match the active plan")
    return payload["planner"], payload["occurrences"]


def committed_epochs(progress: dict[str, int], size: int, *, finite: bool) -> float | None:
    """Finite quotas measure admitted passes. Other schedules track physical source passes."""
    capacity = size - progress["excluded"] if finite else size
    if capacity <= 0:
        return None
    processed = progress["trained"] if finite else progress["trained"] + progress["excluded"]
    return processed / capacity


def _budget(planner: Planner) -> int | None:
    """Requested horizon in the sampling unit, before any depletion or rounding."""
    inputs = planner.target * (planner.main_steps + planner.calibration)
    if planner.mix_unit == "input_tokens":
        return inputs
    # Historical cursors alone can still request the old supervision budget.
    if planner.mix_unit == "loss_tokens" and all(
        stream.config.data_type == "text" and stream.config.resolution_policy is None
        for sid, stream in planner.streams.items()
        if planner.weights[sid]
    ):
        return inputs
    if planner.mix_unit == "row" and (planner.full_rows or planner.record_batch_size is not None):
        return inputs // planner.seq_len
    return None


def _rows(planner: Planner, sid: str, cursor: dict, inputs: int, completed: int) -> int | None:
    if not inputs:
        return 0
    for step, counts in planner.row_history:
        if step == cursor["step"]:
            return counts[sid]
    if len(planner.streams) == 1:
        return cursor["last_row_id"] + 1
    rule = planner.streams[sid].rule
    if rule == "no_pack":
        return completed
    if rule == "hard_truncate" and cursor["epoch"] == 0:
        # At most one short terminal row per stream in the first epoch.
        return (inputs + planner.seq_len - 1) // planner.seq_len
    return None


def grain_exposure(planner: Planner, *, snapshot: bytes | None = None) -> list[StreamExposure]:
    """Use the consumer's data_plan when the producer may have prefetched updates."""
    point, occurrences = _committed(planner, snapshot)
    cursor, state = point["cursor"], point["state"]
    budget = None if planner.auto else _budget(planner)
    mass = math.fsum(planner.weights.values())
    result = []
    for sid, stream in planner.streams.items():
        size = len(stream.source)
        progress = occurrences[sid]
        trained = Counts(*point["trained"][sid])
        if planner.auto:
            cfg = stream.config
            kind = "choose" if cfg.choose is not None else "repeat"
            result.append(
                StreamExposure(
                    sid=sid,
                    unit="occurrences",
                    policy="quota",
                    committed=progress["trained"],
                    input_tokens=trained.input_tokens,
                    loss_tokens=trained.loss_tokens,
                    capacity=size - len(planner.exclusions[sid]),
                    quota=getattr(cfg, kind),
                    planned=len(planner.selection[sid]),
                    first_exhaustion=planner.quota_exhaustion.get(sid),
                    dropped=planner.planned_drops[sid],
                    notes=(kind,),
                )
            )
            continue

        share = planner.weights[sid] / mass
        actual = (
            _rows(planner, sid, cursor, trained.input_tokens, progress["trained"])
            if planner.mix_unit == "row"
            else getattr(trained, planner.mix_unit)
        )
        # A full first pass establishes usable capacity. A cursor inside a
        # split record or already into another epoch does not establish it.
        position, partial = state.get("positions", {}).get(sid, (0, 0))
        exhausted = position == size or state.get("weights", {}).get(sid) == 0
        capacity = actual if share and cursor["epoch"] == 0 and exhausted and not partial else None
        result.append(
            StreamExposure(
                sid=sid,
                unit=planner.mix_unit,
                policy=planner.mode,
                independent_epochs=planner.independent_epochs,
                committed=actual,
                proportional=stream.config.proportion is not None,
                input_tokens=trained.input_tokens,
                loss_tokens=trained.loss_tokens,
                share=share,
                capacity=capacity,
                planned=budget * share if budget is not None else (0 if not share else None),
                source_passes=committed_epochs(progress, size, finite=False),
            )
        )
    return result
