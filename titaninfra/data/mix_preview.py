"""Offline mix estimates from a fresh Grain planner.

Use the training snapshot, seed, budget and horizon. The step limit bounds
committed preview updates, while finite admission still runs at initialization.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from copy import copy
from typing import TYPE_CHECKING

from titaninfra.config.data import _check_mix_request
from titaninfra.data.grain_exposure import committed_epochs
from titaninfra.data.stream_exposure import mix_deviation_pp
from titaninfra.data.stream_mix import data_file_count
from titaninfra.planning.inputs import place_grain_rows

if TYPE_CHECKING:
    from titaninfra.data.grain_packing import Stream
    from titaninfra.data.grain_plan import Planner


def _positive(**dimensions: int) -> None:
    for name, value in dimensions.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name}={value!r} must be a positive integer")


def _inventory(stream: Stream) -> dict:
    source = stream.source
    if hasattr(source, "records"):
        source = source.records._source
    manifest = source.manifest
    if "files" in manifest:
        kind = "jsonl" if manifest.get("format") == "jsonl-v1" else "parquet"
    else:
        kind = "lance"
    return dict(format=kind, files=data_file_count(manifest), source_records=len(source), snapshot=source.digest)


def _report(
    planner: Planner,
    streams: dict[str, dict],
    rank_inputs: list[int],
    slots: int,
    digests: list[str],
    warnings: list[str],
    blocked: bool,
) -> dict:
    unit = planner.mix_unit
    proportional = len(streams) > 1 and all(s.config.proportion is not None for s in planner.streams.values())
    rows = sum(item["rows"] for item in streams.values())
    total = sum(rank_inputs)
    if total != sum(item["input_tokens"] for item in streams.values()):
        raise ValueError("DP placement disagrees with global input count")
    for key, share in (("rows", "row_share"), ("input_tokens", "input_share"), ("loss_tokens", "loss_share")):
        count = sum(item[key] for item in streams.values())
        for item in streams.values():
            item[share] = item[key] / count if count else None
    occurrences = planner.occurrences
    epochs = {}
    for sid, item in streams.items():
        item["exclusions"] = (
            dict(Counter(d.reason for d in planner.exclusions[sid])) if planner.auto else planner.state["audit"][sid]
        )
        progress = occurrences[sid]
        item["occurrences"] = progress
        if planner.auto:
            item["admitted_records"] = item["source_records"] - progress["excluded"]
            item["selected_occurrences"] = len(planner.selection[sid])
        epoch = committed_epochs(progress, item["source_records"], finite=planner.auto)
        if epoch is not None:
            epochs[sid] = epoch
        requested = item["requested_share"]
        observed = item["row_share" if unit == "row" else "input_share"]
        item["mix_deviation_pp"] = mix_deviation_pp(unit, requested, observed) if proportional else None
        if requested and not item["rows"]:
            warnings.append(f"{sid}: positive requested share but no row observed in this prefix")
        if requested and item["first_exhaustion"]:
            if observed is not None and observed < requested:
                warnings.append(f"{sid}: exhausted below requested share in this prefix")
    return dict(
        estimate=True,
        mix_unit=unit,
        steps=len(digests),
        streams=streams,
        warnings=warnings,
        rank_inputs=rank_inputs,
        max_rank_over_mean=max(rank_inputs) * len(rank_inputs) / total if total else None,
        physical_slots=slots,
        dummy_slots=slots - rows,
        dummy_fraction=(slots - rows) / slots if slots else None,
        padding_tokens=rows * planner.seq_len - total,
        step_digests=digests,
        blocked=blocked,
        end_policy=planner.mode,
        data_epochs=epochs,
    )


def preview_grain(make_planner: Callable[[], Planner], *, steps: int, dp: int, local_batch_size: int = 1) -> dict:
    """Plan complete global updates and place each once, without reading a live cursor.

    Exhaustion steps are one-based. Reuse counts repeated source-document starts
    in the prefix, never continuations of a split document. Planning shortfalls
    preserve the accepted prefix. Initialization and integrity errors propagate.
    """
    _positive(steps=steps, dp=dp, local_batch_size=local_batch_size)
    planner = copy(make_planner())
    if planner.kernel.cursor.step or planner.pending is not None or planner._restoring is not None:
        raise ValueError("preview_grain requires a fresh planner")
    _check_mix_request(planner.mix_unit)
    # Rebind StepScheduler to a private cursor. Keep the validated read-only
    # selection, but never mutate the source planner or a shared probe cache.
    planner._reset()
    scale = math.fsum(planner.weights.values())
    streams = {}
    for sid, stream in planner.streams.items():
        streams[sid] = dict(
            _inventory(stream),
            requested_share=None if planner.auto else planner.weights[sid] / scale,
            rows=0,
            input_tokens=0,
            loss_tokens=0,
            first_exhaustion=None,
            reused_documents=0,
        )
    seen = set()
    rank_inputs = [0] * dp
    slots = 0
    warnings = []
    digests = []
    blocked = False
    for step in range(1, steps + 1):
        try:
            plan = planner.advance()
        except ValueError as exc:
            if not str(exc).startswith(
                (
                    "horizon shortfall",
                    "explicit horizon shortfall",
                    "no admissible rows",
                    "zero supervision",
                    "zero loss_tokens",
                    "crossing:",
                    "short terminal suffix",
                )
            ):
                raise
            warnings.append(f"step {step} unattainable: {str(exc)[:256]}")
            for sid, item in streams.items():
                rejected = Counter(planner.work["audit"][sid]) - Counter(planner.state["audit"][sid])
                if rejected:
                    item["uncommitted_exclusions"] = dict(rejected)
            blocked = True
            break
        if plan is None:
            break
        grid = place_grain_rows(
            plan, dp=dp, local_batch_size=local_batch_size,
            record_batch_size=planner.record_batch_size,
            record_trajectories=int(next(iter(planner.streams.values())).config.data_type == "messages"),
            repeating=planner.mode == "infinite",
        )
        refs = planner.refs
        planner.ack(plan)
        digests.append(plan.digest)
        for rank, batches in enumerate(grid):
            for batch in batches:
                slots += len(batch)
                rank_inputs[rank] += sum(plan.rows[i].input_tokens for i in batch if i is not None)
        for ref in refs:
            row = ref.row
            item = streams[row.stream_id]
            item["rows"] += 1
            item["input_tokens"] += row.input_tokens
            item["loss_tokens"] += row.loss_tokens
            for span in ref.spans:
                if span.start:
                    continue
                key = row.stream_id, span.occurrence.index
                item["reused_documents"] += int(key in seen)
                seen.add(key)
                if span.occurrence.epoch and not item["first_exhaustion"]:
                    item["first_exhaustion"] = {"step": step, "event": "rollover"}
        for event in planner.exhaustions:
            item = streams[event["stream_id"]]
            item.setdefault("first_rebase", {"step": step, **event})
            if not item["first_exhaustion"]:
                item["first_exhaustion"] = item["first_rebase"]
        for sid, item in streams.items():
            position, offset = planner.state["positions"][sid]
            length = len(planner.selection[sid]) if planner.auto else item["source_records"]
            if (
                planner.weights[sid]
                and not item["first_exhaustion"]
                and (not planner.state["weights"][sid] or (position >= length and not offset))
            ):
                item["first_exhaustion"] = {"step": step, "event": "end"}
    return _report(planner, streams, rank_inputs, slots, digests, warnings, blocked)
