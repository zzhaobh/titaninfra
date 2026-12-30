"""Global stream selection and the packed-row horizon of historical cursors."""

from collections.abc import Mapping, Sequence
from math import ceil, fsum, isfinite

STREAM_ROLLOVER = "stream-v1"


def saved_rollover(planner: Mapping) -> str:
    """Read the rollover identity before replaying any row of a saved transition."""
    if "rollover" not in planner:
        return "legacy"
    if planner["rollover"] != STREAM_ROLLOVER or "preload_v2" in planner:
        raise ValueError("unsupported Grain rollover in saved cursor")
    unit = planner.get("mix_unit", "row")
    if unit not in ("input_tokens", "row"):
        raise ValueError("incompatible Grain rollover mix_unit")
    try:
        _check_stream_ledger(planner, unit)
        if anchor := planner.get("anchor"):
            _check_stream_ledger(anchor["previous"], unit)
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError("incomplete Grain rollover ledger") from error
    return STREAM_ROLLOVER


def _check_stream_ledger(point: Mapping, unit: str) -> None:
    """The ordinal spans all source passes. The draw and token clocks never reset."""
    cursor, state = point["cursor"], point["state"]
    if not cursor["step"]:
        return
    if cursor["epoch"] or state["epoch"] or cursor["offset"] != cursor["last_row_id"] + 1:
        raise ValueError("Grain rollover cursor drift")
    if state["draw"] != cursor["offset"] or not point["trained"]:
        raise ValueError("Grain rollover draw drift")
    for sid, counts in point["trained"].items():
        position, partial = state["positions"][sid]
        started = point["started"][sid]
        if (
            type(position) is not int
            or position < 0
            or type(partial) is not int
            or partial < 0
            or type(started) is not int
            or started < 0
            or position + bool(partial) != started + sum(state["audit"][sid].values())
            or started + max(0, partial - 1) > counts[0] + cursor["offset"]
            or (not state["weights"][sid] and (position or partial or counts[0]))
        ):
            raise ValueError("Grain rollover position drift")
        if unit != "row" and state["consumed"][sid] != counts[0]:
            raise ValueError("Grain rollover stream token counts drift")


def legacy_repeat_budget(slots: float, global_microbatch_size: int, gas: int) -> tuple[int, int]:
    """Recover whole optimizer steps and microbatches for a saved packed-pool repeat plan."""
    per_step = max(1, gas)
    microbatches = max(1, ceil(slots / max(1, global_microbatch_size)))
    steps = (microbatches + per_step - 1) // per_step
    return steps, steps * per_step


def data_file_count(manifest: dict) -> int:
    """Count physical data files, excluding Lance version manifests and deletion files."""
    if "files" in manifest:
        return len(manifest["files"])
    return sum(key.startswith("data/") for key in manifest["objects"])


def select_stream(weights: Sequence[float], consumed: Sequence[int]) -> int:
    """Return the first largest deficit, rebasing both totals on eligible streams."""
    if len(weights) != len(consumed):
        raise ValueError("mix weights and token counts must have the same length")
    active = []
    total = 0
    for i, weight in enumerate(weights):
        if not isfinite(weight) or weight < 0 or type(consumed[i]) is not int or consumed[i] < 0:
            raise ValueError("mix weights and token counts must be finite and nonnegative")
        if weight > 0:
            active.append(i)
            total += consumed[i]
    if not active:
        raise ValueError("no positive stream weight")
    # The common denominator cancels. max keeps configuration order on ties.
    mass = fsum(weights[i] for i in active)
    return max(active, key=lambda i: weights[i] * total - consumed[i] * mass)
