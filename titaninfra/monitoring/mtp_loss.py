"""Publish the training objective already computed by a supervised MTP step."""

import logging
import math
import re
from collections.abc import Mapping
from typing import Any

_LOG = logging.getLogger(__name__)
_COUNT = re.compile(r"mtp/depth-([1-9][0-9]*)/count")


def draft_loss_scalar(metrics: Mapping[str, Any]) -> float | None:
    """Select one replicated DSpark loss from either a local or combined record.

    train_draft_step has already summed counts and loss numerators globally,
    applied the weight and divided by the configured number of depths. A
    rank with no local targets also receives the complete global result.
    """
    if "mtp/updated" not in metrics and "mtp/loss" not in metrics:
        return None
    partial = set(metrics.get("rank_local_keys") or ())
    ranks = len(metrics.get("per_rank") or ()) or None

    def replicated(key):
        nonlocal ranks
        value = metrics.get(key)
        values = value if isinstance(value, (list, tuple)) else (value,)
        if ranks is None:
            ranks = len(values)
        if (
            key in partial
            or not values
            or len(values) != ranks
            or any(type(v) not in (float, int) or v != values[0] or not math.isfinite(v) for v in values)
        ):
            raise ValueError(key)
        return values[0]

    try:
        updated = replicated("mtp/updated")
        if updated == 0:
            return None
        if updated != 1:
            raise ValueError("mtp/updated")
        depths = {int(match[1]) for key in metrics if (match := _COUNT.fullmatch(key))}
        if not depths or max(depths) != len(depths):
            raise ValueError("depth coverage")
        counts = [replicated(f"mtp/depth-{depth}/count") for depth in depths]
        if any(n < 0 or n != int(n) for n in counts):
            raise ValueError("target counts")
        if not any(counts):
            return None
        loss = replicated("mtp/loss")
        if loss < 0:
            raise ValueError("mtp/loss")
        return float(loss)
    except (ValueError, OverflowError) as error:
        _LOG.warning("Skipping inconsistent MTP training scalar (%s)", error)
        return None


class MTPJournal:
    """Mirror a completed SFT metric window into its existing local journal."""

    def __init__(self, identity, sink):
        self.identity = identity
        self.sink = sink

    def log(self, metrics, step, *, diagnostics=None):
        has_point = "mtp/loss" in metrics
        if not has_point and not diagnostics:
            return
        row = {
            "event": "mtp_loss" if has_point else "mtp_diagnostics",
            "task": self.identity.task,
            "run_id": self.identity.run_id,
            "attempt": self.identity.attempt,
            "step": step,
        }
        if has_point:
            row["scalars"] = {"mtp/loss": metrics["mtp/loss"]}
        if diagnostics:
            row["diagnostics"] = diagnostics
        self.sink.emit(row)

    def close(self):
        pass
