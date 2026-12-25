"""Pure metric-extraction helpers for the RL trainer service.

Conversion-only module: scalar tensors/numbers -> JSON-safe python values,
per-microbatch loss-metric aggregation, and batch token-count reduction.
Ordinary CUDA loss scalars share one host read. Other inputs retain the
duck-typed ``.item()``/``.sum()`` path without requiring a torch import.

Manifest contract shared with ``titaninfra.rl.services.trainer``:

* every value is JSON-safe: scalar tensors become python numbers, and a
  non-finite result (nan/±inf) becomes ``None`` — never a silent 0;
* keys whose value is ``None`` for that reason are listed explicitly under
  :data:`NONFINITE_KEYS_METRIC` in the manifest;
* anything that is not a scalar number raises ``TypeError`` (fail loud,
  never drop a metric silently), except the batch-statistic reducer, which
  omits statistics it cannot read safely instead of inventing them.

Aggregation follows the upstream ``combine_microbatch_metrics`` key rules
(``torchtitan/rl/controller/metrics.py``): per-microbatch loss metrics are
pre-normalized for SUM reduction, so within one rank ``/mean``/``_mean``/
``/frac``/``_frac`` keys SUM across microbatches, ``/max`` keys take the MAX,
and keys with no recognized suffix never masquerade as a global aggregate —
they keep every per-microbatch value as an explicit list plus an entry in
:data:`PER_MICROBATCH_KEYS_METRIC`. A non-finite observation anywhere
contaminates the whole key: the aggregate becomes ``None`` and the key is
listed under :data:`NONFINITE_KEYS_METRIC` (a partial mean over the finite
subset would fabricate signal).
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterable, Mapping
from typing import Any

from titaninfra.monitoring.scalars import read_cuda_scalars

__all__ = [
    "NONFINITE_KEYS_METRIC",
    "PER_MICROBATCH_KEYS_METRIC",
    "PRENORMALIZED_KEYS_METRIC",
    "coerce_scalar",
    "combine_microbatch_scalars",
    "combine_rank_metrics",
    "sum_token_count",
]

NONFINITE_KEYS_METRIC = "nonfinite_keys"
"""Reserved manifest key: sorted list of keys recorded as null because their
source value was non-finite (nan/±inf), never because it was missing."""

PER_MICROBATCH_KEYS_METRIC = "per_microbatch_keys"
"""Reserved manifest key: sorted list of metric keys whose aggregation rule is
unknown, recorded as the ordered list of per-microbatch values (never
masquerading as one global scalar)."""

PRENORMALIZED_KEYS_METRIC = "prenormalized_metric_keys"
"""Loss-metric keys whose scalar shares may be reduced across ranks.

Batch statistics with the same suffix are actual rank-local observations and
are deliberately excluded from this set.
"""

# Upstream combine_microbatch_metrics key rules: pre-normalized shares sum;
# explicit /max keys max; anything else never aggregates (first value wins
# upstream — here it becomes an explicit per-microbatch list instead).
_SUM_SUFFIXES = ("/mean", "_mean", "/frac", "_frac")


def coerce_scalar(value: Any) -> float | int | None:
    """Convert one scalar observation into a JSON-safe python number.

    ``None`` is returned only for non-finite results (nan/±inf). Non-scalar
    input raises ``TypeError``: a metric we cannot read is a loud error, not
    a silently omitted one.
    """
    if isinstance(value, bool):
        return int(value)
    if hasattr(value, "item") and callable(value.item):
        try:
            value = value.item()
        except (RuntimeError, ValueError) as exc:
            raise TypeError(f"metric value {value!r} is not a scalar: {exc}") from exc
        if isinstance(value, bool):
            return int(value)
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        return number if math.isfinite(number) else None
    raise TypeError(
        f"metric value of type {type(value).__name__} is not a JSON-safe scalar: {value!r}"
    )


def _cuda_metric_items(groups: Iterable[Iterable[Mapping[str, Any]]]) -> Iterable[tuple[str, Any]] | None:
    """Batch only TorchTitan's detached, homogeneous list-of-lists result."""
    if type(groups) is not list:
        return None
    keys = []
    values = []
    for group in groups:
        if type(group) is not list:
            return None
        for microbatch in group:
            if type(microbatch) is not dict:
                return None
            for key, value in microbatch.items():
                if type(key) is not str:
                    return None
                keys.append(key)
                values.append(value)
    if len(values) < 2:
        return None
    numbers = read_cuda_scalars(values)
    return None if numbers is None else zip(keys, numbers, strict=True)


def combine_microbatch_scalars(
    microbatch_metrics: Iterable[Iterable[Mapping[str, Any]]],
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Aggregate upstream ``ForwardBackwardResult.loss_metrics`` into one mapping.

    Upstream shape: one list of dicts per microbatch group, one dict per
    microbatch, each mapping a metric name to a scalar tensor. Key rules
    (upstream ``combine_microbatch_metrics``):

    * ``/max`` keys: the MAX across microbatches — a true rank-level max;
    * ``/mean``/``_mean``/``/frac``/``_frac`` keys: the SUM across
      microbatches — each microbatch value is a pre-normalized share, so
      summing reconstructs this rank's contribution, exactly what the
      controller's cross-rank reduction expects to consume;
    * any other key: the ordered list of per-microbatch values, never a
      fabricated global scalar; the key is reported in the per-microbatch
      list so consumers know how to read it.

    A key with ANY non-finite observation anywhere aggregates to ``None``
    and is reported in the non-finite key list.

    Returns:
        ``(aggregates, nonfinite_keys, per_microbatch_keys)``, both key lists
        sorted.
    """
    sums: dict[str, float] = {}
    maxima: dict[str, float] = {}
    unknown: dict[str, list[float]] = {}
    contaminated: set[str] = set()
    items = _cuda_metric_items(microbatch_metrics)
    if items is None:
        items = (item for group in microbatch_metrics for microbatch in group for item in microbatch.items())
    for key, raw in items:
        value = coerce_scalar(raw)  # raises TypeError on non-scalars
        if value is None:
            contaminated.add(key)
            continue
        number = float(value)
        if key.endswith("/max"):
            maxima[key] = number if key not in maxima else max(maxima[key], number)
        elif key.endswith(_SUM_SUFFIXES):
            sums[key] = sums.get(key, 0.0) + number
        else:
            unknown.setdefault(key, []).append(number)
    # A rank that observed only NaN/Inf still reported the key. Dropping
    # it here would make the cross-rank reducer report missing coverage.
    contaminated.update(key for key, total in sums.items() if not math.isfinite(total))
    aggregated: dict[str, Any] = {**sums, **maxima, **unknown}
    per_microbatch = set(unknown)
    nonfinite = sorted(contaminated)
    for key in nonfinite:
        aggregated[key] = None
        if not key.endswith(("/max", *_SUM_SUFFIXES)):
            per_microbatch.add(key)
    return aggregated, nonfinite, sorted(per_microbatch)


def combine_rank_metrics(rank_metrics: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Combine per-rank manifests without hiding rank-local observations.

    Recognized loss suffixes follow the same reduction as the microbatch
    combiner. Other metrics remain ordered per-rank lists. The complete input
    records are retained under ``per_rank``; ``rank_local_keys`` identifies
    keys absent from at least one rank and therefore not globally reducible.
    """
    records = [dict(values) for values in rank_metrics]
    if not records:
        raise ValueError("rank_metrics must be a non-empty iterable of mappings")
    reserved = {"per_rank", "rank_local_keys"}
    if any(reserved & values.keys() for values in records):
        raise ValueError(f"rank metric keys {sorted(reserved)} are reserved")

    keys = set().union(*(values.keys() for values in records))
    nonfinite = {
        key
        for values in records
        for key in values.get(NONFINITE_KEYS_METRIC, ())
    }
    per_microbatch = sorted(
        {
            key
            for values in records
            for key in values.get(PER_MICROBATCH_KEYS_METRIC, ())
        }
    )
    prenormalized = {
        key
        for values in records
        for key in values.get(PRENORMALIZED_KEYS_METRIC, ())
    }
    rank_local: set[str] = set()
    combined: dict[str, Any] = {}
    metadata_keys = {
        NONFINITE_KEYS_METRIC,
        PER_MICROBATCH_KEYS_METRIC,
        PRENORMALIZED_KEYS_METRIC,
    }
    for key in sorted(keys - metadata_keys):
        observed = [values[key] for values in records if key in values]
        if len(observed) != len(records):
            rank_local.add(key)
        if key in prenormalized and (
            key.endswith("/max") or key.endswith(_SUM_SUFFIXES)
        ):
            if len(observed) != len(records):
                combined[key] = observed
                continue
            scalars = [coerce_scalar(value) for value in observed if value is not None]
            finite = [value for value in scalars if value is not None]
            if len(finite) != len(records):
                combined[key] = None
                nonfinite.add(key)
            elif key.endswith("/max"):
                combined[key] = max(finite)
            else:
                total = sum(finite)
                combined[key] = total if math.isfinite(total) else None
                if combined[key] is None:
                    nonfinite.add(key)
        else:
            combined[key] = observed
    combined[NONFINITE_KEYS_METRIC] = sorted(nonfinite)
    combined[PER_MICROBATCH_KEYS_METRIC] = per_microbatch
    combined[PRENORMALIZED_KEYS_METRIC] = sorted(prenormalized)
    combined["rank_local_keys"] = sorted(rank_local)
    combined["per_rank"] = records
    return combined


def sum_token_count(value: Any) -> int | None:
    """Safely reduce a batch token counter (int or tensor) to a python int.

    Returns ``None`` when the value carries no usable count: a non-numeric
    type (the service fakes ride sentinel strings through, and the engine
    receives them verbatim), a non-finite content, or a non-whole number.
    Callers omit the statistic rather than invent it.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, numbers.Integral):
        return int(value)
    if hasattr(value, "sum") and callable(value.sum):
        try:
            value = value.sum()
        except (RuntimeError, ValueError):
            return None
    if hasattr(value, "item") and callable(value.item):
        try:
            value = value.item()
        except (RuntimeError, ValueError):
            return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    number = float(value)
    if not math.isfinite(number) or not number.is_integer():
        return None
    return int(number)
