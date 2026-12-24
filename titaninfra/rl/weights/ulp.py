"""Bounded ULP monitoring for bf16 weight publishes.

Reusable precision-loss monitor for the fp32-master / RN-bf16 publish path: the
fp32 master weights move almost every element per optimizer step while the
bf16 payload rounds most of those moves away. This module computes how much
movement the served payload actually captures, per exported tensor and
aggregated, from small deterministic samples — never from retained full
previous weights.

Numerical semantics (all metric values are JSON-safe; non-finite inputs are
rejected, never silently coerced to 0):

* ``bf16_ulp(x)`` is the spacing of the bf16 grid at a finite value ``x``:
  ``2^(e-7)`` for ``|x|`` in the normal binade ``[2^e, 2^(e+1))`` and the
  fixed subnormal quantum ``2^-133`` for ``|x| < 2^-126`` (zero included).
  ``1.0`` has ULP ``2^-7``; non-finite values raise.
* changed fractions are exact over the retained sample of one tensor;
  fractions for tensors with ``sampled=True`` are sample estimates of the
  full tensor, never exact full-tensor measurements.
* ``stuck_fraction`` = P(master changed AND served unchanged) over the sample.
* ``master_delta_over_ulp`` = ``|master_delta| / ULP(previous_master)``
  over the changed elements only (mean / p50 / p90 / max).
* ``sub_half_ulp_fraction`` = P(|delta| < 0.5 * ULP(previous_master)) over
  the changed elements — the moves RN drops *because* they are below the
  rounding threshold at the previous value.
* ``capture_ratio`` = sum(|served_delta|) / sum(|master_delta|) over the
  sample; ``None`` (with reason) when the denominator is 0.
* ``lag`` = |current master - current served| / ULP(current master), mean
  and max over the sample — how far the served payload lags the master it
  claims to represent.

Reason strings (a ``None`` metric value always carries one):

* ``no_master_change`` — previous == current master sample: capture and the
  ULP-movement distribution are undefined, not zero.
* ``first_publish_baseline`` — no previous publish exists yet.
* ``no_previous_sample`` — the key (or its usable sample) is new.
* ``numel_changed`` — the tensor's numel changed; index sets are incomparable.
* ``served_dtype_not_bfloat16`` / ``non_float_dtype`` — dtype-scope skip:
  bf16-ULP monitoring does not apply to this tensor; the publish continues.
* ``empty_tensor`` — no elements to lag-measure.
* ``no_sampled_tensors`` — aggregate with no usable samples.

Loud failures (never a reason, never a silent skip): a sampled inf/nan in
the master or served sample, a master/served shape or type violation, and
any sampling failure raise before the tensor is yielded; the caller aborts
the pass, so the publish fails with no metrics committed. The finiteness
gate inspects the bounded sample only — it is a sample-level monitor, not a
full-tensor finite gate.
"""

from __future__ import annotations

import hashlib
import logging
import math
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch

logger = logging.getLogger(__name__)

__all__ = [
    "UlpPublishMonitor",
    "bf16_ulp",
    "compute_current_lag_ulp",
    "compute_ulp_metrics",
    "sample_weight_indices",
]

_BF16_MANTISSA_BITS = 7
_BF16_MIN_SUBNORMAL = 2.0**-133
_BF16_MIN_NORMAL = 2.0**-126

_INDEX_SEED_DOMAIN = "titaninfra.rl.weights.ulp.v1"


def bf16_ulp(x: float) -> float:
    """Spacing of the bf16 grid at a finite value (see module docstring)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"bf16_ulp requires a real number, got {x!r}")
    value = float(x)
    if not math.isfinite(value):
        raise ValueError(f"bf16_ulp requires a finite value, got {value!r}")
    magnitude = abs(value)
    if magnitude < _BF16_MIN_NORMAL:
        return _BF16_MIN_SUBNORMAL
    mantissa, exponent = math.frexp(magnitude)  # |x| = m * 2**e, 0.5 <= m < 1
    return math.ldexp(1.0, exponent - 1 - _BF16_MANTISSA_BITS)


def _bf16_ulp_tensor(values: torch.Tensor) -> torch.Tensor:
    """Elementwise bf16 ULP grid spacing, float64, for finite values."""
    magnitude = values.detach().to(torch.float64).abs()
    _, exponent = torch.frexp(magnitude)  # |x| = m * 2**e, 0.5 <= m < 1
    ulp = torch.exp2((exponent - 1 - _BF16_MANTISSA_BITS).to(torch.float64))
    return torch.where(magnitude < _BF16_MIN_NORMAL, _BF16_MIN_SUBNORMAL, ulp)


def _quantile(sorted_values: torch.Tensor, q: float) -> float:
    """Deterministic linear-interpolation quantile of a 1-D sorted tensor."""
    count = sorted_values.numel()
    if count == 1:
        return float(sorted_values[0])
    position = q * (count - 1)
    lower = int(math.floor(position))
    upper = min(lower + 1, count - 1)
    fraction = position - lower
    return float(sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction)


def _require_sample(name: str, tensor: Any, dtype: torch.dtype) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
    return tensor


def compute_current_lag_ulp(
    curr_master: torch.Tensor, curr_served: torch.Tensor
) -> dict[str, Any]:
    """Lag of the served payload behind the current master, in bf16 ULPs.

    lag = |curr_master - curr_served| / ULP(curr_master), mean and max over
    the (already sampled) tensors. Both tensors must be finite, same shape,
    master fp32 and served bf16.
    """
    master = _require_sample("curr_master", curr_master, torch.float32)
    served = _require_sample("curr_served", curr_served, torch.bfloat16)
    if master.shape != served.shape:
        raise ValueError(
            f"curr_master shape {tuple(master.shape)} != curr_served shape "
            f"{tuple(served.shape)}"
        )
    if not torch.isfinite(master).all() or not torch.isfinite(served).all():
        raise ValueError("lag inputs must be finite")
    if master.numel() == 0:
        return {"ulp_mean": None, "ulp_max": None, "reason": "empty_tensor"}
    master64 = master.detach().to(torch.float64)
    lag = (master64 - served.detach().to(torch.float64)).abs() / _bf16_ulp_tensor(master64)
    return {"ulp_mean": float(lag.mean()), "ulp_max": float(lag.max()), "reason": None}


def _master_delta_ulp_ratios(
    prev_master: torch.Tensor, curr_master: torch.Tensor
) -> torch.Tensor | None:
    """|delta| / ULP(previous_master) over the changed elements, or None."""
    prev_m = prev_master.detach().to(torch.float64)
    curr_m = curr_master.detach().to(torch.float64)
    changed = curr_m != prev_m
    if not bool(changed.any()):
        return None
    delta = (curr_m - prev_m).abs()[changed]
    return delta / _bf16_ulp_tensor(prev_m)[changed]


def compute_ulp_metrics(
    prev_master: torch.Tensor,
    curr_master: torch.Tensor,
    prev_served: torch.Tensor,
    curr_served: torch.Tensor,
) -> dict[str, Any]:
    """Full delta + lag metrics between two publishes of one tensor's sample.

    Raises ValueError loudly on shape mismatch, wrong dtypes (master must be
    fp32, served bf16) or non-finite values — monitoring never rewrites bad
    values into zeros. The returned dict is JSON-safe; undefined quantities
    (no master change) are ``None`` with reason ``no_master_change``.
    """
    prev_master = _require_sample("prev_master", prev_master, torch.float32)
    curr_master = _require_sample("curr_master", curr_master, torch.float32)
    prev_served = _require_sample("prev_served", prev_served, torch.bfloat16)
    curr_served = _require_sample("curr_served", curr_served, torch.bfloat16)
    shapes = {
        "prev_master": tuple(prev_master.shape),
        "curr_master": tuple(curr_master.shape),
        "prev_served": tuple(prev_served.shape),
        "curr_served": tuple(curr_served.shape),
    }
    if len(set(shapes.values())) != 1:
        raise ValueError(f"sample shape mismatch: {shapes}")
    for name, tensor in (
        ("prev_master", prev_master),
        ("curr_master", curr_master),
        ("prev_served", prev_served),
        ("curr_served", curr_served),
    ):
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name} contains non-finite values")

    prev_m = prev_master.detach().to(torch.float64)
    curr_m = curr_master.detach().to(torch.float64)
    prev_s = prev_served.detach().to(torch.float64)
    curr_s = curr_served.detach().to(torch.float64)

    sample_size = int(prev_m.numel())
    master_changed = curr_m != prev_m
    served_changed = curr_s != prev_s
    stuck = master_changed & ~served_changed
    master_changed_count = int(master_changed.sum())
    served_changed_count = int(served_changed.sum())
    stuck_count = int(stuck.sum())

    ulp_prev = _bf16_ulp_tensor(prev_m)
    delta = (curr_m - prev_m).abs()
    sum_master = float(delta.sum())
    sum_served = float((curr_s - prev_s).abs().sum())

    if master_changed_count:
        changed_delta = delta[master_changed]
        changed_ulp = ulp_prev[master_changed]
        ratios = changed_delta / changed_ulp
        sorted_ratios, _ = torch.sort(ratios)
        delta_over_ulp = {
            "mean": float(ratios.mean()),
            "p50": _quantile(sorted_ratios, 0.5),
            "p90": _quantile(sorted_ratios, 0.9),
            "max": float(ratios.max()),
        }
        sub_half_count = int((changed_delta < 0.5 * changed_ulp).sum())
        sub_half_fraction = sub_half_count / master_changed_count
        movement_reason: str | None = None
    else:
        delta_over_ulp = {"mean": None, "p50": None, "p90": None, "max": None}
        sub_half_count = None  # type: ignore[assignment]
        sub_half_fraction = None
        movement_reason = "no_master_change"

    lag = compute_current_lag_ulp(curr_master, curr_served)

    return {
        "sample_size": sample_size,
        "counts": {
            "master_changed": master_changed_count,
            "served_changed": served_changed_count,
            "stuck": stuck_count,
            "sub_half_ulp": sub_half_count,
        },
        "fractions": {
            "master_changed_fraction": master_changed_count / sample_size if sample_size else None,
            "served_changed_fraction": served_changed_count / sample_size if sample_size else None,
            "stuck_fraction": stuck_count / sample_size if sample_size else None,
            "sub_half_ulp_fraction": sub_half_fraction,
        },
        "master_delta_over_ulp": delta_over_ulp,
        "sums": {"abs_master_delta": sum_master, "abs_served_delta": sum_served},
        "capture_ratio": (sum_served / sum_master) if sum_master > 0.0 else None,
        "lag": lag,
        "reason": movement_reason,
    }


def sample_weight_indices(
    key: str,
    shape: tuple[int, ...],
    numel: int,
    sample_size: int,
) -> torch.Tensor:
    """Deterministic sample indices for one canonical tensor, O(sample_size).

    Same ``(key, shape, numel)`` always yields the same index set across
    publishes. Tensors within the budget return full-coverage ``arange``;
    larger tensors derive ``start`` and a ``stride`` coprime with ``numel``
    from the key/shape hash, so ``(start + i * stride) % numel`` visits
    distinct elements for ``i < numel`` — no permutation of the full tensor
    is ever materialized (indices stay bounded at ``sample_size`` int64s).
    Coprimality holds by construction; ``int64`` overflow requires
    ``sample_size * numel >= 2**63``, unreachable for real weight tensors.

    Indices are CPU int64.
    """
    if isinstance(sample_size, bool) or not isinstance(sample_size, int):
        raise ValueError(f"sample_size must be an integer, got {sample_size!r}")
    if sample_size <= 0:
        raise ValueError(f"sample_size must be strictly positive, got {sample_size!r}")
    if numel <= 0:
        raise ValueError(f"numel must be positive, got {numel!r}")
    if numel <= sample_size:
        return torch.arange(numel, dtype=torch.int64)
    digest = hashlib.sha256(
        f"{_INDEX_SEED_DOMAIN}|{key}|{tuple(shape)}|{numel}".encode()
    ).digest()
    start = int.from_bytes(digest[:8], "little") % numel
    stride = 1 + int.from_bytes(digest[8:16], "little") % (numel - 1)
    while math.gcd(stride, numel) != 1:
        stride = stride % numel + 1
    steps = torch.arange(sample_size, dtype=torch.int64)
    return (start + steps * stride) % numel


@dataclass
class _TensorSample:
    """Bounded retained sample of one exported tensor from one publish pass."""

    key: str
    shape: tuple[int, ...]
    numel: int
    sample_size: int
    sampled: bool
    master: torch.Tensor | None = None  # fp32, CPU, sample_size elements
    served: torch.Tensor | None = None  # bf16, CPU, sample_size elements
    reason: str | None = None  # set iff no usable data


class UlpPublishMonitor:
    """Samples every published tensor on the existing pass and diffs passes.

    Lifecycle: ``begin_pass()`` -> one ``observe_component()`` per component ->
    ``finish_pass()`` (only a fully completed pass becomes the baseline and
    produces metrics; ``abort_pass()`` discards a partial one). Retained
    state between passes is bounded by ``sample_size`` fp32 + bf16 pairs and indices
    per exported tensor — never full previous weights.
    """

    def __init__(self, sample_size: int, *, collect_metrics: bool = True) -> None:
        if isinstance(sample_size, bool) or not isinstance(sample_size, int):
            raise ValueError(f"sample_size must be an integer, got {sample_size!r}")
        if sample_size <= 0:
            raise ValueError(f"sample_size must be strictly positive, got {sample_size!r}")
        if type(collect_metrics) is not bool:
            raise ValueError("collect_metrics must be a boolean")
        self._collect_metrics = collect_metrics
        self.sample_size = sample_size
        self._index_cache: dict[tuple[str, tuple[int, ...], int, torch.device], torch.Tensor] = {}
        self._prev: dict[str, _TensorSample] | None = None
        self._current: dict[str, _TensorSample] | None = None
        self._pass_version = 0
        self._last_metrics: dict[str, Any] | None = None

    # -- pass lifecycle -----------------------------------------------------
        self._validated_seconds = 0.0
        self._validated_samples = 0

    def begin_pass(self) -> None:
        self._current = {}

    def abort_pass(self) -> None:
        self._current = None

    def observe(
        self,
        key: str,
        shape: tuple[int, ...],
        master: Any,
        served: Any,
    ) -> None:
        """Sample one exported tensor already materialized on the publish path.

        Loud failure contract: content corruption or a sampling failure
        raises *before* the caller yields the tensor, and the caller aborts
        the pass (``iter_full`` does) — a broken publish is never completed
        silently and monitoring never degrades to a skip. The finiteness gate
        checks the bounded sample only (``sample_size`` elements); it is not
        a full-tensor finite gate.

        The only recorded (non-loud) skips are dtype-scope limitations:
        non-floating served tensors and non-bf16 wire dtypes, where bf16-ULP
        monitoring does not apply.
        """
        self.observe_component([(key, shape, master, served)])

    def observe_component(
        self, entries: Iterable[tuple[str, tuple[int, ...], torch.Tensor, torch.Tensor]]
    ) -> None:
        """Validate bounded samples before the component's first wire yield."""
        current = self._current
        if current is None:
            raise RuntimeError("observe() outside a pass; call begin_pass() first")
        groups: dict[torch.device, list[_TensorSample]] = {}
        try:
            for key, shape, master, served in entries:
                sample = self._sample(key, shape, master, served)
                if self._collect_metrics:
                    current[key] = sample
                if sample.master is not None:
                    groups.setdefault(sample.master.device, []).append(sample)
            for samples in groups.values():
                if not self._collect_metrics:
                    self._validate_samples(samples)
                    continue
                started = time.perf_counter()
                self._validate_samples(samples)
                elapsed = time.perf_counter() - started
                self._validated_seconds += elapsed
                self._validated_samples += len(samples)
                if elapsed > 1.0:
                    logger.warning(
                        "ULP monitor: validating %d samples took %.3fs",
                        len(samples),
                        elapsed,
                    )
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"ULP monitor: sampling failed near {key!r}: {exc}") from exc

    def _sample(
        self, key: str, shape: tuple[int, ...], master: torch.Tensor, served: torch.Tensor
    ) -> _TensorSample:
        if not isinstance(master, torch.Tensor) or not isinstance(served, torch.Tensor):
            raise ValueError(
                f"ULP monitor: {key!r} master/served must be tensors, got "
                f"{type(master).__name__}/{type(served).__name__}"
            )
        numel = int(master.numel())
        if tuple(master.shape) != tuple(served.shape):
            raise ValueError(
                f"ULP monitor: {key!r} master shape {tuple(master.shape)} != "
                f"served shape {tuple(served.shape)}"
            )
        sampled = numel > self.sample_size
        if not served.dtype.is_floating_point:
            return _TensorSample(
                key, shape, numel, min(numel, self.sample_size), sampled,
                reason="non_float_dtype",
            )
        if served.dtype != torch.bfloat16 or master.dtype.is_complex:
            return _TensorSample(
                key, shape, numel, min(numel, self.sample_size), sampled,
                reason="served_dtype_not_bfloat16",
            )
        if master.dtype != torch.float32:
            raise ValueError(
                f"ULP monitor: {key!r} master must be float32, got {master.dtype}; "
                "upcasting a lower-precision master would fabricate zero lag"
            )
        indices = self._indices_for(key, shape, numel, master.device)
        return _TensorSample(
            key, shape, numel, min(numel, self.sample_size), sampled,
            master=master.detach().reshape(-1).index_select(0, indices),
            served=served.detach().reshape(-1).index_select(0, indices.to(served.device)).to(master.device),
        )

    def _validate_samples(self, samples: list[_TensorSample]) -> None:
        # One synchronization per component. With diagnostics off, only the
        # finite check's result crosses to the host on a normal publish.
        masters = []
        payloads = []
        for sample in samples:
            assert sample.master is not None and sample.served is not None
            masters.append(sample.master.view(torch.uint8))
            payloads.append(sample.served.view(torch.uint8))
        packed = torch.cat(masters + payloads)
        if self._collect_metrics:
            packed = packed.to("cpu", copy=True)
        sizes = [s.sample_size for s in samples]
        boundary = sum(sizes) * 4
        master = packed[:boundary].view(torch.float32)
        served = packed[boundary:].view(torch.bfloat16)
        finite = bool(torch.isfinite(master).all() & torch.isfinite(served).all())
        if finite and not self._collect_metrics:
            return
        for sample, m, s in zip(samples, master.split(sizes), served.split(sizes), strict=True):
            if not finite:
                for label, values in (("master", m), ("served", s)):
                    if not torch.isfinite(values).all():
                        raise ValueError(
                            f"ULP monitor: sampled non-finite value in {sample.key!r} "
                            f"{label}; aborting the publish pass"
                        )
            sample.master, sample.served = m, s

    def finish_pass(self) -> dict[str, Any] | None:
        if self._current is None:
            raise RuntimeError("finish_pass() outside a pass; call begin_pass() first")
        if not self._collect_metrics:
            self._current = None
            return None
        self._pass_version += 1
        version = self._pass_version
        current = self._current
        self._current = None
        prev = self._prev

        logger.info(
            "ULP monitor: validated %d samples in %.3fs",
            self._validated_samples,
            self._validated_seconds,
        )
        self._validated_seconds = 0.0
        self._validated_samples = 0
        records: list[dict[str, Any]] = []
        totals = _Aggregate()
        for key in current:
            sample = current[key]
            record = _record_shell(sample)
            if sample.sampled:
                totals.sampled_tensors += 1
            else:
                totals.full_coverage_tensors += 1
            if sample.reason is not None:
                _set_reason(record, sample.reason)
                records.append(record)
                continue
            assert sample.master is not None and sample.served is not None
            totals.sampled_elements += sample.sample_size
            lag = compute_current_lag_ulp(sample.master, sample.served)
            if lag["reason"] is not None or lag["ulp_mean"] is None:
                record["lag"] = {**lag, "reason": lag["reason"]}
                records.append(record)
                continue
            record["lag"] = {**lag, "reason": None}
            totals.lag_sum += lag["ulp_mean"] * sample.sample_size
            totals.lag_count += sample.sample_size
            totals.lag_max = (
                lag["ulp_max"] if totals.lag_max is None else max(totals.lag_max, lag["ulp_max"])
            )
            totals.lag_tensors += 1

            previous = prev.get(key) if prev is not None else None
            if previous is None or previous.master is None:
                record["delta"]["reason"] = (
                    "first_publish_baseline" if prev is None else "no_previous_sample"
                )
            elif previous.numel != sample.numel:
                record["delta"]["reason"] = "numel_changed"
            else:
                # observe() already guaranteed finite, same-shaped, correctly
                # typed samples, so this cannot fail; it stays un-caught so a
                # violation of that invariant is loud, not reason-swallowed.
                computed = compute_ulp_metrics(
                    previous.master, sample.master, previous.served, sample.served
                )
                record["delta"] = _split_delta(computed)
                ratios = _master_delta_ulp_ratios(previous.master, sample.master)
                totals.accumulate(computed, ratios)
            records.append(record)

        metrics = {
            "version": version,
            "sample_size": self.sample_size,
            "num_tensors": len(current),
            "total_sampled_elements": totals.sampled_elements,
            "sampled_tensors": totals.sampled_tensors,
            "full_coverage_tensors": totals.full_coverage_tensors,
            "delta": totals.delta_dict(prev is None),
            "lag": totals.lag_dict(),
            "tensors": records,
        }
        self._prev = current
        if self._last_metrics is None:
            # Multi-replica publishes replay an unchanged source. Preserve the
            # first pass until consume so replay #2 cannot erase the real delta.
            self._last_metrics = metrics
        return metrics

    def consume(self) -> dict[str, Any] | None:
        """Return the first unconsumed pass and clear its pending receipt."""
        metrics, self._last_metrics = self._last_metrics, None
        return metrics

    # -- internals ----------------------------------------------------------

    def _indices_for(
        self, key: str, shape: tuple[int, ...], numel: int, device: torch.device
    ) -> torch.Tensor:
        cache_key = (key, tuple(shape), numel, device)
        indices = self._index_cache.get(cache_key)
        if indices is None:
            indices = sample_weight_indices(key, tuple(shape), numel, self.sample_size).to(
                device, non_blocking=True
            )
            self._index_cache[cache_key] = indices
        return indices


def _record_shell(sample: _TensorSample) -> dict[str, Any]:
    return {
        "key": sample.key,
        "shape": list(sample.shape),
        "numel": sample.numel,
        "sample_size": sample.sample_size,
        "sampled": sample.sampled,
        "reason": None,
        "delta": _empty_delta(),
        "lag": {"ulp_mean": None, "ulp_max": None, "reason": None},
    }


def _empty_delta() -> dict[str, Any]:
    return {
        "counts": {
            "master_changed": None,
            "served_changed": None,
            "stuck": None,
            "sub_half_ulp": None,
        },
        "fractions": {
            "master_changed_fraction": None,
            "served_changed_fraction": None,
            "stuck_fraction": None,
            "sub_half_ulp_fraction": None,
        },
        "master_delta_over_ulp": {"mean": None, "p50": None, "p90": None, "max": None},
        "sums": {"abs_master_delta": None, "abs_served_delta": None},
        "capture_ratio": None,
        "reason": None,
    }


def _split_delta(computed: dict[str, Any]) -> dict[str, Any]:
    return {
        "counts": computed["counts"],
        "fractions": computed["fractions"],
        "master_delta_over_ulp": computed["master_delta_over_ulp"],
        "sums": computed["sums"],
        "capture_ratio": computed["capture_ratio"],
        "reason": computed["reason"],
    }


def _set_reason(record: dict[str, Any], reason: str) -> None:
    record["reason"] = reason
    record["delta"]["reason"] = reason
    record["lag"]["reason"] = reason


class _Aggregate:
    """Cross-tensor accumulation; fractions are exact over the union of
    retained samples, not population-wide measurements."""

    def __init__(self) -> None:
        self.sampled_elements = 0
        self.sampled_tensors = 0
        self.full_coverage_tensors = 0
        self.master_changed = 0
        self.served_changed = 0
        self.stuck = 0
        self.sub_half_ulp = 0
        self.sum_master = 0.0
        self.sum_served = 0.0
        self.ratio_chunks: list[torch.Tensor] = []
        self.changed_total = 0
        self.lag_sum = 0.0
        self.lag_count = 0
        self.lag_max: float | None = None
        self.lag_tensors = 0

    def accumulate(self, computed: dict[str, Any], ratios: torch.Tensor | None) -> None:
        counts = computed["counts"]
        self.master_changed += counts["master_changed"]
        self.served_changed += counts["served_changed"]
        self.stuck += counts["stuck"]
        self.sum_master += computed["sums"]["abs_master_delta"]
        self.sum_served += computed["sums"]["abs_served_delta"]
        if counts["sub_half_ulp"] is not None:
            self.sub_half_ulp += counts["sub_half_ulp"]
        if ratios is not None:
            self.ratio_chunks.append(ratios)
            self.changed_total += ratios.numel()

    def delta_dict(self, first_publish: bool) -> dict[str, Any]:
        if self.sampled_elements == 0:
            result = _empty_delta()
            result["reason"] = "no_sampled_tensors"
            return result
        if first_publish:
            result = _empty_delta()
            result["reason"] = "first_publish_baseline"
            return result
        changed = self.changed_total
        if changed:
            ratios = torch.cat(self.ratio_chunks)
            sorted_ratios, _ = torch.sort(ratios)
            delta_over_ulp = {
                "mean": float(ratios.mean()),
                "p50": _quantile(sorted_ratios, 0.5),
                "p90": _quantile(sorted_ratios, 0.9),
                "max": float(ratios.max()),
            }
            sub_half = self.sub_half_ulp / changed
            reason = None
        else:
            delta_over_ulp = {"mean": None, "p50": None, "p90": None, "max": None}
            sub_half = None
            reason = "no_master_change"
        return {
            "counts": {
                "master_changed": self.master_changed,
                "served_changed": self.served_changed,
                "stuck": self.stuck,
                "sub_half_ulp": self.sub_half_ulp if changed else None,
            },
            "fractions": {
                "master_changed_fraction": self.master_changed / self.sampled_elements,
                "served_changed_fraction": self.served_changed / self.sampled_elements,
                "stuck_fraction": self.stuck / self.sampled_elements,
                "sub_half_ulp_fraction": sub_half,
            },
            "master_delta_over_ulp": delta_over_ulp,
            "sums": {"abs_master_delta": self.sum_master, "abs_served_delta": self.sum_served},
            "capture_ratio": (self.sum_served / self.sum_master) if self.sum_master > 0.0 else None,
            "reason": reason,
        }

    def lag_dict(self) -> dict[str, Any]:
        if self.lag_count == 0:
            return {"ulp_mean": None, "ulp_max": None, "reason": "no_sampled_tensors"}
        return {
            "ulp_mean": self.lag_sum / self.lag_count,
            "ulp_max": self.lag_max,
            "reason": None,
        }
