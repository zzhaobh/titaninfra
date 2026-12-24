"""Bucket-local momentum for the private Mini DistMuon scheduling experiment.

The pinned FlexShard runtime calls prepare in redistribution order on the
transfer stream. It packs the result immediately and reuses the output slot.
Only the persistent momentum can be updated ahead of the individual callbacks.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch
from torch import Tensor
from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import _BucketPlan, _RedistributionBucketPlan
from torchtitan.distributed.flex_shard.dist_muon import DistMuon, _ParameterComputeLayout

_Row = tuple[Tensor, Tensor, Tensor, dict[str, Any]]


def _compatible(rows: list[_Row]) -> bool:
    first, _, _, group = rows[0]
    if first.dtype not in (torch.float32, torch.bfloat16) or first.device.type not in ("cpu", "cuda"):
        return False
    # Compare byte ranges, not storage identities. FSDP may pack disjoint views
    # into one allocation. Aliasing a gradient with a later write changes lerp.
    spans = []
    for grad, momentum, _, current in rows:
        if current is not group or grad.shape != momentum.shape:
            return False
        for tensor in (grad, momentum):
            if (
                type(tensor) is not Tensor
                or tensor.layout != torch.strided
                or tensor.ndim != 2
                or not tensor.numel()
                or tensor.device != first.device
                or tensor.dtype != first.dtype
                or not tensor.is_contiguous()
                or tensor.is_neg()
                or tensor.is_conj()
            ):
                return False
            start = tensor.data_ptr()
            spans.append((start, start + tensor.numel() * tensor.element_size()))
    spans.sort()
    return all(left[1] <= right[0] for left, right in zip(spans, spans[1:], strict=False))


class DenseBucketLerp:
    """One instance per audited optimizer plan, rebuilt after state restore."""

    def __init__(self, plans: Sequence[_BucketPlan[_ParameterComputeLayout]]):
        self._order = []
        seen = set()
        for plan in plans:
            if not isinstance(plan, _RedistributionBucketPlan):
                continue
            items = plan.redistributed_items
            for index, item in enumerate(items):
                if item.fqn in seen or item.storage_is_compute_ready or item.param.ndim != 2:
                    raise ValueError(f"invalid Mini dense redistribution item {item.fqn!r}")
                seen.add(item.fqn)
                self._order.append((item, items if index == 0 else ()))
        self._pending: list[_Row] = []
        self._index: int | None = None
        self._failed = False
        self.foreach_calls = self.foreach_tensors = self.scalar_tensors = 0

    @contextmanager
    def step(self) -> Iterator[None]:
        """Wrap the upstream step, including preflight and buffer release."""
        if self._index is not None:
            raise RuntimeError("nested Mini momentum step")
        if self._failed:
            raise RuntimeError("interrupted Mini momentum update, restore the optimizer before retrying")
        self._index = 0
        self.foreach_calls = self.foreach_tensors = self.scalar_tensors = 0
        try:
            yield
            if self._index != len(self._order) or self._pending:
                raise RuntimeError("incomplete Mini dense bucket traversal")
            self._failed = False
        finally:
            self._pending.clear()
            self._index = None

    def _begin(self, optimizer: DistMuon, items: tuple[_ParameterComputeLayout, ...]) -> None:
        if any(item.param.grad is None for item in items):
            raise RuntimeError("missing Mini dense gradient after preflight")
        lerp = getattr(torch, "_foreach_lerp_", None)
        if len(items) < 2 or lerp is None:
            return
        rows = [optimizer._local_gradient_and_momentum(item) for item in items]
        if not _compatible(rows):
            return

        # Never fall back after this call starts, even on a synchronous error.
        lerp([row[1] for row in rows], [row[0] for row in rows], 1 - rows[0][3]["momentum"])
        self.foreach_calls += 1
        self.foreach_tensors += len(rows)
        rows.reverse()
        self._pending = rows

    def prepare(self, optimizer: DistMuon, item: _ParameterComputeLayout, out: Tensor) -> bool:
        """Return False only when upstream scalar preparation still owns this item."""
        if self._index is None:
            raise RuntimeError("Mini momentum prepare outside step")
        # Only a successful step can clear this latch. Missing gradients
        # rejected by upstream preflight never reach the first prepare.
        self._failed = True
        if item.storage_is_compute_ready:
            return False
        if self._index >= len(self._order) or self._order[self._index][0] is not item:
            raise RuntimeError(f"unexpected Mini dense bucket order at {item.fqn!r}")
        _, bucket = self._order[self._index]
        self._index += 1
        if bucket:
            self._begin(optimizer, bucket)
        if not self._pending:
            self.scalar_tensors += 1
            return False

        grad, momentum, state, group = self._pending.pop()
        if group["nesterov"]:
            torch.lerp(grad, momentum, group["momentum"], out=out)
        else:
            out.copy_(momentum)
        torch.autograd.graph.increment_version(state)
        return True
