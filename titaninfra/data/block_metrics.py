"""Grain materialization sidecar and detached device-local CE counters."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

_segments = ContextVar("grain_segments", default=None)
_window = ContextVar("grain_window", default=None)
NAMES = ("text", "thinking", "tool_use", "stop")
_SHAPE = (3, len(NAMES) + 1)


@contextmanager
def capture_segments():
    ids = bytearray()
    token = _segments.set(ids)
    try:
        yield ids
    finally:
        _segments.reset(token)


def append_segment(kind, length, scale):
    ids = _segments.get()
    if ids is not None:
        from titaninfra.data.sft.segment import SegKind

        # Action payloads are text; keep the existing packed metric IDs stable.
        mapping = {
            SegKind.CONTENT: 1, SegKind.ACTION: 1, SegKind.THINKING: 2, SegKind.TOOL_CALL: 3, SegKind.STOP_MARKER: 4,
        }
        code = mapping[kind] if scale else 0
        ids.extend(bytes([code]) * length)


def _scatter_block_sums(sums, ids, ce, weighted, labels, weights):
    if ids is None or ids.shape != labels.shape:
        raise ValueError("missing or misaligned block_type_ids")
    index = torch.where((labels != -100) & (weights > 0), ids, 0).long().flatten()
    values = torch.stack((torch.ones_like(ce), ce.detach(), weighted.detach())).reshape(3, -1).double()
    if sums is None:
        sums = values.new_zeros(_SHAPE)
    return sums.scatter_add_(1, index.expand_as(values), values)


def block_sums(ids, ce, weighted, labels, weights) -> torch.Tensor:
    """Return detached counts, CE and weighted CE. Column zero holds excluded tokens."""
    return _scatter_block_sums(None, ids, ce, weighted, labels, weights)


def observe(ids, ce, weighted, labels, weights):
    window = _window.get()
    if window is not None:
        window.sums = _scatter_block_sums(window.sums, ids, ce, weighted, labels, weights)


class BlockWindow:
    def __init__(self, options):
        self.options = options
        self.sums = None

    @contextmanager
    def capture(self):
        # Do not let an aborted forward contaminate earlier successful steps.
        previous = self.sums
        self.sums = None
        token = _window.set(self)
        try:
            yield
            if previous is None:
                previous = self.sums
            elif self.sums is not None:
                previous.add_(self.sums)
        finally:
            _window.reset(token)
            self.sums = previous

    def add_sums(self, sums: torch.Tensor) -> None:
        """Consume a real result outside replay without retaining its reusable storage."""
        if sums.shape != _SHAPE or sums.dtype != torch.float64:
            raise ValueError("block sums must match the bound block types and float64 counters")
        if self.sums is None:
            self.sums = sums.detach().clone()
        else:
            self.sums.add_(sums.detach())

    def flush(self, prefix="", *, group=None):
        """Pool distinct label shards only. A local loss mesh needs no collective."""
        if self.sums is None:
            raise RuntimeError("block metrics require WeightedCELoss")
        sums = self.sums
        self.sums = None
        if group is not None:
            torch.distributed.all_reduce(sums, group=group)
        rows = sums[:, 1:].T.tolist()
        total = sum(n for n, _, _ in rows)
        metrics = {}
        for name, (n, ce, weighted) in zip(NAMES, rows, strict=True):
            if self.options.token_counts:
                metrics[f"{prefix}tokens_block/{name}"] = int(n)
                if total:
                    metrics[f"{prefix}token_ratio/{name}"] = n / total
            if self.options.loss and n:
                metrics[f"{prefix}loss_block/{name}"] = ce / n
                metrics[f"{prefix}loss_contribution/{name}"] = weighted / total
        return metrics
