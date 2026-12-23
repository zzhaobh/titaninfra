"""Grain materialization sidecar and detached device-local CE counters."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

_segments = ContextVar("grain_segments", default=None)
_window = ContextVar("grain_window", default=None)
NAMES = ("text", "thinking", "tool_use", "stop")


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


def observe(ids, ce, weighted, labels, weights):
    window = _window.get()
    if window is None:
        return
    if ids is None or ids.shape != labels.shape:
        raise ValueError("missing or misaligned block_type_ids")
    index = torch.where((labels != -100) & (weights > 0), ids, 0).long().flatten()
    values = torch.stack((torch.ones_like(ce), ce.detach(), weighted.detach())).reshape(3, -1).double()
    if window.sums is None:
        window.sums = values.new_zeros(3, 5)
    window.sums.scatter_add_(1, index.expand_as(values), values)


class BlockWindow:
    def __init__(self, options):
        self.options = options
        self.sums = None

    @contextmanager
    def capture(self):
        token = _window.set(self)
        try:
            yield
        finally:
            _window.reset(token)

    def flush(self, prefix=""):
        if self.sums is None:
            raise RuntimeError("block metrics require WeightedCELoss")
        sums = self.sums
        self.sums = None
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(sums)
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
