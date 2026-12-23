"""Capture the raw target features expected by the independent Mini DSpark draft."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

import spmd_types as spmd
import torch
from torch.distributed.tensor import DTensor

if TYPE_CHECKING:
    from .model import Inkling2Mini


TARGET_LAYER_IDS = (5, 23, 41, 48)
_HIDDEN_SIZE = 2304


@dataclass(frozen=True, slots=True)
class DraftTaps:
    """One local microbatch in original packed token order.

    Features are detached BF16 [T, 4, 2304], in TARGET_LAYER_IDS order.
    Padding features are zero. Consumers must still exclude every padding
    row and respect document boundaries in positions.
    """

    features: torch.Tensor
    positions: torch.Tensor
    padding_mask: torch.Tensor


_ACTIVE: ContextVar[tuple[object, list[DraftTaps]] | None] = ContextVar("inkling2_draft_taps", default=None)


@contextmanager
def capture_draft_taps(model: "Inkling2Mini") -> Iterator[list[DraftTaps]]:
    """Collect framework forwards in order, for one model on the calling rank.

    Scope this around one forward/backward operation. The backbone writes the
    features outside checkpointed decoder blocks, so block recomputations in
    backward do not append microbatches. No parameters or model hooks are added.
    """
    from .model import Inkling2Mini

    if not isinstance(model, Inkling2Mini):
        raise ValueError("DSpark taps require one native Inkling2Mini backbone")
    if (
        model.config.dim != _HIDDEN_SIZE
        or len(model.layers) != 24
        or (model.loop.start, model.loop.end, model.loop.passes) != (6, 18, 3)
        or any(layer.block_size != 6 for layer in model.config.layers)
        or model.norm is None
    ):
        raise ValueError("DSpark taps require the published Mini loop layout and final norm")
    if _ACTIVE.get() is not None:
        raise RuntimeError("nested Inkling2 draft tap capture is unsupported")
    batches: list[DraftTaps] = []
    token = _ACTIVE.set((model, batches))
    try:
        yield batches
    except BaseException:
        batches.clear()
        raise
    finally:
        _ACTIVE.reset(token)


class DraftTapFrame:
    """A transient feature buffer owned by a single outer forward."""

    def __init__(self, hidden, positions, padding_mask, batches):
        if (
            hidden.ndim != 2
            or hidden.shape[1] != _HIDDEN_SIZE
            or hidden.dtype != torch.bfloat16
            or isinstance(hidden, DTensor)
        ):
            raise ValueError("DSpark taps require local BF16 [T, 2304] decoder states")
        if (
            padding_mask is None
            or positions.shape != hidden.shape[:1]
            or padding_mask.shape != positions.shape
            or positions.dtype != torch.int64
            or padding_mask.dtype != torch.bool
            or positions.device != hidden.device
            or padding_mask.device != hidden.device
            or isinstance(positions, DTensor)
            or isinstance(padding_mask, DTensor)
        ):
            raise ValueError("DSpark taps require local int64 positions and a bool padding mask for every row")
        with torch.no_grad(), spmd.no_typecheck():
            self._features = hidden.new_empty((hidden.shape[0], len(TARGET_LAYER_IDS), _HIDDEN_SIZE))
            self._positions = positions.detach().clone()
            self._padding_mask = padding_mask.detach().clone()
        self._batches = batches
        self._next = 0

    def record(self, visit: int, hidden: torch.Tensor) -> None:
        if self._next >= len(TARGET_LAYER_IDS) or visit > TARGET_LAYER_IDS[self._next]:
            raise RuntimeError("missing or out-of-order Inkling2 draft tap")
        if visit != TARGET_LAYER_IDS[self._next]:
            return
        if (
            hidden.shape != (self._features.shape[0], _HIDDEN_SIZE)
            or hidden.dtype != self._features.dtype
            or hidden.device != self._features.device
        ):
            raise ValueError(f"Inkling2 draft tap {visit} has a different shape, dtype or device")
        with torch.no_grad(), spmd.no_typecheck():
            self._features[:, self._next].copy_(hidden.detach())
        self._next += 1

    def finish(self, hidden: torch.Tensor) -> None:
        self.record(TARGET_LAYER_IDS[-1], hidden)
        with torch.no_grad(), spmd.no_typecheck():
            self._features.masked_fill_(self._padding_mask[:, None, None], 0)
        self._batches.append(DraftTaps(self._features, self._positions, self._padding_mask))


def begin_draft_tap_frame(model, hidden, positions, padding_mask) -> DraftTapFrame | None:
    active = _ACTIVE.get()
    if active is None or active[0] is not model:
        return None
    if torch.compiler.is_compiling():
        raise RuntimeError("Inkling2 draft taps require an eager outer backbone forward")
    return DraftTapFrame(hidden, positions, padding_mask, active[1])
