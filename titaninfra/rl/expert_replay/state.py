# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Replay activation state and context for R3 router substitution.

``ReplayState`` carries the packed recorded routes of ONE microbatch together
with the route-column slot indices expected to consume them. ``routes`` has
shape ``(tokens, route_layers, top_k)``: for non-loop models ``route_layers``
equals the model's hidden layer count, and for looped models it equals the
number of layer visits (``num_layer_visits``), where each loop stage of a
repeated physical layer owns a distinct slot column. A ``contextvars.ContextVar``
holds at most one active state per context, set by ``activate_replay`` around
the trainer forward/loss/backward. Transformed routers resolve their current
visit slot through ``peek_visit_slot`` and mark it through
``mark_visit_consumed``; the engine checks closure through the read-only
consumption interface. This module imports torch only, so it loads on a
CPU-only host.
"""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Iterator
from dataclasses import dataclass, field

import torch

__all__ = [
    "ReplayState",
    "activate_replay",
    "current_replay_state",
]


@dataclass
class _NativeRouteStats:
    """Mutable per-microbatch counters for the native-vs-replay comparison.

    Holder pattern: ``ReplayState`` is frozen, so its counters live behind one
    mutable field (same idea as ``_consumed``). Only bounded counts are kept
    here — the raw ID rows are compared and discarded inside
    ``ReplayState.note_native_route_rows``.
    """

    rows: int = 0
    mismatches: int = 0
    noted_layers: set[int] = field(default_factory=set)
    pending: torch.Tensor | None = None
    padding_only: bool = False

    def counts(self) -> tuple[int, int]:
        """Read both counters together, only after another visit was noted."""
        if self.pending is not None:
            rows, mismatches = self.pending.cpu().tolist()
            self.rows += rows
            self.mismatches += mismatches
            self.pending = None
        return self.rows, self.mismatches


@dataclass(frozen=True, slots=True)
class ReplayState:
    """Recorded routed-expert IDs for one microbatch.

    ``routes`` is ``(num_microbatch_tokens, num_route_columns, top_k)`` with
    ``-1`` on every padding row, so the signed dtype is part of the contract
    (never uint or float). ``expected_layer_indices`` are the route-column slot
    indices that must each consume their routes column exactly once while the
    state is active (global layer indices for non-loop models; per-visit slot
    indices for looped models). The state also carries the bounded
    native-vs-replay route counters (counts only, exposed read-only through
    ``native_route_rows`` / ``native_mismatch_rows`` /
    ``native_mismatch_rate``) that transformed routers note per consumed slot.
    """

    routes: torch.Tensor
    expected_layer_indices: tuple[int, ...]
    _consumed: set[int] = field(default_factory=set, repr=False, compare=False)
    compare_native_routes: bool = field(default=True, kw_only=True, repr=False, compare=False)
    _native_route_stats: _NativeRouteStats | None = field(default=None, init=False, repr=False, compare=False)
    _occurrence_by_layer: dict[int, int] = field(
        default_factory=dict, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.routes.ndim != 3:
            raise ValueError(f"routes must be a rank-3 (tokens, layers, top_k) tensor, got rank {self.routes.ndim}.")
        if self.routes.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise ValueError(
                f"routes must use a signed integer dtype so -1 padding is representable, got {self.routes.dtype}."
            )
        if (
            not self.expected_layer_indices
            or any(not isinstance(index, int) or index < 0 for index in self.expected_layer_indices)
            or len(set(self.expected_layer_indices)) != len(self.expected_layer_indices)
        ):
            raise ValueError(
                "expected_layer_indices must be a non-empty tuple of unique "
                f"non-negative layer indices, got {self.expected_layer_indices!r}."
            )
        if max(self.expected_layer_indices) >= self.routes.shape[1]:
            raise ValueError(
                f"expected layer indices {self.expected_layer_indices} exceed "
                f"the routes layer dimension {self.routes.shape[1]}."
            )

        if self.compare_native_routes:
            object.__setattr__(self, "_native_route_stats", _NativeRouteStats())

    def _native_stats(self) -> _NativeRouteStats:
        if self._native_route_stats is None:
            raise RuntimeError("native route comparison was not requested for this microbatch")
        return self._native_route_stats

    def peek_visit_slot(self, layer_index: int, visit_slots: tuple[int, ...]) -> int:
        """Return the slot for this physical layer's next loop pass without mutating.

        ``visit_slots`` lists the route columns of one physical layer in
        execution order (loop pass 0, loop pass 1, ...). Non-loop layers pass a
        single-element tuple. Resolving by the per-layer visit ordinal keeps
        each loop stage's recorded experts distinct; any unexpected extra
        invocation (e.g. a replay during backward recompute) fails loudly.
        """
        if isinstance(layer_index, bool) or not isinstance(layer_index, int) or layer_index < 0:
            raise ValueError(f"layer_index must be a non-negative int, got {layer_index!r}.")
        if (
            not visit_slots
            or len(set(visit_slots)) != len(visit_slots)
            or any(isinstance(slot, bool) or not isinstance(slot, int) or slot < 0 for slot in visit_slots)
        ):
            raise ValueError(
                f"visit_slots must be non-empty unique non-negative ints, got {visit_slots!r}."
            )
        occurrence = self._occurrence_by_layer.get(layer_index, 0)
        if occurrence >= len(visit_slots):
            raise RuntimeError(
                f"layer {layer_index} requested visit {occurrence} beyond its recorded "
                f"visit slots {visit_slots}; each MoE layer and loop stage must consume "
                f"its route column exactly once per forward (check loop_passes and recompute)."
            )
        slot = visit_slots[occurrence]
        if slot not in self.expected_layer_indices:
            raise ValueError(
                f"layer {slot} is not in this replay state's expected MoE layers {self.expected_layer_indices}."
            )
        return slot

    def mark_visit_consumed(self, layer_index: int, slot: int) -> None:
        """Mark one resolved ``(physical layer, slot)`` visit consumed atomically."""
        self.mark_consumed(slot)
        self._occurrence_by_layer[layer_index] = self._occurrence_by_layer.get(layer_index, 0) + 1

    @property
    def consumed_layer_indices(self) -> tuple[int, ...]:
        """Route slots that already consumed their recorded column, sorted."""
        return tuple(sorted(self._consumed))

    @property
    def unconsumed_layer_indices(self) -> tuple[int, ...]:
        """Expected route slots not yet consumed, sorted."""
        return tuple(sorted(set(self.expected_layer_indices) - self._consumed))

    def all_layers_consumed(self) -> bool:
        """Whether every expected route slot consumed its column exactly once."""
        return self._consumed == set(self.expected_layer_indices)

    def mark_consumed(self, layer_index: int) -> None:
        """Record that route slot ``layer_index`` consumed its routes column.

        Raises on a slot the state does not expect (wrong layer/stage, or routes
        shaped for a different model) and on a repeated consumption, so a
        transformed router can never silently skip or double-apply a slot.
        """
        if layer_index not in self.expected_layer_indices:
            raise ValueError(
                f"layer {layer_index} is not in this replay state's expected MoE layers {self.expected_layer_indices}."
            )
        if layer_index in self._consumed:
            raise RuntimeError(
                f"layer {layer_index} already consumed its recorded routes; "
                "each MoE layer must consume its column exactly once per "
                "microbatch."
            )
        self._consumed.add(layer_index)

    @property
    def native_route_rows(self) -> int:
        """Real-token top-k rows compared so far, across all noted slots."""
        return self._native_stats().counts()[0]

    @property
    def native_mismatch_rows(self) -> int:
        """Rows whose sorted expert set differed between native and replay."""
        return self._native_stats().counts()[1]

    @property
    def native_mismatch_rate(self) -> float | None:
        """``native_mismatch_rows / native_route_rows`` for this microbatch.

        ``None`` when no real row was compared (e.g. every noted slot was
        all-padding), so consumers never divide by zero.
        """
        rows, mismatches = self._native_stats().counts()
        if rows == 0:
            return None
        return mismatches / rows

    def note_native_route_rows(
        self,
        layer_index: int,
        native_ids_TK: torch.Tensor,
        replay_ids_TK: torch.Tensor,
    ) -> None:
        """Count this route slot's native-vs-replay top-k rows (bounded observability).

        The counting unit is one REAL token row of this slot's top-k;
        recorded rows whose top-k is all ``-1`` (mechanical padding) never
        count, so padding can never pollute the mismatch rate. Comparison is
        SET semantic per row: both rows are sorted before the elementwise
        compare, so a different top-k ORDER with the same expert set is not a
        mismatch; repeated IDs and all-expert-0 rows are legal data and count
        like any other row. Only counts are retained — the raw ID rows never
        leave this state. Each slot may be noted exactly once per
        microbatch; a wrong slot, a repeated note, or a shape/device
        disagreement fails loudly instead of silently skewing the counters.
        ``layer_index`` is the route-column slot index.
        """
        if layer_index not in self.expected_layer_indices:
            raise ValueError(
                f"layer {layer_index} is not in this replay state's expected MoE layers {self.expected_layer_indices}."
            )
        stats = self._native_stats()
        if layer_index in stats.noted_layers:
            raise RuntimeError(
                f"layer {layer_index} already noted its native route rows; "
                "each MoE layer must be counted exactly once per microbatch."
            )
        for name, ids_TK in (("native_ids_TK", native_ids_TK), ("replay_ids_TK", replay_ids_TK)):
            if not isinstance(ids_TK, torch.Tensor) or ids_TK.ndim != 2:
                shape = tuple(ids_TK.shape) if isinstance(ids_TK, torch.Tensor) else type(ids_TK).__name__
                raise ValueError(f"{name} must be a rank-2 (tokens, top_k) tensor, got shape {shape}.")
        if native_ids_TK.shape != replay_ids_TK.shape:
            raise ValueError(
                "native/replay id shape mismatch: "
                f"{tuple(native_ids_TK.shape)} vs {tuple(replay_ids_TK.shape)}."
            )
        num_tokens, top_k = replay_ids_TK.shape
        if num_tokens != self.routes.shape[0] or top_k != self.routes.shape[2]:
            raise ValueError(
                f"id rows hold (tokens={num_tokens}, top_k={top_k}) but the recorded routes hold "
                f"(tokens={self.routes.shape[0]}, top_k={self.routes.shape[2]})."
            )
        if native_ids_TK.device != replay_ids_TK.device or replay_ids_TK.device != self.routes.device:
            raise ValueError(
                f"native ids live on {native_ids_TK.device} and replay ids on {replay_ids_TK.device}, "
                f"but the recorded routes live on {self.routes.device}; all three must agree."
            )

        if stats.padding_only:
            # The engine already counted every CPU row as padding. Preserve
            # slot validation and duplicate detection without sorting or D2H.
            stats.noted_layers.add(layer_index)
            return
        # Boolean gathers need a data-dependent output size. Compare fixed-size
        # rows and exclude padding in the reduction instead of syncing per visit.
        real_T = ~(replay_ids_TK == -1).all(dim=-1)
        sorted_replay_TK = torch.sort(replay_ids_TK.to(torch.int64), dim=-1).values
        sorted_native_TK = torch.sort(native_ids_TK.to(torch.int64), dim=-1).values
        mismatch_T = (sorted_replay_TK != sorted_native_TK).any(dim=-1)
        counts = torch.stack((real_T, real_T & mismatch_T)).sum(dim=1, dtype=torch.int64)
        stats.pending = counts if stats.pending is None else stats.pending + counts
        stats.noted_layers.add(layer_index)


_replay_state: contextvars.ContextVar[ReplayState | None] = contextvars.ContextVar(
    "titaninfra_rl_expert_replay_state",
    default=None,
)


def current_replay_state() -> ReplayState | None:
    """The replay state active in this context, or ``None`` outside replay."""
    return _replay_state.get()


@contextlib.contextmanager
def activate_replay(state: ReplayState) -> Iterator[ReplayState]:
    """Activate ``state`` for the current microbatch.

    Exactly one state may be active per context: nesting is a programmer
    error and fails loudly. The state is cleared on both normal return and
    exception, so a transformed router can never observe a stale state.
    Whether every expected slot actually consumed its column is checked by
    the engine through ``ReplayState.all_layers_consumed()``, not here, so
    partial forward failures surface with their original exception.
    """
    if not isinstance(state, ReplayState):
        raise TypeError(f"activate_replay expects a ReplayState, got {type(state).__name__}.")
    if _replay_state.get() is not None:
        raise RuntimeError(
            "an expert replay state is already active in this context; replay states must not be nested."
        )
    token = _replay_state.set(state)
    try:
        yield state
    finally:
        _replay_state.reset(token)
