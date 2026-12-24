"""Loop-stage visit schedule for MoE routing capture and replay.

Pure Python (no torch import). One `LayerVisit` describes one execution of a
physical decoder layer during a single microbatch forward pass:

- ``layer_index`` is the physical layer index (``0 <= layer_index < num_layers``).
- ``loop_pass`` is the 0-based pass index for recurrent-core layers and ``0`` for
  prelude/coda (non-core) layers.
- ``is_core`` distinguishes a core layer's pass 0 from a non-core layer's pass 0.
- ``slot`` is the column index in the ``(tokens, route_layers, top_k)`` route
  tensor. Slots are assigned in execution order (prelude, then each loop pass's
  core, then coda) and equal vLLM's per-visit capture row (`layer_visit_ids` and
  `num_layer_visits` in `vllm/models/inkling2/configs.py`).
"""

from __future__ import annotations

from dataclasses import dataclass

from titaninfra.config.expert_replay import _validate_loop_bounds, num_layer_visits

__all__ = [
    "LayerVisit",
    "layer_visit_schedule",
    "layer_visit_slots_by_layer",
    "num_layer_visits",
]


@dataclass(frozen=True, slots=True)
class LayerVisit:
    """One execution of a physical decoder layer in forward order."""

    slot: int
    layer_index: int
    loop_pass: int
    is_core: bool


def layer_visit_schedule(
    num_layers: int,
    *,
    loop_start: int | None = None,
    loop_end: int | None = None,
    loop_passes: int | None = None,
) -> tuple[LayerVisit, ...]:
    """Build the ordered visit schedule matching model and vLLM execution order.

    Execution order: prelude ``[0, loop_start)``, then for each ``p`` in
    ``range(loop_passes)`` core ``[loop_start, loop_end)``, then coda
    ``[loop_end, num_layers)``. The resulting ``slot`` values equal the per-layer
    visit IDs of vLLM's `Inkling2ModelConfig.layer_visit_ids`:
    ``i`` for prelude, ``i + p * core_len`` for core pass ``p``, and
    ``i + (passes - 1) * core_len`` for coda.
    """
    _validate_loop_bounds(num_layers, loop_start, loop_end, loop_passes)
    if loop_start is None:
        return tuple(
            LayerVisit(slot=i, layer_index=i, loop_pass=0, is_core=False)
            for i in range(num_layers)
        )
    assert loop_end is not None and loop_passes is not None
    raw: list[tuple[int, int, bool]] = []
    raw.extend((i, 0, False) for i in range(loop_start))
    for p in range(loop_passes):
        raw.extend((i, p, True) for i in range(loop_start, loop_end))
    raw.extend((i, 0, False) for i in range(loop_end, num_layers))
    visits = tuple(
        LayerVisit(slot=slot, layer_index=layer_index, loop_pass=pass_index, is_core=is_core)
        for slot, (layer_index, pass_index, is_core) in enumerate(raw)
    )
    core_len = loop_end - loop_start
    for visit in visits:
        if visit.layer_index < loop_start:
            expected = visit.layer_index
        elif visit.layer_index >= loop_end:
            expected = visit.layer_index + (loop_passes - 1) * core_len
        else:
            expected = visit.layer_index + visit.loop_pass * core_len
        if visit.slot != expected:
            raise AssertionError(
                f"visit slot invariant broken at {visit}: expected vLLM slot {expected}."
            )
    return visits


def layer_visit_slots_by_layer(
    schedule: tuple[LayerVisit, ...],
) -> dict[int, tuple[int, ...]]:
    """Map each physical layer index to its ordered visit slots (by loop pass)."""
    grouped: dict[int, list[int]] = {}
    for visit in schedule:
        grouped.setdefault(visit.layer_index, []).append(visit.slot)
    return {layer: tuple(slots) for layer, slots in grouped.items()}
