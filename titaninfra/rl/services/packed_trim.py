"""Execute a shared, validated FlexAttention width on an already packed DP grid."""

from dataclasses import replace

import torch

from titaninfra.rl.diagnostics.packed_extent import PackedExtentPlan
from titaninfra.rl.diagnostics.packed_extent_adapter import plan_grid_row
from titaninfra.rl.expert_replay.container import RoutedExpertsReplayInput

# TorchTitan stores a flat decoder sequence. Top-k logprobs have a compact
# loss-token axis, while image patches and grids have independent image axes.
_TOKEN_FIELDS = (
    "input",
    "labels",
    "positions",
    "padding_mask",
    "loss_mask",
    "generator_logprobs",
    "temperature",
    "advantages",
    "loss_weight",
    "block_ids",
)


def _prefix(leaf, width):
    """Keep views of the original host storage until the training call returns."""
    if leaf.input.ndim != 1:
        raise ValueError("packed trim requires a flat decoder sequence")
    if width == leaf.input.numel():
        return leaf
    fields = {name: value[:width] for name in _TOKEN_FIELDS if (value := getattr(leaf, name, None)) is not None}
    kwargs = dict(leaf.model_kwargs)
    for name in ("image_vision_bank_indices_T", "mrope_positions"):
        if name in kwargs:
            kwargs[name] = kwargs[name][:width]
    if (routes := kwargs.get("routed_experts")) is not None:
        if not isinstance(routes, RoutedExpertsReplayInput):
            raise ValueError("packed trim requires the native R3 container")
        kwargs["routed_experts"] = replace(routes, tensor=routes.tensor[:width])
    return replace(leaf, model_kwargs=kwargs, **fields)


def _denominator(value, expected, name):
    if (
        type(value) is not torch.Tensor
        or value.device.type != "cpu"
        or value.dtype != torch.int64
        or value.layout != torch.strided
        or value.shape not in ((), (1,))
        or value.item() != expected
    ):
        raise ValueError(f"packed trim disagrees with the global {name} token count")


def trim_rank_column(
    grid,
    *,
    dp_rank,
    dp_degree,
    alignment,
    width,
    expect_r3,
    model_family,
    global_loss_token_counts,
    global_routing_token_counts,
    shadow_plans: list[PackedExtentPlan] | None = None,
):
    """Choose each microbatch width from all ranks, then slice only this rank.

    The replicated grid supplies the same decision on every rank, even for an
    empty local leaf. Original batch statistics and both reduction denominators
    remain untouched. Unknown field layouts fail before any training forward.
    When requested, publish tensor-free plans only after validating both
    denominators so the shadow can report without inspecting the grid again.
    """
    if not grid or not 0 <= dp_rank < dp_degree:
        raise ValueError("packed trim requires an existing DP column")
    original = executed = routing = loss = local_real = 0
    column = []
    plans = []
    for group in grid:
        if len(group) != 1:
            raise ValueError("packed trim requires one microbatch per pipeline group")
        (row,) = group
        plan = plan_grid_row(
            row, dp_degree=dp_degree, alignment=alignment, expect_r3=expect_r3, model_family=model_family
        )
        if plan.original_width != width or any(leaf.input.ndim != 1 for leaf in row):
            raise ValueError("packed trim requires flat leaves matching the configured sequence width")
        original += width
        executed += plan.proposed_width
        routing += plan.routing_tokens
        loss += plan.effective_loss_tokens
        local_real += plan.ranks[dp_rank].routing_tokens
        column.append([_prefix(row[dp_rank], plan.proposed_width)])
        if shadow_plans is not None:
            plans.append(plan)
    _denominator(global_loss_token_counts, loss, "loss")
    _denominator(global_routing_token_counts, routing, "routing")
    if shadow_plans is not None:
        shadow_plans.extend(plans)
    return column, {
        "packing/original_slots_per_rank": original,
        "packing/executed_slots_per_rank": executed,
        "packing/non_padding_per_rank": local_real,
        "packing/executed_padding_fraction": 1 - routing / (dp_degree * executed),
    }
