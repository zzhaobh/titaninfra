"""Read-only host shadow over the trainer's already complete DP pack grid."""

from collections.abc import Sequence
from dataclasses import fields, is_dataclass, replace

import torch

from titaninfra.rl.diagnostics.packed_extent import PackedExtentInput, PackedExtentPlan, plan_packed_extent
from titaninfra.rl.token_counts import single_objective_count
from titaninfra.rl.vision import SPECS

_REQUIRED_FIELDS = (
    "input",
    "labels",
    "positions",
    "padding_mask",
    "loss_mask",
    "generator_logprobs",
    "temperature",
    "advantages",
    "loss_token_counts",
    "routing_token_counts",
    "model_kwargs",
)
_OPTIONAL_FIELDS = (
    "generator_topk_token_ids",
    "generator_topk_logprobs",
    "replays_kept_sets",
    "vision_processor",
    "loss_weight",
    "block_ids",
    "response_spans",  # Host diagnostics carried unchanged through a pad-only trim.
    "lance_spans",  # Shifted document ranges on the same host leaf.
)
_VISION_PAYLOADS = {"image_files", "image_file_sizes", "pixel_values", "grid_thw"}
_MODEL_FIELDS = _VISION_PAYLOADS | {
    "special_tokens",
    "routed_experts",
    "image_vision_bank_indices_T",
    "mrope_positions",
}


def _host(name, value, shape=None):
    # Reject tensor subclasses, including DTensor and FakeTensor, before any
    # tensor operation. Host RDMA descriptors never get materialized here.
    if type(value) is not torch.Tensor or value.device.type != "cpu" or value.layout != torch.strided:
        raise ValueError(f"{name} requires an ordinary dense CPU tensor")
    if shape is not None and value.shape != shape:
        raise ValueError(f"{name} has an unsupported shape")
    return value


def _contiguous_image_mask(leaf, kwargs, family):
    # Only these native scatter paths use the packer's declared placeholder ID.
    spec = SPECS.get(family)
    special = kwargs.get("special_tokens")
    if spec is None or type(special) is not dict or special.get("image_id") != spec.token:
        raise ValueError("vision payload lacks an explicit packed image bank index map or supported scatter metadata")
    if kwargs.keys() & _VISION_PAYLOADS != {"pixel_values", "grid_thw"} or leaf.input.ndim != 1:
        raise ValueError("native vision scatter requires flat tokens, pixels and grid_thw")
    grid = kwargs["grid_thw"]
    if grid.ndim != 2 or grid.shape[1] != 3 or grid.dtype not in (torch.int32, torch.int64):
        raise ValueError("native vision requires integer [images, 3] grid_thw")
    grids = grid.tolist()
    if not grids or any(t != 1 or min(h, w) < 1 or h % spec.merge or w % spec.merge for t, h, w in grids):
        raise ValueError("native image grid is invalid for the family")
    expected = [h * w // spec.merge**2 for _, h, w in grids]
    mask = leaf.input == spec.token
    sentinel = mask.new_zeros(1, dtype=torch.int8)
    edges = torch.diff(mask.char(), prepend=sentinel, append=sentinel)
    starts = (edges == 1).nonzero(as_tuple=True)[0]
    stops = (edges == -1).nonzero(as_tuple=True)[0]
    if (stops - starts).tolist() != expected:
        raise ValueError("native image placeholder runs disagree with grid_thw")
    return mask


def _adapt_leaf(leaf, *, expect_r3, model_family):
    if not is_dataclass(leaf) or isinstance(leaf, type):
        raise ValueError("missing native host microbatch fields (remote or unknown leaf)")
    names = {field.name for field in fields(leaf)}
    for name in _REQUIRED_FIELDS:
        if name not in names:
            raise ValueError(f"missing microbatch field {name}")
    if names.difference(_REQUIRED_FIELDS, _OPTIONAL_FIELDS):
        raise ValueError("unknown microbatch fields (e.g. actor-critic or out-of-tree inputs)")

    positions = _host("positions", leaf.positions)
    shape = positions.shape
    for name in ("input", "labels", "padding_mask", "loss_mask", "generator_logprobs", "temperature", "advantages"):
        _host(name, getattr(leaf, name), shape)
    for name in ("loss_weight", "block_ids"):
        value = getattr(leaf, name, None)
        if value is not None:
            _host(name, value, shape)
    loss_count = single_objective_count(_host("loss_token_counts", leaf.loss_token_counts), "loss_token_counts")
    routing_count = _host("routing_token_counts", leaf.routing_token_counts, (1,))
    if loss_count.dtype != torch.int64 or routing_count.dtype != torch.int64:
        raise ValueError("loss and routing token counts require int64 receipts")

    topk_ids = getattr(leaf, "generator_topk_token_ids", None)
    topk_logprobs = getattr(leaf, "generator_topk_logprobs", None)
    topk_rows = None
    if topk_ids is not None or topk_logprobs is not None or getattr(leaf, "replays_kept_sets", False):
        ids = _host("generator_topk_token_ids", topk_ids)
        _host("generator_topk_logprobs", topk_logprobs, ids.shape)
        if ids.ndim != 2 or not ids.shape[1]:
            raise ValueError("compressed top-k tensors require [loss tokens, k]")
        topk_rows = ids.shape[0]

    kwargs = leaf.model_kwargs
    if type(kwargs) is not dict or kwargs.keys() - _MODEL_FIELDS:
        raise ValueError("unknown model kwargs")
    route = None
    replay = kwargs.get("routed_experts")
    if replay is not None or expect_r3:
        route = _host("R3 routed_experts.tensor", getattr(replay, "tensor", None))

    bank = kwargs.get("image_vision_bank_indices_T")
    for name in sorted(kwargs.keys() & _VISION_PAYLOADS):
        _host(name, kwargs[name])
    image_mask = None
    if bank is not None:
        bank = _host("image_vision_bank_indices_T", bank, shape)
    elif kwargs.keys() & _VISION_PAYLOADS:
        image_mask = _contiguous_image_mask(leaf, kwargs, model_family)
    elif (spec := SPECS.get(model_family)) is not None and (leaf.input == spec.token).any():
        raise ValueError("native image placeholder without vision payload")
    if "mrope_positions" in kwargs:
        _host("mrope_positions", kwargs["mrope_positions"], (*shape, 3))
    return (
        PackedExtentInput(
            positions,
            leaf.padding_mask,
            leaf.loss_mask,
            leaf.generator_logprobs,
            routed_experts=route,
            image_bank_indices=bank,
            image_token_mask=image_mask,
            compact_topk_rows=topk_rows,
        ),
        (loss_count.item(), routing_count.item()),
    )


def plan_grid_row(
    row, *, dp_degree, alignment, expect_r3, model_family, max_context_length=None, max_num_documents=None
):
    """Check fields and packed token counts before either reporting or using a width."""
    sources, counts = {}, []
    if type(dp_degree) is not int or dp_degree < 1 or len(row) != dp_degree:
        raise ValueError("incomplete DP row")
    for dp_rank, leaf in enumerate(row):
        try:
            source, count = _adapt_leaf(leaf, expect_r3=expect_r3, model_family=model_family)
        except ValueError as error:
            raise ValueError(f"DP rank {dp_rank}: {error}") from error
        sources[dp_rank] = source
        counts.append(count)
    plan = plan_packed_extent(
        sources,
        dp_degree=dp_degree,
        alignment=alignment,
        max_context_length=max_context_length,
        max_num_documents=max_num_documents,
    )
    for rank, packed_counts in zip(plan.ranks, counts, strict=True):
        if packed_counts != (rank.effective_loss_tokens, rank.routing_tokens):
            raise ValueError(f"DP rank {rank.rank}: packed loss or routing counts disagree")
    return plan


def summarize_packed_grid(
    grid: Sequence[Sequence[Sequence]],
    *,
    dp_degree: int,
    ep_degree: int,
    alignment: int,
    max_context_length: int | None = None,
    max_num_documents: int | None = None,
    expect_r3: bool = False,
    model_family: str | None = None,
) -> dict:
    """Return JSON-safe candidate widths for `grid[group][microbatch][dp]`.

    Call after the last row/leaf rearrangement and before taking the local
    DP column. EP overlaps that grid and has no distinct packing axis.
    Unsupported rows are excluded from the potential savings totals.
    """

    def checked_rows():
        for group_index, group in enumerate(grid):
            for microbatch_index, row in enumerate(group):
                try:
                    plan = plan_grid_row(
                        row,
                        dp_degree=dp_degree,
                        alignment=alignment,
                        max_context_length=max_context_length,
                        max_num_documents=max_num_documents,
                        expect_r3=expect_r3,
                        model_family=model_family,
                    )
                except ValueError as error:
                    plan = str(error)
                yield group_index, microbatch_index, plan

    return _summarize_rows(checked_rows(), dp_degree=dp_degree, ep_degree=ep_degree, alignment=alignment)


def summarize_validated_trim_plans(
    plans: Sequence[PackedExtentPlan],
    *,
    dp_degree: int,
    ep_degree: int,
    alignment: int,
) -> dict:
    """Report the original Flex shadow candidate without reading the packed tensors."""
    rows = []
    for group_index, plan in enumerate(plans):
        if alignment < 1 or plan.alignment % alignment:
            raise ValueError("shadow alignment must divide the execution alignment")
        # Any right edge at or beyond the last real token retains all real
        # documents and their original offsets. The execution plan already
        # validated their masks, routes and images. Varlen metadata has
        # additional shape constraints and never uses this Flex-only path.
        extent = max(length for rank in plan.ranks for length in rank.real_extents)
        proposed = max(alignment, (extent + alignment - 1) // alignment * alignment)
        rows.append((group_index, 0, replace(plan, alignment=alignment, proposed_width=proposed)))
    return _summarize_rows(rows, dp_degree=dp_degree, ep_degree=ep_degree, alignment=alignment)


def _summarize_rows(plans, *, dp_degree, ep_degree, alignment):
    rows = []
    original_slots = 0
    removed_slots = 0
    unsupported = 0
    for group_index, microbatch_index, plan in plans:
        entry = {"group": group_index, "microbatch": microbatch_index}
        if isinstance(plan, str):
            entry.update(status="unsupported", reason=plan)
            unsupported += 1
        else:
            slots = plan.original_width * plan.rows_per_rank * dp_degree
            original_slots += slots
            removed_slots += plan.removed_padding_slots
            entry.update(
                status="planned",
                original_width=plan.original_width,
                proposed_width=plan.proposed_width,
                rows_per_rank=plan.rows_per_rank,
                removed_padding_slots=plan.removed_padding_slots,
                effective_loss_tokens=plan.effective_loss_tokens,
                routing_tokens=plan.routing_tokens,
                image_tokens=sum(rank.image_tokens for rank in plan.ranks),
                real_extents=[list(rank.real_extents) for rank in plan.ranks],
            )
        rows.append(entry)
    return {
        "dp_degree": dp_degree,
        "ep_degree": ep_degree,
        "alignment": alignment,
        "planned_rows": len(rows) - unsupported,
        "unsupported_rows": unsupported,
        "original_slots_in_planned_rows": original_slots,
        "removable_padding_slots_in_planned_rows": removed_slots,
        "rows": rows,
    }
