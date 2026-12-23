"""Plan a shared right-edge crop of packed padding without mutating a microbatch.

The caller supplies every DP column of one packed row on the host. This module
only proves a candidate token layout. The shadow reports it without mutation.
The optional packed_trim service applies it to supported FlexAttention leaves
before transfer to the training device.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class PackedExtentInput:
    """Token-aligned views of one DP rank's packed microbatch.

    Positions and masks have shape [tokens] or [rows, tokens]. R3 extends the
    token shape with [layer_visits, experts]. Image positions are optional
    explicit evidence from the packer, never inferred from sampled token IDs.
    """

    positions: torch.Tensor
    padding_mask: torch.Tensor
    loss_mask: torch.Tensor
    generator_logprobs: torch.Tensor
    routed_experts: torch.Tensor | None = None
    image_token_mask: torch.Tensor | None = None
    image_bank_indices: torch.Tensor | None = None
    compact_topk_rows: int | None = None


@dataclass(frozen=True, slots=True)
class PackedRankExtent:
    """Real document bounds, retained rows and policy counts for one DP rank."""

    rank: int
    real_extents: tuple[int, ...]
    real_documents: tuple[tuple[tuple[int, int], ...], ...]
    routing_tokens: int
    effective_loss_tokens: int
    image_tokens: int


@dataclass(frozen=True, slots=True)
class PackedExtentPlan:
    """A read-only layout proposal; width is common to every DP rank and row."""

    original_width: int
    proposed_width: int
    rows_per_rank: int
    alignment: int
    ranks: tuple[PackedRankExtent, ...]

    @property
    def removed_padding_slots(self) -> int:
        return (self.original_width - self.proposed_width) * self.rows_per_rank * len(self.ranks)

    @property
    def routing_tokens(self) -> int:
        return sum(rank.routing_tokens for rank in self.ranks)

    @property
    def effective_loss_tokens(self) -> int:
        return sum(rank.effective_loss_tokens for rank in self.ranks)


def _check_tensor(name: str, data: torch.Tensor, shape, dtypes) -> None:
    if (
        not isinstance(data, torch.Tensor)
        or data.device.type != "cpu"
        or data.layout != torch.strided
        or data.shape != shape
        or data.dtype not in dtypes
    ):
        raise ValueError(f"{name} must be a host tensor with the expected layout, shape and dtype")


def _document_spans(row: torch.Tensor, padding: torch.Tensor) -> tuple[tuple[int, int], ...]:
    if row[0].item() != 0 or ((row[1:] != 0) & (row[1:] != row[:-1] + 1)).any():
        raise ValueError("packed document positions must start at zero and increase until the next reset")
    starts = (row == 0).nonzero(as_tuple=True)[0].tolist()
    spans = []
    for start, stop in zip(starts, [*starts[1:], row.numel()], strict=True):
        live = (~padding[start:stop]).nonzero(as_tuple=True)[0]
        if live.numel():
            if padding[start]:
                raise ValueError("a real document cannot start on a padded position")
            spans.append((start, start + live[-1].item() + 1))
    return tuple(spans)


def _check_varlen(row, padding, *, max_context_length, max_num_documents):
    if max_context_length is None:
        return
    if int(row.max()) >= max_context_length:
        raise ValueError("packed position exceeds the varlen maximum context length")
    if max_num_documents is None:
        return
    starts = row == 0
    real_starts = int((starts & ~padding).sum())
    padding_starts = int((starts & padding).sum())
    padding_capacity = (row.numel() + max_context_length - 1) // max_context_length
    if real_starts > max_num_documents or padding_starts > padding_capacity:
        raise ValueError("packed document starts exceed the fixed varlen metadata capacity")


def _check_rank(rank, source, shape):
    bool_types = (torch.bool,)
    int_types = (torch.int16, torch.int32, torch.int64)
    _check_tensor("positions", source.positions, shape, (torch.int32, torch.int64))
    _check_tensor("padding_mask", source.padding_mask, shape, bool_types)
    _check_tensor("loss_mask", source.loss_mask, shape, bool_types)
    _check_tensor(
        "generator_logprobs",
        source.generator_logprobs,
        shape,
        (torch.float16, torch.bfloat16, torch.float32, torch.float64),
    )
    pad = source.padding_mask
    if (source.loss_mask & pad).any():
        raise ValueError("padding carries active loss labels")
    if source.compact_topk_rows is not None and (
        type(source.compact_topk_rows) is not int or source.compact_topk_rows != int(source.loss_mask.sum())
    ):
        raise ValueError("compact top-k row count differs from the original loss mask")
    routes = source.routed_experts
    if routes is not None:
        if (
            not isinstance(routes, torch.Tensor)
            or routes.ndim != len(shape) + 2
            or tuple(routes.shape[: len(shape)]) != shape
            or not routes.shape[-2]
            or not routes.shape[-1]
        ):
            raise ValueError("R3 routed_experts must extend the packed token axes")
        _check_tensor("routed_experts", routes, routes.shape, int_types)
        smallest = routes.amin(dim=(-2, -1))
        largest = routes.amax(dim=(-2, -1))
        if (pad & ((smallest != -1) | (largest != -1))).any() or (~pad & (smallest < 0)).any():
            raise ValueError("R3 padding requires sentinel routes and real tokens require expert IDs")

    images = source.image_token_mask
    if images is not None:
        _check_tensor("image_token_mask", images, shape, bool_types)
    bank_indices = source.image_bank_indices
    if bank_indices is not None:
        _check_tensor("image_bank_indices", bank_indices, shape, int_types)
        if (bank_indices < -1).any():
            raise ValueError("image bank indices contain an invalid sentinel")
        bank_mask = bank_indices >= 0
        if images is not None and not torch.equal(images, bank_mask):
            raise ValueError("image bank indices differ from the placeholder mask")
        images = bank_mask
    if images is not None and (images & pad).any():
        raise ValueError("padding carries an image placeholder")

    masks = pad.reshape(-1, shape[-1])
    positions = source.positions.reshape_as(masks)
    extents = []
    documents = []
    for row, mask in zip(positions, masks, strict=True):
        live = (~mask).nonzero(as_tuple=True)[0]
        extents.append(live[-1].item() + 1 if live.numel() else 0)
        documents.append(_document_spans(row, mask))
    return PackedRankExtent(
        rank,
        tuple(extents),
        tuple(documents),
        int((~pad).sum()),
        int((source.loss_mask & torch.isfinite(source.generator_logprobs)).sum()),
        int(images.sum()) if images is not None else 0,
    )


def plan_packed_extent(
    ranks: Mapping[int, PackedExtentInput],
    *,
    dp_degree: int,
    alignment: int,
    max_context_length: int | None = None,
    max_num_documents: int | None = None,
) -> PackedExtentPlan:
    """Find the aligned last real column across all DP ranks and packed rows.

    The supplied alignment must cover the loss chunks and any kernel constraints.
    A completely empty DP row keeps one aligned padding interval for shape and
    collective participation. Set the optional varlen limits when applicable;
    the fixed-capacity check is applied both before and after the proposal.
    """
    if (
        type(dp_degree) is not int
        or dp_degree < 1
        or (any(type(rank) is not int for rank in ranks) or ranks.keys() != set(range(dp_degree)))
    ):
        raise ValueError("extent planning requires every DP rank of exactly one packed row")
    if type(alignment) is not int or alignment < 1:
        raise ValueError("alignment must be a positive integer")
    if max_context_length is not None and (type(max_context_length) is not int or max_context_length < 1):
        raise ValueError("max_context_length must be a positive integer")
    if max_num_documents is not None and (
        max_context_length is None or type(max_num_documents) is not int or max_num_documents < 1
    ):
        raise ValueError("fixed varlen document capacity requires positive context and document limits")
    shape = tuple(ranks[0].positions.shape)
    if len(shape) not in (1, 2) or any(size == 0 for size in shape) or shape[-1] % alignment:
        raise ValueError("expected nonempty aligned [tokens] or [rows, tokens] packed layout")
    width = shape[-1]
    receipts = tuple(_check_rank(rank, ranks[rank], shape) for rank in range(dp_degree))
    extent = max(length for receipt in receipts for length in receipt.real_extents)
    proposed = max(alignment, (extent + alignment - 1) // alignment * alignment)
    for receipt in receipts:
        source = ranks[receipt.rank]
        positions = source.positions.reshape(-1, width)
        masks = source.padding_mask.reshape_as(positions)
        for row, mask, documents in zip(positions, masks, receipt.real_documents, strict=True):
            if not mask[proposed:].all() or _document_spans(row[:proposed], mask[:proposed]) != documents:
                raise ValueError("extent changes real packed document boundaries")
            for size in (width, proposed):
                _check_varlen(
                    row[:size], mask[:size], max_context_length=max_context_length, max_num_documents=max_num_documents
                )
    return PackedExtentPlan(width, proposed, 1 if len(shape) == 1 else shape[0], alignment, receipts)
