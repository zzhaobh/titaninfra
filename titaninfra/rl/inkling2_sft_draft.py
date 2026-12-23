"""Map shifted, binary Grain SFT supervision to detached Mini draft rows."""

import torch
from torch.distributed.tensor import DTensor

from titaninfra.models.inkling2_loop.draft_taps import TARGET_LAYER_IDS, DraftTaps
from titaninfra.rl.inkling2_draft_step import DraftRows

_IGNORE_INDEX = -100
_HIDDEN_SIZE = 2304
_INTEGER_DTYPES = (torch.int32, torch.int64)


def sft_draft_rows(
    *,
    labels: torch.Tensor,
    positions: torch.Tensor,
    padding_mask: torch.Tensor,
    taps: DraftTaps,
    loss_weights: torch.Tensor | None = None,
    turn_ids: torch.Tensor | None = None,
    single_turn: bool = False,
) -> DraftRows:
    """Adapt one local Grain microbatch in its original shifted-label order.

    Turn IDs align with labels, including the label after each input position.
    A caller may explicitly attest that every document contains one turn.
    Otherwise turn IDs are required. Use -1 for padding or unsupervised
    positions without a turn assignment. Weight zero masks a nonnegative
    label if Grain retains it, and -100 is the only supported ignore label.
    """
    if not isinstance(taps, DraftTaps) or type(single_turn) is not bool or (single_turn and turn_ids is not None):
        raise ValueError("expected detached DraftTaps and one unambiguous turn-evidence mode")
    if turn_ids is None and not single_turn:
        raise ValueError("provide aligned turn IDs or explicitly attest single_turn")
    if (
        labels.ndim != 1
        or labels.dtype not in _INTEGER_DTYPES
        or positions.dtype not in _INTEGER_DTYPES
        or padding_mask.dtype != torch.bool
        or (turn_ids is not None and turn_ids.dtype not in _INTEGER_DTYPES)
    ):
        raise ValueError(
            "expected a local one-dimensional Grain label row, integer positions/turn IDs and bool padding"
        )
    aligned = (labels, positions, padding_mask, taps.positions, taps.padding_mask)
    aligned += tuple(value for value in (loss_weights, turn_ids) if value is not None)
    if any(value.shape != labels.shape or isinstance(value, DTensor) for value in aligned):
        raise ValueError("Grain supervision tensors must share one local packed layout")

    features = taps.features
    device = features.device
    if (
        isinstance(features, DTensor)
        or features.dtype != torch.bfloat16
        or features.shape != (labels.numel(), len(TARGET_LAYER_IDS), _HIDDEN_SIZE)
        or features.requires_grad
        or taps.positions.dtype != torch.long
        or taps.padding_mask.dtype != torch.bool
        or taps.positions.device != device
        or taps.padding_mask.device != device
    ):
        raise ValueError("expected detached local BF16 Mini taps with native position and padding metadata")

    labels = labels.to(device=device, dtype=torch.long)
    positions = positions.to(device=device, dtype=torch.long)
    padding = padding_mask.to(device=device)
    if not torch.equal(positions, taps.positions) or not torch.equal(padding, taps.padding_mask):
        raise ValueError("Grain positions or padding differ from the captured Mini taps")
    real = ~padding
    if ((labels < 0) & (labels != _IGNORE_INDEX)).any() or (padding & (labels != _IGNORE_INDEX)).any():
        raise ValueError("Grain labels must be nonnegative or ignored; all padding labels must be ignored")
    if loss_weights is None:
        active = labels >= 0
    else:
        weights = loss_weights.to(device=device)
        if weights.is_complex() or ((weights != 0) & (weights != 1)).any():
            raise ValueError("detached draft requires binary SFT loss weights")
        active = weights == 1
        if (active & ((labels == _IGNORE_INDEX) | padding)).any():
            raise ValueError("positive SFT weight on an ignored or padded label")

    # Grain resets position for each document. A nonpadding slot following
    # padding must start another document rather than continuing across it.
    starts = real & (positions == 0)
    prior_document = real[:-1] & (positions[1:] == positions[:-1] + 1)
    if (
        (real & (positions < 0)).any()
        or (real[:1] & ~starts[:1]).any()
        or (real[1:] & ~starts[1:] & ~prior_document).any()
    ):
        raise ValueError("broken Grain document position boundary")
    documents = starts.long().cumsum(0).masked_fill(padding, -1)

    if turn_ids is None:
        turns = documents
    else:
        turns = turn_ids.to(device=device, dtype=torch.long)
        if ((turns < -1) | (padding & (turns != -1)) | (active & (turns < 0))).any():
            raise ValueError("invalid Grain turn ID on a supervised or padded slot")
    return DraftRows(labels, active, documents, turns, positions, features)
