"""Model-facing positions for fixed-width Grain rows with Varlen attention."""

import torch


def varlen_positions(positions: torch.Tensor, padding_mask: torch.Tensor, *, row_width: int) -> torch.Tensor:
    """Give each right-padding suffix its own sequence, including a whole dummy row.

    Grain uses -1 in its sealed data positions. TorchTitan's Varlen metadata
    builder starts a segment only at position zero, even with a padding mask.
    Keep real document resets untouched and bound each padding segment by the
    context width. The original mask still owns routing and loss accounting.
    """
    if (
        positions.ndim != 1
        or positions.dtype != torch.long
        or padding_mask.shape != positions.shape
        or padding_mask.dtype != torch.bool
        or row_width < 1
        or not positions.numel()
        or positions.numel() % row_width
    ):
        raise ValueError("Varlen requires whole, flat Grain rows and a matching boolean padding mask")
    padding_positions = padding_mask.reshape(-1, row_width).cumsum(dim=1).flatten() - 1
    return torch.where(padding_mask, padding_positions, positions)
