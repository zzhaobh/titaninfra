"""FlexAttention block-diagonal mask helper for TitanInfra vision encoders.

TitanInfra vision towers default to FlexAttention with a packed block-diagonal
mask (non-causal attention within each image/video segment, no cross-segment
attention). Upstream replaced ``create_block_diagonal_mask`` with varlen
metadata; this helper preserves the exact Flex BlockMask construction so Flex
vision towers do not depend on an external FA3/FA4 package on Hopper GPUs.
"""

from __future__ import annotations

import torch
from torch.nn.attention.flex_attention import BlockMask, create_block_mask
from torchtitan.distributed.local_compile import compile as _tt_compile

_compiled_create_block_mask = _tt_compile(create_block_mask)

__all__ = ["create_vision_block_mask"]


def create_vision_block_mask(
    segment_lengths: torch.Tensor,
    total_tokens: int,
    device: torch.device,
) -> BlockMask:
    """Create a FlexInnerAttention mask over contiguous packed segments."""
    segment_ids = torch.repeat_interleave(
        torch.arange(segment_lengths.shape[0], device=device, dtype=torch.int32),
        segment_lengths.to(device=device, dtype=torch.int32),
        output_size=total_tokens,
    )

    def mask_mod(b, h, q_idx, kv_idx):
        return segment_ids[q_idx] == segment_ids[kv_idx]

    return _compiled_create_block_mask(
        mask_mod,
        1,
        None,
        total_tokens,
        total_tokens,
        device=device,
    )
