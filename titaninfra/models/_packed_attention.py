# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Packed short convolutions, dynamic KV taps and per-vector clipping."""

import math

import spmd_types as spmd
import torch
import torch.nn.functional as F
import torch_remat as remat
from torchtitan.models.common.attention import create_varlen_metadata_for_document
from torchtitan.models.common.attn_gym import causal_conv1d

# Each DP rank holds independent packed documents, not a contiguous shard of
# one longer stream. Padding and attention never cross those rank boundaries.
_LOCAL_TOKENS = {"dp": spmd.S(0)}


@spmd.no_typecheck(out_types={"dp": spmd.V})
def short_conv_offsets(
    positions_T: torch.Tensor, padding_mask_T: torch.Tensor | None, max_context_length: int
) -> torch.Tensor:
    """Build fixed-capacity, rank-local offsets once for all Inkling layer visits."""
    # Grain can use -1 for padding, including an entire dummy row. Encode each
    # padding run as a separate segment without changing the model's positions.
    padding = positions_T < 0 if padding_mask_T is None else padding_mask_T
    previous_pad = F.pad(padding[:-1], (1, 0), value=False)
    starts = torch.where(padding, previous_pad.to(positions_T.dtype), positions_T)
    # Reserve T slots including padding. Unused offsets repeat the endpoint.
    return create_varlen_metadata_for_document(
        starts, max_num_documents=positions_T.numel(), max_context_length=max_context_length
    ).cu_seq_q


@spmd.local_map(
    in_types=(_LOCAL_TOKENS, {"dp": spmd.R}, {"dp": spmd.V}), out_types=_LOCAL_TOKENS
)
def packed_short_convolution(
    x_TD: torch.Tensor, weight_DCK: torch.Tensor, cu_seqlens: torch.Tensor
) -> torch.Tensor:
    """Run the fixed depthwise filter without materializing a [T, D, K] window."""
    remat.recompute_needs_tensor(x_TD)
    # Attention Gym requires contiguous channels, including for transposed views.
    conv = causal_conv1d(
        x_TD.float().contiguous().unsqueeze(0), weight_DCK[:, 0].float(), cu_seqlens=cu_seqlens
    )
    assert isinstance(conv, torch.Tensor)
    # Cast the residual independently so each gradient rounds to the input dtype.
    return ((conv.squeeze(0) + x_TD.float()) / math.sqrt(weight_DCK.size(-1) + 1)).to(x_TD.dtype)


@spmd.local_map(in_types=(_LOCAL_TOKENS, None, _LOCAL_TOKENS), out_types=_LOCAL_TOKENS)
def _causal_windows(x_TD: torch.Tensor, kernel_size: int, positions_T: torch.Tensor) -> torch.Tensor:
    """Gather each document's causal window, oldest tap first, with zero left padding."""
    # A saved projection must be available to the bare ops that form its taps.
    remat.recompute_needs_tensor(x_TD)
    windows_TDK = F.pad(x_TD.float(), (0, 0, kernel_size - 1, 0)).unfold(0, kernel_size, 1)
    lags_K = torch.arange(kernel_size - 1, -1, -1, device=x_TD.device)
    return windows_TDK.masked_fill(lags_K > positions_T[:, None, None], 0)


def _dynamic_convolution(
    x_TD: torch.Tensor,
    static_KD: torch.Tensor,
    taps_TJK: torch.Tensor,
    positions_T: torch.Tensor,
) -> torch.Tensor:
    """Combine per-channel static taps with per-token, per-KV-head taps."""
    remat.recompute_needs_tensor(taps_TJK)
    _, num_heads, kernel_size = taps_TJK.shape
    # Dynamic taps use lag order (current token first), unlike conv1d weights.
    windows_TJNK = _causal_windows(x_TD, kernel_size, positions_T).flip(-1).unflatten(1, (num_heads, -1))
    weights_TJNK = static_KD.float().T.unflatten(0, (num_heads, -1)) + taps_TJK.float().unsqueeze(2)
    conv_TD = (windows_TJNK * weights_TJNK).sum(-1).flatten(1)
    return ((conv_TD + x_TD.float()) / math.sqrt(2 * kernel_size + 1)).to(x_TD.dtype)


def _clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (threshold / (norm + 1e-6)).clamp(max=1.0)
