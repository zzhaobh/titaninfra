"""CPU-only differentiable FlexAttention for small MTP tests."""

import pytest
import torch
from torch.nn.attention.flex_attention import AuxOutput, AuxRequest, BlockMask
from torchtitan.models.common.attention import FlexInnerAttention


def _cpu_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    block_mask: BlockMask,
    return_aux: AuxRequest,
    score_mod=None,
    scale: float | None = None,
    enable_gqa: bool = False,
    kernel_options=None,
) -> tuple[torch.Tensor, AuxOutput]:
    """Evaluate the real model's elementwise modifiers on the entire small score grid."""
    batch, heads, length, dim = q.shape
    keys = k.size(2)
    assert batch * heads * length * keys <= 2**22, "Dense CPU attention is only for small fixtures"
    assert k.shape[:3] == v.shape[:3] and k.size(0) == batch and k.size(3) == dim
    if heads != k.size(1):
        assert enable_gqa and heads % k.size(1) == 0
        repeats = heads // k.size(1)
        k = k.repeat_interleave(repeats, dim=1)
        v = v.repeat_interleave(repeats, dim=1)

    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    scores = q.to(dtype) @ k.to(dtype).transpose(-2, -1)
    scores = scores * (dim**-0.5 if scale is None else scale)
    b, h, i, j = torch.meshgrid(
        *(torch.arange(n, dtype=torch.int32, device=q.device) for n in scores.shape), indexing="ij"
    )
    if score_mod is not None:
        scores = score_mod(scores, b, h, i, j)
    scores = scores.masked_fill(~block_mask.mask_mod(b, h, i, j), -torch.inf)
    # A fully masked row has zero output and gradient. Avoid differentiating
    # through softmax/logsumexp of a row of only negative infinities.
    empty = scores.isneginf().all(dim=-1)
    safe = scores.masked_fill(empty.unsqueeze(-1), 0)
    weights = safe.softmax(-1).masked_fill(empty.unsqueeze(-1), 0)
    output = (weights @ v.to(dtype)).to(q.dtype)
    return output, AuxOutput(
        lse=safe.logsumexp(-1).masked_fill(empty, -torch.inf) if return_aux.lse else None,
        max_scores=scores.amax(-1) if return_aux.max_scores else None,
    )


def _dispatch(native):
    def attention(q, k, v, **kwargs):
        if q.device.type == "cpu":
            return _cpu_attention(q, k, v, **kwargs)
        return native(q, k, v, **kwargs)

    return attention


@pytest.fixture
def cpu_flex_reference(monkeypatch):
    """Keep TorchTitan's SPMD boundary, V4 gather/sink, and all accelerator kernels."""
    from titaninfra.models.inkling2_loop import attention

    monkeypatch.setattr(
        FlexInnerAttention, "_compiled_flex_attn", staticmethod(_dispatch(FlexInnerAttention._compiled_flex_attn))
    )
    # Mini invokes the PyTorch symbol directly for its relative position bias.
    monkeypatch.setattr(attention, "flex_attention", _dispatch(attention.flex_attention))
