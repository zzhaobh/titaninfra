"""Independent CPU checks of the MTP test attention substitute."""

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import AuxRequest, create_block_mask
from torchtitan.models.common.attention import FlexInnerAttention

from tests.mtp_flex import cpu_flex_reference as cpu_flex_reference
from titaninfra.models._vision_mask import create_vision_block_mask


def _compare(actual, reference, inputs):
    torch.testing.assert_close(actual, reference)
    upstream = torch.linspace(-1, 1, actual.numel()).reshape_as(actual)
    grads = torch.autograd.grad(actual, inputs, upstream)
    expected = torch.autograd.grad(reference, inputs, upstream)
    for grad, target in zip(grads, expected, strict=True):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
        torch.testing.assert_close(grad, target)
    return grads


def test_cpu_gqa_and_lse_sink_match_sdpa_with_an_extra_zero_value(cpu_flex_reference):
    rng = torch.Generator().manual_seed(137)

    def sample(*shape):
        return torch.randn(*shape, generator=rng, requires_grad=True)

    q, k, v = sample(1, 4, 4, 8), sample(1, 2, 4, 8), sample(1, 2, 4, 5)
    bias, sink = sample(4, 4), sample(4)
    mask = create_block_mask(lambda b, h, i, j: (i < 3) & (i >= j) & (i - j <= 1), 1, None, 4, 4, device="cpu")
    out, aux = FlexInnerAttention.compiled_flex_attn(
        q,
        k,
        v,
        block_mask=mask,
        scale=0.25,
        enable_gqa=True,
        score_mod=lambda score, b, h, i, j: score + bias[h, j],
        return_aux=AuxRequest(lse=True),
        kernel_options={},
    )
    assert torch.isneginf(aux.lse[..., -1]).all() and not out[..., -1, :].any()
    actual = out * torch.sigmoid(aux.lse - sink[:, None]).unsqueeze(-1)

    # Independent visibility matrix, explicit GQA head selection, and a
    # zero-valued sink in the same softmax instead of LSE rescaling.
    visible = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 0]], dtype=torch.bool)
    offsets = bias[:, None, :].expand(4, 4, 4).masked_fill(~visible, -torch.inf)
    offsets = torch.cat((offsets, sink[:, None, None].expand(4, 4, 1)), -1)
    reference = F.scaled_dot_product_attention(
        q,
        F.pad(k[:, [0, 0, 1, 1]], (0, 0, 0, 1)),
        F.pad(v[:, [0, 0, 1, 1]], (0, 0, 0, 1)),
        attn_mask=offsets[None],
        scale=0.25,
    )
    dq, dk, dv, *_ = _compare(actual, reference, (q, k, v, bias, sink))
    assert all(not grad[..., -1, :].any() for grad in (dq, dk, dv))


def test_cpu_vision_segments_match_independent_bidirectional_attention(cpu_flex_reference):
    rng = torch.Generator().manual_seed(138)
    inputs = tuple(torch.randn(1, 2, 5, 4, generator=rng, requires_grad=True) for _ in range(3))
    with torch.compiler.set_stance("force_eager"):
        mask = create_vision_block_mask(torch.tensor([2, 3]), 5, torch.device("cpu"))
        actual, _ = FlexInnerAttention.compiled_flex_attn(
            *inputs,
            block_mask=mask,
            scale=None,
            enable_gqa=False,
            score_mod=None,
            return_aux=AuxRequest(),
            kernel_options={},
        )
    reference = torch.cat(
        [
            F.scaled_dot_product_attention(*(tensor[:, :, start:end] for tensor in inputs))
            for start, end in ((0, 2), (2, 5))
        ],
        dim=2,
    )
    _compare(actual, reference, inputs)
