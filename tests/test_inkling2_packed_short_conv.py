from importlib import import_module

import pytest
import torch


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Packed Attention Gym requires CUDA")
@pytest.mark.parametrize("family", ["inkling2", "inkling2_loop"])
def test_packed_short_conv_bf16_isolates_dummy_rows_and_padding(family):
    from attn_gym.linear.short_conv import causal_conv1d

    from titaninfra.models import _packed_attention as packed

    assert packed.causal_conv1d is causal_conv1d
    attention = import_module(f"titaninfra.models.{family}.attention")
    # Four Grain rows, including a whole dummy row and adjacent documents.
    positions = torch.tensor([0, 1, 0, 1, -1, -1, -1, -1, 0, 1, 2, -1, 0, 0, 1, -1], device="cuda")
    padding = positions < 0
    offsets = packed.short_conv_offsets(positions, padding, 4)
    x = (torch.arange(128 * 16, device="cuda") % 13 - 6).view(128, 16).T.bfloat16().requires_grad_()
    w = torch.arange(1, 5, device="cuda", dtype=torch.float32).repeat(128, 1, 1).requires_grad_()

    result = attention.short_convolution(x, w, positions, cu_seqlens=offsets)
    expected = attention.short_convolution(x, w, positions)
    assert result.stride() == expected.stride()
    torch.testing.assert_close(result[~padding], expected[~padding], rtol=0, atol=0)

    upstream = torch.zeros_like(result)
    upstream[8:11] = 1
    upstream[13:15] = 1
    dx, dw = torch.autograd.grad(result, (x, w), upstream)
    reference = torch.autograd.grad(expected, (x, w), upstream)
    torch.testing.assert_close((dx, dw), reference, rtol=2e-5, atol=2e-5)
    assert not dx[padding].count_nonzero()
    assert not dx[12].count_nonzero()  # The singleton just before the last active document.
