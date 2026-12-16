import math

import pytest
import torch


@pytest.mark.parametrize("length", [1, 4, 1024, 1025])
def test_convolution(length):
    from titaninfra.models.inkling2_loop.attention import _dynamic_convolution, short_convolution

    x = torch.randn(length, 4, requires_grad=True)
    positions = torch.arange(length) % 1024
    w = torch.randn(4, 1, 4, requires_grad=True)
    taps = torch.randn(length, 2, 4, requires_grad=True)
    windows = torch.stack([torch.where((positions >= i)[:, None], x.roll(i, 0), 0.0) for i in range(4)], -1)
    fixed = (x + (windows * w[:, 0].flip(-1)).sum(-1)) / math.sqrt(5)
    dyn = (x + (windows * (w[:, 0] + taps.repeat_interleave(2, 1))).sum(-1)) / 3
    a = short_convolution(x, w, positions)
    b = _dynamic_convolution(x, w[:, 0].T, taps, positions)
    torch.testing.assert_close(a, fixed)
    torch.testing.assert_close(b, dyn)
    args = (x, w, taps)
    torch.testing.assert_close(
        torch.autograd.grad((a + b).sum(), args), torch.autograd.grad((fixed + dyn).sum(), args), atol=2e-5, rtol=1e-4
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention backward requires CUDA")
@pytest.mark.parametrize("length", [1, 4, 1024, 1025])
@pytest.mark.parametrize("sliding", [False, True], ids=["global", "sliding"])
def test_flex_sink_dense_reference(length, sliding):
    from torchtitan.models.common.attention import FlexInnerAttention, SlidingWindowFlexInnerAttention

    from titaninfra.models.inkling2_loop.attention import relative_attention

    torch.manual_seed(10)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", requires_grad=True)

    extent = min(1024, length)
    q, k, v, r, proj, sinks = inputs = (
        rand(length, 4, 16),
        rand(length, 2, 16),
        rand(length, 2, 16),
        rand(length, 4, 4),
        rand(4, extent),
        rand(length, 4),
    )
    t = torch.arange(length, device="cuda")
    config = (
        SlidingWindowFlexInnerAttention.Config(sliding_window_size=1024) if sliding else FlexInnerAttention.Config()
    )
    mask = config.build_attention_metadata(t)
    out = relative_attention(q, k, v, r, proj, sinks, mask, kernel_options={})
    lag = t[:, None] - t[None, :]
    bias = (
        (r @ proj)
        .gather(-1, lag[:, None].expand(-1, 4, -1).clamp(0, extent - 1))
        .masked_fill(lag[:, None] >= extent, 0)
    )
    scores = torch.einsum("thd,shd->ths", q, k.repeat_interleave(2, 1)) / 4 + bias
    masked = lag < 0
    if sliding:
        masked |= lag >= 1024
    logits = torch.cat([scores.masked_fill(masked[:, None], -torch.inf), sinks.unsqueeze(-1)], -1)
    ref = torch.einsum("ths,shd->thd", logits.softmax(-1)[..., :-1], v.repeat_interleave(2, 1))
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)
    cotangent = torch.randn_like(out)
    torch.testing.assert_close(
        torch.autograd.grad(out, inputs, cotangent), torch.autograd.grad(ref, inputs, cotangent), atol=2e-5, rtol=1e-4
    )


def test_global_log_scale(monkeypatch):
    from titaninfra.models.inkling2_loop import attention, model_registry

    cfg = model_registry("debugmodel")
    layer = cfg.layers[1].attention.build()
    layer.init_states()
    x = torch.randn(1, 64).expand(3, 64)
    positions = torch.tensor([8190, 8191, 8192])
    seen = []

    def capture(q, k, v, r, *args, **kwargs):
        seen.extend((q, r))
        return q

    monkeypatch.setattr(attention, "relative_attention", capture)
    layer(x, x, x, positions, None)
    for tensor in seen:
        torch.testing.assert_close(tensor[0], tensor[1], rtol=0, atol=0)
        torch.testing.assert_close(tensor[2], tensor[1] * (1 + 0.1 * math.log(8193 / 8192)), rtol=2e-7, atol=1e-8)


def test_short_conv_preserves_reference_layout_per_document():
    from titaninfra.models.inkling2_loop.attention import short_convolution

    torch.manual_seed(42)
    x = torch.randn(24, 32, dtype=torch.bfloat16)
    w = torch.randn(32, 1, 4)
    positions = torch.arange(24) % 12
    expected = torch.cat(
        [torch.nn.functional.conv1d(doc.float().T[None], w, padding=3, groups=32)[0, :, :12] for doc in x.chunk(2)],
        dim=1,
    )
    expected = ((expected + x.T.float()) / math.sqrt(5)).bfloat16().T
    torch.testing.assert_close(short_convolution(x, w, positions), expected, rtol=0, atol=0, check_stride=True)
