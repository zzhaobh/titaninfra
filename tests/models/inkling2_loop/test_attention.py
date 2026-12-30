import math
from importlib import import_module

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

    torch.manual_seed(0)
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


@pytest.mark.parametrize("family", ["inkling2", "inkling2_loop"])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA"))],
)
def test_packed_short_conv_matches_independent_documents(monkeypatch, family, device):
    from titaninfra.models import _packed_attention as packed

    attention = import_module(f"titaninfra.models.{family}.attention")
    lengths = (3, 1, 5, 7)
    positions = torch.cat([torch.arange(n, device=device) for n in lengths])
    offsets = packed.short_conv_offsets(positions, None, 16)
    assert offsets.dtype == torch.int32 and offsets.shape == (17,)
    assert offsets.tolist() == [0, 3, 4, 9] + [16] * 13

    def reference(x, weight, *, cu_seqlens):
        assert cu_seqlens is offsets and x.dtype == weight.dtype == torch.float32
        assert x.shape == (1, 16, 128) and weight.shape == (128, 4)
        assert x.stride(-1) == 1
        outputs = []
        for doc in x.split(lengths, dim=1):
            conv = torch.nn.functional.conv1d(doc.transpose(1, 2), weight[:, None], padding=3, groups=128)
            outputs.append(conv[:, :, : doc.shape[1]].transpose(1, 2))
        return torch.cat(outputs, dim=1)

    if device == "cpu":
        # The training wheel's Attention Gym 0.0.21 has no CPU implementation.
        monkeypatch.setattr(packed, "causal_conv1d", reference)
    torch.manual_seed(20)
    x = torch.randn(128, 16, device=device).T.requires_grad_()
    w = torch.randn(128, 1, 4, device=device, requires_grad=True)
    result = attention.short_convolution(x, w, positions, cu_seqlens=offsets)
    expected = attention.short_convolution(x, w, positions)
    torch.testing.assert_close(result, expected, check_stride=True, rtol=1e-5, atol=2e-6)
    upstream = torch.randn_like(result)
    upstream[:9] = 0
    actual_grads = torch.autograd.grad(result, (x, w), upstream)
    expected_grads = torch.autograd.grad(expected, (x, w), upstream)
    assert not actual_grads[0][:9].count_nonzero()
    torch.testing.assert_close(actual_grads, expected_grads, rtol=2e-5, atol=2e-5)


def test_short_conv_offsets_isolate_grain_padding_and_dummy_rows():
    from titaninfra.models._packed_attention import short_conv_offsets

    for positions, starts in (
        ([0, 1, -1, -1, 0, 1, 2, -1], [0, 2, 4, 7]),
        ([-1, -1, -1, -1, 0, 1, 0, 1], [0, 4, 6]),
        ([-1] * 8, [0]),
    ):
        pos = torch.tensor(positions)
        offsets = short_conv_offsets(pos, pos < 0, 4)
        assert offsets.tolist() == starts + [8] * (9 - len(starts))
        assert pos.tolist() == positions


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Packed Attention Gym requires CUDA")
@pytest.mark.parametrize(
    "family, flavor", [("inkling2", "debug-small"), ("inkling2", "debug-mini"), ("inkling2_loop", "debugmodel")]
)
def test_decoder_reuses_packed_offsets_across_visits(monkeypatch, family, flavor):
    from titaninfra.models import _packed_attention as packed

    model = import_module(f"titaninfra.models.{family}").model_registry(flavor).build().cuda()
    model.init_states()
    kernel = packed.causal_conv1d
    observed = []
    expected = []

    def observe(x, weight, *, cu_seqlens):
        observed.append(cu_seqlens)
        return kernel(x, weight, cu_seqlens=cu_seqlens)

    def count_filters(layer, args):
        # Every block filters attention and FFN outputs. Only sliding K/V use fixed taps.
        expected.append(4 if layer.attention.wk_taps is None else 2)

    monkeypatch.setattr(packed, "causal_conv1d", observe)
    for layer in model.layers.values():
        layer.register_forward_pre_hook(count_filters)
    positions = torch.arange(16, device="cuda") % 8
    model(positions, positions, model._get_attention_metadata(positions))
    assert len(observed) == sum(expected) > 0
    assert all(offsets is observed[0] for offsets in observed)
    assert observed[0].tolist() == [0, 8] + [16] * 15
