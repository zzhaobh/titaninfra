"""Check V4 HC at the block boundary, including the compiled pre-mix operation."""

import pytest
import torch
from torch.nn import functional as F

pytest.importorskip("torchtitan.models.common.moe")

from titaninfra.kernels import get_spec  # noqa: E402
from titaninfra.models.deepseek_v4 import build_model_config, enable_mtp, model_registry  # noqa: E402
from titaninfra.models.deepseek_v4.mhc import HcSplitSinkhorn  # noqa: E402


@pytest.mark.parametrize("name", ["Flash", "Pro"])
def test_released_sinkhorn_covers_backbone_and_prediction(name):
    spec = enable_mtp(model_registry(name))
    for block in [*spec.layers, *spec.mtp_layers]:
        op = block.sinkhorn
        assert isinstance(op, HcSplitSinkhorn.Config)
        assert (op.hc_mult, op.sinkhorn_iters, op.eps) == (4, 20, 1e-6)


@pytest.mark.parametrize("name", ["debugmodel", "16B", "16B-csa"])
def test_original_checkpoints_keep_row_final_operator(name):
    assert all(block.sinkhorn is None for block in model_registry(name).layers)


def _reference(x, weight, scale, bias, norm_eps, eps, iterations):
    # https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/kernel.py
    hidden = x.float().flatten(1)
    logits = F.linear(hidden, weight) * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + norm_eps)
    pre, post, comb = (
        part * scale[i] + offset
        for i, (part, offset) in enumerate(zip(logits.split([4, 4, 16], -1), bias.split([4, 4, 16]), strict=True))
    )
    comb = comb.reshape(-1, 4, 4)
    comb = (comb - comb.amax(-1, keepdim=True)).exp()
    comb = comb / comb.sum(-1, keepdim=True) + eps
    for i in range(iterations):
        if i:
            comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return ((pre.sigmoid() + eps).unsqueeze(-1) * x).sum(1), 2 * post.sigmoid(), comb


@pytest.mark.parametrize("compiled", [False, True])
def test_block_pre_mix_gradients(compiled):
    spec = build_model_config("debugmodel", seq_len=128).layers[0]
    spec.norm_eps = 0.002
    block = spec.build()
    assert isinstance(block.sinkhorn, HcSplitSinkhorn)
    if compiled:
        block._hc_pre_impl = get_spec("hc_pre").custom_impl
    generator = torch.Generator().manual_seed(144)
    x = (torch.randn(3, 4, spec.dim, generator=generator) * 0.05).requires_grad_()
    w = (torch.randn(24, 4 * spec.dim, generator=generator) * 0.005).requires_grad_()
    scale = torch.ones(3, requires_grad=True)
    # Put two rows in competition for one column to expose a final row rescale.
    bias = torch.zeros(24)
    bias[8:16:4] = 12
    bias.requires_grad_()
    args = (x, w, scale, bias)
    expected = _reference(*args, spec.norm_eps, 1e-6, 20)
    actual = block.hc_pre(*args)
    weights = tuple(torch.randn(y.shape, generator=generator) for y in expected)
    for candidate, target in zip(actual, expected, strict=True):
        torch.testing.assert_close(candidate, target, rtol=1e-5, atol=2e-6)
    got = torch.autograd.grad(actual, args, weights)
    want = torch.autograd.grad(expected, args, weights)
    for candidate, target in zip(got, want, strict=True):
        torch.testing.assert_close(candidate, target, rtol=1e-4, atol=1e-5)
