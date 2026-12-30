"""CPU controls for router state across steps and the stock post-W2 expert path."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tests.test_kimi_latent_moe import _grouped_mm_cpu, _latent_config
from titaninfra.models.inkling2_loop.flavors import MODEL_FLAVORS, _moe
from titaninfra.models.inkling2_loop.model import Inkling2Mini
from titaninfra.models.kimi_k3.model import KimiK3Model


def _mini_config():
    shape = replace(MODEL_FLAVORS["debugmodel"], dim=4, expert_hidden_dim=5)
    return replace(_moe(shape, enable_ep=False), load_balance_coeff=0.01)


def _optimizer(moe, model_type):
    # Keep the model's balancing hooks. Momentum and decay expose unintended
    # optimizer state or weight changes on a frozen gate.
    block = nn.ModuleDict({"feed_forward": moe})
    part = nn.ModuleDict({"layers": nn.ModuleList([block])})
    context = SimpleNamespace(ep_enabled=False, get_optional_mesh=lambda name: None)
    optimizer = torch.optim.SGD(part.parameters(), lr=0.01, momentum=0.9, weight_decay=0.1)
    model_type._register_optimizer_hooks(optimizer, [part], context)
    return optimizer


def test_k3_quartile_counts_all_candidates_and_only_live_training_tokens():
    cfg = _latent_config()
    experts = cfg.routed_experts
    moe = replace(
        cfg,
        router=replace(cfg.router, num_bins=8, top_k=1, freeze_gate=True),
        routed_experts=replace(experts, token_dispatcher=replace(experts.token_dispatcher, top_k=1)),
    ).build()
    optimizer = _optimizer(moe, KimiK3Model)
    router = moe.router
    hist = router.quantile_balancer.required_bias_histogram_EB
    router.gate.weight.detach().copy_(torch.eye(4))
    prior = torch.tensor([-0.125, 0.0, 0.125, 0.0])
    moe.expert_bias_E.copy_(prior)
    x = torch.logit(
        torch.tensor(
            [
                [0.85, 0.4, 0.5, 0.1],
                [0.9, 0.5, 0.1, 0.4],
                [0.1, 0.1, 0.2, 0.9],  # padding
                [0.6, 0.45, 0.1, 0.3],
                [0.73, 0.1, 0.4, 0.15],
                [0.35, 0.1, 0.6, 0.15],
            ]
        )
    )
    router(x[:3], moe.expert_bias_E, padding_mask_T=torch.tensor([False, False, True]))
    moe.eval()
    router(x, moe.expert_bias_E)
    moe.train()
    router(x[3:], moe.expert_bias_E)

    # Second-highest biased scores: .625, .5, .45, .525, .225. Bin the
    # difference from each unbiased score on [-1.125, 1.125].
    assert router.tokens_per_expert_E.tolist() == [4, 0, 1, 0]
    assert hist.tolist() == [
        [0, 0, 1, 4, 0, 0, 0, 0],
        [0, 0, 0, 0, 4, 1, 0, 0],
        [0, 0, 1, 0, 2, 2, 0, 0],
        [0, 0, 0, 0, 3, 2, 0, 0],
    ]
    assert torch.equal(moe.expert_bias_E, prior)
    optimizer.step()
    # The rank is 5/4, including for experts receiving no assignments.
    positions = torch.tensor([3 + 0.25 / 4, 4 + 1.25 / 4, 4 + 0.25 / 2, 4 + 1.25 / 3])
    expected = (positions - positions.mean()) * (2.25 / 8)
    torch.testing.assert_close(moe.expert_bias_E, expected)
    assert not hist.any() and not router.tokens_per_expert_E.any()
    after_live = moe.expert_bias_E.clone()
    router(x, moe.expert_bias_E, padding_mask_T=torch.ones(len(x), dtype=torch.bool))
    optimizer.step()
    assert torch.equal(moe.expert_bias_E, after_live)


@pytest.mark.parametrize("model_type,scale", [(KimiK3Model, 1.0), (Inkling2Mini, 8.0)])
@pytest.mark.parametrize("freeze_gate,freeze_bias", [(True, False), (False, True)])
def test_gate_gradients_and_selection_bias_are_independent(model_type, scale, freeze_gate, freeze_bias):
    if model_type is Inkling2Mini:
        cfg = _mini_config()
        router = replace(cfg.router, gate=replace(cfg.router.gate, freeze_router=freeze_gate))
    else:
        cfg = _latent_config()
        router = replace(cfg.router, freeze_gate=freeze_gate)
    moe = replace(cfg, router=router, freeze_expert_bias=freeze_bias).build()
    optimizer = _optimizer(moe, model_type)
    gate = moe.router.gate.weight
    gate.detach().copy_(torch.eye(4))
    prior = torch.tensor([0.125, -0.5, 0.125, 0.0])
    moe.expert_bias_E.copy_(prior)
    x = torch.tensor([[3.0, 0, 2, -2], [2.0, 1, -1, 1.5], [1.5, 2, 3, -1]], requires_grad=True)
    scores, ids, routes = moe.router(x, moe.expert_bias_E)
    assert routes.sum(0).tolist() == [3, 0, 2, 1]
    assert ids.sort(-1).values.tolist() == [[0, 2], [0, 3], [0, 2]]
    selected = x.sigmoid().gather(1, ids)
    expected = scale * selected / selected.sum(-1, keepdim=True)
    torch.testing.assert_close(scores, expected)
    probe = torch.tensor([1.0, -0.75, 0.5, 1.5])[ids]
    (scores * probe).sum().backward()
    (dx,) = torch.autograd.grad((expected * probe).sum(), x)
    torch.testing.assert_close(x.grad, dx)
    assert x.grad.abs().sum() > 0
    if not freeze_gate:
        torch.testing.assert_close(gate.grad, dx.T @ x.detach())
    optimizer.step()
    if freeze_gate:
        assert gate.grad is None and gate not in optimizer.state
        assert torch.equal(gate, torch.eye(4))
    else:
        assert gate in optimizer.state and not torch.equal(gate, torch.eye(4))
    if freeze_bias:
        assert torch.equal(moe.expert_bias_E, prior)
    else:
        assert not moe.router.tokens_per_expert_E.any()
        if model_type is Inkling2Mini:
            torch.testing.assert_close(moe.expert_bias_E, prior + torch.tensor([-0.01, 0.01, -0.01, 0.01]))
        else:
            assert not torch.equal(moe.expert_bias_E, prior)
            assert not moe.router.quantile_balancer.required_bias_histogram_EB.any()


def _by_expert(x, ids, scores, w13, w2):
    """Independent dense reference for locally dispatched post-W2 scores."""
    result = torch.zeros_like(x)
    for expert in (0, 2, 3):
        rows, slots = torch.where(ids == expert)
        paired = F.linear(x[rows].bfloat16().float(), w13[expert].bfloat16().float().flatten(0, 1))
        gate, up = paired.bfloat16().float().chunk(2, dim=-1)
        hidden = (4 * torch.tanh(gate / 4) * gate.sigmoid()) * (25 * torch.tanh(up / 25))
        down = F.linear(hidden.bfloat16().float(), w2[expert].bfloat16().float()).bfloat16()
        weighted = (down.float() * scores[rows, slots, None]).to(x.dtype)
        result = result.index_add(0, rows, weighted)
    return result


@pytest.mark.parametrize("config", [_latent_config, _mini_config])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_empty_middle_expert_has_zero_parameter_gradients(monkeypatch, config, dtype):
    monkeypatch.setattr(torch, "_grouped_mm", _grouped_mm_cpu)
    experts = config().routed_experts.build()
    w13, w2 = experts.w13.weight, experts.w2.weight
    generator = torch.Generator().manual_seed(718)
    w13.detach().normal_(std=3.5, generator=generator)
    w2.detach().normal_(std=0.7, generator=generator)
    x = torch.randn(3, w13.size(-1), generator=generator).to(dtype).requires_grad_()
    ids = torch.tensor([[2, 0], [0, 3], [0, 2]])
    scores = torch.tensor([[0.73, 0.27], [0.86, 0.14], [0.23, 0.77]], requires_grad=True)
    routes = torch.zeros(3, 4, dtype=torch.bool).scatter_(1, ids, True)
    actual = experts(x, scores, ids, routes)
    expected = _by_expert(x, ids, scores, w13, w2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    probe = torch.randn(actual.shape, generator=generator).to(dtype)
    inputs = (x, scores, w13, w2)
    grads = torch.autograd.grad(actual, inputs, probe)
    reference = torch.autograd.grad(expected, inputs, probe)
    for observed, target in zip(grads, reference, strict=True):
        assert observed.isfinite().all()
        torch.testing.assert_close(observed, target, rtol=0, atol=0)
    for weight_grad in grads[2:]:
        assert weight_grad.flatten(1).any(1).tolist() == [True, False, True, True]
