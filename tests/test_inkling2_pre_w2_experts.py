"""The optional expert config keeps native weight/FQN and gradient semantics."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torchtitan.models.common.activation import LimitedSwiGLU, SiTUGLU, SwiGLU

from titaninfra.models.inkling2_loop.expert_weight_placement import (
    Inkling2PreW2Experts,
    _check_parallelism,
    _validate_route_inputs,
    pre_w2_experts_config,
    weighted_situ,
)
from titaninfra.models.inkling2_loop.flavors import MODEL_FLAVORS, _moe, model_registry


def test_optional_config_preserves_native_parameters():
    native = _moe(MODEL_FLAVORS["Mini"], enable_ep=True).routed_experts
    selected = pre_w2_experts_config(native)
    assert selected._owner is Inkling2PreW2Experts
    with torch.device("meta"):
        original = native.build()
        candidate = selected.build()
    assert {k: (v.shape, v.dtype) for k, v in original.named_parameters()} == {
        k: (v.shape, v.dtype) for k, v in candidate.named_parameters()
    }
    assert original._sharding_config == candidate._sharding_config


def test_config_rejects_incompatible_expert_activation():
    native = _moe(MODEL_FLAVORS["Mini"], enable_ep=True).routed_experts
    wrong = replace(native, activation_fn=replace(native.activation_fn, beta=3.0))
    with pytest.raises(ValueError, match="native Mini grouped experts"):
        pre_w2_experts_config(wrong)


@pytest.mark.parametrize(
    "activation",
    [SwiGLU.Config(), LimitedSwiGLU.Config(limit=10.0), SiTUGLU.Config(beta=4.0, linear_beta=None)],
)
def test_plain_and_weighted_experts_reject_a_different_activation(activation):
    block = model_registry("Mini").layers[0]
    experts = replace(block.feed_forward.routed_experts, activation_fn=activation)
    with pytest.raises(ValueError, match="SiTU-GLU"):
        replace(block, feed_forward=replace(block.feed_forward, routed_experts=experts))
    with pytest.raises(ValueError, match="native Mini grouped experts"):
        pre_w2_experts_config(experts)


@pytest.mark.parametrize("rows", [0, 6])
@pytest.mark.parametrize("frozen", [True, False])
def test_situ_sigmoid_uses_raw_gate_and_scores_are_applied_before_rounding(rows, frozen):
    config = _moe(MODEL_FLAVORS["Mini"], enable_ep=True)
    activation = config.routed_experts.activation_fn.build()
    assert type(activation) is SiTUGLU
    # Uneven expert counts [3, 0, 1, 0, 2], including two empty experts.
    offsets = torch.tensor([3, 3, 4, 4, 6], dtype=torch.int32).clamp_max(rows)
    gate = torch.tensor([-30.0, -5.0, -0.5, 1.0, 7.0, 40.0])[:rows, None]
    up = torch.tensor([-70.0, -15.0, 0.5, 5.0, 35.0, 90.0])[:rows, None]
    gate_up = torch.stack((gate, up), dim=1).bfloat16().requires_grad_()
    scores = torch.linspace(0.11, 1.73, 6)[:rows].requires_grad_(not frozen)
    g, u = gate_up.float().unbind(1)
    expected = (4 * torch.tanh(g / 4) * g.sigmoid()) * (25 * torch.tanh(u / 25))
    actual = activation(gate_up, offsets=offsets)
    weighted = weighted_situ(gate_up, scores)
    assert actual.dtype == weighted.dtype == gate_up.dtype
    assert torch.equal(actual, expected.bfloat16())
    reference = (expected * scores[:, None]).bfloat16()
    assert torch.equal(weighted, reference)
    params = (gate_up,) if frozen else (gate_up, scores)
    for result, target, inputs in ((actual, expected.bfloat16(), (gate_up,)), (weighted, reference, params)):
        grads = torch.autograd.grad(result.sum(), inputs)
        oracle = torch.autograd.grad(target.sum(), inputs, retain_graph=True)
        for observed, gradient in zip(grads, oracle, strict=True):
            torch.testing.assert_close(observed, gradient, rtol=0, atol=0)
            assert observed.isfinite().all()


@pytest.mark.parametrize("axis", ["tp", "pp", "cp", "dp_replicate", "ep", "dp_shard", "world_size"])
def test_parallelism_requires_the_validated_eight_rank_topology(axis):
    values = dict(dp_replicate=1, dp_shard=8, ep=8, tp=1, cp=1, pp=1, world_size=8)
    _check_parallelism(SimpleNamespace(**values))
    values[axis] *= 2
    with pytest.raises(ValueError, match="eight-rank"):
        _check_parallelism(SimpleNamespace(**values))


@pytest.mark.parametrize("wrong", ["scores", "ids", "map", "mask", "hidden"])
def test_route_input_contract_rejects_unverified_types(wrong):
    values = [
        torch.zeros((2, 2304), dtype=torch.bfloat16),
        torch.ones((2, 8)),
        torch.zeros((2, 8), dtype=torch.int64),
        torch.zeros((2, 128), dtype=torch.bool),
        torch.zeros(2, dtype=torch.bool),
    ]
    _validate_route_inputs(*values)
    index = ["hidden", "scores", "ids", "map", "mask"].index(wrong)
    values[index] = values[index].to(torch.float64)
    with pytest.raises(ValueError, match="native route tensors"):
        _validate_route_inputs(*values)


def test_fp32_single_rounding_matches_frozen_diagnostic_recipe():
    gen = torch.Generator().manual_seed(12)
    a = torch.randn(5, 2, 15, generator=gen).bfloat16().requires_grad_()
    scores = torch.rand(5, generator=gen).requires_grad_()
    gate, up = a.float().unbind(1)
    # W256's original private implementation computes in this order.
    prior = (
        (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(up / 25.0)) * scores[:, None]
    ).to(a.dtype)
    observed = weighted_situ(a, scores)
    assert torch.equal(observed, prior)
    old = torch.autograd.grad(prior.sum(), (a, scores))
    new = torch.autograd.grad(observed.sum(), (a, scores))
    assert all(torch.equal(x, y) for x, y in zip(old, new, strict=True))
