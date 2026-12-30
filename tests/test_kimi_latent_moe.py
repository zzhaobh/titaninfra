"""CPU checks for the Kimi latent branch, native quantile balancing and SiTU-GLU."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


def _latent_config():
    from titaninfra.models.kimi_k3.flavors import _latent_moe_config

    return _latent_moe_config(
        dim=4,
        latent_dim=3,
        expert_hidden_dim=5,
        num_experts=4,
        top_k=2,
        num_shared_experts=1,
        enable_sp=False,
        enable_ep=False,
    )


def _situ(gate_up):
    gate, up = gate_up.float().unbind(-2)
    saturated_gate = 4 * torch.tanh(gate / 4)
    saturated_up = 25 * torch.tanh(up / 25)
    return (saturated_gate * gate.sigmoid() * saturated_up).to(gate_up.dtype)


def test_situ_is_shared_across_dense_shared_routed_and_recurrent_experts():
    from torchtitan.models.common import SiTUGLU
    from torchtitan.models.common.moe import QuantileBalancedTopKRouter

    from titaninfra.models import inkling2, kimi_k3, kimi_k3_1

    for family in (kimi_k3, kimi_k3_1):
        cfg = family.model_registry("debugmodel")
        activations = [cfg.layers[0].feed_forward.activation_fn]
        for layer in cfg.layers[1:]:
            moe = layer.feed_forward
            assert isinstance(moe.router, QuantileBalancedTopKRouter.Config)
            assert moe.load_balance_coeff is None
            activations.extend([moe.shared_experts.activation_fn, moe.routed_experts.activation_fn])
        for fn in activations:
            assert type(fn) is SiTUGLU.Config
            assert (fn.beta, fn.linear_beta) == (4.0, 25.0)
    for flavor in ("debug-mini", "debug-small"):
        for layer in inkling2.model_registry(flavor).layers:
            fn = layer.feed_forward.routed_experts.activation_fn
            assert type(fn) is SiTUGLU.Config
            assert (fn.beta, fn.linear_beta) == (4.0, 25.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows", [0, 1])
def test_situ_uses_the_raw_sigmoid_and_one_output_cast(dtype, rows):
    activation = _latent_config().routed_experts.activation_fn.build()
    gate_up = torch.tensor([[[-80, -8, -1, 0.5, 9, 90], [170, 7.5, -1, 70, -150, -3]]], dtype=dtype)[
        :rows
    ].requires_grad_()
    actual = activation(gate_up)
    expected = _situ(gate_up)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), gate_up)[0],
        torch.autograd.grad(expected.sum(), gate_up)[0],
    )


def _grouped_mm_cpu(inputs, weights, *, offs):
    """Only replace the accelerator GEMM. Leave dispatch, scores and activations native."""
    rows = inputs.split(offs.diff(prepend=offs.new_zeros(1)).tolist())
    return torch.cat([(x.float() @ w.float()).to(x.dtype) for x, w in zip(rows, weights, strict=True)])


def _latent_reference(moe, x):
    scores = F.linear(x, moe.router.gate.weight).sigmoid()
    indices = (scores + moe.expert_bias_E).topk(2, dim=-1).indices
    weights = F.normalize(scores.gather(-1, indices), p=1, dim=-1)
    latent = F.linear(x, moe.routed_down.weight)
    routed = []
    for token, ids in enumerate(indices.tolist()):
        terms = []
        for slot, expert in enumerate(ids):
            w13 = moe.routed_experts.w13.weight[expert].bfloat16()
            w2 = moe.routed_experts.w2.weight[expert].bfloat16()
            # Dispatch copies each FP32 latent into its selected routes before
            # W13 casts. Each route's BF16 gradient therefore returns to FP32
            # before the gradients for a repeated token are added.
            route_input = latent[token].bfloat16()
            pair = (w13.float() @ route_input.float()).bfloat16()
            result = F.linear(_situ(pair).float(), w2.float()).bfloat16()
            terms.append(result.float() * weights[token, slot])
        routed.append(terms[0] + terms[1])
    combined = torch.stack(routed)
    normalized = F.rms_norm(combined, (3,), moe.routed_norm.weight, eps=1e-5)
    up = F.linear(normalized, moe.routed_up.weight)
    shared = moe.shared_experts
    pair = F.linear(x, shared.w13.weight.flatten(0, 1)).unflatten(-1, (2, -1))
    return up + F.linear(_situ(pair), shared.w2.weight)


@pytest.mark.parametrize("frozen", [False, True])
def test_weighted_routed_sum_is_normalized_before_up_and_shared_add(monkeypatch, frozen):
    monkeypatch.setattr(torch, "_grouped_mm", _grouped_mm_cpu)
    config = _latent_config()
    config = replace(config, router=replace(config.router, freeze_gate=frozen), freeze_expert_bias=frozen)
    moe = config.build()
    generator = torch.Generator().manual_seed(214)
    with torch.no_grad():
        for param in moe.parameters():
            param.normal_(std=0.35, generator=generator)
        moe.router.gate.weight.copy_(torch.eye(4))
        moe.expert_bias_E.copy_(torch.tensor([0.0, 0.0, 0.45, 0.0]))
    x = torch.tensor(
        [[2, 1, 0, -3], [1, 0.5, 0.2, -3], [0, 3, 2, -4], [2, 1, 0, -3]],
        requires_grad=True,
    )
    actual = moe(x, padding_mask_T=torch.tensor([False, False, False, True]))
    expected = _latent_reference(moe, x)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert moe.router.tokens_per_expert_E.tolist() == [2, 1, 3, 0]
    assert moe.router.quantile_balancer.required_bias_histogram_EB.sum(-1).tolist() == [3] * 4
    assert moe.expert_bias_E.dtype == torch.float32
    assert moe.router.gate.weight.requires_grad is (not frozen)
    grads = [x, moe.routed_down.weight, moe.routed_norm.weight, moe.routed_up.weight, moe.shared_experts.w13.weight]
    if not frozen:
        grads.append(moe.router.gate.weight)
    actual_grads = torch.autograd.grad(actual[:3].square().sum(), grads)
    reference_grads = torch.autograd.grad(expected[:3].square().sum(), grads)
    for observed, reference in zip(actual_grads, reference_grads, strict=True):
        torch.testing.assert_close(observed, reference, atol=1e-5, rtol=2e-5)


@pytest.mark.parametrize("frozen", [False, True])
def test_quantile_hook_uses_one_bias_update_or_preserves_frozen_state(frozen):
    from titaninfra.models.kimi_k3.model import KimiK3Model

    cfg = _latent_config()
    with pytest.raises(ValueError, match="cannot combine sign-based and quantile"):
        replace(cfg, load_balance_coeff=1e-3).build()

    moe = replace(cfg, freeze_expert_bias=frozen).build()
    counts = torch.tensor([[2, 1, 1, 0], [0, 1, 2, 1], [0, 0, 0, 4], [0, 4, 0, 0]])
    hist = moe.router.quantile_balancer.required_bias_histogram_EB
    hist[:, :4].copy_(counts)
    moe.router.tokens_per_expert_E.copy_(torch.tensor([3, 2, 3, 0]))
    prior = torch.tensor([-0.1, 0.2, -0.3, 0.2])
    moe.expert_bias_E.copy_(prior)
    hooks = []
    optimizer = SimpleNamespace(register_step_pre_hook=hooks.append)
    context = SimpleNamespace(ep_enabled=False, get_optional_mesh=lambda name: None)
    KimiK3Model._register_optimizer_hooks(optimizer, [moe], context)
    # One auxiliary-loss reset in both cases, plus a single update for active biases.
    assert len(hooks) == (1 if frozen else 2)
    for hook in hooks:
        hook()
    if frozen:
        torch.testing.assert_close(moe.expert_bias_E, prior)
        return
    positions = torch.tensor([1.0, 2.5, 3.5, 1.5])
    expected = (positions - positions.mean()) * (2.5 / hist.shape[1])
    torch.testing.assert_close(moe.expert_bias_E, expected)
    assert hist.count_nonzero() == 0
    assert moe.router.tokens_per_expert_E.count_nonzero() == 0


def test_all_dummy_batch_does_not_corrupt_quantile_bias():
    moe = _latent_config().build()
    prior = torch.tensor([-0.125, 0.25, -0.375, 0.25])
    balancer = moe.router.quantile_balancer
    balancer.observe(torch.ones(3, 4), torch.zeros(3, 1), prior, torch.ones(3, dtype=torch.bool))
    hist = balancer.required_bias_histogram_EB
    assert hist.count_nonzero() == 0
    actual = balancer.estimate_expert_bias(hist, prior)
    torch.testing.assert_close(actual, prior, rtol=0, atol=0)


@pytest.mark.parametrize("tied", [False, True])
def test_hybrid_estimate_counts_only_active_experts_and_full_attention(tied):
    from titaninfra.models._tt_compat import get_moe_model_nparams_and_flops, resolve_max_context_length
    from titaninfra.models.kimi_k3 import model_registry

    config = model_registry("debugmodel", seq_len=64)
    assert resolve_max_context_length(config) == 64
    assert sum(layer.attention.inner_attention.is_full_attention for layer in config.layers) == 5
    model = torch.nn.Module()
    model.feed_forward = _latent_config().build()
    model.vision_encoder = torch.nn.Linear(5, 4)
    model.tok_embeddings = torch.nn.Embedding(32, 4)
    model.lm_head = torch.nn.Linear(4, 32, bias=False)
    if tied:
        model.lm_head.weight = model.tok_embeddings.weight

    total = sum(p.numel() for p in model.parameters())
    routed = sum(p.numel() for p in model.feed_forward.routed_experts.parameters())
    vision = sum(p.numel() for p in model.vision_encoder.parameters())
    active = total - vision - routed // 2 - (0 if tied else 32 * 4)
    assert get_moe_model_nparams_and_flops(config, model, 4, 64, 64) == (total, 6 * active + 6 * 5 * 4 * 64 * 64)

    attention = SimpleNamespace(rope=SimpleNamespace(max_context_length=128))
    assert resolve_max_context_length(SimpleNamespace(first_full_attention=attention)) == 128
    assert resolve_max_context_length(SimpleNamespace(first_attention=attention)) == 128
