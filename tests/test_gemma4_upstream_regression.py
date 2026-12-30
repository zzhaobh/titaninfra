"""Regression tests for gemma4's upstream validation and device-buffer contracts."""

from __future__ import annotations

import dataclasses
import math

import pytest

pytest.importorskip("torchtitan")

import torch  # noqa: E402
from torchtitan.config.parallelism import ParallelismConfig  # noqa: E402
from torchtitan.config.validation import _validate_declared_parallel_axes  # noqa: E402

from titaninfra.models.gemma4 import _make_gemma4_model, gemma4_configs, model_registry  # noqa: E402


@pytest.mark.parametrize(
    ("ep", "dp_replicate", "dp_shard"),
    [
        (1, 2, 2),
        (2, 2, 1),
        (2, 1, 2),
    ],
)
def test_declared_parallel_axes_match_runtime_ep(ep, dp_replicate, dp_shard):
    """Expert layouts must pass the same upstream validator as common MoE layouts."""
    parallelism = ParallelismConfig(
        expert_parallel_degree=ep,
        data_parallel_replicate_degree=dp_replicate,
        data_parallel_shard_degree=dp_shard,
    )
    config = model_registry("debugmodel", parallelism=parallelism)

    _validate_declared_parallel_axes(config, parallelism)


def test_ep_config_alignment_does_not_rename_runtime_experts():
    """The upstream config contract must not alter checkpoint-producing module names."""
    parallelism = ParallelismConfig(
        expert_parallel_degree=2,
        data_parallel_replicate_degree=1,
        data_parallel_shard_degree=2,
    )
    config = model_registry("debugmodel", parallelism=parallelism)
    with torch.device("meta"):
        model = config.build()

    moe = model.layers["0"].moe
    assert hasattr(moe, "experts")
    assert not hasattr(moe, "routed_experts")
    assert moe.experts.w1 is not None


@pytest.mark.parametrize("embed_scale", [16.0, math.sqrt(2816)])
def test_embed_scale_materializes_as_nonpersistent_device_buffer(embed_scale):
    """The HF-rounded normalizer must not require a host-to-device copy in forward."""
    config = dataclasses.replace(gemma4_configs["debugmodel"], embed_scale=embed_scale)
    with torch.device("meta"):
        model = config.build()

    assert isinstance(model.embed_scale, torch.Tensor)
    model._init_self_buffers(buffer_device=torch.device("cpu"))

    assert model.embed_scale.device.type == "cpu"
    assert "embed_scale" in dict(model.named_buffers())
    assert "embed_scale" not in model.state_dict()

    h = torch.randn(8, dtype=torch.bfloat16)
    hf_scaled = h * torch.tensor(config.embed_scale, dtype=h.dtype)
    buffer_scaled = h * model.embed_scale.to(dtype=h.dtype)
    assert torch.equal(buffer_scaled, hf_scaled)


def _small_config():
    return _make_gemma4_model(
        dim=8,
        vocab_size=16,
        layer_types=["full_attention"],
        n_heads=2,
        sliding_n_kv_heads=2,
        sliding_head_dim=4,
        full_n_kv_heads=1,
        full_head_dim=4,
        full_rope_dim=2,
        mlp_hidden_dim=12,
        moe_hidden_dim=6,
        num_experts=4,
        top_k=2,
        max_seq_len=32,
    )


@pytest.mark.parametrize("cap", [0.0, 1.75, 30.0])
def test_softcap_applies_once_to_logits_with_direct_or_chunked_projection(cap):
    # Isolate the embedding, final norm and tied output path from attention.
    config = dataclasses.replace(_small_config(), layers=[], final_logit_softcapping=cap)
    model = config.build()
    assert model.lm_head.weight is model.tok_embeddings.weight
    assert set(model.lm_head.state_dict()) == {"weight"}
    with torch.no_grad():
        model.lm_head.weight.copy_(torch.linspace(-4, 4, 128).view(16, 8))
    tokens = torch.tensor([0, 4, 12, 15])
    full = model(tokens)
    model._skip_lm_head = True
    hidden = model(tokens)
    assert hidden.shape == (4, 8)
    raw = torch.nn.functional.linear(hidden, model.lm_head.weight)
    expected = cap * torch.tanh(raw / cap) if cap else raw
    chunked = torch.cat([model.lm_head(part) for part in hidden.chunk(2)])
    torch.testing.assert_close(full, expected)
    torch.testing.assert_close(chunked, expected)
    (direct_grad,) = torch.autograd.grad(full.sum(), model.lm_head.weight)
    (chunked_grad,) = torch.autograd.grad(chunked.sum(), model.lm_head.weight)
    torch.testing.assert_close(direct_grad, chunked_grad)
    # Stages without a vocabulary projection must return uncapped residuals.
    model._skip_lm_head = False
    model.lm_head = None
    assert torch.equal(model(tokens), hidden)


@pytest.mark.parametrize("frozen", [True, False])
def test_router_normalizes_hidden_before_selection_and_scales_after_topk(frozen):
    router = _small_config().layers[0].moe.router.build()
    assert not list(router.norm.parameters())
    with torch.no_grad():
        router.proj.weight.copy_(torch.eye(4, 8))
        router.scale.copy_(torch.linspace(0.5, 1.5, 8))
        router.per_expert_scale.copy_(torch.tensor([0.5, 1.5, 2.0, 10.0]))
    router.requires_grad_(not frozen)
    inputs = torch.tensor([[5.0, 3, 1, -1, 0, 0, 0, 0], [4.0, 1, 3, -1, 1, 2, 3, 4]], requires_grad=True)
    scores, ids, counts, mask = router(inputs)
    normalized = inputs / torch.sqrt(inputs.square().mean(-1, keepdim=True) + 1e-6)
    logits = ((normalized * router.scale) @ router.proj.weight.T) / math.sqrt(8)
    probs = logits.softmax(-1)
    selected = probs.gather(1, ids)
    expected = (selected / selected.sum(1, keepdim=True)) * router.per_expert_scale[ids]
    assert torch.equal(ids.sort(1).values, torch.tensor([[0, 1], [0, 2]]))
    assert torch.equal(counts, torch.tensor([2.0, 1.0, 1.0, 0.0]))
    assert torch.equal(mask, torch.zeros_like(mask).scatter_(1, ids, True))
    torch.testing.assert_close(scores, expected)
    params = (inputs,) if frozen else (inputs, *router.parameters())
    actual_grads = torch.autograd.grad(scores.sum(), params)
    expected_grads = torch.autograd.grad(expected.sum(), params)
    for actual, reference in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, reference)
    assert actual_grads[0].abs().sum() > 0


def test_branch_norms_are_independent_and_required():
    config = _small_config().layers[0]
    block = config.build()
    assert block.post_feedforward_layernorm_1.weight is not block.post_feedforward_layernorm_2.weight
    for key in ("post_feedforward_layernorm_1", "post_feedforward_layernorm_2", "post_feedforward_layernorm"):
        with pytest.raises(ValueError, match="dense, routed and combined"):
            dataclasses.replace(config, **{key: None})
    with pytest.raises(ValueError, match="one scale per expert"):
        dataclasses.replace(config.moe.router, top_k=5)


@torch.no_grad()
def test_dense_and_routed_outputs_are_normalized_before_their_sum(monkeypatch):
    from torchtitan.models.common.moe.token_dispatcher import LocalTokenDispatcher

    cfg = _small_config().layers[0]
    cfg.moe.routed_experts.use_grouped_mm = False
    cfg.moe.routed_experts.token_dispatcher = LocalTokenDispatcher.Config(num_experts=4, top_k=2)
    block = cfg.build()
    # Isolate the parallel MLP/MoE residual from attention. Exercise real
    # routing, the local dispatcher, GELU experts and both output scales.
    monkeypatch.setattr(block.attention, "forward", lambda hidden, *_: torch.zeros_like(hidden))
    gen = torch.Generator().manual_seed(123)
    for weight in block.parameters():
        weight.uniform_(0.1, 1.5, generator=gen)
    residual = torch.randn(3, 8, generator=gen)
    dense = block.feed_forward(block.pre_feedforward_layernorm(residual))
    routed = block.moe(residual, block.pre_feedforward_layernorm_2(residual))

    def rms(x, scale):
        return torch.nn.functional.rms_norm(x, (8,), scale, eps=1e-6)

    joined = rms(dense, block.post_feedforward_layernorm_1.weight) + rms(
        routed, block.post_feedforward_layernorm_2.weight
    )
    expected = (residual + rms(joined, block.post_feedforward_layernorm.weight)) * block.layer_scalar
    actual = block(residual, {"full": None}, None)
    torch.testing.assert_close(actual, expected)
