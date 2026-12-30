"""Tiny CPU updates through local decoder configs, adapters and native optimizer hooks.

Only grouped GEMM and the compiled Flex kernel use CPU references. This covers
model and optimizer semantics, not sharded execution or accelerator kernels.
"""

from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F
from torchtitan.components.loss import IGNORE_INDEX, CrossEntropyLoss
from torchtitan.components.optim import AdamW
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.aux_loss import AuxLoss
from torchtitan.models.common.moe import MoE

from tests.mtp_flex import cpu_flex_reference as cpu_flex_reference
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from titaninfra.models import load_model_spec
from titaninfra.models.deepseek_v3.flavors import _build_dsv3_layers
from titaninfra.models.gpt_oss.flavors import _make_gptoss_attn_config
from titaninfra.models.llama3.flavors import _build_llama3_layers
from titaninfra.optimizers.resume import OptimizersContainer

_DIM = 256
_VOCAB = 128
_LENGTH = 16


def _deepseek_layers(spec):
    # Retain both dense and sparse blocks, the native Q projection choice,
    # and all routing constraints (including top-8 over four of eight groups).
    sparse = spec.layers[-1]
    attention = sparse.attention
    moe = sparse.feed_forward
    router = moe.router
    shared = moe.shared_experts.w13.out_features // moe.routed_experts.w13.out_features
    return _build_dsv3_layers(
        n_layers=2,
        n_dense_layers=1,
        dim=_DIM,
        n_heads=2,
        q_lora_rank=64 if attention.q_lora_rank else 0,
        kv_lora_rank=64,
        qk_nope_head_dim=attention.qk_nope_head_dim,
        qk_rope_head_dim=attention.qk_rope_head_dim,
        v_head_dim=attention.v_head_dim,
        mscale=attention.mscale,
        dense_hidden_dim=256,
        moe_hidden_dim=64,
        num_experts=min(32, moe.num_experts),
        num_shared_experts=shared,
        router_top_k=router.top_k,
        router_score_func=router.score_func,
        router_num_expert_groups=router.num_expert_groups,
        router_num_limited_groups=router.num_limited_groups,
        router_route_scale=router.route_scale,
        router_route_norm=router.route_norm,
        norm_eps=sparse.ffn_norm.eps,
        mla_norm_eps=attention.kv_norm.eps,
        attn_backend="flex",
        rope=replace(attention.rope, max_context_length=_LENGTH),
        enable_sp=False,
        enable_ep=False,
    )


def _gpt_layers(spec):
    layers = []
    for index, layer in enumerate(spec.layers[:2]):
        # Shrink the window so a seven-token document actually crosses it.
        attn = layer.attention
        window = 4 if attn.sliding_window_size is not None else None
        attention = _make_gptoss_attn_config(
            dim=_DIM,
            layer_id=index,
            attn_backend="flex",
            n_heads=attn.n_heads // attn.n_kv_heads,
            n_kv_heads=1,
            head_dim=attn.head_dim,
            sliding_window_size=window,
            rope=attn.rope,
            enable_sp=False,
        )
        experts = layer.feed_forward.routed_experts
        experts = replace(experts, w13=replace(experts.w13, out_features=64), w2=replace(experts.w2, in_features=64))
        layers.append(
            replace(layer, attention=attention, feed_forward=replace(layer.feed_forward, routed_experts=experts))
        )
    assert [layer.attention.sliding_window_size for layer in layers] == [4, None]
    return layers


def _llama_layers(spec):
    if spec.dim == _DIM:
        return spec.layers[:1]
    # The 1B and 8B flavors use the same GQA ratio but differ in weight tying.
    attn = spec.layers[0].attention
    return _build_llama3_layers(
        n_layers=1,
        dim=_DIM,
        n_heads=8,
        n_kv_heads=8 * attn.n_kv_heads // attn.n_heads,
        hidden_dim=512,
        rope=replace(attn.rope, dim=_DIM // 8, max_context_length=_LENGTH),
        attn_backend="flex",
        enable_sp=False,
    )


def _tiny(family, flavor, build_layers):
    spec = load_model_spec(
        family,
        flavor,
        parallelism=ParallelismConfig(enable_sequence_parallel=False),
        attn_backend="flex",
        seq_len=_LENGTH,
    )
    assert spec._owner.__module__ == f"titaninfra.models.{family}.model"
    assert spec._owner.state_dict_adapter_cls.__module__ == f"titaninfra.models.{family}.state_dict_adapter"
    layers = build_layers(spec)
    assert all(type(layer) is type(spec.layers[0]) for layer in layers)
    return replace(
        spec,
        dim=_DIM,
        vocab_size=_VOCAB,
        max_context_length=_LENGTH,
        layers=layers,
        tok_embeddings=replace(spec.tok_embeddings, num_embeddings=_VOCAB, embedding_dim=_DIM),
        norm=replace(spec.norm, normalized_shape=_DIM),
        lm_head=replace(spec.lm_head, in_features=_DIM, out_features=_VOCAB),
    )


def _grouped_mm(rows, weights, *, offs):
    assert rows.device.type == weights.device.type == "cpu"
    assert len(offs) == len(weights) and int(offs[-1]) == len(rows)
    chunks = rows.tensor_split(offs[:-1].tolist())
    return torch.cat([chunk @ weight for chunk, weight in zip(chunks, weights, strict=True)])


def _build(spec, context):
    model = spec.build()
    model.init_states(buffer_device=torch.device("cpu"))
    assert (model.lm_head.weight is model.tok_embeddings.weight) == spec.enable_weight_tying
    config = OptimizersContainer.Config(
        optimizers=[AdamW.Config(pattern=".*", lr=1e-3, weight_decay=0.0, fused=False, foreach=False)]
    )
    optimizer = config.build(model_parts=[model], parallelism_context=context)
    model._register_optimizer_hooks(optimizer, [model], context)
    params = [param for opt in optimizer.optimizers for group in opt.param_groups for param in group["params"]]
    assert len(params) == len(set(params))
    assert set(params) == {param for param in model.parameters() if param.requires_grad}
    return model, optimizer


def _update(model, optimizer, context, step, witness_names):
    optimizer.zero_grad(set_to_none=True)
    tokens = torch.arange(_LENGTH) + 5 * step
    labels = tokens + 1
    # Two packed documents and two padding slots. Exclude document ends and
    # prompt positions from CE, and only padding from router accounting.
    padding = torch.arange(_LENGTH) >= 14
    labels[[0, 6, 7, 13, 14, 15]] = IGNORE_INDEX
    inputs, targets, kwargs, loss_kwargs = model.preprocess_inputs(
        {
            "input": tokens.masked_fill(padding, 0),
            "labels": labels,
            "positions": torch.arange(_LENGTH) % 7,
            "padding_mask": padding,
        },
        parallelism_context=context,
        parallelism=ParallelismConfig(enable_sequence_parallel=False),
        global_routing_token_counts=torch.tensor([14]),
    )
    probes = [model.get_parameter(name) for name in witness_names]
    before = [param.detach().clone() for param in probes]
    logits = model(inputs, **kwargs)
    assert logits.shape == (_LENGTH, _VOCAB) and torch.isfinite(logits).all()
    criterion = CrossEntropyLoss.Config(global_vocab_size=_VOCAB).build()
    loss, _ = criterion(logits, targets, global_loss_token_counts=torch.tensor(10), **loss_kwargs)
    torch.testing.assert_close(loss, F.cross_entropy(logits.float(), labels, ignore_index=IGNORE_INDEX))
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None and torch.isfinite(param.grad).all(), name
    for param in probes:
        assert param.grad.count_nonzero()
    deltas = []
    for moe in (module for module in model.modules() if isinstance(module, MoE)):
        if moe.expert_bias_E is not None:
            counts = moe.router.tokens_per_expert_E.float()
            assert counts.sum() == 14 * moe.router.top_k
            delta = moe.load_balance_coeff * torch.sign(counts.mean() - counts)
            deltas.append((moe, moe.expert_bias_E + (delta - delta.mean())))
        if moe.router.aux_loss is not None:
            assert moe.router.aux_loss.instance_acc > 0
    optimizer.step()
    for moe, expected in deltas:
        assert torch.equal(moe.expert_bias_E, expected)
        assert not moe.router.tokens_per_expert_E.count_nonzero()
    for module in model.modules():
        if isinstance(module, AuxLoss):
            assert module.instance_acc == 0
    (adam,) = optimizer.optimizers
    for param, previous in zip(probes, before, strict=True):
        assert not torch.equal(previous, param)
        assert adam.state[param]["step"].item() == step
        assert adam.state[param]["exp_avg"].count_nonzero()
        assert adam.state[param]["exp_avg_sq"].count_nonzero()
    return logits.detach(), loss.detach()


def _assert_state_matches(restored, resumed, model, opt):
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    actual, expected = resumed.state_dict(), opt.state_dict()
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(actual[key], value, rtol=0, atol=0, msg=key)
        else:
            assert actual[key] == value, key


@pytest.mark.parametrize(
    "family,flavor,build_layers,extra",
    [
        ("llama3", "debugmodel", _llama_layers, ("layers.0.feed_forward.w13.weight",)),
        ("llama3", "1B", _llama_layers, ("layers.0.attention.qkv_linear.wqkv.weight",)),
        ("llama3", "8B", _llama_layers, ("layers.0.attention.qkv_linear.wqkv.weight",)),
        (
            "deepseek_v3",
            "debugmodel",
            _deepseek_layers,
            (
                "layers.0.attention.wq.weight",
                "layers.1.feed_forward.routed_experts.w13.weight",
                "layers.1.feed_forward.shared_experts.w2.weight",
            ),
        ),
        (
            "deepseek_v3",
            "moonlight_16b_a3b",
            _deepseek_layers,
            ("layers.0.attention.wq.weight", "layers.1.feed_forward.router.gate.weight"),
        ),
        (
            "deepseek_v3",
            "236B",
            _deepseek_layers,
            ("layers.0.attention.wq_a.weight", "layers.1.feed_forward.router.gate.weight"),
        ),
        (
            "deepseek_v3",
            "671B",
            _deepseek_layers,
            (
                "layers.0.attention.wq_a.weight",
                "layers.0.attention.wq_b.weight",
                "layers.1.feed_forward.router.gate.weight",
                "layers.1.feed_forward.routed_experts.w2.weight",
            ),
        ),
        (
            "gpt_oss",
            "debugmodel",
            _gpt_layers,
            (
                "layers.0.attention.sinks",
                "layers.1.attention.sinks",
                "layers.0.feed_forward.router.gate.bias",
                "layers.1.feed_forward.routed_experts.w13.bias",
                "layers.1.feed_forward.routed_experts.w2.weight",
            ),
        ),
    ],
)
def test_native_decoder_update_and_resume(
    family, flavor, build_layers, extra, tmp_path, monkeypatch, mtp_mesh, cpu_flex_reference
):
    monkeypatch.setattr(torch, "_grouped_mm", _grouped_mm)
    # Two independent model builds must leave no global metrics in other tests.
    monkeypatch.setattr(AuxLoss, "_group_counts", defaultdict(int))
    monkeypatch.setattr(AuxLoss, "group_acc", {})
    context = SimpleNamespace(
        cp_enabled=False, ep_enabled=False, tp=1, spmd_dense_mesh=lambda: mtp_mesh, get_optional_mesh=lambda _: None
    )
    probes = ("lm_head.weight", "layers.0.attention.wo.weight", *extra)
    with torch.random.fork_rng(devices=[]), torch.compiler.set_stance("force_eager"):
        torch.random.default_generator.manual_seed(1187)
        spec = _tiny(family, flavor, build_layers)
        assert spec.enable_weight_tying == (flavor == "1B")
        model, opt = _build(spec, context)
        _update(model, opt, context, 1, probes)
        adapter = model.state_dict_adapter_cls(spec, None)
        hf = adapter.to_hf(model.state_dict())
        assert ("lm_head.weight" in hf) != spec.enable_weight_tying
        path = tmp_path / "update-1.pt"
        torch.save({"hf": hf, "optimizer": opt.state_dict()}, path)

        fresh = _tiny(family, flavor, build_layers)
        restored, resumed = _build(fresh, context)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        reader = restored.state_dict_adapter_cls(fresh, None)
        restored.load_state_dict(reader.from_hf(checkpoint["hf"]), strict=True)
        resumed.load_state_dict(checkpoint["optimizer"])
        assert (restored.lm_head.weight is restored.tok_embeddings.weight) == fresh.enable_weight_tying
        _assert_state_matches(restored, resumed, model, opt)
        expected = _update(model, opt, context, 2, probes)
        actual = _update(restored, resumed, context, 2, probes)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        _assert_state_matches(restored, resumed, model, opt)
