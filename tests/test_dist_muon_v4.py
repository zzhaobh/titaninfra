"""Reference checks for V4 hybrid Muon and explicit attention projection boundaries."""

import copy
import math
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import Shard, distribute_tensor
from torchtitan.components.optim import AdamW
from torchtitan.models.common.linear import GroupedLinear, Linear

from titaninfra.optimizers._dist_muon_heads import declared_head_blocks
from titaninfra.optimizers._dist_muon_v4 import (
    HYBRID_COEFFICIENTS,
    V4DistMuonContainer,
    build_v4_plan,
    hybrid_direction_,
)
from titaninfra.optimizers.dist_muon_core import matrix_coefficients, quintic_direction_


def _config(**options):
    return V4DistMuonContainer.Config(
        adamw=AdamW.Config(pattern=".*", lr=0.001, eps=1e-20, fused=False, foreach=False),
        muon_lr=0.025,
        **options,
    )


def _small():
    model = nn.Module()
    model.hc_head_fn = nn.Parameter(torch.empty(2, 8))
    model.hc_head_base = nn.Parameter(torch.zeros(2))
    model.hc_head_scale = nn.Parameter(torch.ones(1))
    block = nn.Module()
    model.layers = nn.ModuleList([block])
    block.dim, block.hc_mult = 4, 2
    for part in ("attn", "ffn"):
        setattr(block, f"hc_{part}_fn", nn.Parameter(torch.empty(8, 8)))
        setattr(block, f"hc_{part}_base", nn.Parameter(torch.zeros(8)))
        setattr(block, f"hc_{part}_scale", nn.Parameter(torch.ones(3)))
    attn = block.attention = nn.Module()
    attn.n_heads, attn.head_dim, attn.n_groups, attn.o_lora_rank = 3, 2, 3, 2
    attn.wq_b = nn.Linear(4, 6, bias=False)
    attn.wkv = nn.Linear(4, 2, bias=False)
    attn.wo_a = nn.Linear(2, 6, bias=False)
    attn.indexer = None
    routed = block.feed_forward = nn.Module()
    routed.router = nn.Module()
    routed.router.num_experts = 3
    routed.router.gate = nn.Linear(4, 3, bias=False)
    routed.router.register_buffer("tid2eid", torch.tensor([[2, 1]]))
    routed.routed_experts = nn.Module()
    routed.routed_experts.w13 = GroupedLinear.Config(group_size=3, in_features=4, out_features=5, num_linears=2).build()
    routed.routed_experts.w2 = GroupedLinear.Config(group_size=3, in_features=5, out_features=4).build()
    model.norm = nn.RMSNorm(4)
    model.tok_embeddings = nn.Embedding(7, 4)
    model.lm_head = nn.Linear(4, 7, bias=False)
    random = torch.Generator().manual_seed(604)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(generator=random)
    return model


def _reference(direction: torch.Tensor, rows: int) -> torch.Tensor:
    """One matrix at a time, with its smaller axis first, in the native BF16 operation order."""
    projected = []
    for matrix in direction.reshape(-1, rows, direction.shape[-1]):
        x = matrix.bfloat16().float()
        transposed = x.size(0) > x.size(1)
        if transposed:
            x = x.T
        if x.count_nonzero():
            x = (x / x.norm()).bfloat16()
        for i in range(10):
            a, b, c = (3.4445, -4.775, 2.0315) if i < 8 else (2.0, -1.5, 0.5)
            gram = x @ x.T
            x = a * x + (b * gram + c * (gram @ gram)) @ x
        projected.append(x.T if transposed else x)
    return torch.stack(projected).reshape_as(direction).float()


@pytest.mark.parametrize("size", [2, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_square_heads_and_mhc_follow_left_gram_bf16_rounding(size, dtype):
    # A diagonal input cannot distinguish left and right BF16 Gram products.
    x = torch.randn(3, size, size, generator=torch.Generator().manual_seed(604)).to(dtype)
    expected = _reference(x, size)
    hybrid_direction_(x)
    torch.testing.assert_close(x.float(), expected, atol=0, rtol=0)


def test_hybrid_coefficients_are_bound_to_the_recipe_and_zero_stays_zero():
    assert HYBRID_COEFFICIENTS == ((3.4445, -4.775, 2.0315),) * 8 + ((2.0, -1.5, 0.5),) * 2
    assert matrix_coefficients(10) != HYBRID_COEFFICIENTS
    matrix = torch.stack((torch.diag(torch.tensor([1.0, 0.5, 0.2])), torch.zeros(3, 3)))
    five = matrix.clone()
    quintic_direction_(five, steps=5)
    ten = matrix.clone()
    quintic_direction_(ten, steps=10)
    hybrid_direction_(matrix)
    torch.testing.assert_close(matrix[0], torch.eye(3), atol=0.02, rtol=0)
    assert matrix[1].count_nonzero() == 0
    assert not torch.equal(five, matrix)
    assert not torch.equal(ten, matrix)


def test_real_v4_projection_ownership_including_prediction_layer_and_legacy_placeholders():
    from titaninfra.models.deepseek_v4.config_registry import enable_mtp, model_registry

    with torch.device("meta"):
        spec = model_registry("debugmodel")
        legacy = spec.build()
        model = enable_mtp(spec).build()
    with pytest.raises(ValueError, match="inactive MTP"):
        build_v4_plan(legacy)
    plan = build_v4_plan(model)
    muon = set(plan.matrix.matrices)
    assert {
        "hc_head_fn",
        "layers.0.hc_attn_fn",
        "layers.0.hc_ffn_fn",
        "layers.1.feed_forward.router.gate.weight",
        "layers.1.feed_forward.shared_experts.w13.weight",
        "layers.1.feed_forward.routed_experts.w13.weight",
        "mtp.0.hc_head.hc_fn",
        "mtp.0.e_proj.weight",
        "mtp.0.h_proj.weight",
    } <= muon
    adam = {name for name, _ in plan.matrix.groups[("adamw", 1.0)]}
    assert {
        "tok_embeddings.weight",
        "lm_head.weight",
        "norm.weight",
        "hc_head_base",
        "hc_head_scale",
        "layers.0.hc_attn_base",
        "layers.0.hc_ffn_scale",
        "layers.0.attention.q_norm.weight",
        "mtp.0.hc_head.hc_base",
        "mtp.0.hc_head.hc_scale",
    } <= adam
    assert muon.isdisjoint(adam)
    assert not any("tid2eid" in name for name in muon | adam)
    assert plan.logical_rows["layers.0.attention.wq_b.weight"] == spec.layers[0].attention.head_dim


def test_v4_two_step_direction_rms_decay_and_raw_momentum_after_restart():
    model = _small()
    frozen = model.layers[0].attention.wkv.weight.requires_grad_(False)
    frozen_initial = frozen.clone()
    plan = build_v4_plan(model)
    cfg = _config(matrix_signature=plan.signature())
    optimizer = cfg.build(model_parts=[model])
    random = torch.Generator().manual_seed(54)
    probe = {
        "layers.0.attention.wq_b.weight": 2,
        "layers.0.attention.wo_a.weight": 2,
        "layers.0.feed_forward.routed_experts.w13.weight": 5,
        "layers.0.feed_forward.router.gate.weight": 3,
        "layers.0.hc_ffn_fn": 8,
    }
    params = dict(model.named_parameters())
    momentum = {key: torch.zeros_like(params[key]) for key in probe}
    restored = candidate = None
    for step in (1, 2):
        before = {name: params[name].detach().clone() for name in probe}
        for name, p in params.items():
            if p.requires_grad:
                p.grad = torch.randn(p.shape, generator=random)
                if candidate is not None:
                    candidate.get_parameter(name).grad = p.grad.clone()
        optimizer.step()
        state = optimizer.state_dict()
        for name, rows in probe.items():
            p = params[name]
            momentum[name] = 0.95 * momentum[name] + p.grad
            expected = _reference(p.grad + momentum[name] * 0.95, rows)
            scale = 0.18 * math.sqrt(max(rows, p.shape[-1]))
            applied = ((1 - 0.025 * 0.1) * before[name] - p.detach()) / 0.025
            torch.testing.assert_close(applied, expected * scale, atol=2e-5, rtol=1e-5)
            torch.testing.assert_close(applied.square().mean().sqrt(), expected.square().mean().sqrt() * scale)
            torch.testing.assert_close(state[f"state.{name}.momentum_buffer"], momentum[name])
        assert torch.equal(frozen, frozen_initial)
        if step == 1:
            candidate = copy.deepcopy(model)
            restored = cfg.build(model_parts=[candidate])
            restored.load_state_dict(copy.deepcopy(state))
        else:
            restored.step()
            for p, q in zip(candidate.parameters(), model.parameters(), strict=True):
                assert torch.equal(p, q)
            restored_state = restored.state_dict()
            assert restored_state.keys() == state.keys()
            for name, value in state.items():
                if isinstance(value, torch.Tensor):
                    assert torch.equal(restored_state[name], value), name
                else:
                    assert restored_state[name] == value, name
    assert optimizer.dist_muon_first_update[0]["local_kernels"] == ["_dist_muon_v4.hybrid_direction_"]


@pytest.mark.parametrize(
    "options",
    [
        {"muon_scale_factor": 0.2},
        {"muon_ns_steps": 5},
        {"muon_nesterov": False},
        {"muon_min_ndim_size": 4096},
        {"ns_backend": "torchtitan"},
    ],
)
def test_incompatible_hybrid_settings_rejected_before_build(options):
    with pytest.raises(ValueError, match="8\\+2"):
        _config(**options).build(model_parts=[_small()])


def test_v4_rejects_invalid_roles_and_incompatible_state():
    model = _small()
    plan = build_v4_plan(model)
    cfg = _config(matrix_signature=plan.signature())
    opt = cfg.build(model_parts=[model])
    state = opt.state_dict()
    state["titaninfra.dist_muon.matrix.v1"] = state.pop(opt._checkpoint_key)
    with pytest.raises(ValueError, match="recipe"):
        opt.load_state_dict(state)
    model.layers[0].attention.n_heads = 4
    with pytest.raises(ValueError, match="boundaries"):
        build_v4_plan(model)
    model.layers[0].attention.n_heads = 3
    model.layers[0].hc_attn_scale = nn.Parameter(torch.ones(2))
    with pytest.raises(ValueError, match="gating factors"):
        build_v4_plan(model)


@pytest.mark.parametrize("flavor", ["torchtitan_debugmodel", "Flash", "Pro"])
def test_released_attention_sinks_and_indexer_are_bound_from_actual_projections(flavor):
    from titaninfra.models.deepseek_v4.config_registry import model_registry

    with torch.device("meta"):
        model = model_registry(flavor).build()
    plan = build_v4_plan(model)
    assert not any(name.startswith("mtp.") for name in plan.matrix.matrices)
    assert "layers.0.attention.attn_sink.weight" in plan.matrix.matrices
    assert "layers.0.feed_forward.router.gate.weight" in plan.matrix.matrices
    csa = [(key, layer.attention) for key, layer in model.layers.items() if hasattr(layer.attention, "indexer")]
    assert csa
    key, attention = csa[0]
    prefix = f"layers.{key}.attention."
    assert plan.logical_rows[prefix + "indexer.wq_b.weight"] == attention.indexer.head_dim
    assert prefix + "compressor.ape" in plan.matrix.matrices
    assert prefix + "indexer.compressor.ape" in plan.matrix.matrices
    attention.inner_attention.aux_loss = None
    with pytest.raises(ValueError, match="auxiliary loss"):
        build_v4_plan(model)


def test_v4_shared_physical_projection_cannot_have_two_logical_partitions():
    model = _small()
    model.alias = model.layers[0].attention.wq_b
    with pytest.raises(ValueError, match="shared head widths"):
        build_v4_plan(model)


def test_generalized_blocks_keep_the_original_k3_heterogeneous_projection_boundaries():
    from tests.test_dist_muon_config import _k3_config_and_spec
    from titaninfra.optimizers.dist_muon import build_kimi_k3_dist_muon_layout

    config, spec = _k3_config_and_spec()
    _, layouts, _ = build_kimi_k3_dist_muon_layout(spec, config.to_torchtitan_parallelism_config())
    for depth in (0, 3):
        with torch.device("meta"):
            attention = spec.layers[depth].attention.build()
        projection_blocks = declared_head_blocks(attention)
        for key, blocks in projection_blocks.items():
            original = layouts[f"layers.{depth}.attention.{key}"]
            assert blocks.block_shard() == original.shardings_by_mesh_axis["dp_shard"]


@pytest.mark.parametrize("kv", [1, 3])
def test_declared_mha_gqa_fused_and_separate_preserve_shared_kv_heads(kv):
    from torchtitan.models.common.attention import QKVLinear

    attention = nn.Module()
    attention.n_heads, attention.n_kv_heads, attention.head_dim = 3, kv, 2
    for name, count in (("q_proj", 3), ("k_proj", kv), ("v_proj", kv)):
        setattr(attention, name, nn.Linear(5, count * 2))
    separate = declared_head_blocks(attention)
    assert [x.count for x in separate.values()] == [3, kv, kv]

    fused = QKVLinear.Config(
        n_heads=3,
        n_kv_heads=kv,
        head_dim=2,
        wqkv=Linear.Config(in_features=5, out_features=2 * (3 + 2 * kv)),
    ).build()
    attention.qkv_linear = fused
    packed = declared_head_blocks(attention)["qkv_linear.wqkv.weight"]
    data = fused.wqkv.weight.detach().clone()
    (heads,) = packed.views(data)
    assert heads.shape == (3 + 2 * kv, 2, 5)
    with pytest.raises(ValueError, match="complete"):
        packed.views(data[:-1])
    attention.n_kv_heads = 2
    with pytest.raises(ValueError, match="head counts"):
        declared_head_blocks(attention)


def test_logical_mla_kda_projections_preserve_heterogeneous_blocks():
    mla = nn.Module()
    mla.n_heads, mla.qk_nope_head_dim, mla.qk_rope_head_dim = 3, 4, 2
    mla.kv_lora_rank, mla.v_head_dim = 7, 3
    mla.wq_b, mla.wkv_a = nn.Linear(5, 18), nn.Linear(5, 9)
    mla.inner_attention = nn.Module()
    mla.inner_attention.wkv_b = nn.Linear(7, 21)
    layout = declared_head_blocks(mla)
    q = layout["wq_b.weight"]
    assert q.block_shard().block_sizes == (4, 2)
    assert layout["wkv_a.weight"].widths == (7, 2)
    assert layout["inner_attention.wkv_b.weight"].widths == (4, 3)
    value = mla.wq_b.weight.detach().clone()
    with torch.no_grad():
        expected = torch.stack(
            [
                torch.cat([_reference(chunk, chunk.shape[0]) for chunk in head.split((4, 2))])
                for head in value.reshape(3, 6, 5)
            ]
        )
        for block in q.views(value):
            hybrid_direction_(block)
        torch.testing.assert_close(value.view_as(expected), expected)

    kda = nn.Module()
    kda.n_heads, kda.head_dim = 3, 4
    for field in ("q_proj", "k_proj", "v_proj", "forget_b", "output_gate"):
        setattr(kda, field, nn.Linear(5, 12))
    assert {spec.widths for spec in declared_head_blocks(kda).values()} == {(4,)}
    kda.forget_b = nn.Linear(5, 8)
    with pytest.raises(ValueError, match="head boundaries"):
        declared_head_blocks(kda)


def _v4_distributed(rank, store):
    from torchtitan.distributed.fsdp import resolve_fsdp_mesh
    from torchtitan.distributed.parallelism_context import ParallelismContext

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        context = ParallelismContext(
            dp_replicate=1, dp_shard=2, cp=1, tp=1, pp=1, ep=1, world_size=2, enable_sequence_parallel=False
        )
        with patch("torchtitan.distributed.parallelism_context.device_type", "cpu"):
            context.build_mesh()
        mesh, _ = resolve_fsdp_mesh(context)
        assert mesh.device_type == "cpu"
        model = _small()
        plan = build_v4_plan(model)
        random = torch.Generator().manual_seed(72)
        expected = {}
        gradients = {}
        for name, p in list(model.named_parameters()):
            grad = torch.randn(p.shape, generator=random)
            if name in plan.matrix.matrices:
                rows = plan.logical_rows.get(name, p.shape[-2])
                direction = _reference(grad + 0.95 * grad, rows)
                expected[name] = (1 - 0.025 * 0.1) * p.detach() - (
                    0.025 * 0.18 * math.sqrt(max(rows, p.shape[-1])) * direction
                )
            else:
                p.requires_grad_(False)
                continue
            # Three heads split over two ranks: each rank owns half of the middle
            # head. Packed experts instead exercise matrix-row redistribution.
            dim = 1 if name.endswith("wo_a.weight") else (p.ndim - 2)
            placements = [Shard(dim)]
            parent, _, field = name.rpartition(".")
            setattr(model.get_submodule(parent), field, nn.Parameter(distribute_tensor(p.detach(), mesh, placements)))
            gradients[name] = distribute_tensor(grad, mesh, placements)
        opt = _config().build(model_parts=[model], parallelism_context=context)
        for name, grad in gradients.items():
            model.get_parameter(name).grad = grad
        opt.step()
        for name, ref in expected.items():
            torch.testing.assert_close(model.get_parameter(name).full_tensor(), ref)
    finally:
        dist.destroy_process_group()


def test_v4_split_heads_and_experts_match_independent_unsharded_update(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    torch.multiprocessing.spawn(_v4_distributed, args=((tmp_path / "store").as_uri(),), nprocs=2)
