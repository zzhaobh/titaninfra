"""First effective matrix update under Grain recipes, with compact TorchTitan projections."""

from dataclasses import dataclass

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from torchtitan.distributed.fsdp import resolve_fsdp_mesh, resolve_sparse_fsdp_mesh
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.linear import GroupedLinear, Linear

from tests.test_preflight_grain import _GPT_OSS, _MATRIX_GRAIN, _matrix_grain
from titaninfra.engine._pretrain_helpers import _build_optimizer_config
from titaninfra.models.gpt_oss.moe import GptOssGroupedLinear
from titaninfra.optimizers._dist_muon_matrix import build_matrix_plan, build_qkv_plan


@dataclass(frozen=True)
class _CompactSpec:
    moe: bool
    gpt: bool

    def build(self):
        return _projections(moe=self.moe, gpt=self.gpt)


def _projections(*, moe, gpt):
    """Keep true projection types and a global threshold of 4096 elements."""
    model = nn.Module()
    model.tok_embeddings = nn.Embedding(96, 64)
    model.norm = nn.LayerNorm(64)
    model.lm_head = nn.Linear(64, 96, bias=False)
    if not moe:
        model.lm_head.weight = model.tok_embeddings.weight
    layer = nn.Module()
    model.layers = nn.ModuleList([layer])
    layer.attention = nn.Module()
    layer.attention.n_heads = 4
    layer.attention.n_kv_heads = 2
    layer.attention.head_dim = 16
    layer.attention.wqkv = nn.Linear(64, 128, bias=False)
    layer.attention.wo = nn.Linear(64, 64, bias=False)
    ff = layer.feed_forward = nn.Module()
    if moe:
        ff.router = nn.Module()
        ff.router.num_experts = 4
        ff.router.gate = nn.Linear(64, 4, bias=gpt)
        routed = ff.routed_experts = nn.Module()
        grouped = GptOssGroupedLinear if gpt else GroupedLinear
        routed.w13 = grouped.Config(group_size=4, in_features=64, out_features=48, num_linears=2).build()
        routed.w2 = grouped.Config(group_size=4, in_features=48, out_features=64).build()
    else:
        ff.w13 = Linear.Config(in_features=64, out_features=96, num_linears=2).build()
        ff.w2 = Linear.Config(in_features=96, out_features=64).build()
    return model


def _distribute(model, context, grads, *, invalid):
    dense, _ = resolve_fsdp_mesh(context)
    sparse, _ = resolve_sparse_fsdp_mesh(context)
    assert dense.mesh_dim_names == ("dp_shard",)
    for name, p in list(model.named_parameters()):
        mesh, placements = dense, [Shard(0)]
        if context.ep == 2 and ".routed_experts." in name:
            mesh = sparse
            assert mesh.mesh_dim_names in (("ep",), ("edp_shard", "ep"))
            placements = [Replicate()] * (mesh.ndim - 1) + [Shard(0)]
            if invalid and name.endswith("w13.weight"):
                placements[-1] = Shard(1)
        elif name.endswith("attention.wo.weight"):
            # Column shards have the same local numel as row shards. Identity
            # and complete logical shape must survive both placements.
            placements = [Shard(1) if context.ep > 1 else Shard(0)]
            if invalid and context.ep == 1:
                placements = [Replicate()]
        parent, _, field = name.rpartition(".")
        value = distribute_tensor(p.detach(), mesh, placements)
        setattr(model.get_submodule(parent), field, nn.Parameter(value))
        grads[name] = distribute_tensor(grads[name], mesh, placements)


def _full(tensor):
    value = tensor.detach()
    return value.full_tensor() if isinstance(value, DTensor) else value.clone()


def _step(case, *, context=None, invalid=False, saved_layout=None):
    name, dp, _ = case
    model_cfg, train = _matrix_grain(*case)
    # The CPU controls use the same AdamW moment policy on the local and sharded paths.
    train = train.model_copy(update={"optimizer": {"implementation": "for-loop"}})
    spec = _CompactSpec(moe=dp == 2, gpt=name == _GPT_OSS)
    cfg = _build_optimizer_config(train, [], model_cfg, spec, saved_matrix_layout=saved_layout)
    model = spec.build()
    if model_cfg.param_dtype == "bf16":
        model.bfloat16()
    resolved = build_matrix_plan(model) if saved_layout == "matrix" else build_qkv_plan(model)
    plan = resolved if saved_layout == "matrix" else resolved.matrix
    assert cfg.matrix_signature == resolved.signature()
    rng = torch.Generator().manual_seed(733)
    initial, grads = {}, {}
    for fqn, p in model.named_parameters():
        initial[fqn] = (torch.randn(p.shape, generator=rng) * 0.01).to(p.dtype)
        grads[fqn] = torch.randn(p.shape, generator=rng).to(p.dtype)
        p.detach().copy_(initial[fqn])
    if context is not None:
        _distribute(model, context, grads, invalid=invalid)
    if invalid:
        # A valid global inventory does not authorize invalid storage.
        assert build_matrix_plan(model).signature() == plan.signature()
        with pytest.raises(ValueError, match="storage|placement|Shard"):
            cfg.build(model_parts=[model], parallelism_context=context)
        return None

    opt = cfg.build(model_parts=[model], parallelism_context=context)
    assert opt.dist_muon_first_update is None
    for fqn, p in model.named_parameters():
        p.grad = grads[fqn]
    opt.step()
    records = {record["optimizer"]: record for record in opt.dist_muon_first_update}
    assert set(records) == {"DistMuon", "AdamW"}
    muon, adam = records["DistMuon"], records["AdamW"]
    assert (muon["lr"], muon["weight_decay"], muon["layout"]) == (0.01, 0.02, saved_layout or "qkv")
    assert (muon["ns_backend"], muon["compile_ns"], muon["ns_dtype"]) == ("titaninfra", False, "torch.bfloat16")
    assert (adam["lr"], adam["weight_decay"]) == (1e-4, 0.1)
    prefix = "layers.0.feed_forward." + ("routed_experts." if dp == 2 else "")
    assert set(muon["members"]) == {
        "layers.0.attention.wo.weight",
        "layers.0.attention.wqkv.weight",
        prefix + "w13.weight",
        prefix + "w2.weight",
    }
    assert set(adam["members"]) == set(initial) - set(muon["members"])

    result = {}
    for leaf in opt.optimizers:
        (group,) = leaf.param_groups
        for fqn, p in zip(group["param_names"], group["params"], strict=True):
            assert fqn not in result
            value = _full(p)
            assert torch.isfinite(value).all() and not torch.equal(value, initial[fqn]), fqn
            state = leaf.state[p]
            if fqn in plan.matrices:
                assert set(state) == {"momentum_buffer"}
            else:
                assert set(state) == {"exp_avg", "exp_avg_sq", "step"}
                assert state["step"].item() == 1
            result[fqn] = {"weight": value}
            for slot in sorted(state.keys() - {"step"}):
                moment = state[slot]
                assert moment.dtype == p.dtype and moment.shape == p.shape
                if context is not None:
                    assert moment.placements == p.placements and moment.device_mesh == p.device_mesh
                result[fqn][slot] = _full(moment)
    assert result.keys() == initial.keys()
    return result


def test_grain_dense_local_first_step_without_process_group():
    assert not dist.is_initialized()
    current = _step(_MATRIX_GRAIN[0])
    torch.testing.assert_close(current, _step(_MATRIX_GRAIN[0], saved_layout="qkv"))
    historical = _step(_MATRIX_GRAIN[0], saved_layout="matrix")
    projection = "layers.0.attention.wqkv.weight"
    assert not torch.equal(current[projection]["weight"], historical[projection]["weight"])
    for name in current.keys() - {projection}:
        torch.testing.assert_close(current[name], historical[name])
    assert not dist.is_initialized()


def test_grain_moe_first_step_reassembles_physical_parameters_and_slots(tmp_path):
    # Build references outside the process group. Identical initialized
    # parameters and gradients are regenerated independently on each rank.
    expected = {case: _step(case) for case in _MATRIX_GRAIN if case[1] == 2}
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "store").as_uri(), expected), nprocs=2)


def _worker(rank, store, expected):
    from unittest.mock import patch

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        for ep in (1, 2):
            ctx = ParallelismContext(
                dp_replicate=1, dp_shard=2, cp=1, tp=1, pp=1, ep=ep, world_size=2, enable_sequence_parallel=False
            )
            with patch("torchtitan.distributed.parallelism_context.device_type", "cpu"):
                ctx.build_mesh()
            with ctx.activate_spmd():
                for case, reference in expected.items():
                    if case[2] != ep:
                        continue
                    _step(case, context=ctx, invalid=True)
                    state = _step(case, context=ctx)
                    torch.testing.assert_close(state, reference)
    finally:
        dist.destroy_process_group()
