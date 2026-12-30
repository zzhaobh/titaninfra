"""Exercise the QKV optimizer against complete, independently specified head matrices."""

import inspect
import json
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.tensor import DTensor, Shard, distribute_tensor
from torchtitan.components.optim import AdamW
from torchtitan.distributed.flex_shard.dist_muon import DistMuon as NativeDistMuon
from torchtitan.distributed.fsdp import resolve_fsdp_mesh
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.linear import GroupedLinear

from tests.test_dist_muon_core import _matrix_config, _reference_matrix_update
from tests.test_dist_muon_heads import _grouped
from tests.test_dist_muon_partition_recovery import (
    _check_transport,
    _check_update,
    _distribute,
    _gradient,
    _snapshot,
)
from tests.test_muon_structural_boundaries import _separate
from titaninfra.optimizers._dist_muon_matrix import build_qkv_plan, qkv_head_blocks
from titaninfra.optimizers.dist_muon_container import QKVDistMuonContainer

_QKV = "titaninfra.dist_muon.qkv.v1"
_MATRIX = "titaninfra.dist_muon.matrix.v1"


def _config(model, *, threshold=1):
    plan = build_qkv_plan(model, muon_min_ndim_size=threshold)
    return QKVDistMuonContainer.Config(
        adamw=AdamW.Config(pattern=".*", lr=0.003, weight_decay=0.125, fused=False, foreach=False),
        muon_lr=0.02,
        muon_momentum=0.75,
        muon_ns_steps=2,
        muon_weight_decay=0.25,
        muon_min_ndim_size=threshold,
        matrix_signature=plan.signature(),
    )


def _mixed():
    """Odd MQA query count, a shorter V, a fused GQA and an ordinary projection."""
    model = nn.Module()
    model.direct = _separate(heads=5, kv=1, width=4)
    model.direct.v_head_dim = 3
    model.direct.wv = nn.Linear(11, 3, bias=False)
    model.fused = _grouped(3).build()
    model.fused.wo.requires_grad_(False)
    model.projection = nn.Linear(11, 7, bias=False)
    model.norm = nn.RMSNorm(11)
    # These shapes come from the fixture's declarations, never from the optimizer.
    shapes = {
        "direct.wq.weight": (5, 4, 11),
        "direct.wk.weight": (1, 4, 11),
        "direct.wv.weight": (1, 3, 11),
        "fused.qkv_linear.wqkv.weight": (12, 4, 24),
        "projection.weight": (7, 11),
    }
    return model, shapes


def _reference(weight, gradient, momentum, shape, *, lr=0.02):
    new, state = _reference_matrix_update(
        weight.reshape(shape), gradient.reshape(shape), momentum.reshape(shape), lr=lr
    )
    return new.view_as(weight), state.view_as(weight)


def test_direct_and_fused_updates_use_head_norms_logical_lr_and_physical_momentum():
    model, shapes = _mixed()
    model.experts = GroupedLinear.Config(group_size=3, in_features=11, out_features=7, num_linears=2).build()
    shapes["experts.weight"] = (3, 2, 7, 11)
    params = dict(model.named_parameters())
    for name, p in params.items():
        p.detach().copy_(_gradient(name, p.shape, 0))
    opt = _config(model).build(model_parts=[model])
    muon, adam = opt.optimizers
    expected = {name: p.detach().clone() for name, p in params.items()}
    momentum = {name: torch.zeros_like(params[name]) for name in shapes}
    norm = expected["norm.weight"]
    oracle = torch.optim.AdamW([norm], lr=0.003, weight_decay=0.125, betas=(0.9, 0.95), fused=False, foreach=False)
    for step, lr in enumerate((0.02, 0.005), 1):
        muon.param_groups[0]["lr"] = lr
        for name, p in params.items():
            p.grad = _gradient(name, p.shape, step)  # Includes a stale gradient on the frozen output.
        norm.grad = params["norm.weight"].grad.clone()
        oracle.step()
        for name, shape in shapes.items():
            expected[name], momentum[name] = _reference(expected[name], params[name].grad, momentum[name], shape, lr=lr)
        opt.step()
        state = opt.state_dict()
        assert _QKV in state and _MATRIX not in state
        assert not any("fused.wo." in key for key in state)
        for name, p in params.items():
            torch.testing.assert_close(p, expected[name], msg=lambda msg, key=name: f"{key}: {msg}")
        for name, value in momentum.items():
            torch.testing.assert_close(state[f"state.{name}.momentum_buffer"], value, rtol=0, atol=0)
            assert state[f"param_groups.{name}.lr"] == lr
        for field in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(state[f"state.norm.weight.{field}"], oracle.state[norm][field])
    assert adam.param_groups[0]["lr"] == 0.003
    main, other = opt.dist_muon_first_update
    assert main["layout"] == "qkv" and main["members"] == tuple(sorted(shapes))
    assert main["lr"] == 0.02 and other["lr"] == 0.003
    assert other["optimizer"] == "AdamW" and other["members"] == ("norm.weight",)


@pytest.mark.parametrize("kv", [1, 2, 3, 6])
def test_masked_gradient_moves_only_the_selected_fused_key_in_the_known_direction(kv):
    model = _grouped(kv).build()
    model.wo.requires_grad_(False)
    opt = _config(model).build(model_parts=[model])
    weight = model.qkv_linear.wqkv.weight
    weight.detach().zero_()
    # [KV group, queries per group + key + value, width, input].
    key = (kv - 1) * (6 // kv + 2) + 6 // kv
    weight.grad = torch.zeros_like(weight)
    weight.grad.view(-1, 4, 24)[key, 1, 3] = -1
    opt.step()
    heads = weight.view(-1, 4, 24)
    assert heads.nonzero().tolist() == [[key, 1, 3]]
    # A negative unit direction has a scalar Gram product. The LR scale
    # uses the 4x24 key even when the packed projection is 72x24.
    x = torch.tensor(-1.0, dtype=torch.bfloat16)
    for a, b, c in ((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377)):
        gram = x * x
        x = a * x + x * (b * gram + c * (gram * gram))
    assert heads[key, 1, 3] > 0
    torch.testing.assert_close(heads[key, 1, 3], -0.02 * 0.2 * 24**0.5 * x.float())


def test_threshold_and_repeated_attention_leave_frozen_keys_unowned():
    model = _separate(heads=5, kv=1)
    model.wk.weight.requires_grad_(False)
    # Expose a repeated attention visit, not a whole-matrix use of the query.
    repeated = nn.ModuleList([model, model])
    opt = _config(repeated, threshold=100).build(model_parts=[repeated])
    for p in repeated.parameters():
        p.grad = torch.ones_like(p)
    before = model.wk.weight.detach().clone()
    opt.step()
    muon, adam = opt.dist_muon_first_update
    assert muon["members"] == ("0.wq.weight",)
    assert adam["members"] == ("0.wv.weight",)
    state = opt.state_dict()
    assert torch.equal(model.wk.weight, before)
    assert not any(".wk." in name or ".1." in name for name in state)
    assert "state.0.wv.weight.exp_avg_sq" in state


def test_no_partial_step_or_stale_binding_on_missing_or_repartitioned_heads():
    model = _separate()
    cfg = _config(model)
    opt = cfg.build(model_parts=[model])
    before = deepcopy(model.state_dict())
    model.wk.weight.grad = torch.ones_like(model.wk.weight)
    model.wq.weight.grad = torch.ones_like(model.wq.weight)
    with pytest.raises(RuntimeError, match=r"wv\.weight.*gradient"):
        opt.step()
    torch.testing.assert_close(model.state_dict(), before, rtol=0, atol=0)
    assert all(not leaf.state for leaf in opt.optimizers)
    with pytest.raises(ValueError, match="signature|pre-sharding"):
        cfg.build(model_parts=[_separate(heads=3, kv=1, width=8)])
    with pytest.raises(ValueError, match="layer_lr_overrides"):
        replace(cfg, layer_lr_overrides={"wq": 0.5}).build(model_parts=[model])
    model.requires_grad_(False)
    model.dense = nn.Linear(11, 7, bias=False)
    with pytest.raises(ValueError, match="trainable QKV"):
        _config(model).build(model_parts=[model])


def test_recovery_rejects_legacy_layout_both_ways_changed_partition_and_partial_momentum():
    model = _separate()
    old = _matrix_config().build(model_parts=[model])
    new = _config(model).build(model_parts=[model])
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    new.step()
    saved = deepcopy(new.state_dict())
    legacy = deepcopy(old.state_dict())
    assert _MATRIX in legacy and _QKV not in legacy
    assert _QKV in saved and _MATRIX not in saved
    other = _separate(heads=3, kv=1, width=8)
    different = _config(other).build(model_parts=[other])
    for target, foreign in ((old, saved), (new, legacy), (different, saved)):
        with pytest.raises(ValueError, match="checkpoint"):
            target.load_state_dict(foreign)
    key = "state.wq.weight.momentum_buffer"
    with pytest.raises(ValueError, match="momentum"):
        new.load_state_dict(saved | {key: saved[key][:4]})
    torch.testing.assert_close(new.state_dict()[key], saved[key], rtol=0, atol=0)


def test_live_rate_must_match_before_replaying_each_physical_update():
    model, _ = _mixed()
    cfg = _config(model)
    opt = cfg.build(model_parts=[model])
    for name, p in model.named_parameters():
        p.detach().copy_(_gradient(name, p.shape, 0))
        if p.requires_grad:
            p.grad = _gradient(name, p.shape, 1)
    opt.step()
    opt.optimizers[0].param_groups[0]["lr"] = 0.007
    resumed, _ = _mixed()
    resumed.load_state_dict(model.state_dict(), strict=True)
    restored = cfg.build(model_parts=[resumed])
    restored.load_state_dict(deepcopy(opt.state_dict()))
    for current in (model, resumed):
        for name, p in current.named_parameters():
            if p.requires_grad:
                p.grad = _gradient(name, p.shape, 2)
    before = _snapshot(resumed, restored.state_dict())
    with pytest.raises(ValueError, match="learning rates"):
        restored.step()
    assert _snapshot(resumed, restored.state_dict()) == before
    restored.optimizers[0].param_groups[0]["lr"] = 0.007
    opt.step()
    restored.step()
    assert _snapshot(resumed, restored.state_dict()) == _snapshot(model, opt.state_dict())


def _column_storage(model, cfg, context, mesh):
    packed = model.fused.qkv_linear.wqkv
    columns = packed.weight.detach().redistribute(placements=[Shard(1)])
    local = columns.to_local()
    assert local.shape == (48, 12)
    # Advertising the correct global shape cannot make a missing column legal.
    damaged = DTensor.from_local(
        local[:, :-1].contiguous(), mesh, [Shard(1)], shape=columns.shape, stride=columns.stride()
    )
    packed.weight = nn.Parameter(damaged)
    with pytest.raises(ValueError, match="local storage"):
        cfg.build(model_parts=[model], parallelism_context=context)
    packed.weight = nn.Parameter(columns)
    with pytest.raises(ValueError, match="complete projection"):
        qkv_head_blocks(model.fused)
    with pytest.raises(ValueError, match="complete local matrix"):
        build_qkv_plan(model, muon_min_ndim_size=1).views("fused.qkv_linear.wqkv.weight", local)


def _check_column_update(model, opt, initial, state):
    name = "fused.qkv_linear.wqkv.weight"
    weight = initial[name]
    # Measure the effective rate against an independent unit-LR update. The
    # packed 48x24 scale would multiply the logical 4x24 update by sqrt(2).
    unit, _ = _reference(
        torch.zeros_like(weight), _gradient(name, weight.shape, 1), torch.zeros_like(weight), (12, 4, 24), lr=1.0
    )
    delta = model.get_parameter(name).full_tensor().detach() - weight * (1 - 0.02 * 0.25)
    rate = (delta.norm() / unit.norm()).item()
    assert rate == pytest.approx(0.02, rel=1e-5)
    assert rate != pytest.approx(0.02 * (48 / 24) ** 0.5, rel=1e-5)
    key = f"state.{name}.momentum_buffer"
    assert state[key].placements == (Shard(1),)
    # The same full tensor and optimizer recipe cannot authorize a row slice.
    misplaced = state[key].redistribute(placements=[Shard(0)])
    with pytest.raises(ValueError, match="changed field"):
        opt.load_state_dict(state | {key: misplaced})


def _gloo_worker(rank, root, restart):
    torch.set_num_threads(1)
    address = root / ("restore" if restart else "start")
    dist.init_process_group("gloo", init_method=address.as_uri(), rank=rank, world_size=2)
    try:
        context = ParallelismContext(
            dp_replicate=1, dp_shard=2, cp=1, tp=1, pp=1, ep=1, world_size=2, enable_sequence_parallel=False
        )
        with patch("torchtitan.distributed.parallelism_context.device_type", "cpu"):
            context.build_mesh()
            mesh, _ = resolve_fsdp_mesh(context)
        model, shapes = _mixed()
        cfg = _config(model)
        initial = _distribute(model, mesh, shapes, restart)
        # Each Q shard cuts the third head in half. The V head is split 2+1.
        assert model.direct.wq.weight.to_local().shape == (10, 11)
        assert model.direct.wv.weight.to_local().shape == (2 - rank, 11)
        # Also test a column shard. Owned must gather a full projection and
        # still apply the scale of a single head on the return path.
        _column_storage(model, cfg, context, mesh)
        with pytest.raises(ValueError, match="signature|pre-sharding"):
            replace(cfg, matrix_signature=None).build(model_parts=[model], parallelism_context=context)
        opt = cfg.build(model_parts=[model], parallelism_context=context)
        muon, _ = opt.optimizers
        assert inspect.unwrap(type(muon).step) is inspect.unwrap(NativeDistMuon.step)
        checkpoint = {"model": model, "optimizer": opt}
        if restart:
            dcp.load(checkpoint, checkpoint_id=root / "qkv")
        _check_transport(muon, mesh, "qkv", torch.device("cpu"))
        for step in (1, 2):
            if not restart or step == 2:
                opt.zero_grad(set_to_none=True)
                for name, p in model.named_parameters():
                    if p.requires_grad:
                        p.grad = distribute_tensor(_gradient(name, p.shape, step), mesh, list(p.placements))
                opt.step()
            state = opt.state_dict()
            assert state[_QKV] == opt._checkpoint_digest
            _check_update(model, state, initial, shapes, _reference, step)
            if step == 1:
                _check_column_update(model, opt, initial, state)
            snapshot = _snapshot(model, state)
            witness = root / f"step-{step}-rank-{rank}.json"
            if restart:
                assert snapshot == json.loads(witness.read_text())
            else:
                witness.write_text(json.dumps(snapshot, sort_keys=True))
                if step == 1:
                    dcp.save(checkpoint, checkpoint_id=root / "qkv")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo for native FlexShard transport")
def test_gloo_dp2_reassembles_partial_qkv_heads_and_restarts_from_dcp(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    for restart in (False, True):
        torch.multiprocessing.spawn(_gloo_worker, args=(tmp_path, restart), nprocs=2)
