"""Kimi-VL complete-matrix ownership, update and checkpoint checks."""

# ruff: noqa: E402

import hashlib
import json
from collections import Counter
from dataclasses import asdict
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchtitan")

import torch.distributed as dist
from torch.distributed.checkpoint import load, save
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard
from torch.testing._internal.distributed.fake_pg import FakeStore
from torchtitan.components.optim import AdamW
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.flex_shard import Owned
from torchtitan.distributed.flex_shard.dist_muon import _apply_muon_update

from titaninfra.models.kimi_k2_7.flavors import build_model_config
from titaninfra.optimizers.dist_muon_container import DistMuonContainer
from titaninfra.optimizers.kimi_vl_dist_muon import (
    KimiParameter,
    KimiVLDistMuon,
    _dense_owner,
    _quintic_direction_,
    _validate_storage,
    kimi_vl_parameter_groups,
    kimi_vl_parameter_inventory,
)
from titaninfra.optimizers.kimi_vl_dist_muon_container import KimiVLDistMuonContainer
from titaninfra.optimizers.muon import _newton_schulz_impl
from titaninfra.optimizers.resume import LRSchedulersContainer
from titaninfra.utils.optim_load_compat import install_preserve_state_dtype_on_load_compat

_DENSE_W13 = "layers.0.feed_forward.w13.weight"
_EXPERT_W13 = "layers.1.feed_forward.routed_experts.w13.weight"
_EXPERT_W2 = "layers.1.feed_forward.routed_experts.w2.weight"
_ROUTER = "layers.1.feed_forward.router.gate.weight"


def test_pinned_meta_inventory_and_frozen_vision_optimizer_ownership():
    config = build_model_config(
        "Kimi-VL-A3B",
        seq_len=32768,
        parallelism=ParallelismConfig(expert_parallel_degree=2),
    )
    with torch.device("meta"):
        model = config.build()
    model.vision_encoder.requires_grad_(False)
    inventory = kimi_vl_parameter_inventory()
    assert Counter(entry.role for entry in inventory.values()) == {
        "dense": 162,
        "expert": 52,
        "adamw": 110,
        "vision": 443,
    }
    for name, shape, local_shape in (
        (_DENSE_W13, (2, 11264, 2048), (2, 5632, 2048)),
        (_EXPERT_W13, (64, 2, 1408, 2048), (32, 2, 1408, 2048)),
        (_EXPERT_W2, (64, 2048, 1408), (32, 2048, 1408)),
    ):
        assert inventory[name].shape == shape
        assert inventory[name].local_shape == local_shape
    assert inventory[_DENSE_W13].resolved_compute_placements() == {"dp_replicate": Replicate(), "dp_shard": Owned()}
    assert inventory[_EXPERT_W13].resolved_compute_placements() == {
        "dp_replicate": Replicate(),
        "edp_shard": Replicate(),
        "ep": Shard(0),
    }
    assert inventory["layers.0.attention.inner_attention.wkv_b.weight"].shape == (4096, 512)

    groups, frozen = kimi_vl_parameter_groups(model, {r"^layers\.1\.": 0.5})
    names = {group: {name for name, _ in rows} for group, rows in groups.items()}
    assert _EXPERT_W13 in names["muon", 0.5]
    assert _DENSE_W13 in names["muon", 1.0]
    assert _ROUTER in names["adamw", 0.5]
    assert {"tok_embeddings.weight", "norm.weight", "lm_head.weight"} <= names["adamw", 1.0]
    assert set(frozen) == {name for name, contract in inventory.items() if contract.role == "vision"}
    assert sum(map(len, names.values())) == len(inventory) - len(frozen)

    with pytest.raises(ValueError, match="Conflicting Kimi LR"):
        kimi_vl_parameter_groups(model, {r"^layers\.1\.": 0.5, r"^layers\.1\.feed_forward": 0.2})
    with pytest.raises(ValueError, match="matched no trainable parameter"):
        kimi_vl_parameter_groups(model, {r"^vision_encoder\.": 0.5})
    model.vision_encoder.requires_grad_(True)
    with pytest.raises(ValueError, match="requires frozen vision"):
        kimi_vl_parameter_groups(model, None)


def _partition(rank, shape, *, offset=None):
    regions = () if offset is None else (SimpleNamespace(shape=shape, offsets=offset),)
    return SimpleNamespace(participant=rank, tensor_shape=shape, logical_regions=regions)


def test_complete_dense_owner_rejects_partial_and_duplicate_matrix_batches():
    shape = (2, 4, 6)
    complete = _partition(2, shape, offset=(0, 0, 0))
    assert _dense_owner(_DENSE_W13, shape, (complete, _partition(3, (0, 4, 6)))) == 2
    with pytest.raises(ValueError, match="divides or duplicates"):
        _dense_owner(_DENSE_W13, shape, (complete, _partition(3, shape, offset=(0, 0, 0))))
    with pytest.raises(ValueError, match="divides or duplicates"):
        _dense_owner(
            _DENSE_W13,
            shape,
            (_partition(2, (1, 4, 6), offset=(0, 0, 0)), _partition(3, (1, 4, 6), offset=(1, 0, 0))),
        )
    with pytest.raises(ValueError, match="no complete"):
        _dense_owner(_DENSE_W13, shape, (_partition(2, (0, 4, 6)), _partition(3, (0, 4, 6))))


@pytest.mark.parametrize("shape", [(2, 4, 7), (3, 2, 4, 7), (3, 7, 4)])
def test_batched_quintic_preserves_independent_matrix_directions(shape):
    source = torch.randn(shape, generator=torch.Generator().manual_seed(100))
    source[0] *= 8
    expected = []
    for matrix in source.reshape(-1, *shape[-2:]):
        operand = matrix.mT if shape[-2] < shape[-1] else matrix
        direction = _newton_schulz_impl(operand.bfloat16(), 5)
        expected.append(direction.mT if shape[-2] < shape[-1] else direction)
    expected = torch.stack(expected).reshape(shape).float()
    compute = source.clone()
    _quintic_direction_(compute, expected_shape=shape, steps=5)
    torch.testing.assert_close(compute, expected, atol=0.09, rtol=0.11)
    with pytest.raises(ValueError, match="complete compute view"):
        _quintic_direction_(compute[..., :2, :].contiguous(), expected_shape=shape, steps=5)
    _quintic_direction_(torch.empty(0, *shape[1:]), expected_shape=(0, *shape[1:]), steps=5)


def test_lr_multiplier_and_logical_matrix_scale_leave_decay_on_group_lr():
    group_lr = 0.04 * 0.5
    decay = 0.1
    logical_shape = (6, 12)
    local = torch.full((3, 12), 2.0)
    direction = torch.ones_like(local)
    _apply_muon_update(
        local,
        direction,
        lr=group_lr,
        weight_decay=decay,
        adjust_lr_fn="match_rms_adamw",
        compute_matrix_shape=logical_shape,
    )
    expected = 2 * (1 - group_lr * decay) - group_lr * 0.2 * 12**0.5
    torch.testing.assert_close(local, torch.full_like(local, expected))


def test_checkpoint_restores_exact_adamw_next_step_and_checks_scheduler(tmp_path, monkeypatch):
    # Keep the FQN, optimizer and DCP paths real. NCCL Muon resume requires a separate distributed GPU test.
    from titaninfra.optimizers import kimi_vl_dist_muon, kimi_vl_dist_muon_container

    monkeypatch.setattr(kimi_vl_dist_muon_container.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(kimi_vl_dist_muon_container.dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(kimi_vl_dist_muon_container, "resolve_fsdp_mesh", lambda context: (None, None))
    monkeypatch.setattr(kimi_vl_dist_muon_container, "resolve_sparse_fsdp_mesh", lambda context: (object(), None))
    inventory = {"weight": KimiParameter((2, 3), "adamw")}
    monkeypatch.setattr(kimi_vl_dist_muon, "kimi_vl_parameter_inventory", lambda: inventory)
    monkeypatch.setattr(kimi_vl_dist_muon_container, "kimi_vl_parameter_inventory", lambda: inventory)
    # DCP uses the same dist module, so limit the patches to optimizer construction.
    config = KimiVLDistMuonContainer.Config(
        adamw=AdamW.Config(pattern=".*", lr=0.02, fused=False),
        layer_lr_overrides={"^weight$": 0.5},
    )
    context = SimpleNamespace(dp_replicate=2, dp_shard=2, ep=2, tp=1, pp=1, cp=1)
    source = torch.nn.Linear(3, 2, bias=False)
    target = torch.nn.Linear(3, 2, bias=False)
    first = config.build(model_parts=[source], parallelism_context=context)
    second = config.build(model_parts=[target], parallelism_context=context)
    monkeypatch.undo()
    assert isinstance(first, DistMuonContainer)
    assert (first.dist_muon_layout, first.ns_backend, first.compile_ns) == ("kimi_vl", "titaninfra", False)
    legacy = (
        "kimi-vl-a3b-hsdp2x2-ep2-full-matrix-v1",
        "titaninfra-eager-bf16-quintic-match_rms_adamw",
        {
            "optimizers": [],
            "adamw": asdict(config.adamw),
            "layer_lr_overrides": {"^weight$": 0.5},
            "muon_lr": 0.02,
            "muon_weight_decay": 0.1,
            "muon_momentum": 0.95,
            "muon_nesterov": True,
            "muon_ns_steps": 5,
        },
        [("adamw", 0.01, ("weight",))],
        (),
        [("weight", (2, 3), "adamw")],
    )
    encoded = json.dumps(legacy, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    assert first._checkpoint_digest == hashlib.sha256(encoded).hexdigest()
    install_preserve_state_dtype_on_load_compat()
    schedule = LRSchedulersContainer.Config(warmup_steps=0)
    first_schedule = schedule.build(optimizers=first, training_steps=3)
    second_schedule = schedule.build(optimizers=second, training_steps=3)
    before = first.optimizers[0].param_groups[0]["lr"]
    assert before == 0.01
    source.weight.grad = torch.full_like(source.weight, 0.7)
    first.step()
    first_schedule.step()
    scheduled = first.optimizers[0].param_groups[0]["lr"]
    assert scheduled != before
    checkpoint = tmp_path / "checkpoint"
    save({"model": source, "optimizer": first, "lr_scheduler": first_schedule}, checkpoint_id=checkpoint)
    load({"model": target, "optimizer": second}, checkpoint_id=checkpoint)
    assert second.optimizers[0].param_groups[0]["lr"] == before
    with pytest.raises(ValueError, match="resumed scheduler"):
        second.step()
    load({"lr_scheduler": second_schedule}, checkpoint_id=checkpoint)
    assert second.optimizers[0].param_groups[0]["lr"] == scheduled
    load({"model": target, "optimizer": second}, checkpoint_id=checkpoint)
    assert second.optimizers[0].param_groups[0]["lr"] == scheduled
    for model, optimizer in ((source, first), (target, second)):
        model.weight.grad = torch.full_like(model.weight, -0.2)
        optimizer.step()
    torch.testing.assert_close(source.weight, target.weight, atol=0, rtol=0)
    for key in ("step", "exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(
            first.optimizers[0].state[source.weight][key],
            second.optimizers[0].state[target.weight][key],
            atol=0,
            rtol=0,
        )


def test_pinned_planner_reassembles_dense_and_keeps_each_ep2_expert_local():
    # Equal mesh shapes on successive fake ranks can reuse DTensor dispatch
    # results with an old process group. Keep one mesh lifetime per process.
    torch.multiprocessing.spawn(_planner_worker, nprocs=4, join=True)


def _planner_worker(rank):
    torch.set_num_threads(1)
    with pytest.MonkeyPatch.context() as monkeypatch:
        _check_planner(rank, monkeypatch)


def _check_planner(rank, monkeypatch):
    # Exercise the real container and planner on one fake rank. Supply CPU
    # meshes and isolate CUDA residency and cross-rank plan validation.
    from titaninfra.optimizers import kimi_vl_dist_muon, kimi_vl_dist_muon_container

    inventory = {_DENSE_W13: KimiParameter((2, 8, 6), "dense"), _EXPERT_W13: KimiParameter((8, 2, 4, 6), "expert")}
    monkeypatch.setattr(kimi_vl_dist_muon, "kimi_vl_parameter_inventory", lambda: inventory)
    monkeypatch.setattr(kimi_vl_dist_muon_container, "kimi_vl_parameter_inventory", lambda: inventory)
    monkeypatch.setattr(kimi_vl_dist_muon, "_validate_cuda_storage", lambda *args: None)
    monkeypatch.setattr(KimiVLDistMuon, "_validate_plan_across_ranks", lambda self: None)
    dist.init_process_group("fake", store=FakeStore(), rank=rank, world_size=4)
    try:
        dense_mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp_replicate", "dp_shard"))
        expert_mesh = init_device_mesh("cpu", (2, 1, 2), mesh_dim_names=("dp_replicate", "edp_shard", "ep"))
        dense = DTensor.from_local(torch.zeros(2, 4, 6), dense_mesh, (Replicate(), Shard(1)))
        dense.requires_grad_(True)
        contract = inventory[_EXPERT_W13]
        expert = DTensor.from_local(
            torch.zeros(contract.local_shape),
            expert_mesh,
            (Replicate(), _StridedShard(0, split_factor=2), Shard(0)),
        ).requires_grad_(True)
        monkeypatch.setattr(kimi_vl_dist_muon_container, "resolve_fsdp_mesh", lambda _: (dense_mesh, None))
        monkeypatch.setattr(kimi_vl_dist_muon_container, "resolve_sparse_fsdp_mesh", lambda _: (expert_mesh, None))
        model = torch.nn.Module()
        for fqn, tensor in ((_DENSE_W13, dense), (_EXPERT_W13, expert)):
            owner = model
            path, _, name = fqn.rpartition(".")
            for child in path.split("."):
                if child not in owner._modules:
                    owner.add_module(child, torch.nn.Module())
                owner = owner._modules[child]
            owner.register_parameter(name, torch.nn.Parameter(tensor))
        context = SimpleNamespace(dp_replicate=2, dp_shard=2, ep=2, tp=1, pp=1, cp=1)
        config = KimiVLDistMuonContainer.Config(
            adamw=AdamW.Config(pattern=".*", fused=False),
            muon_lr=0.03,
            muon_momentum=0.9,
            muon_ns_steps=3,
        )
        assert tuple(model.get_parameter(_DENSE_W13).device_mesh.get_coordinate()) == (rank // 2, rank % 2)
        assert tuple(model.get_parameter(_EXPERT_W13).device_mesh.get_coordinate()) == (rank // 2, 0, rank % 2)
        container = config.build(model_parts=[model], parallelism_context=context)
        (optimizer,) = container
        assert isinstance(optimizer, KimiVLDistMuon)
        assert (optimizer.dist_muon_layout, optimizer.ns_backend, optimizer.compile_ns) == (
            "kimi_vl",
            "titaninfra",
            False,
        )
        assert optimizer._compute_shapes[_DENSE_W13] == ((2, 8, 6) if rank % 2 == 0 else (0, 8, 6))
        assert optimizer._compute_shapes[_EXPERT_W13] == (4, 2, 4, 6)
        flat = container.state_dict()
        assert flat["kimi_vl_dist_muon_container_recipe_sha256"] == container._checkpoint_digest
        key = f"state.{_EXPERT_W13}.momentum_buffer"
        assert flat[key].placements == expert.placements and flat[key].dtype == torch.float32
        assert flat[f"param_groups.{_EXPERT_W13}.lr"] == 0.03
        with pytest.raises(ValueError, match="changed field"):
            container.load_state_dict({**flat, key: torch.zeros(expert.shape)})
        install_preserve_state_dtype_on_load_compat()
        container.load_state_dict(flat)
        assert container.state_dict().keys() == flat.keys()
        bad_expert = DTensor.from_local(
            torch.zeros(8, 1, 4, 6),
            expert_mesh,
            (Replicate(), Replicate(), Shard(1)),
        ).requires_grad_(True)
        with pytest.raises(ValueError, match="unsupported Kimi placements"):
            _validate_storage(_EXPERT_W13, bad_expert, contract, expert_mesh)
        with pytest.raises(ValueError, match="changed field"):
            container.load_state_dict({**flat, key: bad_expert.detach()})
    finally:
        dist.destroy_process_group()
