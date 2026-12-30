"""CPU-side contracts for the explicit Inkling Mini DistMuon backend."""

from types import SimpleNamespace

import pytest
import torch
from torch.distributed.tensor import Replicate, Shard
from torchtitan.distributed.flex_shard import DistMuon, Owned
from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
    _build_region_redistribution_plan,
    _TensorRegion,
)

from titaninfra.optimizers import inkling2_dist_muon as backend

_DENSE = "layers.6.attention.wq.weight"
_W13 = "layers.6.feed_forward.routed_experts.w13.weight"
_W2 = "layers.6.feed_forward.routed_experts.w2.weight"


def test_ep8_mixed_buckets_keep_exact_inventory_and_physical_layer_order():
    inventory = backend._language_inventory()
    names = sorted(k for k, (_, role) in inventory.items() if role in (backend._NATIVE_DENSE, backend._NATIVE_EXPERT))
    buckets = backend._mixed_layer_buckets(names, ep=8)
    assert len(buckets) == 24
    assert [bucket.name for bucket in buckets] == sorted(f"layers.{i}" for i in range(24))
    assert [name for bucket in buckets for name in bucket.patterns] == names
    for bucket in buckets:
        assert all(name.startswith(bucket.name + ".") for name in bucket.patterns)
        assert sum(inventory[name][1] == backend._NATIVE_EXPERT for name in bucket.patterns) == 2
    assert backend._mixed_layer_buckets([_W2, _DENSE, _W13], ep=8)[0].patterns == (_W2, _DENSE, _W13)


@pytest.mark.parametrize("names", [[], [_DENSE, _DENSE], ["layers.6.*"], ["layers.6.feed_forward.router.gate.weight"]])
def test_mixed_buckets_reject_aliases_wildcards_and_adamw(names):
    with pytest.raises(ValueError, match="Mini DistMuon"):
        backend._mixed_layer_buckets(names, ep=8)


def test_mixed_buckets_require_separate_ep4_validation():
    with pytest.raises(ValueError, match="EP8"):
        backend._mixed_layer_buckets([_DENSE, _W13], ep=4)


def test_foreach_is_separate_from_mixed_buckets_and_ep4():
    for options in ({"ep": 4}, {"ep": 8, "bucket_configs": backend._mixed_layer_buckets([_DENSE, _W13], ep=8)}):
        with pytest.raises(ValueError, match="original Mini EP8 buckets"):
            backend._ForeachInkling2DistMuon([], lr=0.001, **options)


@pytest.mark.parametrize(
    ("fqn", "local_shape", "expected_compute"),
    [
        (_DENSE, (768, 2304), {"dp_shard": Owned()}),
        (_W13, (32, 2, 1152, 2304), {"edp_shard": Shard(0), "ep": Shard(0)}),
        (_W2, (32, 2304, 1152), {"edp_shard": Shard(0), "ep": Shard(0)}),
    ],
)
def test_inventory_contracts_distinguish_dense_transport_and_expert_batch(fqn, local_shape, expected_compute):
    contract = backend._make_contract(fqn, *backend._language_inventory()[fqn])
    assert contract.storage_shape == local_shape
    assert dict(contract.upstream_layout.shardings_by_mesh_axis) == expected_compute
    assert dict(contract.kernel_layout.shardings_by_mesh_axis) == {"dp_replicate": Replicate(), **expected_compute}
    assert contract.upstream_layout.compute_dtype is torch.bfloat16


def test_owner_audit_uses_real_pinned_reshard_plan():
    shape = (8, 5)
    ranks = (0, 1, 2, 3)
    shards = tuple(((rank,), _TensorRegion((2 * rank, 0), (2, 5))) for rank in ranks)
    full = _build_region_redistribution_plan(
        shards,
        ((3, _TensorRegion((0, 0), shape)),),
        participants=ranks,
        logical_shape=shape,
    )
    assert backend._dense_owner(_DENSE, shape, (full.compute_partition(rank) for rank in ranks)) == 3
    assert full.compute_partition(0).tensor_shape == (0, 5)

    # A legal redistribution can assign independently valid row blocks.
    # It is forbidden for this physical Mini weight, even when one rank
    # holds every row after packing the separate regions.
    split = _build_region_redistribution_plan(
        shards,
        ((3, _TensorRegion((0, 0), (4, 5))), (3, _TensorRegion((4, 0), (4, 5)))),
        participants=ranks,
        logical_shape=shape,
    )
    assert split.compute_partition(3).tensor_shape == shape
    with pytest.raises(ValueError, match="divides or duplicates"):
        backend._dense_owner(_DENSE, shape, split.compute_partitions)


def test_backend_callback_binds_actual_named_item_and_plan_owner(monkeypatch):
    contracts = {fqn: backend._make_contract(fqn, *backend._language_inventory()[fqn]) for fqn in (_DENSE, _W13)}
    opt = object.__new__(backend.Inkling2DistMuon)
    opt._contracts = contracts
    opt._owns_dense_matrix = {_DENSE: True}
    opt._ns_dtype = torch.float32
    opt._ns_backend = "titaninfra"
    opt._compile_ns = True
    opt._ns_inductor_deterministic = False
    from torchtitan.distributed.flex_shard.dist_muon import _MatrixBatchView

    from titaninfra.optimizers import dist_muon_core

    opt.param_groups = [{"ns_steps": 4, "adjust_lr_fn": "match_rms_adamw"}]
    opt._ns_device = None
    seen = []
    calls = []
    monkeypatch.setattr(backend, "_validate_compute_shape", lambda view, **kw: seen.append((view, kw)))
    monkeypatch.setattr(dist_muon_core, "quintic_direction_", lambda view, **kw: calls.append((view, kw)))

    for fqn, contract in contracts.items():
        item = SimpleNamespace(fqn=fqn, param=SimpleNamespace(shape=contract.shape), group_index=0,
                               storage_is_compute_ready=contract.expert, lr_reference_shape=contract.shape[-2:])
        view = torch.empty(contract.storage_shape if contract.expert else contract.shape, device="meta")
        opt._matrix_views_by_fqn = {fqn: (_MatrixBatchView(view.shape, view.stride(), 0),)}
        opt._compute_update(item, view)
        assert seen[-1] == (
            view,
            {
                "fqn": fqn,
                "global_shape": contract.shape,
                "compute_layout": contract.kernel_layout,
                "mesh_degrees": contract.degrees,
                "owned": True if fqn == _DENSE else None,
            },
        )
        assert calls[-1][0].shape == view.shape
        assert calls[-1][1] == {
            "steps": 4, "ns_dtype": torch.float32, "compile_ns": True, "ns_inductor_deterministic": False,
        }
    assert len(seen) == len(calls) == len(contracts)
    assert backend.Inkling2DistMuon._prepare_local is DistMuon._prepare_local
    assert backend.Inkling2DistMuon._apply_update is DistMuon._apply_update
    assert backend.Inkling2DistMuon.step is DistMuon.step


def test_restore_rejects_wrong_backend_before_native_state_load(monkeypatch):
    opt = object.__new__(backend.Inkling2DistMuon)
    opt._ns_backend = "titaninfra"
    opt._recipe_tag = (backend._TAG, "torch.float32", False, 5, True, 0.95, "match_rms_adamw", 0.1)
    opt._contracts = {_DENSE: None}
    group = dict(
        param_names=(_DENSE,),
        ns_steps=5,
        nesterov=True,
        momentum=0.95,
        adjust_lr_fn="match_rms_adamw",
        weight_decay=0.1,
    )
    monkeypatch.setattr(DistMuon, "load_state_dict", lambda *_: "loaded")
    with pytest.raises(ValueError, match="same full-matrix"):
        opt.load_state_dict({"param_groups": [group]})
    group["inkling2_dist_muon_recipe"] = opt._recipe_tag
    assert opt.load_state_dict({"param_groups": [group]}) == "loaded"
    with pytest.raises(ValueError, match="parameter order"):
        opt.load_state_dict({"param_groups": [dict(group, param_names=(_W2,))]})
    ep8_tag = (backend._EP8_TAG, *opt._recipe_tag[1:])
    with pytest.raises(ValueError, match="same full-matrix"):
        opt.load_state_dict({"param_groups": [dict(group, inkling2_dist_muon_recipe=ep8_tag)]})
    with pytest.raises(ValueError, match="same full-matrix"):
        opt.load_state_dict({"param_groups": [dict(group, ns_steps=4)]})

    with pytest.raises(ValueError, match="same full-matrix"):
        changed_tag = (*opt._recipe_tag[:2], (True, False), *opt._recipe_tag[3:])
        opt.load_state_dict({"param_groups": [dict(group, inkling2_dist_muon_recipe=changed_tag)]})

    opt._ns_backend = "torchtitan"
    opt._recipe_tag = (backend._EP8_TAG + "_torchtitan_ns", "torch.bfloat16", *opt._recipe_tag[2:])
    group.update(inkling2_dist_muon_recipe=opt._recipe_tag, ns_coefficients=(3.4445, -4.7750, 2.0315), eps=1e-7)
    assert opt.load_state_dict({"param_groups": [group]}) == "loaded"
    for bad in ({"eps": 1e-4}, {"ns_coefficients": (1.0, 2.0, 3.0)}):
        with pytest.raises(ValueError, match="pinned default"):
            opt.load_state_dict({"param_groups": [{**group, **bad}]})
    opt._normalizer = object()
    with pytest.raises(ValueError, match="pinned default"):
        opt.load_state_dict({"param_groups": [group]})


def test_fqn_checkpoint_round_trip_retains_recipe_and_canonical_names(monkeypatch):
    parameters = (torch.ones(2), torch.zeros(2))
    names = (_DENSE, _W2)
    opt = object.__new__(backend.Inkling2DistMuon)
    opt._ns_backend = "titaninfra"
    opt._contracts = dict.fromkeys(names)
    opt._base_lr = 0.005
    opt._recipe_tag = (backend._TAG, "torch.bfloat16", True, 5, True, 0.95, "match_rms_adamw", 0.1)
    fields = dict(
        param_names=names,
        ns_steps=5,
        nesterov=True,
        momentum=0.95,
        adjust_lr_fn="match_rms_adamw",
        weight_decay=0.1,
        lr=0.001,
        inkling2_dist_muon_recipe=opt._recipe_tag,
    )
    opt.param_groups = [dict(fields, params=parameters)]
    opt.state = {parameter: {"momentum_buffer": parameter.clone()} for parameter in parameters}
    saved_state = {
        "state": {i: opt.state[parameter] for i, parameter in enumerate(parameters)},
        "param_groups": [dict(fields, params=[0, 1])],
    }
    monkeypatch.setattr(opt, "state_dict", lambda: saved_state)
    monkeypatch.setattr(backend, "init_optim_state", lambda optimizer: None)
    monkeypatch.setattr(DistMuon, "load_state_dict", lambda self, state: state)

    flat = opt.fqn_state_dict()
    assert f"param_groups.{_DENSE}.param_names" not in flat
    flat["state.another_optimizer.exp_avg"] = torch.zeros(1)
    restored = opt.load_fqn_state_dict(flat)
    assert restored["param_groups"] == saved_state["param_groups"]
    assert restored["state"][1]["momentum_buffer"] is opt.state[parameters[1]]["momentum_buffer"]

    with pytest.raises(ValueError, match="disagrees.*lr"):
        opt.load_fqn_state_dict(dict(flat, **{f"param_groups.{_W2}.lr": 0.003}))
    without_momentum = dict(flat)
    del without_momentum[f"state.{_W2}.momentum_buffer"]
    with pytest.raises(ValueError, match="missing parameter momentum"):
        opt.load_fqn_state_dict(without_momentum)

    opt._base_lr *= 2
    with pytest.raises(ValueError, match="same group membership and base recipe"):
        opt.load_fqn_state_dict(flat)
    opt._base_lr /= 2
    opt._contracts = {_DENSE: None}
    with pytest.raises(ValueError, match="same group membership and base recipe"):
        opt.load_fqn_state_dict(flat)


@pytest.mark.parametrize("coordinate", range(8))
def test_ep8_conv_storage_allows_only_proven_empty_regions(coordinate):
    fqn = "layers.5.attention.k_conv_weight"
    contract = backend._make_contract(fqn, *backend._language_inventory()[fqn], ep=8)
    assert contract.degrees == {"dp_shard": 8}
    assert dict(contract.upstream_layout.shardings_by_mesh_axis) == {"dp_shard": Owned()}
    expected = (int(coordinate < 4), 1024)
    offsets = (min(coordinate, 4), 0)
    assert backend._validate_ep8_region(fqn, contract, coordinate, expected, offsets) == expected
    with pytest.raises(ValueError, match="matrix boundary"):
        backend._validate_ep8_region(fqn, contract, coordinate, (1 - expected[0], 1024), offsets)
    with pytest.raises(ValueError, match="matrix boundary"):
        backend._validate_ep8_region(fqn, contract, coordinate, expected, (offsets[0] + 1, 0))
    with pytest.raises(ValueError, match="unsupported uneven"):
        backend._make_contract(_DENSE, (4, 1024), backend._NATIVE_DENSE, ep=8)


def test_ep8_entire_expert_buffer_and_exact_offset():
    contract = backend._make_contract(_W13, *backend._language_inventory()[_W13], ep=8)
    assert contract.storage_shape == (16, 2, 1152, 2304)
    assert dict(contract.upstream_layout.shardings_by_mesh_axis) == {"ep": Shard(0)}
    assert dict(contract.kernel_layout.shardings_by_mesh_axis) == {"edp_shard": Replicate(), "ep": Shard(0)}
    assert backend._validate_ep8_region(_W13, contract, 7, contract.storage_shape, (112, 0, 0, 0))
    with pytest.raises(ValueError, match="matrix boundary"):
        backend._validate_ep8_region(_W13, contract, 7, contract.storage_shape, (0, 0, 0, 0))


def test_ep8_rank_agreement_reports_peer_before_upstream_plan(monkeypatch):
    monkeypatch.setattr(backend, "get_world_size", lambda: 2)

    def gathered(results, local):
        results[:] = [local, ("ValueError: incorrect shard region", local[1])]

    monkeypatch.setattr(backend, "all_gather_object", gathered)
    with pytest.raises(ValueError, match="storage rejected rank 1.*incorrect shard region"):
        with backend._agree_ep8_validation(8, "storage", (_W13,)):
            pass
