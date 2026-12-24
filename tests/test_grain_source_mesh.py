"""Validate the optional physical mesh hint in sealed Grain headers."""

from types import SimpleNamespace

import pytest

from titaninfra.checkpointing.grain import _source_mesh, _validate_source_mesh


def _trainer(*, shard=4, replicate=2, ep=4):
    return SimpleNamespace(
        config=SimpleNamespace(
            parallelism=SimpleNamespace(
                data_parallel_shard_degree=shard,
                data_parallel_replicate_degree=replicate,
                expert_parallel_degree=ep,
            )
        )
    )


def test_source_mesh_resolves_negative_shard_from_loader_dp_size():
    assert _source_mesh(_trainer(shard=-1, replicate=1, ep=4), SimpleNamespace(dp_size=8)) == {
        "dp_shard": 8,
        "dp_replicate": 1,
        "ep": 4,
    }


def test_source_mesh_preserves_replicated_topology():
    assert _source_mesh(_trainer(), SimpleNamespace(dp_size=8)) == {
        "dp_shard": 4,
        "dp_replicate": 2,
        "ep": 4,
    }


def test_source_mesh_does_not_assume_ep_divides_dp_shard():
    assert _source_mesh(_trainer(shard=3, replicate=1, ep=2), SimpleNamespace(dp_size=3)) == {
        "dp_shard": 3,
        "dp_replicate": 1,
        "ep": 2,
    }


@pytest.mark.parametrize(
    ("trainer", "loader"),
    [
        (SimpleNamespace(), SimpleNamespace(dp_size=8)),
        (SimpleNamespace(config=SimpleNamespace()), SimpleNamespace(dp_size=8)),
        (_trainer(), SimpleNamespace()),
    ],
)
def test_source_mesh_skips_fake_or_incomplete_trainers(trainer, loader):
    assert _source_mesh(trainer, loader) is None


def test_source_mesh_rejects_mismatch_and_invalid_topology():
    with pytest.raises(ValueError, match="inconsistent Grain FULL"):
        _source_mesh(_trainer(), SimpleNamespace(dp_size=4))
    with pytest.raises(ValueError, match="inconsistent Grain FULL"):
        _source_mesh(_trainer(shard=-1, replicate=3), SimpleNamespace(dp_size=8))


def test_mini_dist_muon_keeps_legacy_header_and_binds_native_reference():
    from tests.test_preflight_mini_grain import _dist_muon_config
    from titaninfra.checkpointing.grain import _mini_dist_muon_recipe

    mesh = {"dp_replicate": 1, "dp_shard": 8, "ep": 8}
    _, train = _dist_muon_config(1, 8)
    old = _mini_dist_muon_recipe(train, mesh)
    assert "ns_backend" not in old
    train.optimizer.dist_muon_ns_backend = "titaninfra"
    assert _mini_dist_muon_recipe(train, mesh) == old
    train.optimizer.dist_muon_ns_backend = "torchtitan"
    native = _mini_dist_muon_recipe(train, mesh)
    assert native == {**old, "ns_backend": "torchtitan"}
    info = {"dp": 8, "source_mesh": mesh, "schedule": {"mini_dist_muon": native}}
    assert _validate_source_mesh(info) == mesh
    for bad in ({"ns_backend": "shard"}, {"compile_ns": True}, {"muon": {"muon_ns_dtype": "fp32"}}):
        with pytest.raises(ValueError, match="inconsistent Grain FULL"):
            _validate_source_mesh({**info, "schedule": {"mini_dist_muon": {**native, **bad}}})


def test_mini_dist_muon_binds_mesh_and_rejects_cross_topology_headers():
    from titaninfra.checkpointing.grain import _mini_dist_muon_layout

    ep4 = {"dp_replicate": 2, "dp_shard": 4, "ep": 4}
    ep8 = {"dp_replicate": 1, "dp_shard": 8, "ep": 8}
    old = "mini-hsdp2x4-ep4-full-matrix-v1"
    assert _mini_dist_muon_layout(ep4) == old
    assert _mini_dist_muon_layout(ep8) == "mini-fsdp1x8-ep8-full-matrix-v1"
    for mesh, other in ((ep4, ep8), (ep8, ep4)):
        schedule = {"mini_dist_muon": {"layout": _mini_dist_muon_layout(mesh)}}
        info = {"dp": 8, "schedule": schedule}
        assert _validate_source_mesh({**info, "source_mesh": mesh}) == mesh
        with pytest.raises(ValueError, match="inconsistent Grain FULL"):
            _validate_source_mesh({**info, "source_mesh": other})
        if mesh is ep4:
            assert _validate_source_mesh(info) is None
        else:
            with pytest.raises(ValueError, match="inconsistent Grain FULL"):
                _validate_source_mesh(info)
    with pytest.raises(ValueError, match="inconsistent Grain FULL"):
        _mini_dist_muon_layout({**ep8, "ep": 4})


@pytest.mark.parametrize("schedule", [None, [], {"mini_dist_muon": None}, {"mini_dist_muon": "ep8"}])
def test_header_rejects_malformed_optimizer_schedule(schedule):
    with pytest.raises(ValueError, match="inconsistent Grain FULL"):
        _validate_source_mesh({"dp": 8, "schedule": schedule})


def test_legacy_mini_ep4_still_requires_eight_training_ranks():
    info = {"dp": 8, "schedule": {"mini_dist_muon": {"layout": "mini-hsdp2x4-ep4-full-matrix-v1"}}}
    assert _validate_source_mesh(info) is None
    for changed in (dict(dp=16), dict(world_size=16)):
        with pytest.raises(ValueError, match="inconsistent Grain FULL"):
            _validate_source_mesh({**info, **changed})


def test_header_source_mesh_is_optional_for_legacy_and_valid_for_new_seals():
    assert _validate_source_mesh({"dp": 8}) is None
    assert _validate_source_mesh({"dp": 8, "source_mesh": {"dp_shard": 8, "dp_replicate": 1, "ep": 4}}) == {
        "dp_shard": 8,
        "dp_replicate": 1,
        "ep": 4,
    }


@pytest.mark.parametrize(
    "mesh",
    [
        None,
        {"dp_shard": True, "dp_replicate": 1, "ep": 4},
        {"dp_shard": 0, "dp_replicate": 1, "ep": 4},
        {"dp_shard": 4, "dp_replicate": 2, "ep": 0},
        {"dp_shard": 4, "dp_replicate": 2},
        {"dp_shard": 4, "dp_replicate": 2, "ep": 4, "cp": 1},
        {"dp_shard": 4, "dp_replicate": 1, "ep": 4},
    ],
)
def test_header_rejects_malformed_or_inconsistent_source_mesh(mesh):
    with pytest.raises(ValueError, match="inconsistent Grain FULL"):
        _validate_source_mesh({"dp": 8, "source_mesh": mesh})


@pytest.mark.parametrize("ep", [True, 4, 0, "8"])
def test_header_rejects_source_mesh_conflicting_with_recorded_expert_parallelism(ep):
    mesh = {"dp_shard": 8, "dp_replicate": 1, "ep": 8}
    info = {"dp": 8, "source_mesh": mesh, "schedule": {"expert_parallel_degree": ep}}
    with pytest.raises(ValueError, match="inconsistent Grain FULL"):
        _validate_source_mesh(info)


def test_header_accepts_matching_source_mesh_and_expert_parallelism():
    mesh = {"dp_shard": 8, "dp_replicate": 1, "ep": 8}
    schedule = {"expert_parallel_degree": 8}
    assert _validate_source_mesh({"dp": 8, "source_mesh": mesh, "schedule": schedule}) == mesh
    assert _validate_source_mesh({"dp": 8, "schedule": schedule}) is None


def test_grain_v1_schedule_keeps_its_positional_checkpoint_identity():
    from tests.grain_train_support import recipe
    from titaninfra.checkpointing.grain import _schedule_recipe

    train = recipe(
        optimizer={"lr": 2e-5, "beta1": 0.87, "beta2": 0.98, "eps": 1e-7, "weight_decay": 0.04, "state_dtype": "bf16"},
        scheduler={"name": "linear", "min_lr_ratio": 0.25},
        max_grad_norm=0.75,
    )
    assert _schedule_recipe(train) == [2e-5, "linear", 0.25, 0.87, 0.98, 1e-7, 0.04, 0.75, "bf16"]
