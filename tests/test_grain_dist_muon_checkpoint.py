"""Grain DistMuon v1 layout, execution and container identity."""

from types import SimpleNamespace as NS

import pytest

from tests.test_preflight_mini_grain import _dist_muon_config
from titaninfra.checkpointing import grain as ck
from titaninfra.config._optimizer_manifest import MATRIX_DIST_MUON_KEYS


def _trainer(layout, replicas=1, ep=8):
    mesh = NS(data_parallel_replicate_degree=replicas, data_parallel_shard_degree=-1, expert_parallel_degree=ep)
    return NS(config=NS(parallelism=mesh), engine=NS(optim=NS(optimizers=NS(dist_muon_layout=layout))))


@pytest.mark.parametrize(("replicas", "ep"), [(1, 8), (2, 4)])
def test_omitted_compile_keeps_the_explicit_eager_grain_recipe(replicas, ep):
    model, train = _dist_muon_config(replicas, ep)
    raw = train.model_dump(mode="json")
    raw["optimizer"].pop("dist_muon_compile_ns", None)
    omitted = type(train).model_validate(raw)
    trainer, loader = _trainer("loop", replicas, ep), NS(dp_size=8)
    legacy = ck._dist_muon_schedule(trainer, loader, train)
    assert legacy == ck._dist_muon_schedule(trainer, loader, omitted, model_config=model)
    assert legacy["mini_dist_muon"]["compile_ns"] is False
    assert "ns_backend" not in legacy["mini_dist_muon"]
    native = omitted.model_copy(update={"optimizer": {"dist_muon_ns_backend": "torchtitan"}})
    assert ck._dist_muon_schedule(trainer, loader, native, model_config=model) == {
        "mini_dist_muon": {**legacy["mini_dist_muon"], "ns_backend": "torchtitan"}
    }


def test_grain_requires_an_unambiguous_layout_and_matching_mesh():
    model, train = _dist_muon_config(1, 8)
    loader = NS(dp_size=8)
    for layout in (None, "other"):
        with pytest.raises(ValueError, match="Unsupported Grain DistMuon"):
            ck._dist_muon_schedule(_trainer(layout), loader, train)
    for trainer in (_trainer("kimi_vl"), _trainer("loop", 2, 4)):
        with pytest.raises(ValueError):
            ck._dist_muon_schedule(trainer, loader, train, model_config=model)


@pytest.mark.parametrize(("layout", "marker"), MATRIX_DIST_MUON_KEYS.items())
def test_grain_matrix_owner_and_digest_cannot_replace_the_paired_model(layout, marker):
    model, train = _dist_muon_config(1, 8)
    trainer, loader = _trainer(layout), NS(dp_size=8)
    owner = trainer.engine.optim.optimizers
    owner._checkpoint_key = marker
    owner._checkpoint_digest = "a" * 64
    with pytest.raises(ValueError, match="Grain matrix DistMuon requires a paired model and a matching bound layout"):
        ck._dist_muon_schedule(trainer, loader, train)
    # A real model still has to select this particular matrix owner.
    with pytest.raises(ValueError):
        ck._dist_muon_schedule(trainer, loader, train, model_config=model)


def test_grain_checks_saved_container_before_loading_model_or_optimizer():
    model, train = _dist_muon_config(1, 8)
    trainer, loader = _trainer("loop"), NS(dp_size=8)
    trainer.engine.optim.optimizers._checkpoint_digest = "a" * 64
    selection = ck.Selection(info={"step": 1}, optimizer_digest="a" * 64)
    ck._dist_muon_schedule(trainer, loader, train, model_config=model, selection=selection)
    for changed in (None, "b" * 64):
        selection = ck.Selection(info={"step": 1}, optimizer_digest=changed)
        with pytest.raises(ValueError, match="checkpoint groups"):
            ck._dist_muon_schedule(trainer, loader, train, model_config=model, selection=selection)


@pytest.mark.parametrize(
    ("entry", "marker"),
    [
        ("mini_dist_muon", "inkling2_dist_muon_container_recipe_sha256"),
        ("kimi_vl_dist_muon", "kimi_vl_dist_muon_container_recipe_sha256"),
    ],
)
def test_grain_container_digest_matches_only_its_v1_layout(entry, marker):
    schedule = {entry: {}}
    sha = "a" * 64
    assert ck._flex_digest({}, {}) is None
    assert ck._flex_digest({marker: sha}, schedule) == sha
    with pytest.raises(ValueError):
        ck._flex_digest({marker: sha}, {})
    for invalid in ({}, {marker: "bad"}, dict.fromkeys(ck._FLEX_DIGEST_KEYS.values(), sha)):
        with pytest.raises(ValueError):
            ck._flex_digest(invalid, schedule)
