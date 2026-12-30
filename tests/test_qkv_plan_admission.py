"""Bind the selected Grain optimizer boundaries independently of the recipe fingerprint."""

import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from tests.test_dist_muon_resolution import _THRESHOLD
from tests.test_preflight_rebind import _rewrite
from tests.test_preflight_recovery import _data, _digest
from titaninfra.config import ClusterConfig, preflight
from titaninfra.config._dist_muon import resolve_dist_muon
from titaninfra.config._grain_schedule import schedule_recipe
from titaninfra.config._optimizer_manifest import matrix_dist_muon_recipe
from titaninfra.config.train import resolve_lr_schedule
from titaninfra.planning.admission import admit, bind_grain_target, bind_launch
from titaninfra.planning.plan import canonical, digest
from titaninfra.planning.resolution import OptimizerGroupReceipt, RuntimeReceipt


def _recipe():
    model = make_test_model_config(name="qwen3/0.6B")
    train = make_test_train_config(
        data_loading="streaming",
        optimizer={"name": "DistMuon", "implementation": "for-loop", **_THRESHOLD},
        steps=3,
        seq_len=8,
        shuffle=False,
        scheduler={"warmup_steps": 0},
    )
    return model, train


def _full(model, train, layout, step=1):
    data = _data(step=step)
    resolved = replace(resolve_dist_muon(train, model, dp_shard=1), layout=layout)
    info = dict(
        step=step,
        end=3,
        calibration=0,
        dp=1,
        source_mesh={"dp_shard": 1, "dp_replicate": 1, "ep": 1},
        plan=_digest(data),
        next=_digest(["realized", step]),
        schedule=dict(
            end=3,
            calibration=0,
            recipe=schedule_recipe(train),
            scheduler=resolve_lr_schedule(train, main_steps=3),
            matrix_dist_muon=matrix_dist_muon_recipe(train, resolved, model),
        ),
    )
    return {"data": data, "info": info, "receipt": _digest(["seal", layout, step])}


@pytest.fixture
def report_path(tmp_path, monkeypatch):
    path = tmp_path / "plan.json"
    monkeypatch.setenv("TITANINFRA_PLAN", str(path))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.delenv("TORCHELASTIC_RESTART_COUNT", raising=False)
    return path


@pytest.mark.parametrize(("saved", "expected"), [(None, "qkv"), ("matrix", "matrix"), ("qkv", "qkv")])
def test_explain_and_worker_use_the_same_boundaries(report_path, saved, expected):
    model, train = _recipe()
    checkpoint = _full(model, train, saved) if saved else None
    plan = preflight(
        model=model, train=train, cluster=ClusterConfig(gpus_per_node=1), checkpoint=checkpoint, analyze_shapes=True
    )
    candidate = plan.require_valid()
    wire = plan.to_json()
    recovery = json.loads(wire)["candidates"][0]["recovery"]
    if saved:
        assert recovery["matrix_layout"] == saved
    else:
        assert recovery is None
    cost_label = saved or "matrix"
    assert any(f"DistMuon {cost_label} matrix ownership" in reason for reason in candidate.costs.pending)
    assert all(phase.optimizer_bytes is None for phase in candidate.costs.ranks[0].phases)
    assert plan.explain(model=model, train=train).dist_muon.layout == expected
    group = OptimizerGroupReceipt(
        optimizer_type="DistMuon",
        optimizer_index=0,
        group_index=0,
        initial_lr=train.optimizer.muon_lr,
        dist_muon_layout=expected,
    )
    actual = RuntimeReceipt(
        rank=0,
        update_step=2 if saved else 1,
        optimizer_groups=(group,),
        checkpoint_receipt=checkpoint["receipt"] if saved else None,
    )
    report = plan.explain(model=model, train=train, observed=actual)
    assert report.dist_muon.layout == expected
    assert next(rate for rate in report.learning_rates if rate.receipt).receipt == group
    wrong = replace(group, dist_muon_layout="matrix" if expected == "qkv" else "qkv")
    with pytest.raises(ValueError, match="dist_muon_layout"):
        plan.explain(model=model, train=train, observed=replace(actual, optimizer_groups=(wrong,)))
    assert plan.to_json() == wire
    report_path.write_text(wire)
    bound = bind_launch(model=model, train=train, world_size=1)
    assert bound == candidate
    # With no pinned header, the output folder may supply a historical FULL.
    selection = SimpleNamespace(**(checkpoint or _full(model, train, "matrix")))
    assert bind_grain_target(bound, model, train, selection) == 16


@pytest.mark.parametrize(("saved", "changed"), [("matrix", "qkv"), ("qkv", "matrix")])
def test_selected_layout_must_survive_both_initial_restore_and_verified_rejoin(saved, changed):
    from titaninfra.checkpointing._generation import WriterGeneration

    model, train = _recipe()
    checkpoint = _full(model, train, saved)
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=1), checkpoint=checkpoint)
    candidate = plan.require_valid()
    selection = SimpleNamespace(**checkpoint)
    selection.info = _full(model, train, changed)["info"]
    with pytest.raises(ValueError, match="matrix_layout"):
        bind_grain_target(candidate, model, train, selection)

    receipt = checkpoint["receipt"]
    prior = WriterGeneration("1" * 64, "2" * 64, 0, json.loads(plan.to_json())["sha256"])
    after = SimpleNamespace(**_full(model, train, saved, step=2), folder=True, source=None)
    after.writer = replace(prior, epoch="3" * 64, generation=1)
    after.info.update(writer=asdict(prior), ancestors=[receipt], boundaries={receipt: 1})
    assert bind_grain_target(candidate, model, train, after) == 16
    after.info["schedule"] = _full(model, train, changed, step=2)["info"]["schedule"]
    with pytest.raises(ValueError, match="matrix_layout"):
        bind_grain_target(candidate, model, train, after)


def test_v2_projection_omits_unbound_layout_and_rebinds_pre_layout_reports(report_path):
    model, train = _recipe()
    cluster = ClusterConfig(gpus_per_node=1)
    budget = preflight(model=model, train=train, cluster=cluster, saved_target=16)
    raw = json.loads(budget.to_json())
    assert raw["version"] == 2
    recovery = asdict(budget.require_valid().recovery)
    del recovery["matrix_layout"]
    assert recovery.pop("draft_target_sha256") is None
    raw["candidates"][0]["recovery"] = recovery
    del raw["sha256"]
    assert budget.to_json() == canonical(dict(raw, sha256=digest(raw)))

    checkpoint = _full(model, train, "matrix")
    plan = preflight(model=model, train=train, cluster=cluster, checkpoint=checkpoint, analyze_shapes=True)
    report_path.write_text(plan.to_json())
    _rewrite(report_path, lambda rows: rows[0]["recovery"].pop("matrix_layout"))
    candidate = bind_launch(model=model, train=train, world_size=1)
    assert candidate.recovery.matrix_layout is None
    assert bind_grain_target(candidate, model, train, SimpleNamespace(**checkpoint)) == 16


def test_resigned_layout_requires_a_valid_header_kind_and_compatible_model(report_path):
    model, train = _recipe()
    plan = preflight(
        model=model, train=train, cluster=ClusterConfig(gpus_per_node=1), checkpoint=_full(model, train, "qkv")
    )
    report_path.write_text(plan.to_json())
    for invalid in ("loop", True, None):
        _rewrite(report_path, lambda rows, value=invalid: rows[0]["recovery"].update(matrix_layout=value))
        with pytest.raises(ValueError, match="matrix_layout"):
            admit(report_path, nodes="1", gpus_per_node=1)
    _rewrite(report_path, lambda rows: rows[0]["recovery"].update(matrix_layout="v4_hybrid"))
    with pytest.raises(ValueError, match="matrix_dist_muon.layout"):
        bind_launch(model=model, train=train, world_size=1)
