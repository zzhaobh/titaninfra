"""Private decoder recovery needs a full header, including the original frozen target."""

from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from recipes.inkling2_mini import sft
from tests.test_preflight_mini_grain import _train
from tests.test_preflight_recovery import _data, _digest, _seal
from titaninfra.config import DSparkConfig, preflight
from titaninfra.config._grain_schedule import execution_settings, layer_rates, schedule_recipe
from titaninfra.config.train import resolve_lr_schedule
from titaninfra.planning.admission import bind_grain_target
from titaninfra.planning.recovery import RecoveryPlan, plan_recovery
from titaninfra.speculative.binding import bind_draft_optimizer

_TARGET = "a" * 64


def _offline(base=sft.train):
    return base.model_copy(update={"speculative": DSparkConfig(raw_model_path="/raw", draft_only=True)})


def _sealed(train, *, step=1, version=0):
    data = _data(mode=train.grain_end_policy, policy=train.grain_budget_policy, step=step, steps=train.steps)
    data["size"] = train.seq_len
    planner = data["planner"]
    target = train.seq_len * train.global_batch_size
    planner.update(target=target, trained={"text": [step * target, step * target, 0]})
    anchor = planner["anchor"]
    for cursor in (planner["cursor"], anchor["previous"]["cursor"]):
        rows = cursor["step"] * train.global_batch_size
        cursor.update(offset=rows, last_row_id=rows - 1)
    anchor["binding"] = _digest((anchor["previous"], anchor["step_digest"]))
    _seal(data)
    private = bind_draft_optimizer(train.speculative, train.optimizer)
    schedule = dict(
        end=train.steps,
        calibration=0,
        recipe=schedule_recipe(train),
        scheduler=resolve_lr_schedule(train, main_steps=train.steps),
        inkling2_mtp=private.recipe_sha256,
        draft_target_sha256=_TARGET,
        **execution_settings(train),
        **layer_rates(train),
    )
    # Two names for one frozen projection, no target optimizer membership.
    entry = ("embedding", (4, 8), "float32")
    info = dict(
        run="probe", step=step, policy_version=0, draft_version=version, dp=8,
        source_mesh=dict(dp_replicate=1, dp_shard=8, ep=8),
        end=train.steps, calibration=0, schedule=schedule, plan=_digest(data), next=_digest(["next", step]),
        params=set(), frozen={"embedding"}, contract=({"embedding": entry, "head": entry}, {}),
        lr={}, phase=dict(lr={}, next_lr={}, metrics={}),
    )
    return dict(data=data, info=info, receipt=_digest(["receipt", step]))


def _restore(train, saved, *, dp=8):
    return plan_recovery(sft.model, train, dp=dp, checkpoint=saved)


@pytest.mark.parametrize("base", [sft.train, _train()])
@pytest.mark.parametrize("version", [0, 1, 2])
def test_offline_target_and_private_steps_round_trip_without_a_target_optimizer(base, version):
    train = _offline(base)
    recovery = _restore(train, _sealed(train, step=2, version=version))
    assert recovery.step == 2 and recovery.cursor[0] == 2
    assert recovery.draft_target_sha256 == _TARGET
    assert recovery.matrix_layout is None
    assert RecoveryPlan.from_report(asdict(recovery)) == recovery
    assert any("frozen HF" in reason for reason in recovery.pending)


@pytest.mark.parametrize("key", ["optimizer", "optimizer.state.p.step", "lr_scheduler", "lr_scheduler.last_epoch"])
def test_reject_target_optimizer_or_scheduler_even_if_empty(key):
    train = _offline()
    with pytest.raises(ValueError, match="draft_only"):
        _restore(train, _sealed(train) | {key: {}})


@pytest.mark.parametrize(
    "change",
    [
        {"dp": 4}, {"world_size": 16}, {"source_mesh": dict(dp_replicate=2, dp_shard=4, ep=4)},
        {"policy_version": 1}, {"policy_version": False}, {"draft_version": 2}, {"draft_version": -1},
        {"draft_version": True}, {"params": {"embedding"}}, {"frozen": {"head"}}, {"phase": {"lr": 0}},
        {"lr": 0.0}, {"contract": None},
    ],
)
def test_reject_changed_roles_topology_or_clocks(change):
    train = _offline()
    saved = _sealed(train)
    saved["info"].update(change)
    with pytest.raises(ValueError):
        _restore(train, saved)


@pytest.mark.parametrize(
    "change",
    [
        {"draft_target_sha256": None}, {"draft_target_sha256": "A" * 64},
        {"inkling2_mtp": "b" * 64}, {"mini_dist_muon": {}}, {"matrix_dist_muon": {}},
        {"kimi_vl_dist_muon": {}}, {"expert_parallel_degree": 4}, {"builtin_mtp_lr": 1e-5},
    ],
)
def test_reject_changed_schedule(change):
    train = _offline()
    saved = _sealed(train)
    saved["info"]["schedule"].update(change)
    with pytest.raises(ValueError):
        _restore(train, saved)


def test_private_adamw_cannot_override_new_dist_muon_or_cross_training_modes():
    train = _offline()
    saved = _sealed(train)
    joint = train.model_copy(update={"speculative": train.speculative.model_copy(update={"draft_only": False})})
    for other in (sft.train, joint):
        with pytest.raises(ValueError, match="draft_only"):
            _restore(other, saved)
    header = saved["info"]["schedule"]
    header["inkling2_mtp"] = bind_draft_optimizer(train.speculative, _train().optimizer).recipe_sha256
    with pytest.raises(ValueError, match="inkling2_mtp"):
        _restore(train, saved)
    del header["draft_target_sha256"]
    with pytest.raises(ValueError, match="draft_only"):
        _restore(train, saved)
    with pytest.raises(ValueError, match="draft_only"):
        _restore(joint, saved)


def test_require_the_sealed_cursor_and_private_identity():
    train = _offline()
    saved = _sealed(train)
    for incomplete in (None, {}, saved["data"], saved | {"receipt": None}, saved | {"info": {}}):
        with pytest.raises(ValueError, match="draft_only"):
            _restore(train, incomplete)
    del saved["data"]["checksum"]
    with pytest.raises(ValueError, match="draft_only"):
        _restore(train, saved)


def test_unchanged_v2_projection_and_binding_on_restart_and_rejoin():
    from titaninfra.checkpointing._generation import WriterGeneration

    train = _offline()
    full = _sealed(train)
    # Exercise the recovery boundary without bypassing the public launch guard.
    base = preflight(model=sft.model, train=sft.train, cluster=sft.cluster).require_valid()
    ordinary = replace(base, recovery=RecoveryPlan(saved_target=base.inputs.token_target))
    wire = ordinary._report()["recovery"]
    assert "draft_target_sha256" not in wire and "matrix_layout" not in wire
    assert RecoveryPlan.from_report(wire) == ordinary.recovery
    candidate = replace(base, recovery=_restore(train, full))
    wire = candidate._report()["recovery"]
    assert wire["draft_target_sha256"] == _TARGET and "matrix_layout" not in wire
    assert RecoveryPlan.from_report(wire) == candidate.recovery
    for field in ("receipt", "draft_target_sha256"):
        with pytest.raises(ValueError, match="draft_only"):
            RecoveryPlan.from_report(wire | {field: "invalid"})
    receipt = full["receipt"]
    writer = WriterGeneration("1" * 64, "2" * 64, 0, "3" * 64)
    descendant = SimpleNamespace(**_sealed(train, step=2, version=1), folder=True, source=None)
    descendant.writer = replace(writer, epoch="4" * 64, generation=1)
    descendant.info.update(writer=asdict(writer), ancestors=[receipt], boundaries={receipt: 1})
    for selection in (SimpleNamespace(**full), descendant):
        assert bind_grain_target(candidate, sft.model, train, selection) == base.inputs.token_target
        selection.info["schedule"]["draft_target_sha256"] = "f" * 64
        with pytest.raises(ValueError, match="draft_target_sha256"):
            bind_grain_target(candidate, sft.model, train, selection)
