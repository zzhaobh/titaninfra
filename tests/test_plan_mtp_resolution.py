"""Inspect a selected Grain draft policy without binding its assets or optimizer state."""

import json
from dataclasses import replace

import pytest

from recipes.inkling2_mini import sft
from tests.test_preflight_mini_grain import _model, _train
from titaninfra.config import ClusterConfig, MTPConfig, preflight
from titaninfra.planning.resolution import RuntimeReceipt


def _plan(train):
    return preflight(model=sft.model, train=train, cluster=sft.cluster)


@pytest.mark.parametrize("requested", [None, 1e-5, 3e-5])
def test_draft_resolution_uses_selected_policy_without_replanning_or_changing_grain(requested, monkeypatch):
    control = _plan(sft.train).explain(model=sft.model, train=sft.train)
    assert control.draft_optimizer is None
    mtp = MTPConfig(raw_model_path="/no-assets", **({} if requested is None else {"lr": requested}))
    train = sft.train.model_copy(update={"mtp": mtp})
    plan = _plan(train)
    candidate = plan.require_valid()
    wire = plan.to_json()
    assert json.loads(wire)["version"] == 2
    assert "draft_optimizer" not in candidate._report() and "/no-assets" not in wire

    def no_resolution(*args, **kwargs):
        pytest.fail("Inspection must read the selected draft optimizer")

    monkeypatch.setattr("titaninfra.config.mtp.resolve_mtp_optimizer", no_resolution)
    trace = plan.explain(model=sft.model, train=train)
    assert trace.global_batch_size == control.global_batch_size
    assert trace.global_batch_size.resolved == candidate.inputs.token_target == 16 * train.seq_len
    assert trace.learning_rates == control.learning_rates
    graph = trace.compilation.trainer_graph
    assert graph == candidate.execution
    assert "train.mtp" in graph.reason
    baseline = control.compilation.trainer_graph
    assert graph == replace(baseline, reason=graph.reason)
    assert trace.compilation == replace(control.compilation, trainer_graph=graph)
    draft = trace.draft_optimizer
    assert draft.optimizer_type.resolved == candidate.draft_optimizer.name == "DistMuon"
    assert "train.optimizer" in draft.optimizer_type.source
    assert draft.independent_state.resolved is True
    assert draft.lr.requested == draft.muon_lr.requested == requested
    assert draft.lr.resolved == candidate.draft_optimizer.lr == mtp.lr
    assert draft.muon_lr.resolved == candidate.draft_optimizer.muon_lr == mtp.lr
    assert ("default" in draft.lr.source) == (requested is None)
    assert all(item.status == "pending" for item in (draft.lr, draft.muon_lr, draft.independent_state))

    rates = RuntimeReceipt(rank=0, update_step=1, draft_lr=mtp.lr, draft_muon_lr=mtp.lr)
    measured = plan.explain(model=sft.model, train=train, observed=rates).draft_optimizer
    assert measured.lr.status == measured.muon_lr.status == "verified"
    assert measured.independent_state.status == measured.optimizer_type.status == "pending"
    actual = replace(rates, token_target=16 * train.seq_len, draft_independent_state=True)
    result = plan.explain(model=sft.model, train=train, observed=actual)
    assert result.global_batch_size.status == result.draft_optimizer.independent_state.status == "verified"
    assert plan.to_json() == wire


def test_saved_grain_budget_does_not_attest_a_draft_checkpoint():
    train = sft.train.model_copy(update={"mtp": MTPConfig(raw_model_path="/no-assets")})
    target = 16 * train.seq_len
    plan = preflight(model=sft.model, train=train, cluster=sft.cluster, saved_target=target)
    actual = RuntimeReceipt(rank=0, token_target=target, checkpoint_receipt="a" * 64)
    report = plan.explain(model=sft.model, train=train, observed=actual)
    assert report.global_batch_size.status == "verified"
    assert report.draft_optimizer.optimizer_type.status == "pending"
    assert "checkpoint" in report.draft_optimizer.optimizer_type.source
    assert report.draft_optimizer.independent_state.status == "pending"


def test_plain_adamw_draft_has_no_matrix_group():
    model = _model()
    train = _train(mtp=MTPConfig(raw_model_path="/no-assets"))
    plan = preflight(model=model, train=train, cluster=ClusterConfig(nodes=2, gpus_per_node=8))
    observed = RuntimeReceipt(rank=0, update_step=1, draft_lr=1e-5)
    draft = plan.explain(model=model, train=train, observed=observed).draft_optimizer
    assert draft.optimizer_type.resolved == "AdamW" and draft.muon_lr is None
    assert draft.lr.status == "verified"
    with pytest.raises(ValueError, match="draft_muon_lr"):
        plan.explain(model=model, train=train, observed=replace(observed, draft_muon_lr=1e-5))


@pytest.mark.parametrize(
    "field,wrong",
    [
        ("token_target", 16),
        ("draft_lr", sft.train.optimizer.lr),
        ("draft_muon_lr", sft.train.optimizer.muon_lr),
        ("draft_lr", float("nan")),
        ("draft_independent_state", False),
        ("draft_independent_state", 1),
        ("update_step", None),
    ],
)
def test_private_measurements_reject_backbone_rates_and_shared_state(field, wrong):
    train = sft.train.model_copy(update={"mtp": MTPConfig(raw_model_path="/no-assets", lr=3e-5)})
    observed = RuntimeReceipt(rank=0, update_step=1, draft_lr=3e-5)
    with pytest.raises(ValueError, match="global_batch_size" if field == "token_target" else field):
        _plan(train).explain(model=sft.model, train=train, observed=replace(observed, **{field: wrong}))


def test_draft_receipt_requires_a_detached_draft():
    observed = RuntimeReceipt(rank=0, update_step=1, draft_lr=1e-5)
    with pytest.raises(ValueError, match="detached"):
        _plan(sft.train).explain(model=sft.model, train=sft.train, observed=observed)
