"""Verify the offline target and its actual private group receipt independently."""

from dataclasses import replace

import pytest

from recipes.inkling2_mini import sft
from titaninfra.config import DSparkConfig, preflight
from titaninfra.planning.plan import _validated_recipe
from titaninfra.planning.resolution import OptimizerGroupReceipt, RuntimeReceipt, explain_candidate


@pytest.fixture
def offline():
    request = DSparkConfig(raw_model_path="/unopened", lr=3e-5, draft_only=True)
    train = sft.train.model_copy(update={"speculative": request})
    frozen = preflight(model=sft.model, train=train, cluster=sft.cluster, analyze_shapes=True).require_valid()
    model, train, _, fingerprint = _validated_recipe(sft.model, train, None)
    return frozen, model, train, fingerprint


def test_no_target_rates_and_no_private_claims_without_a_receipt(offline):
    candidate, _, train, _ = offline
    trace = explain_candidate(*offline, observed=None)
    assert trace.learning_rates == () and trace.dist_muon is None
    assert "dist_muon_compile_ns" not in trace.compilation.compile_cache.eligible_regions
    assert "train.speculative.draft_only" in trace.trainable_parameters.source
    assert trace.trainable_parameters.resolved == 0
    assert trace.frozen_parameters.resolved == candidate.shapes.global_parameters
    assert trace.trainable_parameters.status == trace.frozen_parameters.status == "pending"
    assert trace.draft_optimizer.optimizer_type.resolved == "DistMuon"
    assert trace.draft_optimizer.lr.status == trace.draft_optimizer.muon_lr.status == "pending"

    observed = RuntimeReceipt(
        rank=0,
        update_step=1,
        trainable_parameters=0,
        frozen_parameters=candidate.shapes.global_parameters,
        draft_lr=train.speculative.lr,
        draft_muon_lr=train.speculative.lr,
        draft_independent_state=True,
    )
    actual = explain_candidate(*offline, observed=observed)
    assert actual.learning_rates == ()
    assert actual.trainable_parameters.status == actual.frozen_parameters.status == "verified"
    draft = actual.draft_optimizer
    assert draft.lr.status == draft.muon_lr.status == draft.independent_state.status == "verified"
    assert draft.optimizer_type.status == "pending"
    with pytest.raises(ValueError, match="draft_lr"):
        explain_candidate(*offline, observed=replace(observed, draft_lr=train.optimizer.lr))


def test_offline_rejects_a_target_group_even_at_zero_lr(offline):
    group = OptimizerGroupReceipt(optimizer_type="AdamW", optimizer_index=0, group_index=0, lr=0.0)
    receipt = RuntimeReceipt(rank=0, update_step=1, optimizer_groups=(group,))
    with pytest.raises(ValueError, match="draft_only.*optimizer_groups"):
        explain_candidate(*offline, observed=receipt)
    with pytest.raises(ValueError, match="trainable_parameters"):
        explain_candidate(*offline, observed=RuntimeReceipt(rank=0, trainable_parameters=1, frozen_parameters=1))


def test_missing_shapes_do_not_invent_a_frozen_count(offline):
    candidate, *args = offline
    trace = explain_candidate(replace(candidate, shapes=None, ownership=None), *args, observed=None)
    assert trace.trainable_parameters.resolved == 0 and trace.learning_rates == ()
    assert trace.frozen_parameters.resolved is None
    assert trace.frozen_parameters.status == "pending"
