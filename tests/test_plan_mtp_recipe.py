"""Follow the ordinary Mini recipe through CPU planning and native draft binding."""

import pytest

from recipes.inkling2_mini import pretrain, sft
from titaninfra.config import DistMuonConfig, MTPConfig, preflight
from titaninfra.config._dist_muon import resolve_dist_muon
from titaninfra.config._execution import resolve_execution
from titaninfra.config._grain import validate_dist_muon_stream
from titaninfra.config._grain_inputs import grain_inputs
from titaninfra.config.mtp import resolve_mtp_optimizer, validate_mtp
from titaninfra.planning.admission import bind_launch
from titaninfra.planning.inputs import plan_inputs
from titaninfra.speculative.binding import bind_draft_optimizer


def _check_backbone(report, model, train):
    assert report.dist_muon == resolve_dist_muon(train, model, dp_shard=8)
    assert report.dist_muon.layout == "loop"
    (loop_pattern,) = train.optimizer.layer_lr_overrides
    expected = {
        (owner, pattern): base * multiplier
        for owner, base in (("AdamW", train.optimizer.lr), ("DistMuon", train.optimizer.muon_lr))
        for pattern, multiplier in ((None, 1.0), (loop_pattern, 0.5))
    }
    rates = report.learning_rates
    assert {(r.optimizer_type, r.rule): r.initial_lr.resolved for r in rates} == expected
    assert len(rates) == len(expected)
    assert all(r.role == "standard" and r.step_lr.status == "pending" for r in rates)


@pytest.mark.parametrize("recipe,packing", [(pretrain, "hard_truncate"), (sft, "full_sample")])
def test_minimal_draft_intent_preserves_the_original_grain_recipe(recipe, packing, tmp_path, monkeypatch):
    model, train = recipe.model, recipe.train
    (stream,) = recipe.streams
    before = train.model_dump_json(), stream.model_dump_json()
    baseline = preflight(model=model, train=train, cluster=recipe.cluster)
    offline = baseline.require_valid()
    main = baseline.explain(model=model, train=train)
    assert train.mtp is None and offline.draft_optimizer is None
    assert "draft_optimizer" not in offline._report()
    assert stream.pack_strategy.value == packing
    assert offline.inputs.kind == "grain" and offline.mesh.dp == 8
    assert offline.inputs.tokens_per_microbatch_per_dp_rank == 2 * train.seq_len
    assert offline.inputs.token_target == 16 * train.seq_len
    _check_backbone(main, model, train)

    # The draft needs a source but does not need another optimizer, input budget or packing recipe.
    minimal = MTPConfig(raw_model_path=str(tmp_path / "draft"))
    explicit = minimal.model_copy(
        update={"lr": 1e-5, "mtp_scale": 0.3, "anchors_per_microbatch": 4, "anchor_chunk_size": 1},
    )
    override = minimal.model_copy(update={"lr": 7e-6})
    assert minimal.model_fields_set == {"raw_model_path"}
    assert minimal.model_dump() == explicit.model_dump()
    assert "lr" in explicit.model_fields_set
    assert not (tmp_path / "draft").exists()

    bindings = []
    for mtp in (minimal, explicit, override):
        enabled = train.model_copy(update={"mtp": mtp})
        assert enabled.optimizer == train.optimizer and enabled.scheduler == train.scheduler
        assert enabled.freeze_params == train.freeze_params == ["vision_encoder"]
        monkeypatch.delenv("TITANINFRA_PLAN", raising=False)
        assert bind_launch(model=model, train=enabled, world_size=8) is None
        bound = grain_inputs(model).bind(stream)
        validate_dist_muon_stream(model, enabled, bound)
        validate_mtp(model, enabled, mtp, streams=[bound])
        assert bound.pack_strategy == stream.pack_strategy and bound.resolution_policy == stream.resolution_policy
        direct = bind_draft_optimizer(mtp, enabled.optimizer)

        plan = preflight(model=model, train=enabled, cluster=recipe.cluster)
        selected = plan.require_valid()
        assert selected.inputs == offline.inputs == plan_inputs(model, enabled, dp=8)
        assert selected.execution == resolve_execution(enabled, model)
        assert offline.execution == resolve_execution(train, model)
        assert selected.execution.mode == offline.execution.mode == "off"
        assert (
            selected.execution.preprocess_microbatch_groups_lazily
            == offline.execution.preprocess_microbatch_groups_lazily
        )
        assert "train.mtp" in selected.execution.reason
        assert selected.mesh == offline.mesh
        report = plan.explain(model=model, train=enabled)
        assert (report.dist_muon, report.learning_rates) == (main.dist_muon, main.learning_rates)
        assert selected.draft_optimizer == direct.optimizer == resolve_mtp_optimizer(mtp, train.optimizer)
        assert isinstance(direct.optimizer, DistMuonConfig)
        assert direct.optimizer.lr == direct.optimizer.muon_lr == mtp.lr
        assert direct.optimizer.layer_lr_overrides is None
        bindings.append((direct, plan.recipe_sha256))

        path = tmp_path / "plan.json"
        path.write_text(plan.to_json())
        assert mtp.raw_model_path not in path.read_text() and "draft_optimizer" not in selected._report()
        monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
        monkeypatch.setenv("TITANINFRA_PLAN", str(path))
        admitted = bind_launch(model=model, train=enabled, world_size=8)
        assert admitted == selected
        assert admitted.draft_optimizer == direct.optimizer
        assert bind_draft_optimizer(mtp, enabled.optimizer, planned=admitted.draft_optimizer) == direct
    with pytest.raises(ValueError, match="stale"):
        bind_launch(model=model, train=train, world_size=8)
    assert bindings[0] == bindings[1]
    assert bindings[2][0].recipe_sha256 != bindings[0][0].recipe_sha256
    assert bindings[2][1] != bindings[0][1]
    assert (train.model_dump_json(), stream.model_dump_json()) == before


def test_only_exact_legacy_identity_overrides_the_planned_private_optimizer():
    mtp = MTPConfig(raw_model_path="/draft")
    policy = sft.train.optimizer
    planned = resolve_mtp_optimizer(mtp, policy)
    reference = resolve_mtp_optimizer(mtp, None)
    with pytest.raises(ValueError, match="family"):
        bind_draft_optimizer(mtp, policy, planned=reference)
    original = bind_draft_optimizer(mtp, reference)
    assert bind_draft_optimizer(mtp, policy, planned=planned, saved=original.recipe_sha256) == original


def test_grain_document_anchors_require_a_proven_bound_without_repacking():
    draft = MTPConfig(raw_model_path="/draft", anchors_per_document=2)
    train = sft.train.model_copy(update={"mtp": draft})
    stream = sft.streams[0].model_copy(update={"pack_strategy": "no_pack", "repeat": 1})
    validate_mtp(sft.model, train, draft, streams=[stream])
    with pytest.raises(ValueError, match="no_pack"):
        validate_mtp(sft.model, train, draft, streams=sft.streams)
    with pytest.raises(ValueError, match="anchors_per_microbatch"):
        validate_mtp(sft.model, train, draft.model_copy(update={"anchors_per_document": 3}), streams=[stream])
    assert stream.pack_strategy == "no_pack" and train.local_batch_size == 2


def test_record_anchor_budget_uses_logical_local_membership_for_each_wave():
    from tests.test_grain_record_config import _stream, _train

    draft = MTPConfig(raw_model_path="/draft", anchors_per_document=2, anchors_per_microbatch=4)
    train = _train(global_batch_size=32, speculative=draft)
    stream = _stream(choose=None, repeat=4)
    plan = preflight(model=sft.model, train=train, streams=[stream], cluster=sft.cluster).require_valid()
    assert train.global_batch_size == 2 * plan.mesh.dp * train.local_batch_size
    assert train.local_batch_size == 2
    validate_mtp(sft.model, train, draft, streams=[stream])
    # Two waves do not share a cap. A wave that executes in one row still
    # owns two examples, so a limit of three would lose an anchor.
    short = draft.model_copy(update={"anchors_per_microbatch": 3})
    with pytest.raises(ValueError, match="2 documents.*anchors_per_microbatch=3"):
        validate_mtp(sft.model, train, short, streams=[stream])
    # A repeat count and token target alone give no bound on per-wave documents.
    with pytest.raises(ValueError, match="known local document count"):
        validate_mtp(sft.model, train, draft, streams=[stream.model_copy(update={"pack_strategy": "full_sample"})])
