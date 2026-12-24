"""Rebind an admitted Grain recipe without substituting fresh budgets for checkpoint state."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from tests.test_preflight_recovery import _data, _digest, _next, _selection
from titaninfra.config import ClusterConfig, preflight
from titaninfra.planning.admission import admit, bind_grain_target, bind_launch, verify_grain_step
from titaninfra.planning.plan import digest


@pytest.fixture
def launch(tmp_path, monkeypatch):
    path = tmp_path / "plan.json"
    monkeypatch.setenv("TITANINFRA_PLAN", str(path))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.delenv("TORCHELASTIC_RESTART_COUNT", raising=False)
    model = make_test_model_config(name="qwen3/8B")

    def configure(*, nodes=2, counts=(1, 2), train=None, **options):
        train = train or make_test_train_config(seq_len=8)
        plan = preflight(
            model=model,
            train=train,
            cluster=ClusterConfig(nodes=nodes, gpus_per_node=2),
            node_counts=counts,
            **options,
        )
        path.write_text(plan.to_json())
        return plan, model, train, path

    return configure


def _rewrite(path, edit):
    payload = json.loads(path.read_text())
    del payload["sha256"]
    edit(payload["candidates"])
    path.write_text(json.dumps(dict(payload, sha256=digest(payload))))


def test_sweep_rebinds_original_preferred_size_without_claiming_a_restore(launch):
    plan, model, train, _ = launch()
    for n in (1, 2):
        candidate = bind_launch(model=model, train=train, world_size=n * 2)
        assert candidate == plan.require_valid(n)
        assert candidate.inputs.target_source == "planned"
        assert candidate.inputs.token_target == 32
        assert candidate.recovery is None
        assert not any("restart" in check.reason for check in candidate.pending)
        assert bind_grain_target(candidate, model, train, SimpleNamespace(data=None)) == 32
        with pytest.raises(ValueError, match="planned token_target"):
            bind_grain_target(candidate, model, train, SimpleNamespace(**_selection()))


def test_single_auto_can_discover_existing_output_with_a_different_dp(launch):
    plan, model, train, _ = launch(counts=(2,))
    candidate = bind_launch(model=model, train=train, world_size=4)
    assert candidate == plan.require_valid()
    assert candidate.inputs.target_source == "auto"
    assert bind_grain_target(candidate, model, train, SimpleNamespace(data=None)) == 32
    assert bind_grain_target(candidate, model, train, SimpleNamespace(**_selection())) == 16


@pytest.mark.parametrize("checkpoint", [{}, {"info": {"step": 1}}])
def test_unknown_restore_target_stays_pending_until_selection(launch, checkpoint):
    plan, model, train, _ = launch(checkpoint=checkpoint)
    for n in (1, 2):
        candidate = bind_launch(model=model, train=train, world_size=n * 2)
        assert candidate == plan.require_valid(n)
        assert candidate.inputs.token_target is candidate.inputs.target_source is None
        assert bind_grain_target(candidate, model, train, SimpleNamespace(**_selection())) == 16
        with pytest.raises(ValueError, match="expects a Grain checkpoint"):
            bind_grain_target(candidate, model, train, SimpleNamespace(data=None))
        with pytest.raises(ValueError, match="incomplete"):
            bind_grain_target(candidate, model, train, SimpleNamespace(data={"planner": {"target": 16}}))


def test_explicit_rows_do_not_cancel_a_saved_budget_requirement(launch):
    train = make_test_train_config(seq_len=8, global_batch_size=2)
    plan, model, train, _ = launch(train=train, saved_target=16)
    candidate = bind_launch(model=model, train=train, world_size=4)
    assert candidate == plan.require_valid()
    assert candidate.inputs.target_source == "explicit"
    with pytest.raises(ValueError, match="expects a Grain checkpoint"):
        bind_grain_target(candidate, model, train, SimpleNamespace(data=None))
    assert bind_grain_target(candidate, model, train, SimpleNamespace(**_selection())) == 16


def test_explicit_resume_does_not_fall_back_to_random_initialization(launch):
    train = make_test_train_config(seq_len=8, resume_from="/private/restart")
    plan, model, train, _ = launch(train=train)
    candidate = bind_launch(model=model, train=train, world_size=4)
    assert candidate == plan.require_valid()
    with pytest.raises(ValueError, match="expects a Grain checkpoint"):
        bind_grain_target(candidate, model, train, SimpleNamespace(data=None))
    # A verified step-0 model seed has no committed planner state.
    assert bind_grain_target(candidate, model, train, SimpleNamespace(data=None, model_only=True)) is None


def test_checkpoint_grid_and_both_next_digests_survive_rebinding(launch):
    checkpoint = _selection()
    next_step = asdict(_next())
    plan, model, train, _ = launch(checkpoint=checkpoint, next_step=next_step)
    for n in (1, 2):
        candidate = bind_launch(model=model, train=train, world_size=n * 2)
        assert candidate == plan.require_valid(n)
        assert len(candidate.recovery.row_indices) == n * 2
        assert candidate.recovery.next_step_digest == next_step["digest"]
        assert candidate.recovery.next_hash == checkpoint["info"]["next"]
        assert bind_grain_target(candidate, model, train, SimpleNamespace(**checkpoint)) == 16
    checkpoint["info"]["next"] = _digest("other rows")
    with pytest.raises(ValueError, match="next_hash"):
        bind_grain_target(candidate, model, train, SimpleNamespace(**checkpoint))


def test_missing_placement_facts_do_not_hide_a_stale_next_step(launch):
    step = asdict(_next())
    plan, _, _, _ = launch(checkpoint={"info": {"step": 1}}, next_step=step)
    recovery = plan.require_valid().recovery
    assert recovery.row_indices is None
    assert recovery.next_step_digest == step["digest"]
    step["step"] = 2
    plan, _, _, _ = launch(checkpoint={"info": {"step": 1}}, next_step=step)
    with pytest.raises(ValueError, match="next_step.step"):
        plan.require_valid()


def test_first_restore_requires_the_admitted_step_and_rejoin_needs_verified_lineage(launch, monkeypatch):
    selected = _selection()
    selected["receipt"] = _digest("original seal")
    selected["info"]["run"] = "private-run"
    plan, model, train, _ = launch(checkpoint=selected, next_step=asdict(_next()))
    assert "private-run" not in plan.to_json()
    candidate = bind_launch(model=model, train=train, world_size=2)
    assert bind_grain_target(candidate, model, train, SimpleNamespace(**selected)) == 16
    later = _data(step=2)
    receipt = selected["receipt"]
    info = dict(
        selected["info"],
        step=2,
        plan=_digest(later),
        next=_digest("new rows"),
        ancestors=[receipt],
        boundaries={receipt: 1},
    )
    resumed = SimpleNamespace(data=later, info=info, receipt=_digest("new seal"))
    with pytest.raises(ValueError, match="admitted step"):
        bind_grain_target(candidate, model, train, resumed)
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "1")
    with pytest.raises(ValueError, match="admitted step"):
        bind_grain_target(candidate, model, train, resumed)
    with pytest.raises(ValueError, match="admitted step"):
        verify_grain_step(candidate, resumed, SimpleNamespace(index=2))
    from titaninfra.checkpointing._generation import WriterGeneration

    # A new agent can join a surviving group without using any of its own restart budget.
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "0")
    resumed.folder, resumed.source = True, None
    report = json.loads(plan.to_json())["sha256"]
    prior = WriterGeneration("1" * 64, "2" * 64, 0, report, 2)
    info["writer"] = asdict(prior)
    resumed.writer = WriterGeneration(prior.owner, "3" * 64, 1, report, 2)
    assert bind_grain_target(candidate, model, train, resumed) == 16
    verify_grain_step(candidate, resumed, SimpleNamespace(index=2))
    for changes in (
        {"owner": "4" * 64},
        {"epoch": resumed.writer.epoch},
        {"generation": 1},
        {"generation": 2},
        {"plan_sha256": "5" * 64},
        {"slot": 0},
    ):
        info["writer"] = asdict(prior) | changes
        with pytest.raises(ValueError, match="admitted step"):
            bind_grain_target(candidate, model, train, resumed)
        with pytest.raises(ValueError, match="admitted step"):
            verify_grain_step(candidate, resumed, SimpleNamespace(index=2))
    info["writer"] = asdict(prior)
    info["ancestors"] = []
    with pytest.raises(ValueError, match="admitted step"):
        bind_grain_target(candidate, model, train, resumed)
    info["run"] = "other-run"
    with pytest.raises(ValueError, match="run differs"):
        bind_grain_target(candidate, model, train, resumed)


def test_environment_cannot_authorize_later_metadata_without_a_checkpoint_receipt(launch, monkeypatch):
    _, model, train, _ = launch(checkpoint=_selection())
    candidate = bind_launch(model=model, train=train, world_size=4)
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "1")
    data = _data(step=2)
    info = dict(_selection()["info"], step=2, plan=_digest(data))
    with pytest.raises(ValueError, match="admitted step"):
        bind_grain_target(candidate, model, train, SimpleNamespace(data=data, info=info))


def test_admission_rejects_inconsistent_candidate_targets_even_after_resigning(launch):
    _, model, train, path = launch()
    _rewrite(path, lambda rows: rows[1]["inputs"].update(token_target=24))
    with pytest.raises(ValueError, match="candidates disagree"):
        admit(path, nodes="1", gpus_per_node=2)
    _rewrite(path, lambda rows: rows[0]["inputs"].update(token_target=24))
    with pytest.raises(ValueError, match="Worker inputs"):
        bind_launch(model=model, train=train, world_size=2)


@pytest.mark.parametrize("field", ["shapes", "costs"])
def test_optional_analysis_survives_rebind_and_drift_stops_launch(launch, field):
    plan, model, train, path = launch(analyze_shapes=True)
    candidate = bind_launch(model=model, train=train, world_size=2)
    assert candidate == plan.require_valid(1)
    assert candidate.costs is not None and candidate.shapes.layouts
    _rewrite(path, lambda rows: rows[0][field]["pending"].append("stale"))
    with pytest.raises(ValueError, match=f"Worker {field}"):
        bind_launch(model=model, train=train, world_size=2)


@pytest.mark.parametrize("phased", [False, True])
def test_peeked_step_checks_dispatch_without_preparing_or_consuming_again(launch, phased):
    checkpoint = _selection()
    next_step = _next()
    _, model, train, _ = launch(checkpoint=checkpoint, next_step=asdict(next_step))
    selected = SimpleNamespace(**checkpoint)
    candidate = bind_launch(model=model, train=train, world_size=4)
    bind_grain_target(candidate, model, train, selected)
    grid = candidate.recovery.row_indices
    tokens = tuple(sum(next_step.rows[i].input_tokens for row in rank for i in row if i is not None) for rank in grid)
    update = SimpleNamespace(
        step=1,
        plan_digest=next_step.digest,
        gas=len(grid[0]),
        rank_inputs=tokens,
        rank_losses=tokens,
    )
    loader = SimpleNamespace(index=1, info=update, pending=next_step, dp_size=4, m=1, size=8)
    wrapped = SimpleNamespace(index=1, next_loader=lambda index: loader) if phased else loader
    verify_grain_step(candidate, selected, wrapped)
    update.rank_losses = (0,) * len(tokens)
    with pytest.raises(ValueError, match="loss_tokens per rank"):
        verify_grain_step(candidate, selected, wrapped)
    update.rank_losses = tokens
    update.gas += 1
    with pytest.raises(ValueError, match="placement"):
        verify_grain_step(candidate, selected, wrapped)
    update.plan_digest = selected.info["next"]
    with pytest.raises(ValueError, match="next_step digest"):
        verify_grain_step(candidate, selected, wrapped)


def test_no_step_constraint_needs_no_runtime_observation(launch):
    verify_grain_step(None, None, None)
    plan, _, _, _ = launch(checkpoint=_selection())
    verify_grain_step(plan.require_valid(), None, None)


def test_old_report_without_step_binding_requires_regeneration(launch):
    _, model, train, path = launch(checkpoint=_selection(), next_step=asdict(_next()))
    _rewrite(path, lambda rows: [row["recovery"].pop("next_step_digest") for row in rows])
    with pytest.raises(ValueError, match="Regenerate"):
        bind_launch(model=model, train=train, world_size=2)


def test_rejected_budget_is_not_recorded_as_checkpoint_data(launch):
    plan, _, _, _ = launch(saved_target="/private/invalid")
    assert not plan.valid_node_counts
    assert "/private/" not in plan.to_json()
