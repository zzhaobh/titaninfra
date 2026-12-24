"""Check offline input accounting against the trainer and Grain budget contracts."""

import json
from dataclasses import FrozenInstanceError, asdict

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import _make_config, _resources, _train
from titaninfra.planning.inputs import plan_inputs


def _model(**fields):
    return make_test_model_config(name="qwen3/8B", **fields)


def test_dense_pipeline_counts_rows_and_accumulation_separately(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "5")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "13")
    model = _model(pp=2, num_pp_microbatches=4)
    train = make_test_train_config(data_loading="full_preload", local_batch_size=2, global_batch_size=48)
    plan = plan_inputs(model, train, dp=3)
    assert train.data_loading == "full_preload" and not train.uses_grain
    assert plan.kind == "in_memory"
    assert plan.tokens_per_microbatch_per_dp_rank == 2 * train.seq_len
    assert (plan.rows_per_accumulation_group, plan.rows_per_step) == (24, 48)
    assert (plan.gradient_accumulation_steps, plan.microbatches_per_step) == (2, 8)
    assert plan.token_target is plan.rollout_slots is None
    assert any("sample availability" in check for check in plan.pending)
    with pytest.raises(ValueError, match=r"train.global_batch_size=48.*multiple of 40"):
        plan_inputs(model, train, dp=5)
    assert plan == plan_inputs(model, train, dp=3)
    assert model.dp_shard == -1
    with pytest.raises(FrozenInstanceError):
        plan.rows_per_step = 1


def test_dense_automatic_budget_preserves_sentinel_and_explicit_fields():
    model = _model(pp=2, num_pp_microbatches=4)
    train = make_test_train_config(data_loading="full_preload", local_batch_size=2)
    before = train.model_dump_json(), train.model_fields_set.copy()
    for dp in (1, 3):
        plan = plan_inputs(model, train, dp=dp)
        assert plan.rows_per_step == 2 * dp * 4
        assert plan.gradient_accumulation_steps == 1
        assert plan.microbatches_per_step == 4
    assert before == (train.model_dump_json(), train.model_fields_set)
    assert train.global_batch_size == -1


@pytest.mark.parametrize("dp", [False, True, -1, 0, 1.5, "2"])
def test_invalid_dp_never_derives_a_budget(dp):
    with pytest.raises(ValueError, match="dp.*positive integer"):
        plan_inputs(_model(), make_test_train_config(), dp=dp)


def test_rollout_count_is_independent_of_microbatch_width_and_generator_ranks():
    rl = _make_config(train=_train(local_batch_size=3))
    plan = plan_inputs(rl.model, rl.train, dp=2, rl=rl)
    assert rl.train.receives_rollouts and not rl.train.uses_grain
    assert plan.kind == "rl"
    assert plan.tokens_per_microbatch_per_dp_rank == 3 * rl.train.seq_len
    assert (plan.prompt_groups, plan.group_size, plan.rollout_slots) == (2, 2, 4)
    assert plan.rows_per_step is plan.gradient_accumulation_steps is plan.token_target is None
    assert plan.nonempty_update_groups is None
    assert any("accumulation" in check for check in plan.pending)
    assert any("Admitted groups" in check for check in plan.pending)
    assert any("packing" in check for check in plan.pending)
    with pytest.raises(ValueError, match=r"trainer_gpus=2.*DP degree 2"):
        plan_inputs(rl.model, rl.train, dp=rl.resources.allocated_gpu_count, rl=rl)
    with pytest.raises(ValueError, match="same RLConfig"):
        plan_inputs(rl.model, _train(), dp=2, rl=rl)
    with pytest.raises(ValueError, match="saved_target.*streaming"):
        plan_inputs(rl.model, rl.train, dp=2, rl=rl, saved_target=128)


def test_single_turn_rollouts_that_fit_dp_need_one_group_per_nonempty_update():
    rl = _make_config(resources=_resources(trainer_gpus=4))
    plan = plan_inputs(rl.model, rl.train, dp=4, rl=rl)
    assert plan.nonempty_update_groups == 1
    assert plan.gradient_accumulation_steps is None
    assert not any("accumulation" in check for check in plan.pending)
    assert any("Admitted groups" in check for check in plan.pending)


def test_grain_preserves_logical_budget_across_dp_resize():
    model = _model()
    train = make_test_train_config(seq_len=128, local_batch_size=2)
    fresh = plan_inputs(model, train, dp=3)
    assert train.data_loading == "streaming" and train.uses_grain
    assert fresh.kind == "grain"
    assert (fresh.token_target, fresh.target_source, fresh.budget_policy) == (768, "auto", "exact")
    restored = plan_inputs(model, train, dp=8, saved_target=fresh.token_target)
    assert (restored.token_target, restored.target_source) == (768, "saved")
    assert restored.rows_per_step is restored.gradient_accumulation_steps is restored.rollout_slots is None
    assert any("cursor" in check for check in restored.pending)
    assert any("packing" in check for check in restored.pending)
    assert plan_inputs(model, train, dp=8).token_target == 2048
    assert train.global_batch_size == -1


def test_grain_explicit_target_may_cross_row_groups_but_must_match_checkpoint():
    train = make_test_train_config(seq_len=128, local_batch_size=2, global_batch_size=3)
    model = _model()
    plan = plan_inputs(model, train, dp=4, saved_target=384)
    assert (plan.token_target, plan.target_source) == (384, "explicit")
    with pytest.raises(ValueError, match=r"train.global_batch_size=3.*saved_target=512.*global_batch_size=-1"):
        plan_inputs(model, train, dp=4, saved_target=512)
    with pytest.raises(ValueError, match="streaming.*model.pp=1"):
        plan_inputs(_model(pp=2, num_pp_microbatches=2), train, dp=4)


@pytest.mark.parametrize("saved", [False, True, -1, 0, 1.5, "256"])
def test_saved_target_is_a_strictly_positive_grain_budget(saved):
    with pytest.raises(ValueError, match="saved_target.*positive integer"):
        plan_inputs(_model(), make_test_train_config(), dp=2, saved_target=saved)


def test_saved_target_is_grain_only_and_honors_its_budget_policy():
    model = _model()
    dense = make_test_train_config(data_loading="full_preload")
    with pytest.raises(ValueError, match="saved_target.*streaming"):
        plan_inputs(model, dense, dp=2, saved_target=128)
    cycle = make_test_train_config(steps=3, seq_len=128, grain_end_policy="cycle")
    with pytest.raises(ValueError, match="cycle.*divisible"):
        plan_inputs(model, cycle, dp=2, saved_target=129)
    cumulative = make_test_train_config(seq_len=128, grain_budget_policy="cumulative")
    with pytest.raises(ValueError, match="cumulative.*train.seq_len"):
        plan_inputs(model, cumulative, dp=2, saved_target=127)
    assert plan_inputs(model, cumulative, dp=2, saved_target=256).budget_policy == "cumulative"


@pytest.mark.parametrize("path_field", ["resume_from", "initial_load_path"])
def test_unknown_restore_budget_is_not_inferred_from_new_mesh(path_field):
    model = _model()
    train = make_test_train_config(**{path_field: "/private/never-open-this"})
    pending = plan_inputs(model, train, dp=8)
    assert pending.token_target is pending.target_source is None
    assert any("saved_target" in check for check in pending.pending)
    assert "/private/" not in json.dumps(asdict(pending))
    explicit = make_test_train_config(global_batch_size=3, **{path_field: "/private/never-open-this"})
    expected = plan_inputs(model, explicit, dp=8)
    assert expected.token_target == 3 * train.seq_len
    assert any("saved_target" in check for check in expected.pending)


@pytest.mark.parametrize("flag", ["initial_load_in_hf", "initial_load_model_only"])
def test_weights_only_seed_uses_fresh_grain_target(flag):
    train = make_test_train_config(initial_load_path="/private/weights", **{flag: True})
    plan = plan_inputs(_model(), train, dp=8)
    assert (plan.token_target, plan.target_source) == (8 * train.seq_len, "auto")
