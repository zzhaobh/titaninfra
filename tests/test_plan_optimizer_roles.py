"""Check observed group ownership against the validated recipe, independently of group order."""

from dataclasses import replace

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import _critic, _gae_ppo_algorithm, _make_config, _train
from tests.test_preflight_mini_grain import _dist_muon_config
from titaninfra.config import ClusterConfig, preflight
from titaninfra.planning.resolution import OptimizerGroupReceipt, RuntimeReceipt


def _observed(*groups):
    return RuntimeReceipt(rank=0, update_step=1, optimizer_groups=groups)


def _adamw(index, initial, **fields):
    return OptimizerGroupReceipt(
        optimizer_type="AdamW", optimizer_index=0, group_index=index, initial_lr=initial, **fields
    )


def test_ppo_value_head_is_separate_from_actor_and_layer_overrides():
    rl = _make_config(
        algorithm=_gae_ppo_algorithm(critic=_critic(lr_multiplier=2.0)),
        train=_train(optimizer={"layer_lr_overrides": {".*": 0.5}}),
    )
    plan = preflight(rl=rl, cluster=ClusterConfig(gpus_per_node=8))
    lr = rl.train.optimizer.lr
    head = _adamw(5, 2 * lr, role="value_head", lr=lr, actual_step_lr=lr, scheduler_lr=lr)
    layer = _adamw(0, lr / 2, rule=".*")
    report = plan.explain(rl=rl, observed=_observed(layer, head))
    rates = {(rate.role, rate.rule): rate for rate in report.learning_rates}
    value = rates["value_head", None]
    assert value.receipt == head and value.multiplier == 2
    assert value.initial_lr.status == value.step_lr.status == "verified"
    assert value.initial_lr.source == "train.optimizer.lr * rl.algorithm.critic.lr_multiplier"
    assert rates["standard", ".*"].initial_lr.resolved == lr / 2
    assert rates["standard", None].initial_lr.status == "pending"
    for wrong, message in [
        (replace(head, role="standard"), "initial_lr"),
        (replace(head, initial_lr=lr), "initial_lr"),
        (replace(head, scheduler_lr=lr / 2), "scheduler"),
        (replace(head, rule=".*"), "role"),
        (replace(head, optimizer_type="Muon"), "optimizer type"),
    ]:
        with pytest.raises(ValueError, match=message):
            plan.explain(rl=rl, observed=_observed(wrong))


def test_explicit_unit_multiplier_still_has_a_distinct_value_head():
    rl = _make_config(algorithm=_gae_ppo_algorithm(critic=_critic(lr_multiplier=1.0)))
    plan = preflight(rl=rl, cluster=ClusterConfig(gpus_per_node=8))
    actor = _adamw(0, rl.train.optimizer.lr)
    head = replace(actor, group_index=1, role="value_head")
    report = plan.explain(rl=rl, observed=_observed(head, actor))
    assert {rate.role: rate.receipt for rate in report.learning_rates} == {"standard": actor, "value_head": head}


def test_ppo_shared_rate_has_no_dedicated_group():
    rl = _make_config(algorithm=_gae_ppo_algorithm())
    plan = preflight(rl=rl, cluster=ClusterConfig(gpus_per_node=8))
    base = _adamw(0, rl.train.optimizer.lr)
    report = plan.explain(rl=rl, observed=_observed(base))
    assert [rate.role for rate in report.learning_rates] == ["standard"]
    with pytest.raises(ValueError, match="role"):
        plan.explain(rl=rl, observed=_observed(replace(base, role="value_head")))


def test_rollout_vision_freeze_does_not_create_optimizer_groups():
    rl = _make_config(train=_train(vision_training={"connector": {"freeze": True, "lr_multiplier": 0.5}}))
    plan = preflight(rl=rl, cluster=ClusterConfig(gpus_per_node=8))
    assert [entry.role for entry in plan.explain(rl=rl).learning_rates] == ["standard"]
    for role in ("vision_backbone", "vision_connector"):
        with pytest.raises(ValueError, match="role"):
            plan.explain(rl=rl, observed=_observed(_adamw(1, rl.train.optimizer.lr, role=role)))


def test_preload_freeze_requires_explicit_role_and_exact_recipe_pattern():
    model = make_test_model_config(name="qwen3/8B")
    train = make_test_train_config(
        data_loading="full_preload", freeze_params=["tok_embeddings"], optimizer={"layer_lr_overrides": {"layers": 0.5}}
    )
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=2))
    lr = train.optimizer.lr
    base = _adamw(0, lr)
    layer = _adamw(1, lr / 2, rule="layers")
    frozen = _adamw(2, 0.0, role="freeze", rule="tok_embeddings", actual_step_lr=0.0)
    with pytest.raises(ValueError, match="role"):
        plan.explain(model=model, train=train, observed=_observed(replace(base, role="vision_connector")))
    report = plan.explain(model=model, train=train, observed=_observed(frozen, base, layer))
    rate = next(rate for rate in report.learning_rates if rate.role == "freeze")
    assert rate.receipt == frozen and rate.initial_lr.status == "verified"
    assert rate.initial_lr.resolved == rate.multiplier == 0.0
    assert rate.step_lr.status == "pending"
    verified = plan.explain(model=model, train=train, observed=_observed(replace(frozen, scheduler_lr=0.0)))
    assert next(rate for rate in verified.learning_rates if rate.role == "freeze").step_lr.status == "verified"
    for wrong, message in [
        (replace(base, initial_lr=0.0), "initial_lr"),
        (replace(layer, initial_lr=0.0), "initial_lr"),
        (replace(frozen, initial_lr=lr), "initial_lr"),
        (replace(frozen, actual_step_lr=lr), "actual_step_lr"),
        (replace(frozen, actual_step_lr=None, lr=lr), "lr"),
        (replace(frozen, actual_step_lr=None, scheduler_lr=lr), "scheduler_lr"),
        (replace(frozen, rule=None), "rule"),
        (replace(frozen, rule="layers"), "rule"),
        (replace(frozen, role="standard"), "role"),
    ]:
        with pytest.raises(ValueError, match=message):
            plan.explain(model=model, train=train, observed=_observed(wrong))


def test_grain_and_rl_freeze_before_optimizer_creation():
    model, train = _dist_muon_config(2, 4)
    rl = _make_config(train=_train(freeze_params=["vision_encoder"]))
    frozen = _adamw(0, 0.0, role="freeze", rule="vision_encoder")
    for recipe in (dict(model=model, train=train), dict(rl=rl)):
        plan = preflight(**recipe, cluster=ClusterConfig(gpus_per_node=8))
        assert all(rate.role != "freeze" for rate in plan.explain(**recipe).learning_rates)
        with pytest.raises(ValueError, match="role"):
            plan.explain(**recipe, observed=_observed(frozen))
