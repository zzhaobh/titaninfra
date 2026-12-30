"""Mini loop defaults must preserve both admission and optimizer identities."""

import pytest
import torch

from recipes.inkling2_mini import grpo, pretrain, sft
from tests.test_inkling2_dist_muon_vlm import _MetaMuon
from titaninfra.checkpointing.grain import _mini_dist_muon_recipe
from titaninfra.config import DistMuonConfig, inkling2_loop_settings, preflight
from titaninfra.config._dist_muon import resolve_dist_muon
from titaninfra.config._grain_schedule import layer_rates, schedule_recipe
from titaninfra.config.train import resolve_lr_schedule
from titaninfra.engine._pretrain_helpers import _build_optimizer_config
from titaninfra.engine.pretrain import build_model_spec
from titaninfra.optimizers import inkling2_dist_muon_container as container
from titaninfra.optimizers.resume import LRSchedulersContainer
from titaninfra.rl.task_pair import mini_dist_muon_digest


def _identity(recipe, train):
    if train.receives_rollouts:
        config = recipe.config.model_copy(update={"train": train})
        plan = preflight(cluster=recipe.cluster, rl=config)
        resume = mini_dist_muon_digest(config)
        assert resume
    else:
        plan = preflight(cluster=recipe.cluster, model=recipe.model, train=train)
        mesh = {"dp_replicate": 1, "dp_shard": 8, "ep": 8}
        resume = schedule_recipe(train), layer_rates(train), _mini_dist_muon_recipe(train, mesh)
    plan.require_valid()
    return plan.recipe_sha256, resume


@pytest.mark.parametrize("recipe", [pretrain, sft, grpo], ids=["pretrain", "sft", "grpo"])
def test_loop_default_preserves_explicit_optimizer_and_admission(recipe):
    train = recipe.config.train if recipe is grpo else recipe.train
    opt = train.optimizer
    original = inkling2_loop_settings("Mini", loop_lr_multiplier=0.5)
    assert recipe.loop == original
    control = train.model_copy(update={"optimizer": {"layer_lr_overrides": original.layer_lr_overrides}})
    assert opt.model_fields_set == control.optimizer.model_fields_set
    fingerprint, resume = _identity(recipe, train)
    assert _identity(recipe, control) == (fingerprint, resume)
    full_rate = train.model_copy(update={"optimizer": {"layer_lr_overrides": None}})
    changed, incompatible = _identity(recipe, full_rate)
    assert changed != fingerprint
    assert incompatible != resume

    # Same EP8 math does not imply the same worker admission fingerprint.
    fields = {key: getattr(opt, key) for key in opt.model_fields_set}
    for key in ("muon_gather_mode", "muon_include_router", "dist_muon_compile_ns"):
        reduced = fields.copy()
        del reduced[key]
        edited = train.model_copy(update={"optimizer": DistMuonConfig(**reduced)})
        assert resolve_dist_muon(edited, recipe.model) == resolve_dist_muon(train, recipe.model)
        assert edited.optimizer.model_dump() == opt.model_dump(exclude={key})
        other, restored = _identity(recipe, edited)
        assert other != fingerprint
        assert restored == resume


@pytest.mark.parametrize(
    "recipe,adam_lr,muon_lr,first,second",
    [(pretrain, 1e-5, 1e-5, 1 / 5, 2 / 5), (sft, 5e-6, 5e-6, 1 / 3, 2 / 3), (grpo, 1e-6, 5e-6, 1.0, 0.55)],
    ids=["pretrain", "sft", "grpo"],
)
def test_mini_loop_rates_at_first_two_updates(recipe, adam_lr, muon_lr, first, second, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setattr(container, "Inkling2DistMuon", _MetaMuon)
    train = recipe.config.train if recipe is grpo else recipe.train
    spec = build_model_spec(recipe.model, train)
    with torch.device("meta"):
        model = spec.build()
    if train.receives_rollouts:
        model.vision_encoder.requires_grad_(False)
        config = _build_optimizer_config(train, [], recipe.model, stage="rl")
    else:
        config = _build_optimizer_config(train, [], recipe.model, spec, streams=recipe.streams)
    optimizer = config.build(model_parts=[model])
    assert not any(p.requires_grad for p in model.vision_encoder.parameters())
    schedule = LRSchedulersContainer.Config(**resolve_lr_schedule(train, main_steps=train.steps))
    bound = schedule.build(optimizers=optimizer, training_steps=train.steps)
    assert len(bound.schedulers) == 4
    assigned = set()
    for item in bound.schedulers:
        (group,) = item.optimizer.param_groups
        (base,) = item.base_lrs
        (factor,) = item.lr_lambdas
        assert group["lr"] == pytest.approx(base * first)
        assert (factor(0), factor(1)) == pytest.approx((first, second))
        rate = muon_lr if isinstance(item.optimizer, _MetaMuon) else adam_lr
        for name in group["param_names"]:
            assert name not in assigned
            assigned.add(name)
            shared = name.startswith("layers.") and 6 <= int(name.split(".")[1]) < 18
            assert base == rate * (0.5 if shared else 1.0)
    assert assigned == {name for name, p in model.named_parameters() if p.requires_grad}
