"""SFT 18 with genuine decoder freezing and native first-match AdamW groups."""

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.conftest import make_test_model_config
from tests.grain_train_support import recipe
from tests.training_controls import build_ordinary_config
from titaninfra.config._grain import supports_grain_adamw_freeze, validate_grain_decoder
from titaninfra.engine._pretrain_helpers import _bind_target_freeze, _build_optimizer_config
from titaninfra.engine.grain import bind_schedule
from titaninfra.engine.vision_optimizer import bind_trainable_clipping


def _model(**overrides):
    options = dict(
        name="deepseek_v3/moonlight_16b_a3b", ep=8, dp_shard=-1, dp_replicate=1, ep_backend="standard",
        attn_mask_type="block_causal", ac_mode="selective", moe_load_balance_coeff=1e-4,
    )
    return make_test_model_config(**(options | overrides))


def _train(**rates):
    return recipe(
        steps=20, seq_len=8192, global_batch_size=8, freeze_params=["tok_embeddings"],
        scheduler={"warmup_steps": 5},
        optimizer={
            "lr": 1e-5, "weight_decay": 0.1, "implementation": "for-loop",
            "layer_lr_overrides": rates or {"gate": 0.1},
        },
    )


def test_moonlight_native_adamw_owns_every_live_parameter_once():
    model, train = _model(), _train()
    assert validate_grain_decoder(model, train, world_size=8) == "sequence_aux"
    assert supports_grain_adamw_freeze(_model(ep_backend="deepep"), train)
    cfg = build_ordinary_config(model, train)
    with torch.device("meta"):
        target = cfg.model.build()
    assert not target.tok_embeddings.weight.requires_grad and target.lm_head.weight.requires_grad
    owner = target._target_ownership
    assert owner.frozen == ("tok_embeddings.weight",)
    native = cfg.optim.optimizer.build(model_parts=[target])
    owner.verify([target], native)
    gates, other = (leaf.param_groups[0] for leaf in native.optimizers)
    expected = {f"layers.{i}.feed_forward.router.gate.weight" for i in range(1, 27)}
    assert set(gates["param_names"]) == expected
    assert set(other["param_names"]) == set(owner.trainable) - expected
    assert "lm_head.weight" in other["param_names"]
    assert gates["lr"] == pytest.approx(1e-6) and other["lr"] == pytest.approx(1e-5)


def test_router_freeze_requires_a_router_with_native_freeze_support():
    with pytest.raises(ValueError, match="freeze_router requires"):
        _model(freeze_router=True)


@pytest.mark.parametrize("unsupported", [dict(moe_aux_loss_coeff=1e-4), dict(compile=True)])
def test_router_freeze_profile_does_not_relax_the_other_grain_guards(unsupported):
    model, train = _model().model_copy(update=unsupported), _train()
    assert not supports_grain_adamw_freeze(model, train)
    with pytest.raises(ValueError, match="layer_lr_overrides"):
        validate_grain_decoder(model, train, world_size=8)


@dataclass
class _SmallDecoder:
    def build(self):
        return nn.Sequential(OrderedDict(
            tok_embeddings=nn.Embedding(5, 4), gate=nn.Linear(4, 3, bias=False), lm_head=nn.Linear(3, 2),
        ))


def _tiny(cfg):
    target = _bind_target_freeze(_SmallDecoder(), ("tok_embeddings",), legacy_zero_lr=False).build()
    with torch.no_grad():
        for p in target.parameters():
            p.fill_(0.1)
    optim = cfg.optim.build(
        model_parts=[target], parallelism_context=None, training_steps=cfg.training.steps, pp_has_last_stage=True
    )
    bind_trainable_clipping(optim, [target])
    return target, optim


def _step(target, optim):
    before = {name: p.detach().clone() for name, p in target.named_parameters()}
    optim.optimizers.zero_grad(set_to_none=True)
    target(torch.tensor([0, 1, 2])).sum().backward()
    frozen = target.tok_embeddings.weight
    assert frozen.grad is None and frozen not in set(optim.parameters)
    assert all(p.grad is not None for p in optim.parameters)
    torch.nn.utils.clip_grad_norm_(optim.parameters, 1.0, error_if_nonfinite=True)
    optim.optimizers.step()
    optim.lr_schedulers.step()
    target._target_ownership.verify([target], optim.optimizers, clipping=optim.parameters)
    for name, param in target.named_parameters():
        assert param.equal(before[name]) is (param is frozen)
    assert {p for leaf in optim.optimizers.optimizers for p in leaf.state} == set(optim.parameters)


def test_group_rates_and_first_restored_update_exclude_frozen_state():
    train = _train()
    cfg = build_ordinary_config(_model(), train)
    bind_schedule(cfg, train, SimpleNamespace(main_steps=20, cfg=SimpleNamespace(calibration=0)))
    target, optim = _tiny(cfg)
    _step(target, optim)
    state = deepcopy(optim.optimizers.state_dict())
    assert all("tok_embeddings" not in name for name in state)
    restored, resumed = _tiny(cfg)
    restored.load_state_dict(target.state_dict())
    resumed.optimizers.load_state_dict(state)
    resumed.lr_schedulers.load_state_dict(optim.lr_schedulers.state_dict())
    for current in (optim, resumed):
        gates, other = (leaf.param_groups[0] for leaf in current.optimizers.optimizers)
        assert gates["lr"] == pytest.approx(1e-6 * 2 / 5)
        assert other["lr"] == pytest.approx(1e-5 * 2 / 5)
    _step(target, optim)
    _step(restored, resumed)
    torch.testing.assert_close(restored.state_dict(), target.state_dict(), atol=0, rtol=0)
    actual, expected = resumed.optimizers.state_dict(), optim.optimizers.state_dict()
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if key.startswith("state."):
            torch.testing.assert_close(actual[key], value, atol=0, rtol=0)
        else:
            assert actual[key] == value


def test_override_entries_must_match_the_recipe_and_preserve_first_match_order():
    model, train = _model(), _train(gate=0.1, weight=0.5)
    cfg = build_ordinary_config(model, train)
    first, second, other = cfg.optim.optimizer.optimizers
    for entries in ([], [second, first], [first, second, other], [replace(first, lr=1e-5), second]):
        with pytest.raises(ValueError, match="layer_lr_overrides"):
            _build_optimizer_config(train, entries, model)
    _, optim = _tiny(cfg)
    assert [leaf.param_groups[0]["param_names"] for leaf in optim.optimizers.optimizers] == [
        ["gate.weight"], ["lm_head.weight"], ["lm_head.bias"],
    ]
    cfg.optim.optimizer.optimizers = [other]
    with pytest.raises(ValueError, match="layer_lr_overrides"):
        _tiny(cfg)


@pytest.mark.parametrize("rules", [{"tok_embeddings": 0.0}, {"gate": 0.1, "gate.weight": 0.2}])
def test_frozen_or_already_claimed_override_cannot_silently_disappear(rules):
    cfg = build_ordinary_config(_model(), _train(**rules))
    with pytest.raises(ValueError, match="matched no parameters"):
        _tiny(cfg)
