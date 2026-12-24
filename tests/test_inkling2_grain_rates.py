"""Bind a Grain continuation to the original freeze and LR decisions."""

from types import SimpleNamespace as NS

import pytest
import torch

from titaninfra.checkpointing.grain import _check_frozen, _layer_schedule, contract, phase
from titaninfra.engine.pretrain import _apply_moe_config
from titaninfra.models.inkling2_loop.flavors import model_registry
from titaninfra.models.inkling2_loop.training import layer_lr_overrides


def test_freeze_contract_requires_declared_complete_router_set():
    spec = model_registry("debugmodel")
    train = NS(optimizer=NS(layer_lr_overrides=None))
    assert _layer_schedule(spec, train) == {}
    rules = layer_lr_overrides("debugmodel", freeze_router=True)
    train.optimizer.layer_lr_overrides = rules
    spec = _apply_moe_config(spec, None, None, freeze_router=True)
    schedule = _layer_schedule(spec, train)
    assert schedule == {"freeze_router": True, "layer_lr_overrides": [list(pair) for pair in rules.items()]}
    with torch.device("meta"):
        model = spec.build()
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params)
    _, groups = contract(model, [optim], 0, {**schedule, "recipe": [None] * 8 + ["fp32"]})
    assert "layers.2.feed_forward.router.gate.weight" not in groups
    names = set(dict(model.named_parameters()))
    frozen = names - set(groups)
    assert len(frozen) == 8
    for bad in (set(), set(sorted(frozen)[1:]), frozen | {"lm_head.weight"}):
        with pytest.raises(ValueError, match="inconsistent Grain"):
            _check_frozen(names, bad, names, schedule)
    with pytest.raises(ValueError, match="inconsistent Grain"):
        _check_frozen(names, frozen, names, {})


@pytest.mark.parametrize("router", [False, True])
def test_vision_freeze_contract_is_independent_of_image_activity(router):
    spec = model_registry("debugmodel")
    if router:
        spec = _apply_moe_config(spec, None, None, freeze_router=True)
    schedule = _layer_schedule(spec, NS(freeze_params=["vision_encoder"]))
    assert schedule == {
        "frozen_vision": {"backbone": "vision_encoder", "connector": "vision_encoder.merger"},
        **({"freeze_router": True} if router else {}),
    }
    with torch.device("meta"):
        model = spec.build()
    model.vision_encoder.requires_grad_(False)
    names = set(dict(model.named_parameters()))
    vision = {n for n in names if n.startswith("vision_encoder.")}
    merger = {n for n in vision if n.startswith("vision_encoder.merger.")}
    assert merger and merger < vision
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    for inactive in (set(), vision):
        _, groups = contract(model, [opt], 0, {**schedule, "recipe": [None] * 8 + ["fp32"]}, inactive)
        frozen = names - set(groups)
        assert vision <= frozen and len(frozen - vision) == (8 if router else 0)
        for bad in (frozen - vision, frozen - merger, frozen | {"lm_head.weight"}):
            with pytest.raises(ValueError, match="inconsistent Grain"):
                _check_frozen(names, bad, inactive, schedule)
        with pytest.raises(ValueError, match="inconsistent Grain"):
            _check_frozen(names - merger, frozen - merger, inactive, schedule)
    assert _layer_schedule(None, NS(freeze_params=["vision_encoder"])) == {}


def test_disjoint_tower_and_projector_bind_both_scopes():
    from titaninfra.models.vision_training import VisionParameterLayout

    layout = VisionParameterLayout("vision_tower", "projector")
    spec = NS(_owner=NS(vision_parameter_layout=layout))
    schedule = _layer_schedule(spec, NS(freeze_params=["vision_tower", "projector"]))
    names = {"vision_tower.x", "projector.x", "projector_suffix.x", "layers.0.projector.x"}
    assert layout.partition(names) == ({"vision_tower.x"}, {"projector.x"})
    _check_frozen(names, {"vision_tower.x", "projector.x"}, set(), schedule)
    with pytest.raises(ValueError, match="inconsistent Grain"):
        _check_frozen(names, {"vision_tower.x"}, set(), schedule)
    with pytest.raises(ValueError, match="inconsistent Grain"):
        _layer_schedule(spec, NS(freeze_params=["vision_tower"]))
    with pytest.raises(ValueError, match="cannot contain"):
        VisionParameterLayout("vision_tower.inner", "vision_tower")


def test_schedule_binds_order_for_first_match_optimizer_groups():
    a = {"router": 0.2, "layer": 0.5}
    b = dict(reversed(list(a.items())))
    assert _layer_schedule(None, NS(optimizer=NS(layer_lr_overrides=a))) != _layer_schedule(
        None, NS(optimizer=NS(layer_lr_overrides=b))
    )


def test_grain_layered_adamw_saves_each_group_rate_even_when_warmup_rates_coincide():
    model = torch.nn.Linear(3, 3)
    opt = torch.optim.AdamW([{"params": [model.weight], "lr": 0.0}, {"params": [model.bias], "lr": 0.0}])
    scheduler = NS(
        optimizer=opt,
        last_epoch=0,
        base_lrs=[0.5, 1.0],
        lr_lambdas=[lambda step: float(step)] * 2,
        host_lrs=[0.0, 0.0],
    )
    schedulers = NS(schedulers=[scheduler], get_metrics=lambda: {})
    engine = NS(model_parts=[model], optim=NS(lr_schedulers=schedulers), num_completed_steps=0)
    actual = phase(NS(engine=engine), {"layer_lr_overrides": [["weight", 0.5]]})
    assert actual["lr"] == {"weight": 0.0, "bias": 0.0}
    assert actual["next_lr"] == {"weight": 0.5, "bias": 1.0}
