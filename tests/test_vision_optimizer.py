"""Verify the actual AdamW groups and Grain schedule for both supported vision layouts."""

from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed.checkpoint as dcp

from tests.grain_train_support import recipe
from tests.test_preflight_mini_grain import _model as mini_model
from tests.test_preflight_mini_grain import _train as mini_train
from titaninfra.checkpointing.grain import _check_frozen, _layer_schedule, _schedule_recipe, contract, phase
from titaninfra.config import ClusterConfig, preflight
from titaninfra.engine._pretrain_helpers import _adamw_shared_kwargs, _build_optimizer_config, _layer_lr_adamw_groups
from titaninfra.engine.vision_optimizer import bind_trainable_clipping
from titaninfra.models.vision_training import VisionParameterLayout
from titaninfra.planning.resolution import GroupRole, OptimizerGroupReceipt, RuntimeReceipt


def _parts(nested=True):
    model = torch.nn.Module()
    layout = (
        VisionParameterLayout("vision_encoder", "vision_encoder.merger")
        if nested
        else VisionParameterLayout("vision_tower", "projector")
    )
    model.vision_parameter_layout = layout
    backbone = torch.nn.Module()
    if nested:
        backbone.layers = torch.nn.ModuleDict({"0": torch.nn.Linear(2, 3), "1": torch.nn.Linear(3, 3)})
        backbone.merger = torch.nn.Linear(3, 3)
    else:
        backbone.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 3), torch.nn.Linear(3, 3)])
        model.projector = torch.nn.Linear(3, 3)
    model.add_module(layout.backbone, backbone)
    model.language = torch.nn.Linear(3, 2)
    model.layers = torch.nn.ModuleDict({"6": torch.nn.Linear(2, 2)})
    return model, NS(_owner=NS(vision_parameter_layout=layout))


def _build(train, model, spec, *, images=True):
    groups = _layer_lr_adamw_groups(train, _adamw_shared_kwargs(train))
    cfg = _build_optimizer_config(
        train,
        groups,
        NS(pp=1),
        spec,
        streams=[NS(data_type="messages", resolution_policy=object() if images else None)],
    )
    cached = list(model.parameters())
    result = NS(parameters=cached, optimizers=cfg.build(model_parts=[model]))
    bind_trainable_clipping(result, [model])
    return result


def _vision_step(optim, model):
    optim.optimizers.zero_grad(set_to_none=True)
    loss = sum((index + 1) * parameter.float().square().sum() for index, parameter in enumerate(model.parameters()))
    loss.backward()
    optim.optimizers.step()
    optim.lr_schedulers.step()


def _equal_tree(left, right):
    if torch.is_tensor(left):
        return torch.is_tensor(right) and left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_equal_tree(left[key], right[key]) for key in left)
        )
    if isinstance(left, (tuple, list)):
        return (
            isinstance(right, type(left))
            and len(left) == len(right)
            and all(_equal_tree(a, b) for a, b in zip(left, right, strict=True))
        )
    return left == right


def _clone_tree(value):
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: _clone_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_clone_tree(item) for item in value)
    if isinstance(value, list):
        return [_clone_tree(item) for item in value]
    return value


def _dcp_view(model, optim):
    return {
        "model": {name: value.detach().clone() for name, value in model.state_dict().items()},
        "optimizer": optim.optimizers.state_dict(),
        "scheduler": optim.lr_schedulers.state_dict(),
    }


@pytest.mark.parametrize(
    "controls, active",
    [
        (
            {"backbone": {"lr_multiplier": 0.25}, "connector": {"lr_multiplier": 0.75}},
            {"vision_backbone": 0.25, "vision_connector": 0.75},
        ),
        ({"backbone": {"freeze": True, "lr_multiplier": 0.25}}, {"vision_connector": 1.0}),
        ({"connector": {"freeze": True}}, {"vision_backbone": 1.0}),
    ],
)
def test_plan_explains_actual_vision_groups(controls, active):
    config, train = mini_model(), mini_train(vision_training=controls)
    plan = preflight(model=config, train=train, cluster=ClusterConfig(nodes=2, gpus_per_node=8))
    model, spec = _parts()
    optim = _build(train, model, spec)
    params = dict(model.named_parameters())
    backbone, connector = model.vision_parameter_layout.partition(params)
    owners: dict[torch.nn.Parameter, GroupRole] = {
        p: "vision_backbone" if name in backbone else "vision_connector" if name in connector else "standard"
        for name, p in params.items()
    }
    # Read the initial rates before attaching a scheduler. An inherited rate can equal the language rate.
    groups = []
    for i, leaf in enumerate(optim.optimizers.optimizers):
        assert isinstance(leaf, torch.optim.AdamW)
        for j, group in enumerate(leaf.param_groups):
            (role,) = {owners[p] for p in group["params"]}
            groups.append(
                OptimizerGroupReceipt(
                    optimizer_type="AdamW",
                    optimizer_index=i,
                    group_index=j,
                    role=role,
                    initial_lr=float(group["lr"]),
                )
            )

    def explain(*rows):
        observed = RuntimeReceipt(rank=0, update_step=1, optimizer_groups=rows)
        return plan.explain(model=config, train=train, observed=observed)

    expected = {"standard": 1.0, **active}
    assert {group.role for group in groups} == expected.keys()
    rates = explain(*groups).learning_rates
    assert len(rates) == len(groups) == len(expected)
    assert {rate.role: rate.multiplier for rate in rates} == expected
    for rate in rates:
        assert rate.rule is None and rate.initial_lr.status == "verified"
        assert rate.initial_lr.observed == pytest.approx(train.optimizer.lr * expected[rate.role])
        assert rate.step_lr.status == "pending"
    if len(active) == 2:
        backbone_group = next(group for group in groups if group.role == "vision_backbone")
        with pytest.raises(ValueError, match="initial_lr"):
            explain(replace(backbone_group, initial_lr=train.optimizer.lr))
        with pytest.raises(ValueError, match="initial_lr"):
            explain(replace(backbone_group, role="vision_connector"))


@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("freeze_backbone", [True, False])
@pytest.mark.parametrize("freeze_connector", [True, False])
def test_ownership_actual_scheduled_lr_freeze_and_grain_contract(nested, freeze_backbone, freeze_connector):
    from titaninfra.optimizers.resume import LRSchedulersContainer

    model, spec = _parts(nested)
    cfg = recipe(
        optimizer={"implementation": "for-loop", "layer_lr_overrides": {r"^layers\.6\.": 0.5}},
        vision_training={
            "backbone": {"freeze": freeze_backbone, "lr_multiplier": 0.25},
            "connector": {"freeze": freeze_connector, "lr_multiplier": 0.75},
        },
    )
    optim = _build(cfg, model, spec)
    optim.lr_schedulers = LRSchedulersContainer.Config(warmup_steps=2, decay_type="cosine").build(
        optimizers=optim.optimizers, training_steps=5
    )
    engine = NS(optim=optim, model_parts=[model], num_completed_steps=0)
    schedule = _layer_schedule(spec, cfg)
    schedule["recipe"] = _schedule_recipe(cfg)
    backbone, connector = model.vision_parameter_layout.partition(dict(model.named_parameters()))
    block_prefix, connector_prefix = (
        ("vision_encoder.layers.", "vision_encoder.merger.") if nested else ("vision_tower.blocks.", "projector.")
    )
    assert backbone == {f"{block_prefix}{index}.{name}" for index in (0, 1) for name in ("weight", "bias")}
    assert connector == {f"{connector_prefix}{name}" for name in ("weight", "bias")}
    frozen = (backbone if freeze_backbone else set()) | (connector if freeze_connector else set())
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    assert {n for n, p in model.named_parameters() if not p.requires_grad} == frozen
    assert set(optim.parameters) == {p for p in model.parameters() if p.requires_grad}
    _check_frozen(before, frozen, (), schedule)
    contract(model, optim.optimizers.optimizers, 0, schedule)
    for step in range(4):
        rates = phase(NS(engine=engine, dataloader=NS(mm=True)), schedule)["lr"]
        assert rates.keys() == before.keys() - frozen
        base = rates["language.weight"]
        for name in rates:
            factor = (
                0.25 if name in backbone else 0.75 if name in connector else 0.5 if name.startswith("layers.") else 1
            )
            assert rates[name] == pytest.approx(base * factor)
        optim.optimizers.zero_grad()
        sum(p.float().sum() for p in model.parameters()).backward()
        assert all((p.grad is None) == (name in frozen) for name, p in model.named_parameters())
        optim.optimizers.step()
        optim.lr_schedulers.step()
        engine.num_completed_steps = step + 1
        contract(model, optim.optimizers.optimizers, step + 1, schedule)
    for name, p in model.named_parameters():
        assert torch.equal(p.detach(), before[name]) == (name in frozen)
    changed = cfg.vision_training.model_dump()
    changed["backbone"]["freeze"] = not freeze_backbone
    other = cfg.model_copy(update={"vision_training": changed})
    assert other.vision_training.connector == cfg.vision_training.connector
    assert other.vision_training.backbone.freeze is not freeze_backbone
    assert cfg.vision_training.backbone.freeze is freeze_backbone
    assert _layer_schedule(spec, other)["vision_training"] != schedule["vision_training"]


def test_disabled_wire_and_conflicting_rules():
    assert "vision_training" not in recipe().model_dump()
    with pytest.raises(ValueError, match="requires a backbone"):
        recipe(vision_training={})
    controls = {"backbone": {"freeze": True}}
    with pytest.raises(ValueError, match="freeze_params"):
        recipe(vision_training=controls, freeze_params=["vision_encoder"])
    cfg = recipe(vision_training=controls, optimizer={"implementation": "for-loop"})
    with pytest.raises(ValueError, match="freeze_params"):
        cfg.model_copy(update={"freeze_params": ["vision_encoder"]})
    with pytest.raises(ValueError, match="lr_multiplier"):
        cfg.model_copy(update={"vision_training": {"connector": {"lr_multiplier": 0.0}}})
    assert "vision_training" not in cfg.model_copy(update={"vision_training": None}).model_dump()
    model, spec = _parts()
    with pytest.raises(ValueError, match="image-enabled"):
        _build(cfg, model, spec, images=False)
    with pytest.raises(ValueError, match="overlaps"):
        _build(cfg.model_copy(update={"optimizer": {"layer_lr_overrides": {"merger": 0.2}}}), model, spec)
    assert all(p.requires_grad for p in model.parameters())
    with pytest.raises(ValueError, match="matched no parameters"):
        _build(cfg.model_copy(update={"optimizer": {"layer_lr_overrides": {"nonexistent": 0.2}}}), model, spec)
    assert all(p.requires_grad for p in model.parameters())
    with pytest.raises(ValueError, match="has no optimizer owner"):
        bind_trainable_clipping(NS(parameters=list(model.parameters()), optimizers=NS(optimizers=[])), [model])


def test_no_loop_overrides_still_records_per_parameter_rates():
    from titaninfra.checkpointing.grain import _group_rates

    cfg = recipe(vision_training={"connector": {"lr_multiplier": 0.4}})
    model, spec = _parts(False)
    schedule = _layer_schedule(spec, cfg)
    assert _group_rates(schedule)
    assert not _group_rates(_layer_schedule(spec, recipe()))
    with pytest.raises(ValueError):
        _check_frozen(dict(model.named_parameters()), {"projector.bias"}, (), schedule)


@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("freeze_backbone", [True, False])
@pytest.mark.parametrize("freeze_connector", [True, False])
def test_vision_adamw_dcp_next_update_matches_and_changed_freeze_is_rejected(
    nested, freeze_backbone, freeze_connector, tmp_path
):
    from titaninfra.optimizers.resume import LRSchedulersContainer

    model, spec = _parts(nested)
    torch.manual_seed(700 + int(nested) * 10 + int(freeze_backbone) * 2 + int(freeze_connector))
    for parameter in model.parameters():
        with torch.no_grad():
            parameter.uniform_(-0.25, 0.25)
    cfg = recipe(
        optimizer={"implementation": "for-loop"},
        vision_training={
            "backbone": {"freeze": freeze_backbone, "lr_multiplier": 0.25},
            "connector": {"freeze": freeze_connector, "lr_multiplier": 0.75},
        },
    )

    def build(source_state=None):
        current, current_spec = _parts(nested)
        if source_state is None:
            current.load_state_dict(model.state_dict())
        else:
            current.load_state_dict(source_state)
        optimizer = _build(cfg, current, current_spec, images=True)
        optimizer.lr_schedulers = LRSchedulersContainer.Config(warmup_steps=1, decay_type="cosine").build(
            optimizers=optimizer.optimizers, training_steps=3
        )
        return current, current_spec, optimizer

    source, source_spec, source_optim = build()
    schedule = _layer_schedule(source_spec, cfg)
    schedule["recipe"] = _schedule_recipe(cfg)
    initial = {name: value.detach().clone() for name, value in source.state_dict().items()}
    _vision_step(source_optim, source)
    step1_model = {name: value.detach().clone() for name, value in source.state_dict().items()}
    step1_optimizer = _clone_tree(source_optim.optimizers.state_dict())
    step1_scheduler = source_optim.lr_schedulers.state_dict()
    step1_contract = contract(source, source_optim.optimizers.optimizers, 1, schedule)
    checkpoint = tmp_path / "vision-step-1"
    dcp.save(_dcp_view(source, source_optim), checkpoint_id=checkpoint, no_dist=True)

    # This arm is the uninterrupted step 2 from the same live optimizer.
    _vision_step(source_optim, source)
    expected_model = {name: value.detach().clone() for name, value in source.state_dict().items()}
    expected_optimizer = _clone_tree(source_optim.optimizers.state_dict())
    expected_scheduler = source_optim.lr_schedulers.state_dict()

    restored, restored_spec, restored_optim = build(initial)
    restored_view = _dcp_view(restored, restored_optim)
    dcp.load(restored_view, checkpoint_id=checkpoint, no_dist=True)
    restored.load_state_dict(restored_view["model"])
    restored_optim.optimizers.load_state_dict(restored_view["optimizer"])
    restored_optim.lr_schedulers.load_state_dict(restored_view["scheduler"])
    restored_schedule = _layer_schedule(restored_spec, cfg)
    restored_schedule["recipe"] = _schedule_recipe(cfg)
    assert _equal_tree(restored.state_dict(), step1_model)
    assert _equal_tree(restored_optim.optimizers.state_dict(), step1_optimizer)
    assert _equal_tree(restored_optim.lr_schedulers.state_dict(), step1_scheduler)
    assert contract(restored, restored_optim.optimizers.optimizers, 1, restored_schedule) == step1_contract

    changed_controls = cfg.model_copy(
        update={
            "vision_training": {
                "backbone": {"freeze": not freeze_backbone, "lr_multiplier": 0.25},
                "connector": {"freeze": freeze_connector, "lr_multiplier": 0.75},
            }
        }
    )
    changed_schedule = _layer_schedule(restored_spec, changed_controls)
    changed_schedule["recipe"] = _schedule_recipe(changed_controls)
    assert changed_schedule != restored_schedule
    with pytest.raises(ValueError, match="inconsistent Grain FULL"):
        contract(restored, restored_optim.optimizers.optimizers, 1, changed_schedule)

    _vision_step(restored_optim, restored)
    assert _equal_tree(restored.state_dict(), expected_model)
    assert _equal_tree(restored_optim.optimizers.state_dict(), expected_optimizer)
    assert _equal_tree(restored_optim.lr_schedulers.state_dict(), expected_scheduler)


@pytest.mark.parametrize("change", ["connector", "shared"])
def test_full_rejects_lr_only_drift_before_load(tmp_path, monkeypatch, change):
    from titaninfra.checkpointing import grain
    from titaninfra.optimizers.resume import LRSchedulersContainer

    # Disk inventory and history are outside this schedule-only test.
    monkeypatch.setattr(grain.Selection, "verify", lambda *_: None)
    monkeypatch.setattr(grain, "reconcile", lambda _: {})
    group = NS(agree=lambda fn: fn(), leader=lambda fn: fn())

    def start(selection, *, connector=2.0, shared=0.5):
        train = recipe(
            steps=4,
            optimizer={"implementation": "for-loop", "layer_lr_overrides": {r"^layers\.6\.": shared}},
            vision_training={
                "backbone": {"freeze": False, "lr_multiplier": 0.25},
                "connector": {"freeze": False, "lr_multiplier": connector},
            },
        )
        model, spec = _parts(nested=True)
        optim = _build(train, model, spec)
        cfg = LRSchedulersContainer.Config(warmup_steps=1, decay_type="cosine", min_lr_factor=0.1)
        optim.lr_schedulers = cfg.build(optimizers=optim.optimizers, training_steps=4)
        manager = NS(
            folder=tmp_path, states={}, _load_checkpoint=lambda *_a, **_k: pytest.fail("read before admission")
        )
        trainer = NS(
            engine=NS(checkpointer=manager, model_parts=[model], optim=optim, num_completed_steps=0),
            dataloader=NS(group=group, cfg=NS(calibration=0), main_steps=4, mm=True),
            grain_key="same",
            output=NS(identity=NS(run_id="same")),
            config=NS(training=NS(steps=4), optim=NS(lr_scheduler=cfg), model=spec),
        )
        return grain.Transaction(trainer, selection, train)

    initial = start(grain.Selection())
    saved = grain.Selection(
        tmp_path / "step-1",
        "receipt",
        info=dict(
            run="same",
            step=1,
            schedule=initial.schedule,
            contract=initial.contract,
            cuda=torch.cuda.is_available(),
            boundaries={},
        ),
        data=dict(planner=dict(key="same"), steps=4),
    )
    assert start(saved).schedule == initial.schedule
    changed = {change: 0.75}
    other = start(grain.Selection(), **changed)
    assert other.contract[0] == initial.contract[0]
    assert other.contract[1].keys() == initial.contract[1].keys()
    assert {k for k in initial.schedule if initial.schedule[k] != other.schedule[k]} == {
        "vision_training" if change == "connector" else "layer_lr_overrides"
    }
    # A later failure comparing restored optimizer settings would mask a lost schedule check.
    monkeypatch.setattr(grain, "live", lambda *_: pytest.fail("passed schedule preflight"))
    with pytest.raises(ValueError, match="inconsistent Grain FULL"):
        start(saved, **changed)
