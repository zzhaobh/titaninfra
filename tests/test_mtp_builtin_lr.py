"""Built-in predictors share native updates but only private weights receive an explicit base LR."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torchtitan.components.optim import AdamW, Optim

from tests.conftest import make_test_model_config, make_test_train_config
from tests.mtp_flex import cpu_flex_reference as cpu_flex_reference
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from titaninfra.config import AdamWConfig, ClusterConfig, MTPConfig, preflight
from titaninfra.engine._pretrain_helpers import _adamw_shared_kwargs, _build_optimizer_config, _layer_lr_adamw_groups
from titaninfra.optimizers.resume import LRSchedulersContainer, OptimizersContainer


class _RenamedDecoder(torch.nn.Module):
    """The registered container is unrelated to the property name. The first shared alias is in the head."""

    def __init__(self):
        super().__init__()
        self.future = torch.nn.ModuleList([torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)])
        self.config = SimpleNamespace(mtp_layers=self.future, num_nextn_predict_layers=2)
        self.trunk = torch.nn.Linear(2, 2)
        self.output = torch.nn.Linear(2, 2, bias=False)
        self.output.weight = self.future[0].weight
        self.future[1].bias = self.future[0].bias
        self.frozen = torch.nn.Linear(2, 2).requires_grad_(False)

    @property
    def mtp_layers(self):
        return self.future


def _config(mtp, *, lr=0.01, rl=False, scales=None):
    optimizer = AdamWConfig(
        lr=lr,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.0,
        implementation="for-loop",
        state_dtype="fp32",
        layer_lr_overrides=scales,
    )
    train = SimpleNamespace(optimizer=optimizer, mtp=None if rl else mtp)
    rules = _layer_lr_adamw_groups(train, _adamw_shared_kwargs(train))
    if rl:
        return _build_optimizer_config(train, rules, stage="rl", rl_mtp=mtp)
    return _build_optimizer_config(train, rules)


def _rates(model, container):
    owned = {}
    for leaf in container.optimizers:
        assert type(leaf) is AdamW
        for group in leaf.param_groups:
            assert group["params"]
            for name, param in zip(group["param_names"], group["params"], strict=True):
                assert param not in owned and model.get_parameter(name) is param
                owned[param] = group["lr"]
    assert set(owned) == {p for p in model.parameters() if p.requires_grad}
    return owned


@pytest.mark.parametrize("rl", [False, True])
@pytest.mark.parametrize("main_lr", [0.01, 0.02])
def test_explicit_rate_only_changes_private_tensors_even_with_overlapping_rules(rl, main_lr):
    model = _RenamedDecoder()
    rules = {r"bias$": 0.25, r"future\.1\.": 0.5}
    cfg = _config(MTPConfig(lr=1e-5), lr=main_lr, rl=rl, scales=rules)
    opt = cfg.build(model_parts=[model])
    rates = _rates(model, opt)
    assert rates[model.future[0].weight] == rates[model.output.weight] == main_lr
    assert rates[model.trunk.weight] == main_lr
    assert rates[model.trunk.bias] == main_lr * 0.25
    assert rates[model.future[0].bias] == rates[model.future[1].bias] == 1e-5 * 0.25
    assert rates[model.future[1].weight] == 1e-5 * 0.5
    # Configs can be rebound after model materialization; physical IDs must never be cached on them.
    second = _RenamedDecoder()
    assert _rates(second, cfg.build(model_parts=[second]))[second.future[1].weight] == 1e-5 * 0.5


@pytest.mark.parametrize("mtp", [None, MTPConfig(), MTPConfig(raw_model_path="/raw", lr=0.3)])
def test_omission_or_detached_draft_preserves_original_groups(mtp):
    model = _RenamedDecoder()
    cfg = _config(mtp, scales={"bias": 0.25})
    assert type(cfg) is OptimizersContainer.Config
    opt = cfg.build(model_parts=[model])
    assert [[group["lr"] for group in leaf.param_groups] for leaf in opt.optimizers] == [[0.0025], [0.01]]
    rates = _rates(model, opt)
    assert rates[model.trunk.weight] == rates[model.future[1].weight]
    assert rates[model.trunk.bias] == rates[model.future[0].bias]


def test_zero_multiplier_and_head_only_override_do_not_change_main_groups():
    model = _RenamedDecoder()
    cfg = _config(MTPConfig(lr=0.002), scales={r"future\.0\.bias": 0.0})
    rates = _rates(model, cfg.build(model_parts=[model]))
    assert rates[model.future[0].bias] == 0
    assert rates[model.future[1].weight] == 0.002
    assert rates[model.trunk.bias] == 0.01


@pytest.mark.parametrize("rl", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("match_wrapper", [False, True])
def test_wrapped_adamw_matches_raw_names_but_saves_canonical_state(rl, explicit, match_wrapper):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    from titaninfra.config.mtp import validate_prediction_updates

    model = torch.nn.Module()
    model.trunk = torch.nn.Linear(3, 2)
    head = torch.nn.Linear(3, 2)
    model.mtp_layers = torch.nn.ModuleList([checkpoint_wrapper(head)])
    # Both spellings claim the trunk weight. The head bias and trunk bias
    # keep the zero-rate rule and the native catch-all nonempty respectively.
    prefix = r"mtp_layers\.0\._checkpoint_wrapped_module" if match_wrapper else r"mtp_layers\.0"
    scales = {rf"^(?:trunk|{prefix})\.weight$": 0.5, r"^mtp_layers\.": 0.0}
    mtp = MTPConfig(lr=0.002) if explicit else MTPConfig()
    train = make_test_train_config(optimizer={"lr": 0.01, "layer_lr_overrides": scales})
    opt = _config(mtp, rl=rl, scales=scales).build(model_parts=[model])
    if match_wrapper:
        validate_prediction_updates(train, model, rl=rl)
    else:
        with pytest.raises(ValueError, match="no trainable MTP parameters"):
            validate_prediction_updates(train, model, rl=rl)

    weight = head.weight.detach().clone()
    bias = head.bias.detach().clone()
    x = torch.ones(1, 3, requires_grad=True)
    (model.trunk(x) + model.mtp_layers[0](x)).sum().backward()
    opt.step()
    state = opt.state_dict()
    assert not any("_checkpoint_wrapped_module" in key for key in state)
    assert state["param_groups.trunk.weight.lr"] == 0.005
    assert state["param_groups.trunk.bias.lr"] == 0.01
    rate = (0.001 if explicit else 0.005) if match_wrapper else 0.0
    assert state["param_groups.mtp_layers.0.weight.lr"] == rate
    assert state["param_groups.mtp_layers.0.bias.lr"] == 0.0
    assert int(state["state.mtp_layers.0.weight.step"]) == 1
    torch.testing.assert_close(head.weight, weight - rate)
    torch.testing.assert_close(head.bias, bias, atol=0, rtol=0)


@pytest.mark.parametrize("mtp", [MTPConfig(), MTPConfig(lr=0.002)])
def test_user_wildcard_leaves_native_adamw_catch_all_empty(mtp):
    cfg = _config(mtp, scales={".*": 0.25})
    # The spelling escapes TitanInfra's own base-group sentinel. It still
    # matches every raw FQN and causes the native final group to be empty.
    with pytest.raises(ValueError, match=r"Optimizer pattern '\.\*' matched no parameters"):
        cfg.build(model_parts=[_RenamedDecoder()])


def _scheduled(model, *, rate=0.003):
    mtp = MTPConfig() if rate is None else MTPConfig(lr=rate)
    opt = _config(mtp).build(model_parts=[model])
    scheduler = LRSchedulersContainer.Config(warmup_steps=2).build(optimizers=opt, training_steps=6)
    return opt, scheduler


def _update(model, opt, schedule):
    opt.zero_grad()
    x = torch.tensor([[0.25, 0.5]])
    (model.trunk(x) + model.future[0](x) + model.future[1](x) + model.output(x)).sum().backward()
    opt.step()
    schedule.step()


def test_joint_step_and_first_resumed_update_preserve_private_rates_and_tied_moments():
    model = _RenamedDecoder()
    opt, schedule = _scheduled(model)
    _update(model, opt, schedule)
    saved = deepcopy(opt.state_dict())
    assert saved["param_groups.future.1.weight.lr"] == 0.003
    assert saved["param_groups.future.0.weight.lr"] == 0.01
    assert not any(key.startswith("state.output.") for key in saved)
    assert int(saved["state.future.0.weight.step"]) == 1
    torch.testing.assert_close(saved["state.future.0.weight.exp_avg"], torch.tensor([[0.05, 0.1]]).expand(2, 2))

    resumed = _RenamedDecoder()
    restored, scheduler = _scheduled(resumed)
    resumed.load_state_dict(model.state_dict())
    restored.load_state_dict(saved)
    scheduler.load_state_dict(schedule.state_dict())
    rates = _rates(resumed, restored)
    assert rates[resumed.output.weight] == 0.01
    assert rates[resumed.future[1].weight] == 0.003
    _update(model, opt, schedule)
    _update(resumed, restored, scheduler)
    for expected, actual in zip(model.parameters(), resumed.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual_state, expected_state = restored.state_dict(), opt.state_dict()
    assert actual_state.keys() == expected_state.keys()
    for key, value in expected_state.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(actual_state[key], value, atol=0, rtol=0)
        else:
            assert actual_state[key] == value


def test_no_private_predictions_cannot_silently_swallow_explicit_rate():
    cfg = _config(MTPConfig(lr=0.002))
    model = _RenamedDecoder()
    model.future[0].bias.requires_grad_(False)
    model.future[1].weight.requires_grad_(False)
    with pytest.raises(ValueError, match="private"):
        cfg.build(model_parts=[model])


def test_real_v4_predictors_get_private_rates_but_checkpoint_placeholders_do_not():
    from tests.models.deepseek_v4.test_mtp_training import _tiny
    from titaninfra.models import deepseek_v4

    cfg = _config(MTPConfig(lr=0.003))
    spec = _tiny(depth=2)
    with torch.device("meta"):
        inactive = spec.build()
        active = deepseek_v4.enable_mtp(spec).build()
    assert len(inactive.mtp_layers) == 2
    with pytest.raises(ValueError, match="MTP"):
        cfg.build(model_parts=[inactive])
    rates = _rates(active, cfg.build(model_parts=[active]))
    assert rates[active.mtp[0].e_proj.weight] == rates[active.mtp[1].h_proj.weight] == 0.003
    assert rates[active.lm_head.weight] == 0.01


@pytest.mark.parametrize("name", ["MuonAdamW", "DistMuon"])
def test_explicit_private_rate_rejects_unverified_layout_before_container_build(name):
    train = SimpleNamespace(mtp=MTPConfig(lr=0.003), optimizer=SimpleNamespace(name=name))
    with pytest.raises(ValueError, match="mtp.lr requires the native AdamW"):
        _build_optimizer_config(train, [])


@pytest.mark.parametrize("saved_rate,requested", [(None, 0.003), (0.003, None), (0.003, 0.006)])
def test_exact_resume_rejects_changing_private_base_before_loading_moments(saved_rate, requested):
    model = _RenamedDecoder()
    original, scheduler = _scheduled(model, rate=saved_rate)
    _update(model, original, scheduler)
    saved = original.state_dict()
    target, _ = _scheduled(_RenamedDecoder(), rate=requested)
    with pytest.raises(ValueError, match="MTP initial_lr"):
        target.load_state_dict(saved)
    assert all(not leaf.state for leaf in target.optimizers)


def test_legacy_inherited_rate_and_every_private_name_are_checked_on_resume():
    model = _RenamedDecoder()
    opt, scheduler = _scheduled(model, rate=None)
    _update(model, opt, scheduler)
    old = opt.state_dict()
    target, _ = _scheduled(_RenamedDecoder(), rate=None)
    target.load_state_dict(old)
    # The native AdamW loader reads one FQN per group. This private tensor
    # is neither the first member nor the shared alias at the group start.
    old["param_groups.future.1.weight.initial_lr"] = 0.25
    with pytest.raises(ValueError, match=r"future\.1\.weight"):
        target.load_state_dict(old)


def test_inactive_checkpoint_placeholders_do_not_opt_into_prediction_rate_checks():
    model = _RenamedDecoder()
    model.config.mtp_layers = ()
    opt, scheduler = _scheduled(model, rate=None)
    _update(model, opt, scheduler)
    saved = opt.state_dict()
    # Inactive slots retain the ordinary loader's live-rate behavior.
    changed = _config(None, lr=0.02).build(model_parts=[model])
    LRSchedulersContainer.Config(warmup_steps=0).build(optimizers=changed, training_steps=6)
    changed.load_state_dict(saved)
    assert _rates(model, changed)[model.future[1].weight] == 0.02


@pytest.mark.parametrize("rate", [None, 0.003])
def test_grain_phase_and_schedule_preserve_scalar_or_per_parameter_rates(rate):
    from titaninfra.checkpointing.grain import _layer_schedule, phase
    from titaninfra.config._grain_schedule import schedule_recipe
    from titaninfra.config.train import resolve_lr_schedule
    from titaninfra.planning.recovery import _check_schedule

    model = _RenamedDecoder()
    opt, scheduler = _scheduled(model, rate=rate)
    _update(model, opt, scheduler)
    engine = SimpleNamespace(num_completed_steps=1, model_parts=[model], optim=SimpleNamespace(lr_schedulers=scheduler))
    trainer = SimpleNamespace(engine=engine, dataloader=SimpleNamespace(mm=False))
    train = make_test_train_config(
        steps=6,
        optimizer={"lr": 0.01, "weight_decay": 0.0, "implementation": "for-loop"},
        scheduler={"name": "linear", "warmup_steps": 2, "min_lr_ratio": 0.0},
        mtp=MTPConfig() if rate is None else MTPConfig(lr=rate),
    )
    schedule = dict(
        end=6,
        calibration=0,
        scheduler=resolve_lr_schedule(train, main_steps=6),
        recipe=schedule_recipe(train),
        **_layer_schedule(model.config, train),
    )
    assert schedule["recipe"][-1] == {"builtin_mtp_scale": train.mtp.mtp_scale}
    _check_schedule(schedule, train, 6, 0, [])
    observed = phase(trainer, schedule)
    if rate is None:
        assert "builtin_mtp_lr" not in schedule
        assert observed["lr"] == 0.01
        assert isinstance(observed["next_lr"], float)
    else:
        assert schedule["builtin_mtp_lr"] == rate
        assert observed["lr"]["future.0.weight"] == 0.01
        assert observed["lr"]["future.1.weight"] == rate
        assert observed["next_lr"].keys() == observed["lr"].keys()
        assert "output.weight" not in observed["lr"]
    for changed in (None, 0.003, 0.006):
        if changed != rate:
            incompatible = MTPConfig() if changed is None else MTPConfig(lr=changed)
            with pytest.raises(ValueError, match="schedule.builtin_mtp_lr"):
                _check_schedule(schedule, train.model_copy(update={"mtp": incompatible}), 6, 0, [])


@pytest.mark.parametrize("rl", [False, True])
def test_plan_matches_observed_prediction_rates_by_owner_and_rule(rl):
    from tests.test_preflight_mtp import _ordinary, _policy
    from titaninfra.planning.resolution import OptimizerGroupReceipt, RuntimeReceipt

    name = "deepseek_v3/debugmodel"
    pattern = r"mtp_norm\."
    rate = 0.003
    mtp = MTPConfig(lr=rate)
    update = {"optimizer": {"layer_lr_overrides": {pattern: 0.25}}}
    if rl:
        recipe = {"rl": _policy(name).model_copy(update={"mtp": mtp, "train": update})}
    else:
        recipe = _ordinary(name)
        recipe["train"] = recipe["train"].model_copy(update={**update, "mtp": mtp})
    plan = preflight(cluster=ClusterConfig(gpus_per_node=3 if rl else 1), **recipe)
    pending = [g for g in plan.explain(**recipe).learning_rates if g.role == "prediction"]
    assert {g.rule for g in pending} == {None, pattern}
    assert all(g.initial_lr.status == "pending" for g in pending)
    group = OptimizerGroupReceipt(
        optimizer_type="AdamW",
        role="prediction",
        optimizer_index=0,
        group_index=0,
        rule=pattern,
        initial_lr=rate * 0.25,
        lr=rate * 0.125,
        actual_step_lr=rate * 0.125,
        scheduler_lr=rate * 0.125,
    )
    actual = RuntimeReceipt(rank=0, update_step=1, optimizer_groups=(group,))
    (bound,) = [g for g in plan.explain(**recipe, observed=actual).learning_rates if g.receipt]
    assert bound.role == "prediction" and bound.multiplier == 0.25
    assert bound.initial_lr.requested == rate and bound.initial_lr.resolved == rate * 0.25
    assert bound.initial_lr.source.startswith("rl.mtp.lr" if rl else "train.mtp.lr")
    assert bound.initial_lr.status == bound.step_lr.status == "verified"
    with pytest.raises(ValueError, match="initial_lr"):
        plan.explain(**recipe, observed=replace(actual, optimizer_groups=(replace(group, initial_lr=rate),)))


@pytest.mark.parametrize("stage", ["pretrain", "sft", "grpo"])
@pytest.mark.parametrize(
    "name", ["deepseek_v3/debugmodel", "deepseek_v4/debugmodel", "qwen3_5/debugmodel", "qwen3_5/debugmodel_moe"]
)
def test_native_joint_update_and_dcp_resume_with_explicit_prediction_rate(
    name, stage, tmp_path, mtp_mesh, cpu_flex_reference
):
    from tests import test_mtp_training_stages as stages
    from titaninfra.engine.pretrain import _with_prediction_layers

    with torch.random.fork_rng(devices=[]), torch.compiler.set_stance("force_eager"):
        torch.random.default_generator.manual_seed(31)
        mtp = MTPConfig(lr=0.003, mtp_scale=stages._SCALE)
        base = stages._spec(name)
        if name == "qwen3_5/debugmodel":
            base = replace(base, hf_tie_word_embeddings=True)
        spec = _with_prediction_layers(base, make_test_model_config(name=name), mtp)
        config = Optim.Config(
            optimizer=_config(mtp, lr=stages._LR, rl=stage == "grpo"),
            lr_scheduler=LRSchedulersContainer.Config(warmup_steps=0, min_lr_factor=0.2),
            max_norm=1e6,
        )
        engine = stages._builtin(spec, stage, mtp_mesh, optim_config=config)
        model = engine.model_parts[0]
        opt = engine.optim.optimizers
        (leaf,) = opt.optimizers
        rates = _rates(model, opt)
        assert rates[model.tok_embeddings.weight] == rates[model.lm_head.weight] == stages._LR
        if name == "qwen3_5/debugmodel":
            assert model.tok_embeddings.weight is model.lm_head.weight
        head = model.mtp_layers[0].mtp_norm.weight
        assert rates[head] == mtp.lr
        if name == "qwen3_5/debugmodel_moe":
            assert rates[model.mtp_layers[0].feed_forward.routed_experts.w13.weight] == mtp.lr

        batch = stages._batch(stage)
        if stage == "grpo":
            policy = stages._policy(model, batch)
            batch.generator_logprobs = policy.float().log_softmax(-1).gather(1, batch.labels[:, None]).flatten()
        result = stages._backward(engine, batch)
        assert torch.isfinite(result.loss) and torch.isfinite(engine.loss)
        probes = {p: (p.detach().clone(), p.grad.detach().clone()) for p in (head, model.lm_head.weight)}
        engine.optim_step()
        for param, (before, grad) in probes.items():
            assert torch.isfinite(grad).all() and grad.abs().sum() > 0
            assert int(leaf.state[param]["step"]) == 1
            torch.testing.assert_close(param, before - rates[param] * grad / (grad.abs() + 1e-8))

        live = stages._state(engine)
        dcp.save(live, checkpoint_id=tmp_path / "commit", no_dist=True)
        resumed = stages._builtin(spec, stage, mtp_mesh, optim_config=config)
        recovered = stages._state(resumed)
        dcp.load(recovered, checkpoint_id=tmp_path / "commit", no_dist=True)
        stages._compare_update(live, recovered)
        expected = stages._backward(engine, batch)
        engine.optim_step()
        actual = stages._backward(resumed, batch)
        resumed.optim_step()
        torch.testing.assert_close(actual.loss, expected.loss, atol=0, rtol=0)
        assert resumed.num_completed_steps == 2
        stages._compare_update(live, recovered)
