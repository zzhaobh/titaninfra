"""Learning-rate grouping and checkpoint behavior of the mixed optimizer."""

from copy import deepcopy

import pytest
import torch
from torch import nn

pytest.importorskip("torchtitan")

from torchtitan.components.optim import AdamW

from titaninfra.optimizers.mixed_optimizer import MixedOptimizersContainer
from titaninfra.optimizers.muon import Muon
from titaninfra.optimizers.resume import LRSchedulersContainer

_CORE = r"^layers\.(?:[6-9]|1[0-7])\."
_MUON_LR = 0.02
_ADAMW_LR = 0.003


def _model():
    model = nn.Module()
    model.layers = nn.ModuleDict({str(i): nn.Linear(8, 8) for i in (5, 6, 17, 18, 60)})
    model.layers["6"].bias.requires_grad_(False)
    model.layers["17"].gate = nn.Linear(8, 8, bias=False)
    model.vision_encoder = nn.Module()
    model.vision_encoder.layers = nn.ModuleDict({"6": nn.Linear(8, 8)})
    return model


def _optimizer(model, overrides, *, parts=None):
    config = MixedOptimizersContainer.Config(
        optimizers=[AdamW.Config(pattern=r".*", lr=_ADAMW_LR, fused=False)],
        muon_lr=_MUON_LR,
        muon_min_ndim_size=8,
        layer_lr_overrides=overrides,
    )
    return MixedOptimizersContainer(config, model_parts=parts or [model])


def _rates(engine):
    return {
        param: (type(optimizer), group["lr"])
        for optimizer in engine.optimizers
        for group in optimizer.param_groups
        for param in group["params"]
    }


def test_mixed_layers_use_their_own_base_rates_and_exact_physical_fqns():
    model = _model()
    engine = _optimizer(model, {_CORE: 0.5})
    rates = _rates(engine)
    assert len(rates) == sum(p.requires_grad for p in model.parameters())
    assert rates[model.layers["6"].weight] == (Muon, 0.5 * _MUON_LR)
    assert model.layers["6"].bias not in rates
    assert rates[model.layers["17"].weight] == (Muon, 0.5 * _MUON_LR)
    assert rates[model.layers["17"].bias] == (torch.optim.AdamW, 0.5 * _ADAMW_LR)
    assert rates[model.layers["17"].gate.weight] == (torch.optim.AdamW, 0.5 * _ADAMW_LR)
    for number in ("5", "18", "60"):
        assert rates[model.layers[number].weight] == (Muon, _MUON_LR)
        assert rates[model.layers[number].bias] == (torch.optim.AdamW, _ADAMW_LR)
    assert rates[model.vision_encoder.layers["6"].weight] == (Muon, _MUON_LR)


def test_mixed_overlap_preserves_first_match_when_both_rules_own_parameters(caplog):
    model = _model()
    engine = _optimizer(model, {_CORE: 0.5, r"^layers\.(?:17|18)\.": 0.25})
    rates = _rates(engine)
    assert rates[model.layers["17"].weight] == (Muon, 0.5 * _MUON_LR)
    assert rates[model.layers["18"].weight] == (Muon, 0.25 * _MUON_LR)
    assert "take precedence over overlapping matches" in caplog.text


@pytest.mark.parametrize(
    "overrides",
    [
        {r"^layers\.42\.": 0.5},
        {r"^layers\.6\.bias$": 0.5},
        {_CORE: 0.5, r"^layers\.17\.": 0.6},
    ],
)
def test_mixed_rejects_rules_with_no_trainable_assignments(overrides):
    with pytest.raises(ValueError, match="matched no unclaimed trainable parameters"):
        _optimizer(_model(), overrides)


@pytest.mark.parametrize("overrides", [{"[": 1}, {"layers": -0.5}, {"layers": float("nan")}, {"layers": True}])
def test_mixed_rejects_invalid_layer_lr_rules(overrides):
    with pytest.raises(ValueError, match="Invalid layer_lr_overrides"):
        _optimizer(_model(), overrides)


def test_mixed_deduplicates_a_shared_physical_param_in_the_same_group():
    model = _model()
    shared = model.layers["6"].weight
    model.layers["17"].weight = shared
    engine = _optimizer(model, {_CORE: 0.5}, parts=[model, model])
    assigned = [param for opt in engine.optimizers for group in opt.param_groups for param in group["params"]]
    assert len(assigned) == len(set(assigned))
    assert sum(param is shared for param in assigned) == 1


def test_mixed_rejects_conflicting_groups_for_shared_parameters():
    model = _model()
    model.layers["18"].weight = model.layers["6"].weight
    with pytest.raises(ValueError, match="Conflicting optimizer groups for a shared parameter"):
        _optimizer(model, {_CORE: 0.5})


def test_mixed_no_overrides_keep_optimizer_order_and_parameter_order():
    model = _model()
    engine = _optimizer(model, None)
    muon, adam = engine.optimizers
    assert isinstance(muon, Muon)
    assert isinstance(adam, torch.optim.AdamW)
    assert len(muon.param_groups) == len(adam.param_groups) == 1
    assert [id(p) for p in muon.param_groups[0]["params"]] == [
        *(id(layer.weight) for layer in model.layers.values()),
        id(model.vision_encoder.layers["6"].weight),
    ]
    assert [id(p) for p in adam.param_groups[0]["params"]] == [
        id(model.layers["5"].bias),
        id(model.layers["17"].bias),
        id(model.layers["17"].gate.weight),
        id(model.layers["18"].bias),
        id(model.layers["60"].bias),
        id(model.vision_encoder.layers["6"].bias),
    ]


def test_mixed_scheduler_and_checkpoint_continue_at_the_scaled_rates(monkeypatch):
    # Unit-test the actual optimizer update and scheduling paths with a fixed NS
    # output, keeping expensive compilation outside this group contract test.
    monkeypatch.setattr(Muon, "_compute_ns_update", lambda self, p, buf, grad, group: torch.ones_like(p))
    model = _model()
    pattern = {_CORE: 0.5, r"^layers\.60\.": 0.0}
    engine = _optimizer(model, pattern)
    schedule_config = LRSchedulersContainer.Config(warmup_steps=2, min_lr_factor=0.1)
    scheduler = LRSchedulersContainer(schedule_config, optimizers=engine, training_steps=4)

    def update(model, engine, scheduler):
        for param in model.parameters():
            if param.requires_grad:
                param.grad = torch.ones_like(param)
        engine.step()
        scheduler.step()

    frozen = model.layers["60"].weight.detach().clone()
    for _ in range(2):
        update(model, engine, scheduler)
        rates = _rates(engine)
        assert rates[model.layers["6"].weight][1] == pytest.approx(0.5 * rates[model.layers["5"].weight][1])
        assert rates[model.layers["17"].bias][1] == pytest.approx(0.5 * rates[model.layers["5"].bias][1])
        assert rates[model.layers["60"].weight][1] == 0
    torch.testing.assert_close(model.layers["60"].weight, frozen, rtol=0, atol=0)

    restored = _model()
    restored.load_state_dict(model.state_dict())
    restored_engine = _optimizer(restored, pattern)
    restored_scheduler = LRSchedulersContainer(schedule_config, optimizers=restored_engine, training_steps=4)
    restored_engine.load_state_dict(deepcopy(engine.state_dict()))
    restored_scheduler.load_state_dict(scheduler.state_dict())
    assert restored_scheduler.get_host_lrs_per_scheduler() == scheduler.get_host_lrs_per_scheduler()
    update(model, engine, scheduler)
    update(restored, restored_engine, restored_scheduler)
    for left, right in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_cold_muon_checkpoint_matches_pytorch_without_a_dummy_update(monkeypatch):
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_optimizer_state_dict

    reference = _model()
    model = deepcopy(reference)
    model.experts = nn.Module()
    model.experts.w1 = nn.Parameter(torch.randn(2, 8, 4))
    reference.experts = deepcopy(model.experts)
    pattern = {_CORE: 0.5}
    engine = _optimizer(model, pattern)
    ref_muon = _optimizer(reference, pattern).optimizers[0]

    # Mixed grouping normally excludes frozen parameters. Exercise Muon's own guards too.
    active, other = model.layers["5"].weight, model.layers["6"].weight
    frozen = nn.Parameter(torch.zeros_like(active), requires_grad=False)
    probe = Muon([active, other, frozen])
    other.grad = torch.ones_like(other)
    probe._prepare_checkpoint_state()
    assert not probe.state and torch.equal(other.grad, torch.ones_like(other))
    other.grad = None
    probe._prepare_checkpoint_state()
    assert set(probe.state) == {active, other}
    del probe.state[other]
    probe.state[active]["step"] = 7
    probe._prepare_checkpoint_state()
    assert set(probe.state) == {active} and probe.state[active]["step"] == 7

    monkeypatch.setattr(Muon, "_compute_ns_update", lambda self, p, *args: torch.zeros_like(p))
    expected = get_optimizer_state_dict(
        reference, ref_muon, options=StateDictOptions(flatten_optimizer_state_dict=True)
    )
    monkeypatch.setattr(Muon, "step", lambda *a, **kw: pytest.fail("dummy Muon update while materializing DCP"))
    actual = engine.state_dict()
    torch.testing.assert_close({key: actual[key] for key in expected}, expected, rtol=0, atol=0)
    assert "state.experts.w1.momentum_buffer" in expected
    assert sum(key.endswith(".momentum_buffer") for key in actual) == len(ref_muon.state)
    assert all(param.grad is None for param in model.parameters())
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(engine.state_dict(), actual, rtol=0, atol=0)


@pytest.mark.parametrize("from_disk", [False, True])
def test_mixed_muon_resume_only_runs_ns_on_the_next_real_update(tmp_path, monkeypatch, from_disk):
    import torch.distributed.checkpoint as dcp

    import titaninfra.optimizers.muon as kernels

    monkeypatch.setattr(kernels, "_newton_schulz_compiled", kernels._newton_schulz_impl)
    model = _model()
    pattern = {_CORE: 0.5}
    engine = _optimizer(model, pattern)

    def update(net, optim):
        for index, p in enumerate(net.parameters()):
            if p.requires_grad:
                p.grad = torch.full_like(p, (index + 1) / 100)
        optim.step()
        optim.zero_grad(set_to_none=True)

    update(model, engine)
    update(model, engine)
    restored = deepcopy(model)
    target = _optimizer(restored, pattern)
    with monkeypatch.context() as patch:
        patch.setattr(Muon, "step", lambda *a, **kw: pytest.fail("dummy Muon update during load"))
        if from_disk:
            with torch.no_grad():
                for param in restored.parameters():
                    param.add_(1)
            assert not torch.equal(restored.layers["6"].weight, model.layers["6"].weight)
            dcp.save({"model": model, "optimizer": engine}, checkpoint_id=tmp_path)
            dcp.load({"model": restored, "optimizer": target}, checkpoint_id=tmp_path)
            torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
        else:
            target.load_state_dict(deepcopy(engine.state_dict()))
    torch.testing.assert_close(target.state_dict(), engine.state_dict(), rtol=0, atol=0)
    update(model, engine)
    update(restored, target)
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(target.state_dict(), engine.state_dict(), rtol=0, atol=0)
