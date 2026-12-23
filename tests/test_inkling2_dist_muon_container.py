"""CPU checks for Mini optimizer ownership, scheduling and the FQN checkpoint seam."""

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict

import pytest
import torch
from torchtitan.components.optim import AdamW
from torchtitan.components.optim.lr_scheduler import LRSchedulersContainer

from titaninfra.optimizers import inkling2_dist_muon_container as container
from titaninfra.optimizers.inkling2_dist_muon_preflight import _language_inventory

_OUTSIDE = "layers.5.attention.wq.weight"
_LOOP = "layers.6.attention.wq.weight"
_EXPERT = "layers.6.feed_forward.routed_experts.w13.weight"
_GATE = "layers.6.feed_forward.router.gate.weight"
_FROZEN = "layers.7.feed_forward.router.gate.weight"
_VISION = "vision_encoder.merger.weight"
_CORE_RULE = r"^layers\.6\.(?!feed_forward\.router\.)"
_GATE_RULE = r"^layers\.6\.feed_forward\.router\.gate\.weight$"


class _MiniFixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.by_name = {}
        for fqn in (_OUTSIDE, _LOOP, _EXPERT, _GATE, _FROZEN, _VISION):
            parameter = torch.nn.Parameter(torch.ones(4, 3), requires_grad=fqn not in (_FROZEN, _VISION))
            self.by_name[fqn] = parameter
            path, _, name = fqn.rpartition(".")
            module = self
            for component in path.split("."):
                if component not in module._modules:
                    module.add_module(component, torch.nn.Module())
                module = module._modules[component]
            module.register_parameter(name, parameter)


class _CPUStubMuon(torch.optim.SGD):
    """Provide the same FQN seam without mocking AdamW or the outer scheduler."""

    def __init__(self, entries, *, lr, ep, **kwargs):
        names, params = zip(*entries, strict=True)
        super().__init__([{"params": params, "param_names": names}], lr=lr, momentum=0.95)
        self.ep = ep
        self.ns_backend = kwargs["ns_backend"]

    def fqn_state_dict(self):
        container.init_optim_state(self)
        return container.get_flat_optim_state_dict(self)

    def load_fqn_state_dict(self, flat):
        container.load_flat_optim_state_dict(self, flat)


@pytest.fixture
def mini(monkeypatch):
    monkeypatch.setattr(
        container,
        "_language_inventory",
        lambda: {
            _OUTSIDE: ((4, 3), container._NATIVE_DENSE),
            _LOOP: ((4, 3), container._NATIVE_DENSE),
            _EXPERT: ((4, 3), container._NATIVE_EXPERT),
            _GATE: ((4, 3), "adamw"),
            _FROZEN: ((4, 3), "adamw"),
        },
    )
    monkeypatch.setattr(container, "_vision_inventory", lambda: {_VISION: (4, 3)})
    monkeypatch.setattr(container, "Inkling2DistMuon", _CPUStubMuon)
    return _MiniFixture


def _config(ep=4):
    return container.Inkling2DistMuonContainer.Config(
        adamw=AdamW.Config(pattern=".*", lr=1e-4, fused=False),
        muon_lr=5e-5,
        layer_lr_overrides={_CORE_RULE: 0.5, _GATE_RULE: 0.15},
        ep=ep,
    )


def _rates(optimizer):
    return [(type(item), item.param_groups[0]["lr"], tuple(item.param_groups[0]["param_names"])) for item in optimizer]


def test_scheduler_sees_exact_dist_muon_and_adamw_groups(mini):
    model = mini()
    optimizer = _config().build(model_parts=[model])
    groups = _rates(optimizer)
    assert groups == [
        (_CPUStubMuon, 5e-5, (_OUTSIDE,)),
        (_CPUStubMuon, 2.5e-5, (_LOOP, _EXPERT)),
        (AdamW, 1e-4 * 0.15, (_GATE,)),
    ]
    scheduler = LRSchedulersContainer.Config(warmup_steps=0).build(optimizers=optimizer, training_steps=2)
    for fqn, param in model.by_name.items():
        if param.requires_grad:
            param.grad = torch.ones_like(param)
    optimizer.step()
    scheduler.step()
    assert all(0 < lr < before[1] for (_, lr, _), before in zip(_rates(optimizer), groups, strict=True))
    assert all(model.by_name[fqn].eq(1).all() for fqn in (_FROZEN, _VISION))
    assert all(model.by_name[fqn].ne(1).any() for fqn in (_OUTSIDE, _LOOP, _EXPERT, _GATE))


def test_checkpoint_validates_all_members_and_restores_scheduled_rates(mini):
    source = _config().build(model_parts=[mini()])
    target = _config().build(model_parts=[mini()], parallelism_context=None)
    config = LRSchedulersContainer.Config(warmup_steps=0)
    source_scheduler = config.build(optimizers=source, training_steps=2)
    target_scheduler = config.build(optimizers=target, training_steps=2)
    source.step()
    source_scheduler.step()
    flat = deepcopy(source.state_dict())
    target.load_state_dict(flat)
    target_scheduler.load_state_dict(source_scheduler.state_dict())
    assert _rates(target) == _rates(source)
    assert target.state_dict().keys() == flat.keys()

    inconsistent = dict(flat)
    inconsistent[f"param_groups.{_EXPERT}.lr"] *= 2
    with pytest.raises(ValueError, match="changed field"):
        target.load_state_dict(inconsistent)
    assert _rates(target) == _rates(source)

    missing = {key: value for key, value in flat.items() if key != f"state.{_GATE}.exp_avg"}
    with pytest.raises(ValueError, match="keys differ"):
        target.load_state_dict(missing)

    changed = _config()
    changed.adamw.lr *= 2
    with pytest.raises(ValueError, match="identical groups"):
        changed.build(model_parts=[mini()]).load_state_dict(flat)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({_CORE_RULE: 0.5, r"^layers\.6\.attention\.": 0.5}, "conflicting"),
        ({r"^layers\.7\.": 0.2}, "no trainable"),
    ],
)
def test_layer_rules_fail_when_overlapping_or_matching_only_frozen(mini, overrides, message):
    config = _config()
    config.layer_lr_overrides = overrides
    with pytest.raises(ValueError, match=message):
        config.build(model_parts=[mini()])


@pytest.mark.parametrize(
    ("problem", "message"), [("alias", "duplicate"), ("shape", "shape"), ("vision", "frozen vision")]
)
def test_inventory_rejects_invalid_live_parameters(mini, problem, message):
    model = mini()
    if problem == "alias":
        model.alias = model.by_name[_OUTSIDE]
    elif problem == "shape":
        getattr(model.layers, "5").attention.wq.weight = torch.nn.Parameter(torch.zeros(5, 3))
    else:
        model.by_name[_VISION].requires_grad_(True)
    with pytest.raises(ValueError, match=message):
        _config().build(model_parts=[model])


def test_ep4_digest_keeps_the_original_recipe_payload(mini):
    cfg = _config()
    optimizer = cfg.build(model_parts=[mini()])
    old_config = {name: value for name, value in asdict(cfg).items() if name not in ("ep", "muon_ns_backend")}
    historical_recipe = (
        "mini-hsdp2x4-ep4-fqn-flat-v1",
        old_config,
        [("muon", 5e-5, (_OUTSIDE,)), ("muon", 2.5e-5, (_LOOP, _EXPERT)), ("adamw", 1e-4 * 0.15, (_GATE,))],
        [_FROZEN, _VISION],
    )
    expected = hashlib.sha256(
        json.dumps(historical_recipe, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    assert optimizer.state_dict()[container._CHECKPOINT_KEY] == expected
    assert all(item.ep == 4 for item in optimizer if isinstance(item, _CPUStubMuon))


@pytest.mark.parametrize("ep", [4, 8])
def test_native_reference_preserves_rates_but_has_separate_checkpoint_identity(mini, ep):
    optimized = _config(ep).build(model_parts=[mini()])
    reference = _config(ep)
    reference.muon_ns_backend = "torchtitan"
    native = reference.build(model_parts=[mini()])
    assert _rates(native) == _rates(optimized)
    assert [opt.ns_backend for opt in native if isinstance(opt, _CPUStubMuon)] == ["torchtitan"] * 2
    reference.build(model_parts=[mini()]).load_state_dict(deepcopy(native.state_dict()))
    for source, target in ((optimized, native), (native, optimized)):
        with pytest.raises(ValueError, match="identical"):
            target.load_state_dict(deepcopy(source.state_dict()))


def test_ep8_forwards_backend_topology_and_rejects_cross_ep_checkpoint(mini):
    ep4 = _config(4).build(model_parts=[mini()])
    ep8 = _config(8).build(model_parts=[mini()])
    ep8_restored = _config(8).build(model_parts=[mini()])
    assert _rates(ep4) == _rates(ep8)
    assert all(item.ep == 8 for item in ep8 if isinstance(item, _CPUStubMuon))
    ep8_state = deepcopy(ep8.state_dict())
    ep8_restored.load_state_dict(ep8_state)
    assert _rates(ep8_restored) == _rates(ep8)
    for source, target in ((ep4, ep8), (ep8, ep4)):
        with pytest.raises(ValueError, match="identical groups"):
            target.load_state_dict(source.state_dict())


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("ep", True, "EP4 or EP8"),
        ("ep", 2, "EP4 or EP8"),
        ("muon_ns_dtype", "fp32", "eager BF16"),
        ("muon_compile_ns", True, "eager BF16"),
        ("muon_ns_inductor_deterministic", False, "eager BF16"),
    ],
)
def test_ep8_rejects_unverified_topology_or_ns_modes(mini, field, value, message):
    config = _config(8)
    setattr(config, field, value)
    with pytest.raises(ValueError, match=message):
        config.build(model_parts=[mini()])


def test_four_row_convolutions_remain_on_muon_for_ep8(mini, monkeypatch):
    model = mini()
    names = tuple(f"layers.5.attention.{kind}_conv_weight" for kind in ("k", "v"))
    actual = _language_inventory()
    rows = container._language_inventory()
    for fqn in names:
        rows[fqn] = shape, role = actual[fqn]
        assert shape == (4, 1024) and role == container._NATIVE_DENSE
        getattr(model.layers, "5").attention.register_parameter(
            fqn.rsplit(".", 1)[-1], torch.nn.Parameter(torch.zeros(shape))
        )
    monkeypatch.setattr(container, "_language_inventory", lambda: rows)
    groups = _rates(_config(8).build(model_parts=[model]))
    assert all(
        any(optimizer_type is _CPUStubMuon and lr == 5e-5 and fqn in group for optimizer_type, lr, group in groups)
        for fqn in names
    )
