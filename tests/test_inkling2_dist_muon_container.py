"""CPU checks for Mini optimizer ownership, scheduling and the FQN checkpoint seam."""

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, replace

import pytest
import torch
from torchtitan.components.optim import AdamW
from torchtitan.components.optim.utils import get_flat_optim_state_dict, init_optim_state, load_flat_optim_state_dict

from titaninfra.optimizers import inkling2_dist_muon_container as container
from titaninfra.optimizers.dist_muon_container import DistMuonContainer
from titaninfra.optimizers.inkling2_dist_muon_preflight import _language_inventory
from titaninfra.optimizers.resume import LRSchedulersContainer
from titaninfra.utils.optim_load_compat import install_preserve_state_dtype_on_load_compat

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
        self.dist_muon_layout = "loop"
        self.ns_backend = kwargs["ns_backend"]
        self.compile_ns = kwargs["compile_ns"]
        self.buckets = kwargs.get("bucket_configs")

    def fqn_state_dict(self):
        init_optim_state(self)
        return get_flat_optim_state_dict(self)

    def load_fqn_state_dict(self, flat):
        load_flat_optim_state_dict(self, flat)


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


def test_mixed_experiment_never_combines_lr_groups_or_reassigns_adamw(mini):
    config = _config(ep=8)
    baseline = config.build(model_parts=[mini()])
    mixed = container.Inkling2DistMuonContainer(config, model_parts=[mini()], _step_experiment="mixed")
    assert _rates(mixed) == _rates(baseline)
    assert all(item.buckets is None for item in baseline if isinstance(item, _CPUStubMuon))
    buckets = [item.buckets for item in mixed if isinstance(item, _CPUStubMuon)]
    assert [[bucket.patterns for bucket in group] for group in buckets] == [[(_OUTSIDE,)], [(_LOOP, _EXPERT)]]
    assert mixed.state_dict()[container._CHECKPOINT_KEY] == baseline.state_dict()[container._CHECKPOINT_KEY]


def test_foreach_experiment_keeps_original_buckets_and_adamw(mini, monkeypatch):
    class Trial(_CPUStubMuon):
        pass

    monkeypatch.setattr(container, "_ForeachInkling2DistMuon", Trial)
    config = _config(ep=8)
    baseline = config.build(model_parts=[mini()])
    candidate = container.Inkling2DistMuonContainer(config, model_parts=[mini()], _step_experiment="foreach")
    assert [kind for kind, _, _ in _rates(candidate)] == [Trial, Trial, _rates(baseline)[2][0]]
    assert [row[1:] for row in _rates(candidate)] == [row[1:] for row in _rates(baseline)]
    assert all(item.buckets is None for item in candidate if isinstance(item, Trial))
    assert candidate.state_dict()[container._CHECKPOINT_KEY] == baseline.state_dict()[container._CHECKPOINT_KEY]


@pytest.mark.parametrize(("ep", "mode"), [(4, "mixed"), (4, "foreach"), (8, "mixed+foreach"), (8, "")])
def test_private_step_experiment_rejects_unvalidated_combinations(mini, ep, mode):
    with pytest.raises(ValueError, match="single supported mode"):
        container.Inkling2DistMuonContainer(_config(ep), model_parts=[mini()], _step_experiment=mode)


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


def test_repeated_loop_visits_have_one_physical_update_and_one_pair_of_model_hooks(mini):
    model = mini()
    optimizer = _config().build(model_parts=[model])
    assert isinstance(optimizer, DistMuonContainer)
    assert (optimizer.dist_muon_layout, optimizer.ns_backend, optimizer.compile_ns) == ("loop", "titaninfra", False)
    events = []
    optimizer.register_step_pre_hook(lambda *_: events.append("before"))
    optimizer.optimizers[1].register_step_post_hook(lambda *_: events.append("loop"))
    optimizer.register_step_post_hook(lambda *_: events.append("after"))
    recurrent = model.by_name[_LOOP]
    (recurrent.sum() + 2 * recurrent.sum()).backward()
    optimizer.step()
    assert events == ["before", "loop", "after"]
    torch.testing.assert_close(recurrent, torch.full_like(recurrent, 1 - 3 * 2.5e-5))
    torch.testing.assert_close(
        optimizer.optimizers[1].state[recurrent]["momentum_buffer"], torch.full_like(recurrent, 3)
    )


@pytest.mark.parametrize("scheduler_first", [False, True])
def test_all_rates_checked_before_resume_and_next_update_matches(mini, scheduler_first):
    install_preserve_state_dtype_on_load_compat()
    source, target = mini(), mini()
    first = _config().build(model_parts=[source])
    second = _config().build(model_parts=[target])
    schedule = LRSchedulersContainer.Config(warmup_steps=0)
    first_schedule = schedule.build(optimizers=first, training_steps=3)
    second_schedule = schedule.build(optimizers=second, training_steps=3)
    for param in source.parameters():
        if param.requires_grad:
            param.grad = torch.full_like(param, 0.7)
    first.step()
    first_schedule.step()
    target.load_state_dict(source.state_dict())
    if scheduler_first:
        second_schedule.load_state_dict(first_schedule.state_dict())
    second.load_state_dict(deepcopy(first.state_dict()))
    if not scheduler_first:
        second_schedule.load_state_dict(first_schedule.state_dict())
    assert _rates(first) == _rates(second)
    events = []
    second.register_step_pre_hook(lambda *_: events.append("before"))
    for leaf in second:
        group = leaf.param_groups[0]
        rate = group["lr"]
        group["lr"] = rate / 2
        with pytest.raises(ValueError, match="resumed scheduler"):
            second.step()
        assert not events
        group["lr"] = rate
    for model, optimizer in ((source, first), (target, second)):
        for param in model.parameters():
            if param.requires_grad:
                param.grad = torch.full_like(param, -0.2)
        optimizer.step()
    assert events == ["before"]
    torch.testing.assert_close(target.state_dict(), source.state_dict(), rtol=0, atol=0)
    for live, restored in zip(first, second, strict=True):
        torch.testing.assert_close(live.state_dict()["state"], restored.state_dict()["state"], rtol=0, atol=0)


def test_bad_last_group_does_not_replace_first_momentum(mini):
    optimizer = _config().build(model_parts=[mini()])
    flat = deepcopy(optimizer.state_dict())
    first = f"state.{_OUTSIDE}.momentum_buffer"
    flat[first].fill_(5)
    flat[f"state.{_GATE}.exp_avg_sq"] = torch.ones(2)
    with pytest.raises(ValueError, match="changed field"):
        optimizer.load_state_dict(flat)
    assert torch.count_nonzero(optimizer.state_dict()[first]) == 0


@pytest.fixture
def fqn_optimizer(mini, monkeypatch):
    """Use real Mini group validation and FQN save/load without CUDA storage or transport."""
    from torchtitan.distributed.flex_shard import dist_muon

    from titaninfra.optimizers import inkling2_dist_muon as backend

    install_preserve_state_dtype_on_load_compat()
    with monkeypatch.context() as patches:
        patches.setattr(container, "Inkling2DistMuon", backend.Inkling2DistMuon)
        patches.setattr(backend, "is_initialized", lambda: True)
        patches.setattr(backend, "get_world_size", lambda: 8)
        patches.setattr(backend, "_validate_storage", lambda *_: None)
        patches.setattr(dist_muon, "_initialize_dist_muon", lambda *args, **kwargs: None)
        return _config().build(model_parts=[mini()])


@pytest.mark.parametrize("field", ["inkling2_dist_muon_recipe", "ns_coefficients"])
def test_later_muon_group_requires_tuple_metadata_before_restoring_first(fqn_optimizer, field):
    flat = deepcopy(fqn_optimizer.state_dict())
    first = f"state.{_OUTSIDE}.momentum_buffer"
    flat[first].fill_(5)
    # Keep the digest, numeric values and all sibling FQNs consistent.
    for name in (_LOOP, _EXPERT):
        key = f"param_groups.{name}.{field}"
        assert isinstance(flat[key], tuple)
        flat[key] = list(flat[key])
    with pytest.raises(ValueError, match=f"changed field.*{field}"):
        fqn_optimizer.load_state_dict(flat)
    assert torch.count_nonzero(fqn_optimizer.state_dict()[first]) == 0


def test_mini_fqn_dcp_preserves_recipe_and_legacy_adamw_sequences(fqn_optimizer, tmp_path):
    from torch.distributed.checkpoint import load, save

    flat = deepcopy(fqn_optimizer.state_dict())
    first = f"state.{_OUTSIDE}.momentum_buffer"
    flat[first].fill_(5)
    betas = f"param_groups.{_GATE}.betas"
    flat[betas] = list(flat[betas])
    checkpoint = tmp_path / "checkpoint"
    save({"optimizer": flat}, checkpoint_id=checkpoint)
    load({"optimizer": fqn_optimizer}, checkpoint_id=checkpoint)
    restored = fqn_optimizer.state_dict()
    assert torch.equal(restored[first], flat[first])
    assert list(restored[betas]) == flat[betas]
    for name in (_OUTSIDE, _LOOP, _EXPERT):
        for field in ("inkling2_dist_muon_recipe", "ns_coefficients"):
            key = f"param_groups.{name}.{field}"
            assert restored[key] == flat[key]


@pytest.mark.parametrize("ep", [4, 8])
def test_dist_muon_preserves_torchtitan_adamw_moment_initialization(mini, ep):
    model = mini()
    config = _config(ep)
    config.adamw = replace(config.adamw, fused=True, moment_dtype="bfloat16")
    optimizer = config.build(model_parts=[model])
    (adam,) = (item for item in optimizer if isinstance(item, AdamW))
    gate = model.by_name[_GATE]
    gate.grad = torch.ones_like(gate)

    # The native hook precedes this probe. Stop before the fused device kernel.
    class MomentsReady(Exception):
        pass

    def stop_before_kernel(optimizer, args, kwargs):
        raise MomentsReady

    with adam.register_step_pre_hook(stop_before_kernel), pytest.raises(MomentsReady):
        adam.step()
    assert gate.dtype == torch.float32
    assert adam.state[gate]["exp_avg"].dtype == torch.bfloat16
    assert adam.state[gate]["exp_avg_sq"].dtype == torch.bfloat16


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
        ({_CORE_RULE: 0.5, r"^layers\.6\.attention\.": 0.5}, "[Cc]onflicting"),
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
    old_config = {k: v for k, v in asdict(cfg).items() if k not in ("ep", "muon_ns_backend", "max_nccl_ctas_for_comms")}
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
    assert (native.ns_backend, native.compile_ns) == ("torchtitan", False)
    assert [opt.ns_backend for opt in native if isinstance(opt, _CPUStubMuon)] == ["torchtitan"] * 2
    reference.build(model_parts=[mini()]).load_state_dict(deepcopy(native.state_dict()))
    for source, target in ((optimized, native), (native, optimized)):
        with pytest.raises(ValueError, match="identical"):
            target.load_state_dict(deepcopy(source.state_dict()))


@pytest.mark.parametrize(
    ("field", "wrong"), [("dist_muon_layout", "mla_kda"), ("ns_backend", "torchtitan"), ("compile_ns", True)]
)
def test_runtime_leaf_must_match_resolved_recipe(mini, monkeypatch, field, wrong):
    class WrongLeaf(_CPUStubMuon):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            setattr(self, field, wrong)

    monkeypatch.setattr(container, "Inkling2DistMuon", WrongLeaf)
    with pytest.raises(ValueError, match="leaf layout or NS execution"):
        _config().build(model_parts=[mini()])


def test_snapshot_materializes_momentum_without_a_muon_step(mini):
    optimizer = _config().build(model_parts=[mini()])
    events = []
    for leaf in optimizer:
        if isinstance(leaf, _CPUStubMuon):
            leaf.register_step_pre_hook(lambda *_: events.append("unexpected"))
    flat = optimizer.state_dict()
    assert not events
    for name in (_OUTSIDE, _LOOP, _EXPERT):
        assert torch.count_nonzero(flat[f"state.{name}.momentum_buffer"]) == 0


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
