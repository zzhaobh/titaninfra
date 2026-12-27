"""CPU regressions for the optimizer and schedule used by TitanInfra trainers."""

from copy import deepcopy

import pytest
import torch
from torchtitan.components.optim import AdamW, DistMuon
from torchtitan.components.optim import OptimizersContainer as NativeContainer

from titaninfra.optimizers.resume import LRSchedulersContainer, OptimizersContainer


def _build(lr, decay):
    model = torch.nn.Linear(2, 1)
    groups = [
        AdamW.Config(pattern="bias", lr=lr * 0.25, weight_decay=decay, fused=False),
        AdamW.Config(pattern=".*", lr=lr, weight_decay=decay, fused=False),
    ]
    optim = OptimizersContainer.Config(optimizers=groups).build(model_parts=[model])
    schedule = LRSchedulersContainer.Config(warmup_steps=2).build(optimizers=optim, training_steps=6)
    return model, optim, schedule


def _step(model, optim, schedule):
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    optim.step()
    schedule.step()


@pytest.mark.parametrize("changed_recipe", [False, True])
def test_adamw_first_resumed_update_matches_live_recipe(changed_recipe):
    model, optim, schedule = _build(0.01, 0.1)
    _step(model, optim, schedule)
    flat = deepcopy(optim.state_dict())
    lr, decay = (0.02, 0.3) if changed_recipe else (0.01, 0.1)
    restored, resumed, resumed_schedule = _build(lr, decay)
    restored.load_state_dict(model.state_dict())
    resumed.load_state_dict(flat)
    resumed_schedule.load_state_dict(schedule.state_dict())

    # The next step is at peak LR. Neither a fresh warmup value nor a saved
    # base rate may override the current group multiplier.
    assert resumed_schedule.get_host_lrs_per_scheduler() == [[lr * 0.25], [lr]]
    for active, original, rate in zip(resumed, optim, (lr * 0.25, lr), strict=True):
        group = active.param_groups[0]
        assert group["lr"] == group["initial_lr"] == rate
        assert group["weight_decay"] == decay
        reference = original.param_groups[0]
        reference.update(lr=rate, weight_decay=decay)
    assert flat["param_groups.weight.weight_decay"] == 0.1
    assert flat["param_groups.weight.lr"] == 0.01
    _step(model, optim, schedule)
    _step(restored, resumed, resumed_schedule)
    for expected, actual in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    actual_state = resumed.state_dict()
    for key, expected in optim.state_dict().items():
        if key.startswith("state."):
            torch.testing.assert_close(expected, actual_state[key], rtol=0, atol=0)


def test_scheduler_only_restore_preserves_tensor_lr_identity():
    model, optim, schedule = _build(0.01, 0.1)
    _step(model, optim, schedule)
    _, restored, resumed_schedule = _build(0.01, 0.1)
    tensors = []
    for optimizer in restored:
        group = optimizer.param_groups[0]
        group["lr"] = torch.tensor(group["lr"], dtype=torch.float64)
        tensors.append(group["lr"])
    resumed_schedule.load_state_dict(schedule.state_dict())
    for active, original, tensor in zip(restored, optim, tensors, strict=True):
        assert active.param_groups[0]["lr"] is tensor
        assert tensor.item() == original.param_groups[0]["lr"]


def test_k3_rejects_partial_native_momentum_before_loading(monkeypatch):
    # Exercise the FQN boundary without CUDA, collectives or optimizer steps.
    params = [torch.nn.Parameter(torch.zeros(2, 3)) for _ in range(2)]
    names = ("layers.0.attention.wq_a.weight", "layers.0.attention.wo.weight")
    leaf = object.__new__(DistMuon)
    leaf.param_groups = [dict(params=params, param_names=names, lr=0.001, ns_coefficients=(3.4445, -4.775, 2.0315))]
    target = object.__new__(OptimizersContainer)
    target.optimizers = [leaf]
    calls = []
    monkeypatch.setattr(NativeContainer, "load_state_dict", lambda self, flat: calls.append(flat))

    keys = [f"state.{name}.momentum_buffer" for name in names]
    markers = [f"param_groups.{name}.ns_coefficients" for name in names]
    group = dict.fromkeys(markers, leaf.param_groups[0]["ns_coefficients"])
    partial = {**group, keys[0]: torch.ones_like(params[0])}
    with pytest.raises(ValueError, match="missing parameter momentum.*wo.weight"):
        target.load_state_dict(partial)
    # Unmarked members of a legacy group may be absent. The native loader
    # still consumes a supplied momentum tensor by FQN, even without markers.
    unmarked = {markers[0]: group[markers[0]], keys[0]: partial[keys[0]]}
    for saved in (partial, unmarked, {}):
        for bad in (None, torch.zeros(3, 2), torch.zeros(2, 3, dtype=torch.bfloat16)):
            with pytest.raises(ValueError, match="invalid parameter momentum.*wo.weight"):
                target.load_state_dict({**saved, keys[1]: bad})
    assert not calls

    # The flat K3 format cannot distinguish a cold start from all state
    # missing. Newly trainable or older unmarked members have no binding.
    for valid in ({}, group, unmarked, {keys[1]: torch.ones_like(params[1])}):
        target.load_state_dict(valid)
    params[1].requires_grad_(False)
    target.load_state_dict(partial)
    params[1].requires_grad_(True)
    complete = {**partial, keys[1]: torch.ones_like(params[1])}
    target.load_state_dict(complete)
    assert len(calls) == 6
    assert calls[-1][keys[1]] is complete[keys[1]]
    assert calls[-1][f"param_groups.{names[0]}.lr"] == 0.001
    assert f"param_groups.{names[0]}.lr" not in complete
