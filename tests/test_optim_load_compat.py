"""Regression for Torch 2.15 optimizer-state restore compatibility."""

from __future__ import annotations

import torch
from torchtitan.components.optim.utils import (
    get_flat_optim_state_dict,
    init_optim_state,
    load_flat_optim_state_dict,
)


def _optimizer_with_state(param_dtype=torch.float32):
    model = torch.nn.Linear(2, 1, bias=False).to(param_dtype)
    optimizer = torch.optim.AdamW([("weight", model.weight)], lr=0.1)
    return model, optimizer


def test_optimizer_load_preserves_saved_state_dtype_and_values():
    from titaninfra.utils.optim_load_compat import (
        install_preserve_state_dtype_on_load_compat,
    )

    model, optimizer = _optimizer_with_state(torch.bfloat16)
    loss = model(torch.tensor([[1.0, -2.0]], dtype=torch.bfloat16)).square().mean()
    loss.backward()
    optimizer.step()
    flat = get_flat_optim_state_dict(optimizer)
    flat["state.weight.exp_avg"] = flat["state.weight.exp_avg"].to(torch.bfloat16)
    flat["state.weight.exp_avg_sq"] = flat["state.weight.exp_avg_sq"].to(torch.bfloat16)
    saved_step = flat["state.weight.step"].clone()

    restored_model, restored = _optimizer_with_state(torch.bfloat16)
    init_optim_state(restored)
    install_preserve_state_dtype_on_load_compat()
    install_preserve_state_dtype_on_load_compat()
    load_flat_optim_state_dict(restored, flat)

    state = restored.state[restored_model.weight]
    assert state["exp_avg"].dtype is torch.bfloat16
    assert state["exp_avg_sq"].dtype is torch.bfloat16
    assert torch.equal(state["exp_avg"], flat["state.weight.exp_avg"])
    assert torch.equal(state["exp_avg_sq"], flat["state.weight.exp_avg_sq"])
    assert torch.equal(state["step"], saved_step)

    restored.zero_grad()
    restored_model(torch.tensor([[0.5, 0.25]], dtype=torch.bfloat16)).sum().backward()
    restored.step()
    assert torch.isfinite(restored_model.weight).all()


def test_fp32_optimizer_state_restores_and_continues_training():
    from titaninfra.utils.optim_load_compat import (
        install_preserve_state_dtype_on_load_compat,
    )

    model, optimizer = _optimizer_with_state()
    model(torch.tensor([[1.0, -2.0]])).square().mean().backward()
    optimizer.step()
    flat = get_flat_optim_state_dict(optimizer)

    restored_model, restored = _optimizer_with_state()
    init_optim_state(restored)
    install_preserve_state_dtype_on_load_compat()
    load_flat_optim_state_dict(restored, flat)
    state = restored.state[restored_model.weight]
    for name in ("step", "exp_avg", "exp_avg_sq"):
        assert state[name].dtype is torch.float32
        assert torch.equal(state[name], flat[f"state.weight.{name}"])

    restored.zero_grad()
    restored_model(torch.tensor([[0.5, 0.25]])).sum().backward()
    restored.step()
    assert torch.isfinite(restored_model.weight).all()


def test_mixed_optimizer_load_uses_the_preserve_dtype_context(monkeypatch):
    from titaninfra.optimizers import mixed_optimizer
    from titaninfra.utils.optim_load_compat import (
        install_preserve_state_dtype_on_load_compat,
    )

    install_preserve_state_dtype_on_load_compat()
    container = object.__new__(mixed_optimizer.MixedOptimizersContainer)
    container.model_parts = [torch.nn.Linear(2, 1)]
    container._muon_optimizers = [None]
    container._adamw_optimizers = [object()]
    events = []

    class Recorder:
        def __enter__(self):
            events.append("enter")

        def __exit__(self, *args):
            events.append("exit")

    def restore(model, optimizer, **kwargs):
        events.append("load")

    monkeypatch.setattr(mixed_optimizer, "set_optimizer_state_dict", restore)
    monkeypatch.setattr(torch.optim, "preserve_state_dtype_on_load", Recorder)

    container.load_state_dict({})
    assert events == ["enter", "load", "exit"]


def test_legacy_optimizer_behavior_outside_the_shim_context_is_unchanged():
    if hasattr(torch.optim, "preserve_state_dtype_on_load"):
        return
    from titaninfra.utils.optim_load_compat import (
        install_preserve_state_dtype_on_load_compat,
    )

    install_preserve_state_dtype_on_load_compat()
    model, optimizer = _optimizer_with_state()
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    state_dict = optimizer.state_dict()
    state_dict["state"][0]["exp_avg"] = state_dict["state"][0]["exp_avg"].to(torch.bfloat16)

    restored_model, restored = _optimizer_with_state()
    init_optim_state(restored)
    restored.load_state_dict(state_dict)
    assert restored.state[restored_model.weight]["exp_avg"].dtype is torch.float32
