from unittest.mock import Mock

import pytest
import torch

from titaninfra.optimizers import muon


def _optimizer(*shapes, deterministic=None):
    params = [torch.nn.Parameter(torch.zeros(shape)) for shape in shapes]
    for param in params:
        param.grad = torch.ones_like(param)
    return muon.Muon(params, ns_inductor_deterministic=deterministic)


def _kernel(mode):
    kernel = Mock(side_effect=lambda value, *, steps: value)
    events = []
    kernel.side_effect = lambda value, *, steps: (events.append("call"), value)[1]

    def config():
        events.append("read")
        return {"deterministic": mode}

    kernel.get_compiler_config = Mock(side_effect=config)
    return kernel, events


def test_reads_first_dispatched_callable_per_path_and_update(monkeypatch):
    matrix, matrix_events = _kernel(False)
    expert, expert_events = _kernel(True)
    legacy = Mock(side_effect=AssertionError("default kernel used for explicit mode"))
    monkeypatch.setattr(muon, "_newton_schulz_compiled", legacy)
    monkeypatch.setattr(muon, "_batched_newton_schulz_compiled", legacy)
    monkeypatch.setattr(
        muon,
        "_compile_ns_with_determinism",
        lambda fn, _: matrix if fn is muon._newton_schulz_impl else expert,
    )
    opt = _optimizer((3, 2), (4, 2), (2, 3, 2), (2, 2, 3, 2), deterministic=False)
    for update in (1, 2):
        with muon.observe_muon_ns_runtime() as observed:
            assert observed == {}
            opt.step()
        assert observed == {"matrix": False, "batched_experts": True}
        assert matrix_events == expert_events == ["call", "read", "call"] * update
    opt.step()
    assert matrix_events == expert_events == ["call", "read", "call"] * 2 + ["call", "call"]
    legacy.assert_not_called()


@pytest.mark.parametrize(
    "readback",
    [
        None,
        object(),
        lambda: None,
        lambda: {},
        lambda: {"deterministic": 1},
        lambda: {"deterministic": "false"},
        Mock(side_effect=RuntimeError("config unavailable")),
    ],
    ids=["missing", "noncallable", "no-config", "missing-key", "int", "str", "error"],
)
def test_unavailable_readback_is_distinct_from_an_unused_path(monkeypatch, readback):
    def kernel(value, *, steps):
        return value

    if readback is not None:
        kernel.get_compiler_config = readback
    monkeypatch.setattr(muon, "_newton_schulz_compiled", kernel)
    opt = _optimizer((3, 2))
    with muon.observe_muon_ns_runtime() as observed:
        opt.step()
    assert observed == {"matrix": None}


def test_failed_update_restores_observation_scope(monkeypatch):
    kernel, events = _kernel(False)
    monkeypatch.setattr(muon, "_newton_schulz_compiled", kernel)
    opt = _optimizer((3, 2))
    with pytest.raises(RuntimeError, match="failed update"), muon.observe_muon_ns_runtime() as observed:
        opt.step()
        raise RuntimeError("failed update")
    opt.step()
    assert observed == {"matrix": False}
    assert events == ["call", "read", "call"]
