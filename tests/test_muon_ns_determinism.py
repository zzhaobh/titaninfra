from types import SimpleNamespace

import pytest
import torch

from titaninfra.optimizers import muon


def test_explicit_muon_compilers_isolate_modes_and_legacy_code(monkeypatch):
    compiled = []

    def compile_stub(fn, **kwargs):
        compiled.append((fn.__code__, kwargs))
        # Match the fullgraph regression in PyTorch 2.16.
        return SimpleNamespace(get_compiler_config=lambda: None)

    monkeypatch.setattr(torch, "compile", compile_stub)
    compile_ns = muon._compile_ns_with_determinism
    compile_ns.cache_clear()
    try:
        for impl in (muon._newton_schulz_impl, muon._batched_newton_schulz_impl):
            off = compile_ns(impl, False)
            on = compile_ns(impl, True)
            off_code, off_kwargs = compiled[-2]
            on_code, on_kwargs = compiled[-1]
            assert off_code is not on_code and all(code is not impl.__code__ for code in (off_code, on_code))
            assert off_kwargs["backend"].config["deterministic"] is False
            assert on_kwargs["backend"].config["deterministic"] is True
            assert off.get_compiler_config()["deterministic"] is False
            assert on.get_compiler_config()["deterministic"] is True
            assert all(kwargs["fullgraph"] and kwargs["isolate_recompiles"] for kwargs in (off_kwargs, on_kwargs))
            assert compile_ns(impl, False) is off and compile_ns(impl, True) is on
        assert len(compiled) == 4
    finally:
        compile_ns.cache_clear()


def test_explicit_fullgraph_muon_passes_the_readback_patch_to_inductor(monkeypatch):
    from torch._inductor import compile_fx, config

    calls = []

    def capture(graph, inputs, *, config_patches, compile_region_name):
        calls.append(config_patches["deterministic"])
        return graph.forward

    monkeypatch.setattr(compile_fx, "compile_fx", capture)
    global_before = config.deterministic
    aten_before = torch.are_deterministic_algorithms_enabled()
    compile_ns = muon._compile_ns_with_determinism
    compile_ns.cache_clear()
    try:
        kernel = compile_ns(muon._batched_newton_schulz_impl, not global_before)
        assert kernel.get_compiler_config()["deterministic"] is not global_before
        value = torch.ones(2, 4, 3)
        assert torch.equal(kernel(value, steps=1), muon._batched_newton_schulz_impl(value, steps=1))
        assert calls == [not global_before]
        assert config.deterministic is global_before
        assert torch.are_deterministic_algorithms_enabled() is aten_before
    finally:
        compile_ns.cache_clear()


def test_explicit_muon_rejects_overridden_backend_readback(monkeypatch):
    def conflicting_backend(*, mode, options, dynamic):
        return SimpleNamespace(config=options, get_compiler_config=lambda: {"deterministic": True})

    monkeypatch.setattr(torch, "_TorchCompileInductorWrapper", conflicting_backend)
    with pytest.raises(RuntimeError, match="did not bind"):
        muon._compile_ns_with_determinism.__wrapped__(muon._batched_newton_schulz_impl, False)


def test_explicit_muon_rejects_disabled_compilation(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    with pytest.raises(RuntimeError, match="did not enable fullgraph"):
        muon._compile_ns_with_determinism.__wrapped__(muon._batched_newton_schulz_impl, False)


@pytest.mark.parametrize("mode", [None, False, True])
def test_muon_routes_matrix_and_experts_without_checkpoint_group_changes(monkeypatch, mode):
    calls = []

    def record(name, policy):
        def kernel(value, *, steps):
            calls.append((name, policy, tuple(value.shape), steps))
            return value

        return kernel

    monkeypatch.setattr(muon, "_newton_schulz_compiled", record("matrix", None))
    monkeypatch.setattr(muon, "_batched_newton_schulz_compiled", record("expert", None))

    def compile_stub(impl, deterministic):
        name = "matrix" if impl is muon._newton_schulz_impl else "expert"
        return record(name, deterministic)

    monkeypatch.setattr(muon, "_compile_ns_with_determinism", compile_stub)
    parameters = [torch.nn.Parameter(torch.ones(shape)) for shape in [(4, 3), (2, 4, 3), (2, 2, 4, 3)]]
    optimizer = muon.Muon(parameters, ns_inductor_deterministic=mode)
    for parameter in parameters:
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    assert calls == [("matrix", mode, (4, 3), 5), ("expert", mode, (2, 4, 3), 5), ("expert", mode, (4, 4, 3), 5)]
    assert "ns_inductor_deterministic" not in optimizer.state_dict()["param_groups"][0]
