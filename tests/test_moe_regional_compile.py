"""Check SFT's actual MoE boundaries with CPU FX capture, independently of scheduling."""

import pytest
import torch
import torchtitan.components.loss  # noqa: F401  Register the native Mini loss region.
from torchtitan.distributed import local_compile
from torchtitan.models.common.activation import BinaryActivationFn, SiTUGLU
from torchtitan.models.common.linear import scale_rows_by_scores

from recipes.inkling2_mini import sft as mini
from recipes.kimi_vl import sft_dist_muon as kimi
from titaninfra.engine.pretrain import build_model_spec
from titaninfra.models.inkling2_loop.model import _mix_blocks


@pytest.fixture
def captured(monkeypatch):
    graphs = []
    calls = []

    def compile_region(reference, **options):
        assert options["fullgraph"] is True

        def backend(graph, _inputs):
            graphs.append(reference)

            def execute(*args):
                calls.append(reference)
                return graph.forward(*args)

            return execute

        # Keep the region's shape policy. Inductor tuning does not apply to CPU FX.
        return torch.compile(reference, backend=backend, fullgraph=True, dynamic=options.get("dynamic"))

    monkeypatch.setattr(local_compile, "_ALWAYS_COMPILE_CALLBACKS", [])
    monkeypatch.setattr(local_compile.LocalCompileConfig, "_compile", staticmethod(compile_region))
    local_compile.LocalCompileConfig().apply()
    try:
        yield graphs, calls
    finally:
        local_compile.LocalCompileConfig().apply()


def _values_and_grads(kernel, *inputs):
    output = kernel(*inputs)
    gradients = torch.autograd.grad(output.float().square().sum(), inputs)
    return (output.detach(), *gradients)


def test_kimi_keeps_score_scale_and_mini_clears_it(captured):
    graphs, calls = captured
    hidden = torch.linspace(-2, 2, 64, dtype=torch.bfloat16).view(8, 8).requires_grad_()
    scores = torch.linspace(0.1, 0.9, 8, requires_grad=True)
    reference = _values_and_grads(scale_rows_by_scores, hidden, scores)

    spec = build_model_spec(kimi.model, kimi.train)
    assert not kimi.model.compile and spec.local_compile.regions == ["score_scale"]
    spec.local_compile.apply()
    torch.testing.assert_close(_values_and_grads(scale_rows_by_scores, hidden, scores), reference)
    assert graphs == calls == [scale_rows_by_scores.__wrapped__]

    # Named bindings are process-wide. A new Mini job must clear the old binding.
    default = build_model_spec(mini.model, mini.train)
    assert not mini.model.compile and default.local_compile.regions == []
    default.local_compile.apply()
    torch.testing.assert_close(_values_and_grads(scale_rows_by_scores, hidden, scores), reference)
    assert graphs == calls == [scale_rows_by_scores.__wrapped__]


def test_mini_optional_situglu_and_block_mix_capture_values_and_gradients(captured):
    graphs, calls = captured
    model = mini.model.model_copy(update={"compile": True})
    spec = build_model_spec(model, mini.train)
    activation = spec.layers[0].feed_forward.routed_experts.activation_fn.build()
    assert isinstance(activation, SiTUGLU)
    assert (activation.beta, activation.linear_beta) == (4.0, 25.0)
    gate_up = torch.linspace(-3, 3, 128, dtype=torch.bfloat16).view(8, 2, 8).requires_grad_()
    query = torch.linspace(-1, 1, 8, requires_grad=True)
    partial = torch.linspace(-2, 2, 64).view(8, 8).requires_grad_()
    block = torch.linspace(1, -1, 64).view(8, 8).requires_grad_()

    def kernels():
        expert = _values_and_grads(activation, gate_up)
        mix = _values_and_grads(lambda *args: _mix_blocks(*args, eps=1e-6), query, partial, block)
        return expert, mix

    reference = kernels()
    assert not graphs and not calls
    spec.local_compile.apply()
    torch.testing.assert_close(kernels(), reference)
    torch.testing.assert_close(kernels(), reference)
    assert graphs == [BinaryActivationFn.__call__.__wrapped__, _mix_blocks.__wrapped__]
    assert calls == graphs * 2
