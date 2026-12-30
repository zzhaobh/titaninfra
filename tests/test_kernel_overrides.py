"""Worker-side component binding on the pinned TorchTitan config and meta model."""

from types import SimpleNamespace

import pytest

from tests.conftest import make_test_model_config


@pytest.fixture
def dense():
    pytest.importorskip("torch")
    pytest.importorskip("torchtitan")
    pytest.importorskip("triton")
    from titaninfra.config import FusedSwiGLU, KernelConfig
    from titaninfra.models.qwen3 import model_registry

    model = make_test_model_config(name="qwen3/debugmodel", kernels=KernelConfig(overrides=(FusedSwiGLU(),)))
    return model, model_registry("debugmodel")


def test_default_and_empty_keep_original_spec(dense):
    from titaninfra.config import KernelConfig
    from titaninfra.kernels.overrides import apply_kernel_overrides

    _, spec = dense
    for options in ({}, {"kernels": KernelConfig(overrides=())}):
        model = make_test_model_config(name="qwen3/debugmodel", **options)
        assert apply_kernel_overrides(model, spec) is spec


def test_bind_only_dense_activations_and_preserve_meta_model(dense):
    import torch
    from torchtitan.models.common.activation import SwiGLU
    from torchtitan_recipes.overrides.fused_swiglu import FusedSwiGLU

    from titaninfra.kernels.overrides import apply_kernel_overrides

    model, spec = dense
    expected = [f"layers.{i}.feed_forward.activation_fn" for i in range(8)]
    fused = apply_kernel_overrides(model, spec)
    assert fused is not spec
    assert [path for path, *_ in spec.traverse(SwiGLU.Config)] == expected
    assert [path for path, *_ in fused.traverse(FusedSwiGLU.Config)] == expected
    assert not list(fused.traverse(SwiGLU.Config))
    assert not list(spec.traverse(FusedSwiGLU.Config))
    assert fused.local_compile.regions == spec.local_compile.regions
    for new, old in zip(fused.layers, spec.layers, strict=True):
        assert new.feed_forward is not old.feed_forward
        assert new.feed_forward.w13.sharding_config == old.feed_forward.w13.sharding_config
        assert new.feed_forward.w2.sharding_config == old.feed_forward.w2.sharding_config

    with torch.device("meta"):
        before, after = spec.build(), fused.build()
    assert after.tok_embeddings.weight is after.lm_head.weight
    assert {name: p.shape for name, p in before.named_parameters()} == {
        name: p.shape for name, p in after.named_parameters()
    }
    for layer in after.layers.values():
        assert type(layer.feed_forward.activation_fn) is FusedSwiGLU
    with pytest.raises(ValueError, match="layers.0.feed_forward.activation_fn"):
        apply_kernel_overrides(model, fused)


def _bound_activation(dense):
    from titaninfra.kernels.overrides import apply_kernel_overrides

    model, spec = dense
    ff = apply_kernel_overrides(model, spec).layers[0].feed_forward
    return ff.activation_fn.build(), ff.w13.out_features


def test_bound_swiglu_fake_forward_backward_trace(dense):
    import torch
    from torch.fx.experimental.proxy_tensor import make_fx

    activation, width = _bound_activation(dense)

    def step(x, dy):
        # Like w13's output, the activation input must be a disposable intermediate.
        y = activation(x.clone())
        return y, torch.autograd.grad(y, x, dy)[0]

    x = torch.empty(5, 2, width, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.empty(5, width, dtype=x.dtype)
    graph = make_fx(step, tracing_mode="fake")(x, dy).graph
    forward = torch.ops.torchtitan.silu_and_mul.default
    backward = torch.ops.torchtitan.silu_and_mul_backward_.default
    calls = [node for node in graph.nodes if node.target in (forward, backward)]
    assert [node.target for node in calls] == [forward, backward]
    assert not forward._schema.is_mutable and forward._schema.returns[0].alias_info is None
    assert [a.name for a in backward._schema.arguments if a.alias_info and a.alias_info.is_write] == ["gate_up"]
    for node, expected in ((calls[0], dy), (calls[1].args[1], x)):
        value = node.meta["val"]
        assert value.shape == expected.shape and value.stride() == expected.stride()
        assert value.dtype == expected.dtype and value.device == expected.device


@pytest.mark.cuda
def test_bound_swiglu_opcheck_and_gradient(dense):
    import torch

    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires one CUDA device with the upstream Triton implementation")
    from torchtitan_recipes.overrides.fused_swiglu import silu_and_mul_op

    from titaninfra.rl.backends.vllm.qwen3_swiglu import _Execution, _Forward

    activation, width = _bound_activation(dense)
    backward = torch.ops.torchtitan.silu_and_mul_backward_.default
    x = torch.linspace(-2, 2, 5 * 2 * width, device="cuda").view(5, 2, width)
    dy = torch.linspace(-0.5, 0.5, 5 * width, device=x.device).view(5, width)
    checks = ("test_schema", "test_faketensor")
    torch.library.opcheck(silu_and_mul_op, (x,), test_utils=checks)
    torch.library.opcheck(backward, (dy, x.clone()), test_utils=checks)
    # opcheck copies inputs into leaves. Check registration separately from execution.
    x.requires_grad_()
    torch.library.opcheck(silu_and_mul_op, (x,), test_utils=("test_autograd_registration",))
    with pytest.raises(ValueError, match="not a leaf tensor"):
        silu_and_mul_op(x)

    reference = torch.nn.functional.silu(x[:, 0]) * x[:, 1]
    expected = torch.autograd.grad(reference, x, dy)[0]
    gate_up = x.clone()
    y = activation(gate_up)
    assert torch.equal(gate_up, x)
    assert y.is_contiguous() and y.untyped_storage().data_ptr() != gate_up.untyped_storage().data_ptr()
    actual = torch.autograd.grad(y, x, dy)[0]
    torch.testing.assert_close(y, reference)
    torch.testing.assert_close(actual, expected)
    assert torch.equal(gate_up, actual)

    # The worker sees flattened BF16 projection rows, the trainer sees the two projections.
    pair = x.detach().bfloat16()
    worker = _Forward(silu_and_mul_op, width, pair.device, _Execution())
    assert torch.equal(worker(pair.flatten(1)), activation(pair))


def test_mini_situglu_never_matches_plain_swiglu(dense):
    from torchtitan.models.common.activation import SiTUGLU

    from titaninfra.kernels.overrides import apply_kernel_overrides
    from titaninfra.models.inkling2_loop.flavors import model_registry

    model, _ = dense
    mini = model_registry("Mini")
    assert list(mini.traverse(SiTUGLU.Config))
    with pytest.raises(ValueError, match="dense Qwen3"):
        apply_kernel_overrides(model, mini)


@pytest.mark.parametrize("damage", ["missing", "subclass", "shared", "aliased_activation", "projection", "unexpected"])
def test_reject_partial_or_overlapping_layout_before_mutation(dense, damage):
    from torchtitan.models.common.activation import SwiGLU

    from titaninfra.kernels.overrides import apply_kernel_overrides

    model, spec = dense
    original = spec.layers[0].feed_forward.activation_fn
    last = spec.layers[-1].feed_forward
    if damage == "missing":
        spec.layers.pop()
    elif damage == "subclass":

        class OtherActivation(SwiGLU.Config):
            pass

        last.activation_fn = OtherActivation()
    elif damage == "shared":
        spec.layers[-1].feed_forward = spec.layers[0].feed_forward
    elif damage == "aliased_activation":
        last.activation_fn = original
    elif damage == "projection":
        last.w13.num_linears = 1
    else:
        spec.norm = SwiGLU.Config()
    with pytest.raises(ValueError, match="FusedSwiGLU"):
        apply_kernel_overrides(model, spec)
    assert spec.layers[0].feed_forward.activation_fn is original


def test_failed_factory_leaves_original_reusable(dense, monkeypatch):
    import torchtitan.config
    from torchtitan.models.common.activation import SwiGLU

    from titaninfra.kernels.overrides import apply_kernel_overrides

    model, spec = dense
    original = spec.layers[0].feed_forward.activation_fn

    def fail_after_mutation(config, candidate):
        assert candidate is not spec
        candidate.layers[0].feed_forward.activation_fn = None
        raise RuntimeError("factory failed")

    with monkeypatch.context() as patch:
        patch.setattr(torchtitan.config, "apply_overrides", fail_after_mutation)
        with pytest.raises(RuntimeError, match="factory failed"):
            apply_kernel_overrides(model, spec)
    assert spec.layers[0].feed_forward.activation_fn is original
    assert not list(apply_kernel_overrides(model, spec).traverse(SwiGLU.Config))


def test_duplicate_worker_requests_fail_before_binding(dense):
    from titaninfra.kernels.overrides import apply_kernel_overrides

    model, spec = dense
    malformed = SimpleNamespace(kernels=SimpleNamespace(overrides=model.kernels.overrides * 2))
    with pytest.raises(ValueError, match="duplicates"):
        apply_kernel_overrides(malformed, spec)
