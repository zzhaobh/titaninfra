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
