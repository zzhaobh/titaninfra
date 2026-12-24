"""Explicit custom kernel requests must be supported and installed before training."""

import sys
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import ModelConfig

_DEEPSEEK = "deepseek_v4/debugmodel"
_KIMI = "kimi_vl/A3B"


@pytest.mark.parametrize(
    ("name", "kernels"),
    [
        (_DEEPSEEK, ["hc_pre", "hc_post", "hc_head"]),
        (_KIMI, ["moonvit_rope", "moonvit_patch_merge"]),
        ("deepseek_v4/debugmodel-p3-gather", []),
    ],
)
def test_selection_round_trips_on_a_cpu_driver_without_loading_kernels(monkeypatch, name, kernels):
    from titaninfra.engine.pretrain import _wire_custom_kernels

    monkeypatch.setitem(sys.modules, "titaninfra.kernels", None)
    model = make_test_model_config(name=name, kernel_impls=kernels)
    assert ModelConfig.from_manifest(model.model_dump(mode="json")) == model
    if kernels:
        with pytest.raises(ValidationError, match="model.kernel_impls"):
            model.name = "qwen3/8B"
        assert model.name == name
    else:
        _wire_custom_kernels(None, model)


@pytest.mark.parametrize(
    ("name", "kernel"),
    [
        (_DEEPSEEK, "csa_gather"),
        (_KIMI, "hc_pre"),
        ("kimi_k2_7/Kimi-VL-A3B", "moonvit_rope"),
        ("qwen3/8B", "hc_head"),
        (_DEEPSEEK, "unwired"),
    ],
)
def test_inactive_requests_fail_for_new_and_historical_models(name, kernel):
    model = make_test_model_config(name=name)
    with pytest.raises(ValidationError, match=f"model.kernel_impls.*{kernel}"):
        model.model_copy(update={"kernel_impls": [kernel]})
    with pytest.raises(ValidationError, match="original code"):
        ModelConfig.from_manifest({**model.model_dump(), "kernel_impls": [kernel]})
    assert model.kernel_impls == []


def test_reject_unsupported_training_routes_before_launch():
    from tests.rl.public_config_fixtures import _make_config
    from titaninfra.engine import run_train

    model = make_test_model_config(name=_DEEPSEEK, kernel_impls=["hc_pre"])
    with pytest.raises(ValidationError, match="RL.*model.kernel_impls"):
        _make_config(model=model)
    with pytest.raises(ValueError, match="model.kernel_impls.*NPU"):
        run_train(model, make_test_train_config(data_loading="full_preload", use_torchtitan_npu=True), [])
    model.kernel_impls.append("hc_pre")
    with pytest.raises(ValueError, match="model.kernel_impls.*once"):
        run_train(model, make_test_train_config(data_loading="full_preload"), [])


@pytest.mark.parametrize("loading", ["streaming", "full_preload"])
def test_cpu_launch_rejects_custom_kernel_before_opening_run(monkeypatch, loading):
    torch = pytest.importorskip("torch")
    from titaninfra.engine import run_train
    from titaninfra.kernels import registry

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(registry._REGISTRY, "hc_pre", registry.KernelSpec("hc_pre", abs, max))
    model = make_test_model_config(name=_DEEPSEEK, kernel_impls=["hc_pre"])
    with pytest.raises(ValueError, match="hc_pre.*CUDA capability"):
        run_train(model, make_test_train_config(data_loading=loading), [])


def test_registry_never_probes_native_reference_or_substitutes_it_for_explicit_custom(monkeypatch):
    torch = pytest.importorskip("torch")
    from titaninfra.kernels import registry

    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("unexpected device probe"))
    for custom in (None, abs):
        monkeypatch.setitem(registry._REGISTRY, "op", registry.KernelSpec("op", abs, custom))
        assert registry.get_kernel("op", None) is abs
        assert registry.get_kernel("op", ["other"]) is abs
        with pytest.raises(ValueError, match="op.*unavailable"):
            registry.get_kernel("op", ["op"])

    monkeypatch.setitem(registry._REGISTRY, "op", registry.KernelSpec("op", abs, max))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (9, 0) if d.index == 1 else (8, 0))
    with pytest.raises(ValueError, match=r"op.*9\.0"):
        registry.get_kernel("op", ["op"], device=torch.device("cuda:0"))
    assert registry.get_kernel("op", ["op"], device=torch.device("cuda:1")) is max


def test_wiring_requires_active_callable_targets_and_tolerates_empty_pipeline_stages(monkeypatch):
    torch = pytest.importorskip("torch")
    from titaninfra.engine.pretrain import _wire_custom_kernels
    from titaninfra.kernels import registry, wiring

    class Block(torch.nn.Module):
        _hc_pre_impl = staticmethod(abs)
        _hc_post_impl = staticmethod(abs)

    class Root(torch.nn.Module):
        _hc_head_impl = staticmethod(abs)

        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleDict()
            self.mtp = Block()

    fake = SimpleNamespace(DeepSeekV4Model=Root, DeepSeekV4TransformerBlock=Block)
    monkeypatch.setitem(sys.modules, "titaninfra.models.deepseek_v4.model", fake)
    model = make_test_model_config(name=_DEEPSEEK, kernel_impls=["hc_head", "hc_pre", "hc_post"])
    for name in model.kernel_impls:
        monkeypatch.setitem(registry._REGISTRY, name, registry.KernelSpec(name, abs, max))
    monkeypatch.setattr(registry, "_has_cuda_capability", lambda *args: True)
    root = Root()
    with pytest.raises(ValueError, match="hc_pre.*callable"):
        wiring.wire_custom_kernels([root], model)
    assert root._hc_head_impl is abs
    split = model.model_copy(update={"pp": 2, "num_pp_microbatches": 2})
    wiring.wire_custom_kernels([root], split)
    assert root._hc_head_impl is max and root.mtp._hc_pre_impl is abs
    block = root.layers["0"] = Block()
    block._hc_post_impl = None
    with pytest.raises(ValueError, match="hc_post.*callable"):
        wiring.wire_custom_kernels([root], model)
    assert block._hc_pre_impl is abs
    block._hc_post_impl = abs
    engine = SimpleNamespace(model_parts=[root], pp_has_first_stage=True, device=torch.device("cuda:1"))
    _wire_custom_kernels(SimpleNamespace(engine=engine), model)
    assert block._hc_pre_impl is block._hc_post_impl is max


def test_moonvit_only_requires_targets_on_first_pipeline_stage(monkeypatch):
    torch = pytest.importorskip("torch")
    from titaninfra.kernels import registry, wiring

    model = make_test_model_config(name=_KIMI, pp=2, num_pp_microbatches=2, kernel_impls=["moonvit_rope"])
    fake = SimpleNamespace(VisionEncoderLayer=torch.nn.Linear, PatchMerger=torch.nn.Identity)
    monkeypatch.setitem(sys.modules, "titaninfra.models.kimi_vl.vision_encoder", fake)
    monkeypatch.delitem(registry._REGISTRY, "moonvit_rope", raising=False)
    wiring.wire_custom_kernels([torch.nn.Identity()], model, pp_has_first_stage=False)
    with pytest.raises(ValueError, match="moonvit_rope.*dependencies"):
        wiring.wire_custom_kernels([torch.nn.Identity()], model, pp_has_first_stage=True)
    monkeypatch.setitem(registry._REGISTRY, "moonvit_rope", registry.KernelSpec("moonvit_rope", abs, max))
    with pytest.raises(ValueError, match="moonvit_rope.*callable"):
        wiring.wire_custom_kernels([torch.nn.Identity()], model, pp_has_first_stage=True)
    layer = torch.nn.Linear(1, 1)
    layer._rope_impl = abs
    monkeypatch.setattr(registry, "_has_cuda_capability", lambda *args: True)
    wiring.wire_custom_kernels([layer], model, pp_has_first_stage=True)
    assert layer._rope_impl is max
