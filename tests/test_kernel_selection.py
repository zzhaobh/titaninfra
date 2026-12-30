"""Explicit custom kernel requests must be supported and installed before training."""

import subprocess
import sys
from pathlib import Path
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
        run_train(model, make_test_train_config(use_torchtitan_npu=True), [])
    model.kernel_impls.append("hc_pre")
    with pytest.raises(ValueError, match="model.kernel_impls.*once"):
        run_train(model, make_test_train_config(), [])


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

    from titaninfra.config import _decoder

    seams = _decoder.custom_kernel_targets(model)
    monkeypatch.setattr(_decoder, "custom_kernel_targets", lambda _: seams)
    alias = model.model_copy(update={"name": "fixture/renamed"})
    layer._rope_impl = abs
    wiring.wire_custom_kernels([layer], alias, pp_has_first_stage=True)
    assert layer._rope_impl is max


def test_merge_only_worker_does_not_require_rope_or_hyper_connections(monkeypatch):
    torch = pytest.importorskip("torch")
    from titaninfra.config import _decoder
    from titaninfra.kernels import registry, wiring

    key = "moonvit_patch_merge"
    monkeypatch.setattr(_decoder, "custom_kernel_targets", lambda _: (key,))
    model = make_test_model_config(name="fixture/merge-only", pp=2, num_pp_microbatches=2, kernel_impls=[key])
    monkeypatch.setitem(
        sys.modules, "titaninfra.models.kimi_vl.vision_encoder", SimpleNamespace(PatchMerger=torch.nn.Identity)
    )
    monkeypatch.setitem(sys.modules, "titaninfra.models.deepseek_v4.model", None)
    monkeypatch.setitem(registry._REGISTRY, key, registry.KernelSpec(key, abs, max))
    monkeypatch.setattr(registry, "_has_cuda_capability", lambda *args: True)
    merger = torch.nn.Identity()
    # A non-owner does not even need the callable. The owner must expose it.
    wiring.wire_custom_kernels([merger], model, pp_has_first_stage=False)
    with pytest.raises(ValueError, match="moonvit_patch_merge.*callable"):
        wiring.wire_custom_kernels([merger], model)
    merger._merge_impl = abs
    wiring.wire_custom_kernels([merger], model)
    assert merger._merge_impl is max
    model.kernel_impls.append("moonvit_rope")
    with pytest.raises(ValueError, match="cannot install 'moonvit_rope'"):
        wiring.wire_custom_kernels([merger], model)
    assert merger._merge_impl is max


@pytest.mark.parametrize("other", ["hc_head", "unbound_component"])
def test_new_adapter_declaration_cannot_skip_worker_binding(monkeypatch, other):
    pytest.importorskip("torch")
    from titaninfra.config import _decoder
    from titaninfra.kernels import wiring

    names = ("moonvit_patch_merge", other)
    monkeypatch.setattr(_decoder, "custom_kernel_targets", lambda _: names)
    model = make_test_model_config(name="fixture/unknown", pp=2, num_pp_microbatches=2, kernel_impls=list(names))
    with pytest.raises(ValueError, match="No verified custom kernel binding"):
        wiring.wire_custom_kernels([], model, pp_has_first_stage=False)


def _fused():
    from titaninfra.config import FusedSwiGLU, KernelConfig

    return KernelConfig(overrides=(FusedSwiGLU(),))


def test_renamed_dense_adapter_checks_actual_fused_projection(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("torchtitan")
    pytest.importorskip("triton")
    from torchtitan.models.common.activation import SwiGLU
    from torchtitan_recipes.overrides.fused_swiglu import FusedSwiGLU as FusedActivation

    from titaninfra.config import _decoder
    from titaninfra.config._kernels import fused_swiglu_targets
    from titaninfra.kernels.overrides import apply_kernel_overrides
    from titaninfra.models.qwen3 import model_registry

    model = make_test_model_config(name="qwen3/debugmodel", kernels=_fused())
    layout = _decoder.fused_swiglu_layout(model)
    expected = fused_swiglu_targets(model)
    # Dimensions by themselves do not authorize the override.
    monkeypatch.setattr(_decoder, "decoder_shape", lambda _: layout)
    with pytest.raises(ValidationError, match="FusedSwiGLU"):
        model.model_copy(update={"name": "fixture/renamed"})
    monkeypatch.setattr(_decoder, "fused_swiglu_layout", lambda _: layout)
    alias = model.model_copy(update={"name": "fixture/renamed"})
    assert fused_swiglu_targets(alias) == expected
    spec = model_registry("debugmodel")
    candidate = apply_kernel_overrides(alias, spec)
    assert tuple(path for path, *_ in candidate.traverse(FusedActivation.Config)) == expected
    assert tuple(path for path, *_ in spec.traverse(SwiGLU.Config)) == expected

    # These two projections agree with each other, but cannot load this checkpoint.
    ff = spec.layers[-1].feed_forward
    ff.w13.out_features = ff.w2.in_features = 4096
    with pytest.raises(ValueError, match=r"gate/up projection layout at layers\.7"):
        apply_kernel_overrides(alias, spec)
    assert tuple(path for path, *_ in spec.traverse(SwiGLU.Config)) == expected


def test_renamed_vision_adapter_preserves_frozen_tower_and_text_attention(monkeypatch):
    from titaninfra.config import KernelConfig, MoonViTSDPA, _decoder
    from titaninfra.config._kernels import moonvit_sdpa_targets, validate_kernel_selection

    model = make_test_model_config(
        name="kimi_k2_7/Kimi-VL-A3B", kernels=KernelConfig(overrides=(MoonViTSDPA(),))
    )
    train = make_test_train_config(freeze_params=["vision_encoder"])
    depth = _decoder.moonvit_sdpa_depth(model)
    monkeypatch.setattr(_decoder, "moonvit_sdpa_depth", lambda _: depth)
    alias = model.model_copy(update={"name": "fixture/renamed"})
    assert _decoder.rl_weight_export(alias) is None
    assert moonvit_sdpa_targets(alias) == moonvit_sdpa_targets(model)
    validate_kernel_selection(alias, train)
    with pytest.raises(ValueError, match="freeze_params"):
        validate_kernel_selection(alias, train.model_copy(update={"freeze_params": None}))
    with pytest.raises(ValidationError, match="attn_backend"):
        alias.attn_backend = "varlen"
    train.optimizer.layer_lr_overrides = {r"\.26\.attn\.wk\.bias$": 0.5}
    with pytest.raises(ValueError, match="overlaps frozen"):
        validate_kernel_selection(alias, train)


def test_vision_only_override_rejects_text_attention_without_qk_clip():
    pytest.importorskip("torch")
    pytest.importorskip("torchtitan")
    pytest.importorskip("triton")
    from torchtitan.models.common.attention import FlexInnerAttention

    from titaninfra.config import KernelConfig, MoonViTSDPA
    from titaninfra.engine.pretrain import build_model_spec
    from titaninfra.kernels.overrides import apply_kernel_overrides

    model = make_test_model_config(name="kimi_k2_7/Kimi-VL-A3B", attn_mask_type="block_causal")
    train = make_test_train_config(freeze_params=["vision_encoder"])
    spec = build_model_spec(model, train)
    tower = spec.vision_encoder
    spec.layers[-1].attention.inner_attention.inner_attention = FlexInnerAttention.Config()
    model.kernels = KernelConfig(overrides=(MoonViTSDPA(),))
    with pytest.raises(ValueError, match="MLA and QK-Clip"):
        apply_kernel_overrides(model, spec)
    assert spec.vision_encoder is tower


def test_kernel_override_omission_preserves_manifest_and_preflight_identity():
    from titaninfra.config import ClusterConfig, KernelConfig, preflight

    model = make_test_model_config(name="qwen3/debugmodel")
    train = make_test_train_config(steps=200)
    cluster = ClusterConfig(gpus_per_node=1)
    empty = model.model_copy(update={"kernels": KernelConfig(overrides=())})
    assert model.kernels.overrides == ()
    assert "kernels" not in model.model_dump()
    assert empty.model_dump_json() == model.model_dump_json()
    assert empty.model_dump(exclude_unset=True) == model.model_dump(exclude_unset=True)
    baseline = preflight(cluster=cluster, model=model, train=train)
    assert preflight(cluster=cluster, model=empty, train=train).recipe_sha256 == baseline.recipe_sha256
    enabled = model.model_copy(update={"kernels": _fused()})
    plan = preflight(cluster=cluster, model=enabled, train=train)
    plan.require_valid()
    assert plan.recipe_sha256 != baseline.recipe_sha256


def test_kernel_override_nested_edits_and_round_trips():
    from titaninfra.config import FusedSwiGLU, KernelConfig
    from titaninfra.config._kernels import fused_swiglu_targets

    model = make_test_model_config(name="qwen3/debugmodel")
    assert fused_swiglu_targets(model) == ()
    selected = model.model_copy(update={"kernels": {"overrides": (FusedSwiGLU(),)}})
    assert selected.kernels == _fused()
    assert fused_swiglu_targets(selected) == tuple(f"layers.{i}.feed_forward.activation_fn" for i in range(8))
    assert ModelConfig.from_manifest(selected.model_dump(mode="json")) == selected
    for options in ({}, {"exclude_unset": True}, {"exclude_defaults": True}):
        values = selected.model_dump(mode="json", **options)
        assert values["kernels"] == {"overrides": [{"name": "fused_swiglu"}]}
        assert ModelConfig.model_validate_json(selected.model_dump_json(**options)) == selected
    before = selected.model_dump_json(), selected.model_fields_set.copy()
    with pytest.raises(ValidationError, match="frozen"):
        model.kernels.overrides = (FusedSwiGLU(),)
    with pytest.raises(ValidationError, match="frozen"):
        selected.kernels.overrides[0].name = "fused_swiglu"
    with pytest.raises(ValidationError, match="model.kernels"):
        selected.name = "inkling2_loop/Mini"
    with pytest.raises(ValidationError, match="kernel_impls"):
        selected.kernel_impls = ["hc_pre"]
    with pytest.raises(ValidationError, match="cpu_offload"):
        selected.cpu_offload = True
    with pytest.raises(ValidationError, match="kernels.overrides"):
        selected.model_copy(update={"kernels": {"overrides": [{"name": "unsupported"}]}})
    assert (selected.model_dump_json(), selected.model_fields_set) == before
    selected.kernels = KernelConfig()
    assert selected == model


@pytest.mark.parametrize(
    "overrides",
    [["fused_swiglu"], [{}], [{"name": "unknown"}], [{"name": "fused_swiglu", "backend": "x"}]],
)
def test_kernel_override_requires_explicit_typed_choices(overrides):
    from titaninfra.config import KernelConfig

    with pytest.raises(ValidationError, match="overrides"):
        KernelConfig.model_validate({"overrides": overrides})


def test_kernel_override_rejects_duplicate_selection_and_compile_conflict():
    from titaninfra.config import FusedSwiGLU, KernelConfig

    class CustomActivation(FusedSwiGLU):
        scale: int = 2

    with pytest.raises(ValidationError, match="overrides"):
        KernelConfig(overrides=(CustomActivation(),))
    with pytest.raises(ValidationError, match="overrides"):
        KernelConfig(overrides=(FusedSwiGLU(), FusedSwiGLU()))
    model = make_test_model_config(name="qwen3/8B", compile=True, local_compile_regions=["rope"], kernels=_fused())
    with pytest.raises(ValidationError, match="fused_binary_activation"):
        model.model_copy(update={"local_compile_regions": ["fused_binary_activation"]})
    assert model.local_compile_regions == ("rope",)
    original = make_test_model_config(name="inkling2_loop/Mini")
    with pytest.raises(ValidationError, match="SiTUGLU"):
        original.kernels = _fused()
    assert "kernels" not in original.model_fields_set and not original.kernels.overrides


@pytest.mark.parametrize("name", ["inkling2_loop/Mini", "qwen3/debugmodel_moe", "qwen3/unknown", "qwen2_5/debugmodel"])
def test_kernel_override_requires_known_dense_qwen3(name):
    with pytest.raises(ValidationError, match="model.kernels.*dense.*qwen3"):
        make_test_model_config(name=name, kernels=_fused())


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"use_torchtitan_npu": True}, "NPU"),
        ({"data_loading": "full_preload", "torchtitan_overrides": ["pkg.replace"]}, "torchtitan_overrides"),
    ],
)
def test_kernel_override_rejects_unsupported_training_routes(options, reason):
    from titaninfra.config import ClusterConfig, preflight

    model = make_test_model_config(name="qwen3/debugmodel", kernels=_fused())
    train = make_test_train_config(steps=200, **options)
    plan = preflight(cluster=ClusterConfig(gpus_per_node=1), model=model, train=train)
    with pytest.raises(ValueError, match=reason):
        plan.require_valid()


def test_kernel_override_rejects_unpaired_rl():
    from tests.rl.public_config_fixtures import _make_config

    model = make_test_model_config(name="qwen3/debugmodel", kernels=_fused())
    with pytest.raises(ValidationError, match=r"RL.*model\.kernels"):
        _make_config(model=model)


def test_empty_kernel_overrides_preserve_legacy_factories():
    from titaninfra.config import ClusterConfig, KernelConfig, preflight

    model = make_test_model_config(name=_DEEPSEEK, kernel_impls=["hc_pre"], kernels=KernelConfig())
    assert ModelConfig.from_manifest(model.model_dump(mode="json")).kernel_impls == ["hc_pre"]
    train = make_test_train_config(data_loading="full_preload", torchtitan_overrides=["pkg.replace"])
    dense = make_test_model_config(name="qwen3/debugmodel", kernels=KernelConfig())
    preflight(model=dense, train=train, cluster=ClusterConfig(gpus_per_node=1)).require_valid()
    assert train.torchtitan_overrides == ["pkg.replace"]


def test_kernel_override_preflight_needs_no_worker_imports_or_device_queries():
    script = """
import sys
sys.path.insert(0, sys.argv[1])
class Guard:
    def find_spec(self, fullname, path, target=None):
        if fullname in {"torch", "torchtitan", "torchtitan_recipes", "triton", "titaninfra.engine", "titaninfra.kernels"}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
def audit(event, args):
    if event in {"socket.connect", "subprocess.Popen"}:
        raise AssertionError(event)
sys.addaudithook(audit)

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import ClusterConfig, FusedSwiGLU, KernelConfig, preflight

model = make_test_model_config(name="qwen3/debugmodel", kernels=KernelConfig(overrides=(FusedSwiGLU(),)))
train = make_test_train_config()
preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=1)).require_valid()
"""
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, str(Path(__file__).resolve().parents[1])],
        check=True,
        timeout=30,
    )
