"""CPU contracts for vision-only replacements, including worker reload checks."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import ClusterConfig, FusedSwiGLU, KernelConfig, ModelConfig, MoonViTSDPA, preflight
from titaninfra.config._kernels import fused_swiglu_targets, validate_kernel_selection
from titaninfra.planning.resolution import RuntimeReceipt

_NAME = "kimi_k2_7/Kimi-VL-A3B"
_IMPL = "torch.nn.functional.scaled_dot_product_attention"
_PATHS = tuple(f"vision_encoder.layers.{i}.attn.inner_attention" for i in range(27))
_CLUSTER = ClusterConfig(gpus_per_node=2)
_SDPA = KernelConfig(overrides=(MoonViTSDPA(),))


def _recipe(kernels=_SDPA):
    return dict(
        model=make_test_model_config(name=_NAME, attn_mask_type="block_causal", kernels=kernels),
        train=make_test_train_config(data_loading="full_preload", freeze_params=["vision_encoder"]),
    )


def test_manifest_selection_rejection_and_rollback():
    model = _recipe()["model"]
    assert fused_swiglu_targets(model) == ()
    assert ModelConfig.from_manifest(model.model_dump(mode="json")) == model
    for options in ({}, {"exclude_defaults": True}, {"exclude_unset": True}):
        assert model.model_dump(mode="json", **options)["kernels"] == {"overrides": [{"name": "moonvit_sdpa"}]}
        assert ModelConfig.model_validate_json(model.model_dump_json(**options)) == model
    before = model.model_dump_json(), model.model_fields_set.copy()
    with pytest.raises(ValidationError):
        model.attn_backend = "varlen"
    with pytest.raises(ValidationError):
        model.name = "kimi_vl/A3B"
    with pytest.raises(ValidationError):
        model.kernel_impls = ["moonvit_rope"]
    assert (model.model_dump_json(), model.model_fields_set) == before
    model.kernels = KernelConfig()
    assert "kernels" not in model.model_dump() and model == _recipe(KernelConfig())["model"]


@pytest.mark.parametrize("other", [MoonViTSDPA(), FusedSwiGLU()])
def test_multiple_owners_rejected(other):
    with pytest.raises(ValidationError, match="overrides"):
        KernelConfig(overrides=(MoonViTSDPA(), other))


@pytest.mark.parametrize(
    "edit",
    [{"name": "qwen3/8B"}, {"name": "kimi_k2_7/debugmodel"}, {"tp": 2}, {"cp": 2}, {"pp": 2}, {"cpu_offload": True}],
)
def test_unsupported_spec(edit):
    with pytest.raises(ValidationError):
        _recipe()["model"].model_copy(update=edit)


def test_ordinary_sft_only_and_freeze_ownership():
    from titaninfra.engine import pretrain

    recipe = _recipe()
    model, train = recipe["model"], recipe["train"]
    for types in (["text"], ["text", "messages"]):
        with pytest.raises(ValueError, match="MoonViTSDPA requires ordinary SFT"):
            pretrain._launch(model, train, [NS(data_type=t) for t in types], _binding=(None, None))
    with pytest.raises(ValueError, match="ordinary SFT"):
        validate_kernel_selection(model, NS(receives_rollouts=True))
    with pytest.raises(ValueError, match="freeze_params"):
        validate_kernel_selection(model, train.model_copy(update={"freeze_params": None}))
    train.torchtitan_overrides.append("vendor.some_factory")
    with pytest.raises(ValueError, match="torchtitan_overrides"):
        validate_kernel_selection(model, train)
    train.torchtitan_overrides.clear()
    train.optimizer.layer_lr_overrides = {r"^layers\.": 0.5}
    validate_kernel_selection(model, train)
    for pattern in ("vision_encoder", r"pos_embed$", r"\.26\.attn\.wk\.bias$", r"projector\.linear_2", r".*"):
        train.optimizer.layer_lr_overrides = {pattern: 0.5}
        with pytest.raises(ValueError, match="overlaps frozen"):
            validate_kernel_selection(model, train)


def test_selection_preserves_grain_dist_muon():
    from tests.test_dist_muon_vlm_admission import _grain

    model, train = _grain()
    before = train.model_dump_json()
    model.kernels = _SDPA
    validate_kernel_selection(model, train)
    assert train.model_dump_json() == before and train.optimizer.name == "DistMuon"


def test_plan_and_cache_need_no_worker_imports():
    script = """
import json
import sys
from titaninfra.compile_cache.profile import recipe_profile
from tests.test_attention_override_binding import _recipe, _CLUSTER, preflight, KernelConfig, _IMPL, _PATHS
base, selected = _recipe(KernelConfig()), _recipe()
control, plan = (preflight(**cfg, cluster=_CLUSTER) for cfg in (base, selected))
control.require_valid()
plan.require_valid()
assert plan.recipe_sha256 != control.recipe_sha256
(item,) = plan.explain(**selected).compilation.kernel_overrides
assert item.status == "pending" and item.observed is None and item.vision_freeze is None
before, after = (recipe_profile(**cfg, world_size=2, role="trainer") for cfg in (base, selected))
assert before.keys() == after.keys()
assert {key for key in before if before[key] != after[key]} == {"operators"}
assert "kernel_overrides" not in json.loads(before["operators"])
assert json.loads(after["operators"])["kernel_overrides"] == [
    {"role": "trainer", "implementation": _IMPL, "paths": list(_PATHS)}
]
workers = {"torch", "torchtitan", "titaninfra.models.kimi_k2_7", "titaninfra.models.kimi_vl.moonvit_override"}
assert not workers & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def _receipt(freeze):
    return dict(
        role="trainer",
        rank=1,
        vision_freeze=freeze,
        observed=[dict(path=p, implementation=_IMPL, device="cuda:1") for p in _PATHS],
    )


@pytest.mark.parametrize("freeze", ["zero_lr", "requires_grad_false"])
def test_binding_requires_exact_vision_ownership_and_freeze(freeze):
    recipe = _recipe()
    plan = preflight(**recipe, cluster=_CLUSTER)
    plan.require_valid()

    def resolve(raw):
        receipt = RuntimeReceipt(rank=1, world_size=2, recipe_sha256=plan.recipe_sha256, kernel_overrides=raw)
        return plan.explain(**recipe, observed=receipt).compilation.kernel_overrides[0]

    item = resolve(_receipt(freeze))
    assert (item.status, item.requested, item.resolved, item.vision_freeze) == (
        "verified",
        "moonvit_sdpa",
        _IMPL,
        freeze,
    )
    assert item.paths == tuple(row.path for row in item.observed) == _PATHS
    for edit in (
        dict(implementation="flex"),
        dict(path="layers.0.attention.inner_attention"),
        dict(path=_PATHS[-1]),
        dict(device="cpu"),
    ):
        raw = _receipt(freeze)
        raw["observed"][0].update(edit)
        with pytest.raises(ValueError, match="kernel_overrides"):
            resolve(raw)
    with pytest.raises(ValueError, match="missing bindings"):
        resolve({**raw, "observed": []})
    with pytest.raises(ValueError, match="vision_freeze"):
        resolve(_receipt("trainable"))


def test_restore_rechecks_freeze_and_physical_binding(monkeypatch):
    from titaninfra.engine import pretrain
    from titaninfra.engine.kernel_binding import observe_kernel_overrides

    class Base:
        def load_checkpoint(self):
            self.freeze = "requires_grad_false"
            return True

    monkeypatch.setitem(sys.modules, "torchtitan.trainer", NS(Trainer=object))
    monkeypatch.setitem(
        sys.modules, "torchtitan.training_engine", NS(TrainingEngine=Base, ForwardBackwardResult=object)
    )
    monkeypatch.setitem(
        sys.modules,
        "titaninfra.models.kimi_vl.moonvit_override",
        NS(observe_moonvit_sdpa=lambda engine, rank: _receipt(engine.freeze)),
    )
    spec = importlib.util.spec_from_file_location("_vision_restore", Path(pretrain.__file__).with_name("train_step.py"))
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    torch = NS(distributed=NS(get_rank=lambda: 1), version=NS(hip=None), cuda=NS(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", torch)
    spec.loader.exec_module(module)
    engine = module.TrainingEngine()
    engine.model_config = NS(vision_encoder=object())
    engine.device = NS(type="cuda")
    engine.freeze = "zero_lr"
    engine.kernel_override_receipt = observe_kernel_overrides(engine, rank=1)
    with pytest.raises(ValueError, match="binding changed after checkpoint restore"):
        engine.load_checkpoint()


def test_pinned_ordinary_build_scopes_replacement_to_vision():
    pytest.importorskip("torch")
    pytest.importorskip("torchtitan")
    pytest.importorskip("triton")
    from torchtitan.models.common.attention import DeterministicVarlenInnerAttention, MLAAttention

    from titaninfra.engine.pretrain import build_model_spec
    from titaninfra.models.kimi_k2_7 import KimiK25Model, KimiK25VisionEncoder
    from titaninfra.models.kimi_k2_7.qk_clip import QKClipFlexInnerAttention
    from titaninfra.models.kimi_vl.moonvit_override import MoonViTInnerSDPA, MoonViTSDPAEncoder

    control = _recipe(KernelConfig())
    default = build_model_spec(control["model"], control["train"])
    assert type(default.vision_encoder) is KimiK25VisionEncoder.Config
    assert type(default.vision_encoder.block.attn.inner_attention) is DeterministicVarlenInnerAttention.Config
    recipe = _recipe()
    spec = build_model_spec(recipe["model"], recipe["train"])
    assert type(default) is type(spec) is KimiK25Model.Config
    assert type(spec.vision_encoder) is MoonViTSDPAEncoder.Config
    assert [path for path, *_ in spec.traverse(MoonViTInnerSDPA.Config)] == [
        "vision_encoder.block.attn.inner_attention"
    ]
    for model in (default, spec):
        assert len(model.layers) == 27
        for block in model.layers:
            assert type(block.attention.inner_attention) is MLAAttention.Config
            assert type(block.attention.inner_attention.inner_attention) is QKClipFlexInnerAttention.Config
