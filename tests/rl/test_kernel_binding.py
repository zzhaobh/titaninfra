"""Trainer-only binding checks. No serving or public RL admission is implied."""

import asyncio
import sys
from types import SimpleNamespace as NS

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import _make_config
from titaninfra.config import FusedSwiGLU, KernelConfig, LoRAConfig, VisionTrainingConfig
from titaninfra.config._kernels import FUSED_SWIGLU_IMPLEMENTATION
from titaninfra.planning.mesh import Mesh
from titaninfra.planning.verification import GROUP_AXES
from titaninfra.rl.services.kernel_binding import bind_trainer_kernels, verify_trainer_kernels


@pytest.fixture
def config():
    recipe = _make_config(model=make_test_model_config(name="qwen3/debugmodel"))
    # Exercise the private trainer boundary without weakening the public pair gate.
    recipe.model.kernels = KernelConfig(overrides=(FusedSwiGLU(),))
    return recipe


def test_unset_and_empty_leave_default_tree_and_engine_alone(monkeypatch):
    monkeypatch.setitem(sys.modules, "titaninfra.kernels.overrides", None)
    monkeypatch.setitem(sys.modules, "titaninfra.engine.kernel_binding", None)
    for options in ({}, {"kernels": KernelConfig(overrides=())}):
        recipe = _make_config(model=make_test_model_config(name="qwen3/8B", **options))
        tree, engine = object(), NS()
        assert bind_trainer_kernels(recipe, tree) is tree
        assert verify_trainer_kernels(recipe, engine, rank=0) is None
        assert not vars(engine)


def test_binding_uses_only_trainer_world_and_preserves_request(config, monkeypatch):
    calls = []
    tree = object()
    bound = NS(dim=256, layers=[NS(feed_forward=NS(w13=NS(out_features=3072))) for _ in range(8)])

    def apply(model, spec):
        calls.append((model, spec))
        return bound

    monkeypatch.setitem(sys.modules, "titaninfra.kernels.overrides", NS(apply_kernel_overrides=apply))
    original = config.model_dump_json()
    assert bind_trainer_kernels(config, tree) is bound
    ((translated, original_tree),) = calls
    assert translated is not config.model and translated.kernels == config.model.kernels
    assert translated.dp_shard == config.resources.trainer_gpus == 2
    assert config.model.dp_shard == -1 and original_tree is tree
    assert config.model_dump_json() == original
    bound.layers[-1].feed_forward.w13.out_features = 6144
    with pytest.raises(ValueError, match="projection dimensions"):
        bind_trainer_kernels(config, tree)


def test_real_transformed_spec_binds_once_on_meta(config):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchtitan")
    pytest.importorskip("triton")
    from torchtitan.models.common.activation import SwiGLU
    from torchtitan_recipes.overrides.fused_swiglu import FusedSwiGLU as FusedActivation

    from titaninfra.models.qwen3 import model_registry

    spec = model_registry("debugmodel")
    bound = bind_trainer_kernels(config, spec)
    assert all(type(layer.feed_forward.activation_fn) is SwiGLU.Config for layer in spec.layers)
    with torch.device("meta"):
        part = bound.build()
    assert all(type(layer.feed_forward.activation_fn) is FusedActivation for layer in part.layers.values())
    assert part.tok_embeddings.weight is part.lm_head.weight
    with pytest.raises(ValueError, match="FusedSwiGLU"):
        bind_trainer_kernels(config, bound)


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("name", "inkling2_loop/Mini", "SiTUGLU"),
        ("name", "qwen3/debugmodel_moe", "dense"),
        ("dtype", "mxfp8", "BF16"),
        ("lora", LoRAConfig(rank=8), "LoRA"),
        ("cpu_offload", True, "cpu_offload"),
        ("local_compile_regions", ["fused_binary_activation"], "fused_binary_activation"),
        ("kernel_impls", ["hc_pre"], "kernel_impls"),
        ("tp", 2, "TP"),
        ("pp", 2, "PP"),
        ("ep", 2, "EP"),
        ("cp", 2, "CP"),
        ("dp_shard", 4, "trainer_gpus"),
        ("kernels", KernelConfig.model_construct(overrides=(FusedSwiGLU(), FusedSwiGLU())), "one typed"),
    ],
)
def test_unsupported_model_does_not_reach_backend(config, field, value, match):
    object.__setattr__(config.model, field, value)
    with pytest.raises(ValueError, match=match):
        bind_trainer_kernels(config, object())


@pytest.mark.parametrize("problem", ["grain", "legacy", "npu", "vision", "image", "replay", "mtp"])
def test_conflicting_routes_are_closed_even_for_unvalidated_edits(config, problem):
    if problem == "grain":
        object.__setattr__(config, "train", make_test_train_config(steps=2))
    elif problem == "legacy":
        config.train.torchtitan_overrides.append("another.override")
    elif problem == "npu":
        object.__setattr__(config.train, "use_torchtitan_npu", True)
    elif problem == "vision":
        object.__setattr__(config.train, "vision_training", VisionTrainingConfig(connector={"freeze": True}))
    elif problem == "image":
        object.__setattr__(config.generator, "image_inputs", True)
    elif problem == "replay":
        object.__setattr__(config.algorithm.expert_replay, "enabled", True)
    else:
        object.__setattr__(config, "mtp", object())
    with pytest.raises(ValueError):
        bind_trainer_kernels(config, object())


class _Device:
    type = "cuda"

    def __str__(self):
        return "cuda:1"


@pytest.fixture
def engine(monkeypatch):
    # Exercise the ordinary observation and planning validators against simulated
    # rank-local metadata. No process group, CUDA call or backend import is needed.
    from titaninfra.engine import kernel_binding  # noqa: F401

    backend, name = FUSED_SWIGLU_IMPLEMENTATION.rsplit(".", 1)
    activation = type(name, (), {"__module__": backend})
    monkeypatch.setitem(sys.modules, backend, NS(FusedSwiGLU=activation))
    monkeypatch.setitem(sys.modules, "torch", NS(version=NS(hip=None), cuda=NS(is_available=lambda: True)))
    device = _Device()
    layers = {
        str(i): NS(feed_forward=NS(activation_fn=activation(), w13=NS(weight=NS(device=device)))) for i in range(8)
    }
    mesh = Mesh(dp=2, dp_replicate=1, dp_shard=2, cp=1, tp=1, pp=1, ep=1, edp_shard=2)
    views = {}
    for axis in GROUP_AXES:
        members = list(mesh.group(axis, 1))
        views[axis] = NS(
            mesh=NS(tolist=lambda members=members: members), get_coordinate=lambda members=members: [members.index(1)]
        )
    return NS(
        device=device,
        model_config=NS(dim=256, layers=[NS(feed_forward=NS(w13=NS(out_features=3072))) for _ in range(8)]),
        model_parts=[NS(layers=layers)],
        parallelism_context=NS(pp_enabled=False, world_size=2, _single_axis_meshes=views),
    )


def test_recheck_live_bindings_after_restore_and_keep_independent_evidence(config, engine):
    receipt = verify_trainer_kernels(config, engine, rank=1)
    assert receipt == engine.kernel_override_receipt
    assert receipt["role"] == "trainer" and receipt["rank"] == 1
    assert receipt["observed"] == [
        dict(path=f"layers.{i}.feed_forward.activation_fn", implementation=FUSED_SWIGLU_IMPLEMENTATION, device="cuda:1")
        for i in range(8)
    ]
    assert verify_trainer_kernels(config, engine, rank=1, before_restore=receipt) == receipt
    receipt["observed"].clear()
    assert len(engine.kernel_override_receipt["observed"]) == 8
    with pytest.raises(ValueError, match="changed after checkpoint"):
        verify_trainer_kernels(config, engine, rank=1, before_restore=receipt)


@pytest.mark.parametrize(
    "damage", ["activation", "device", "missing", "rank", "mesh", "world", "cleared", "stale", "omitted", "width"]
)
def test_restore_cannot_reuse_stale_metadata(config, engine, damage):
    baseline = verify_trainer_kernels(config, engine, rank=1)
    layers = engine.model_parts[0].layers
    if damage == "activation":
        layers["7"].feed_forward.activation_fn = object()
    elif damage == "device":
        layers["2"].feed_forward.w13.weight.device = "cpu"
    elif damage == "missing":
        del layers["7"]
        engine.model_config.layers.pop()
    elif damage == "width":
        engine.model_config.layers[-1].feed_forward.w13.out_features = 6144
    elif damage == "mesh":
        del engine.parallelism_context._single_axis_meshes["ep"]
    elif damage == "world":
        engine.parallelism_context.world_size = 3
    elif damage == "cleared":
        engine.kernel_override_receipt = None
    elif damage == "stale":
        engine.kernel_override_receipt["observed"][0]["path"] = "layers.99"
    elif damage == "omitted":
        config.model.kernels = KernelConfig()
    with pytest.raises(ValueError):
        verify_trainer_kernels(config, engine, rank=0 if damage == "rank" else 1, before_restore=baseline)


def test_singleton_trainer_still_requires_materialized_mesh_and_own_device(config, engine):
    object.__setattr__(config.resources, "trainer_gpus", 1)
    engine.parallelism_context.world_size = 1
    views = engine.parallelism_context._single_axis_meshes
    for axis in GROUP_AXES:
        views[axis] = NS(mesh=NS(tolist=lambda: [0]), get_coordinate=lambda: [0])
    with pytest.raises(ValueError, match="cuda:0"):
        verify_trainer_kernels(config, engine, rank=0)
    del views["loss"]
    with pytest.raises(ValueError, match="mesh loss"):
        verify_trainer_kernels(config, engine, rank=0)


def test_private_service_checks_the_installed_activation_across_load(config, engine, tmp_path, monkeypatch):
    from titaninfra.rl.services import trainer

    # Localize the component check. Production entry points still refuse the
    # unreleased pairing, as covered by test_kernel_overrides.py.
    monkeypatch.setattr(trainer, "validate_rl_kernel_overrides", lambda *_: None)
    monkeypatch.setattr(trainer, "worker_world_size", lambda: 2)
    monkeypatch.setattr(trainer, "_trainer_rank", lambda: 1)
    engine.initialize = lambda **kwargs: None

    def restore():
        assert len(engine.kernel_override_receipt["observed"]) == 8
        engine.model_parts[0].layers["3"].feed_forward.activation_fn = object()
        return True

    engine.load_checkpoint = restore
    service = trainer.RLTrainerService(
        config, str(tmp_path), engine_factory=lambda *_: engine, generator_configs=(config.generator,)
    )
    with pytest.raises(ValueError, match=r"layers\.3"):
        asyncio.run(service.initialize())
