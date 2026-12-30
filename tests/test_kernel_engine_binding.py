"""Worker binding tests without a driver-side Torch dependency."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.engine import pretrain
from titaninfra.engine.kernel_binding import observe_kernel_overrides


@pytest.mark.parametrize("loading", ["streaming", "full_preload"])
def test_build_applies_override_once_after_transforms_and_regions(monkeypatch, loading):
    from titaninfra.config import FusedSwiGLU, KernelConfig, _regions

    train = make_test_train_config(data_loading=loading)
    model = make_test_model_config(name="qwen3/8B")
    monkeypatch.setattr(type(model), "to_torchtitan_parallelism_config", lambda self: None)
    spec = NS()
    transformed = NS()
    bound = NS()
    calls = []
    monkeypatch.setitem(
        sys.modules, "titaninfra.models.moe_balance", NS(resolve_balance=lambda *args: NS(bias_gamma=None))
    )
    monkeypatch.setattr(pretrain, "_load_model_spec", lambda *args, **kwargs: spec)
    monkeypatch.setattr(pretrain, "_build_quantization_config", lambda model: [])
    monkeypatch.setattr(pretrain, "_apply_attn_backend", lambda spec, backend: transformed)
    monkeypatch.setattr(_regions, "apply_model_regions", lambda model, tree: calls.append(("regions", tree)))

    def apply(model, tree):
        calls.append(("override", tree))
        return bound

    monkeypatch.setitem(sys.modules, "titaninfra.kernels.overrides", None)
    assert pretrain.build_model_spec(model, train) is transformed
    pretrain._verify_kernel_overrides(None, model, None)
    model.kernels = KernelConfig()
    assert pretrain.build_model_spec(model, train) is transformed
    assert calls == [("regions", transformed)] * 2
    calls.clear()
    model.kernels = KernelConfig(overrides=(FusedSwiGLU(),))
    monkeypatch.setitem(sys.modules, "titaninfra.kernels.overrides", NS(apply_kernel_overrides=apply))
    assert pretrain.build_model_spec(model, train) is bound
    assert calls == [("regions", transformed), ("override", transformed)]
    with pytest.raises(ValueError, match="Grain FusedSwiGLU"):
        pretrain.build_model_spec(model.model_copy(update={"tp": 2}), make_test_train_config(data_loading="streaming"))
    assert calls[-1] == ("regions", transformed)


class _Device:
    type = "cuda"

    def __str__(self):
        return "cuda:1"


@pytest.fixture
def engine(monkeypatch):
    backend = "torchtitan_recipes.overrides.fused_swiglu"
    activation = type("FusedSwiGLU", (), {"__module__": backend})
    monkeypatch.setitem(sys.modules, backend, NS(FusedSwiGLU=activation))
    monkeypatch.setitem(
        sys.modules,
        "torch",
        NS(version=NS(hip=None), cuda=NS(is_available=lambda: True), distributed=NS(get_rank=lambda: 3)),
    )
    device = _Device()

    def layer():
        return NS(feed_forward=NS(activation_fn=activation(), w13=NS(weight=NS(device=device))))

    return NS(
        model_config=NS(layers=[None, None]),
        model_parts=[NS(layers={"0": layer(), "1": layer()})],
        parallelism_context=NS(pp_enabled=False),
        device=device,
    )


def test_owned_activation_receipt_is_persisted(engine):
    saved = []
    output = NS(rank=3, state={}, persist=lambda: saved.append(json.dumps(output.state)))
    pretrain._verify_kernel_overrides(NS(engine=engine), NS(kernels=NS(overrides=(object(),))), output)
    assert (
        json.loads(saved[0])["kernel_overrides"]
        == engine.kernel_override_receipt
        == {
            "rank": 3,
            "role": "trainer",
            "observed": [
                {
                    "path": f"layers.{i}.feed_forward.activation_fn",
                    "implementation": "torchtitan_recipes.overrides.fused_swiglu.FusedSwiGLU",
                    "device": "cuda:1",
                }
                for i in range(2)
            ],
        }
    )


def test_incomplete_or_incorrect_local_binding_fails(engine):
    layers = engine.model_parts[0].layers
    target = layers["1"].feed_forward
    target.w13.weight.device = "cuda:0"
    with pytest.raises(ValueError, match="w13 on cuda:1"):
        observe_kernel_overrides(engine, rank=3)
    target.w13.weight.device = engine.device
    target.activation_fn = type("Derived", (type(target.activation_fn),), {})()
    with pytest.raises(ValueError, match="layers.1.feed_forward.activation_fn"):
        observe_kernel_overrides(engine, rank=3)
    del layers["1"]
    with pytest.raises(ValueError, match="expected layers"):
        observe_kernel_overrides(engine, rank=3)


def test_cpu_or_rocm_fails_on_owner(engine):
    sys.modules["torch"].version.hip = "6"
    with pytest.raises(ValueError, match="requires CUDA"):
        observe_kernel_overrides(engine, rank=3)
    sys.modules["torch"].version.hip = None
    engine.device = NS(type="cpu")
    with pytest.raises(ValueError, match="requires CUDA"):
        observe_kernel_overrides(engine, rank=3)


def test_pipeline_checks_expected_layers_on_each_local_stage(engine, monkeypatch):
    mesh = NS(get_local_rank=lambda: 1, size=lambda: 2)
    engine.parallelism_context = NS(pp_enabled=True, get_mesh=lambda name: mesh)
    engine.config = NS(
        parallelism=NS(
            pipeline_parallel_schedule="Interleaved1F1B",
            pipeline_parallel_module_fqns_per_model_part=None,
        )
    )

    def indices(rank, degree, schedule, stages):
        assert (rank, degree, schedule, stages) == (1, 2, "Interleaved1F1B", 4)
        return (1, 3)

    stages = [["tok_embeddings"], ["layers.0"], ["layers.1"], ["lm_head"]]
    monkeypatch.setitem(
        sys.modules,
        "torchtitan.distributed.pipeline_parallel",
        NS(
            _get_pp_rank_to_stage_indices_mapping=indices,
            get_module_fqns_per_model_part=lambda *args, **kwargs: stages,
        ),
    )
    engine.model_parts.append(NS(layers={}))
    with pytest.raises(ValueError, match="expected layers"):
        observe_kernel_overrides(engine, rank=3)
    del engine.model_parts[0].layers["1"]
    assert len(observe_kernel_overrides(engine, rank=3)["observed"]) == 1
    stages[0], stages[1] = stages[1], stages[0]
    engine.model_parts[0].layers.clear()
    del engine.device
    monkeypatch.setitem(sys.modules, "torch", None)
    assert observe_kernel_overrides(engine, rank=3)["observed"] == []


def test_checkpoint_restore_rechecks_actual_callable(engine, monkeypatch):
    class Base:
        def load_checkpoint(self):
            self.model_parts[0].layers["0"].feed_forward.activation_fn = object()
            return True

    monkeypatch.setitem(sys.modules, "torchtitan.trainer", NS(Trainer=object))
    monkeypatch.setitem(
        sys.modules, "torchtitan.training_engine", NS(TrainingEngine=Base, ForwardBackwardResult=object)
    )
    path = Path(pretrain.__file__).with_name("train_step.py")
    spec = importlib.util.spec_from_file_location("_test_restore_engine", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    assert module.TorchTitanTrainingEngine is Base
    assert issubclass(module.TrainingEngine, Base)
    assert module.OfflineTrainer.engine_cls is module.TrainingEngine
    worker = module.TrainingEngine()
    vars(worker).update(vars(engine))
    worker.kernel_override_receipt = observe_kernel_overrides(worker, rank=3)
    with pytest.raises(ValueError, match="layers.0.feed_forward.activation_fn"):
        worker.load_checkpoint()


def test_pinned_qwen3_build_precedes_real_pipeline_split():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchtitan")
    pytest.importorskip("triton")
    from torchtitan.distributed.pipeline_parallel import split_module
    from torchtitan_recipes.overrides.fused_swiglu import FusedSwiGLU as Activation

    from titaninfra.config import FusedSwiGLU, KernelConfig
    from titaninfra.config._pipeline import validate_pipeline_stages
    from titaninfra.engine.kernel_binding import _owned_layers

    model = make_test_model_config(
        name="qwen3/8B", pp=2, num_pp_microbatches=2, kernels=KernelConfig(overrides=(FusedSwiGLU(),))
    )
    # Keep the reference split until Grain qualifies this in-place
    # activation under PP. The native Grain path must still reject it.
    with pytest.raises(ValueError, match="Grain FusedSwiGLU"):
        pretrain.build_model_spec(model, make_test_train_config())
    tree = pretrain.build_model_spec(model, make_test_train_config(data_loading="full_preload"))
    validate_pipeline_stages(model, tree)
    with torch.device("meta"):
        whole = tree.build()
        local = split_module(whole, [f"layers.{i}" for i in range(18, 36)] + ["norm", "lm_head"])
    mesh = NS(get_local_rank=lambda: 1, size=lambda: 2)
    worker = NS(
        model_config=tree,
        model_parts=[local],
        device=torch.device("cpu"),
        config=NS(parallelism=model.to_torchtitan_parallelism_config()),
        parallelism_context=NS(pp_enabled=True, pp=2, get_mesh=lambda name: mesh),
    )
    assert len(whole.layers) == 36 and len(local.layers) == 18
    assert _owned_layers(worker) == [list(local.layers.keys())]
    assert all(type(layer.feed_forward.activation_fn) is Activation for layer in whole.layers.values())
    with pytest.raises(ValueError, match="requires CUDA"):
        observe_kernel_overrides(worker, rank=1)
