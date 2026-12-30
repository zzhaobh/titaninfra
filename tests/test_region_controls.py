"""Recipe, model-boundary and installed TorchTitan region-policy checks."""

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import ModelConfig
from titaninfra.config._regions import apply_model_regions, validate_activation_offload_device, validate_region_training

_ATTN = "attention.inner_attention"
_UP = "feed_forward.w13.linear"
_PROJ = "attention.wo.linear"
_QKV = "attention.qkv_linear.wqkv.linear"
_DOWN = "feed_forward.w2.linear"
_QWEN3_DEFAULTS = [
    "loss", "fused_binary_activation", "rope", "fp32_to_bf16_split", "score_scale", "residual_sum_and_norm",
]


def _model(**kwargs):
    return make_test_model_config(**{"name": "qwen3/debugmodel", "ac_mode": "selective", **kwargs})


def _spec(model):
    from titaninfra.engine.pretrain import build_model_spec

    return build_model_spec(model, make_test_train_config(seq_len=64))


@pytest.mark.parametrize("mode", ["none", "selective", "full"])
def test_omitting_regions_preserves_legacy_policies(mode):
    from torchtitan.distributed.activation_remat import DefaultActivationRematConfig, FullActivationRematConfig

    model = _model(ac_mode=mode)
    assert not any(key.endswith("_regions") for key in model.model_dump())
    expected = {"none": None, "selective": DefaultActivationRematConfig(), "full": FullActivationRematConfig()}
    assert model.to_torchtitan_activation_checkpoint_config() == expected[mode]
    # An omitted request preserves the factory list even with compile=False.
    assert _spec(model).local_compile.regions == _QWEN3_DEFAULTS


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"ac_save_regions": []}, "ac_save_regions"),
        ({"ac_recompute_regions": [_ATTN, _ATTN]}, "ac_recompute_regions"),
        ({"ac_offload_regions": ["attention.*"]}, "ac_offload_regions"),
        ({"ac_save_regions": ["ffn_residual"]}, "ac_save_regions"),
        ({"ac_mode": "full", "ac_recompute_regions": [_ATTN]}, "ac_recompute_regions.*ac_mode"),
        ({"ac_save_regions": [_UP], "ac_recompute_regions": [_ATTN]}, "ac_save_regions.*ac_recompute_regions"),
        ({"ac_save_regions": [_UP], "ac_offload_regions": [_ATTN]}, "ac_offload_regions.*saved"),
        ({"ac_recompute_regions": [_UP], "ac_offload_regions": [_UP]}, "ac_offload_regions.*saved"),
        ({"name": "qwen3/30B-A3B", "ac_save_regions": [_ATTN]}, "model.name"),
        ({"name": "inkling2_loop/Mini", "ac_save_regions": [_UP]}, "ac_save_regions"),
        ({"name": "inkling2_loop/Mini", "ac_save_regions": [_ATTN], "attn_backend": "varlen"}, "flex"),
        ({"name": "inkling2_loop/Mini", "ac_offload_regions": [_ATTN]}, "ac_offload_regions"),
        ({"local_compile_regions": ["rope"]}, "local_compile_regions.*compile=True"),
        ({"compile": True, "local_compile_regions": []}, "local_compile_regions"),
        ({"compile": True, "local_compile_regions": ["loss"]}, "local_compile_regions"),
        ({"compile": True, "local_compile_regions": ["score_scale"]}, "local_compile_regions"),
        ({"compile": True, "local_compile_regions": ["residual_sum_and_norm"]}, "local_compile_regions"),
        ({"compile": True, "local_compile_regions": ["inkling2_block_mix"]}, "local_compile_regions"),
    ],
)
def test_reject_unsupported_regions_during_recipe_validation(options, reason):
    with pytest.raises(ValidationError, match=reason):
        _model(**options)


def test_reload_copy_and_assignment_revalidate_combinations():
    original = _model(ac_save_regions=[_ATTN, _UP], ac_offload_regions=[_ATTN])
    model = ModelConfig.model_validate_json(original.model_dump_json())
    assert model.ac_save_regions == (_ATTN, _UP)
    with pytest.raises(ValidationError, match="ac_offload_regions"):
        model.ac_save_regions = (_UP,)
    with pytest.raises(ValidationError, match="ac_mode"):
        model.model_copy(update={"ac_mode": "none"})
    assert model.model_dump_json() == original.model_dump_json()


@pytest.mark.parametrize("family", ["qwen3", "qwen2_5", "llama3"])
@pytest.mark.parametrize("backend", ["flex", "varlen"])
def test_dense_regions_reach_the_real_block_policy(family, backend):
    import torch

    from titaninfra.engine.pretrain import build_model_spec

    model = _model(
        name=f"{family}/debugmodel",
        attn_backend=backend,
        attn_mask_type="block_causal",
        compile=True,
        local_compile_regions=["rope"],
        ac_save_regions=[_ATTN, _QKV, _UP, _DOWN],
    )
    train = make_test_train_config(seq_len=64)
    assert train.uses_grain
    validate_region_training(model, train)
    spec = build_model_spec(model, train)
    assert spec.local_compile.regions == ["rope"]
    spec.layers = spec.layers[:1]
    with torch.device("meta"):
        decoder = spec.build()
    model.to_torchtitan_activation_checkpoint_config().apply(decoder)
    block = decoder.layers["0"]
    assert not block.attention.remat_should_recompute("inner_attention")
    assert not block.attention.qkv_linear.wqkv.remat_should_recompute("linear")
    assert not block.feed_forward.w13.remat_should_recompute("linear")
    assert not block.feed_forward.w2.remat_should_recompute("linear")
    assert block.attention.wo.remat_should_recompute("linear")


@pytest.mark.parametrize("enabled", [False, True])
def test_compile_uses_the_family_default_unless_regions_are_explicit(enabled):
    dense = _spec(_model(compile=enabled))
    mini = _spec(_model(name="inkling2_loop/Mini", compile=enabled))
    assert dense.local_compile.regions == _QWEN3_DEFAULTS
    assert mini.local_compile.regions == (["loss", "fused_binary_activation", "inkling2_block_mix"] if enabled else [])


def test_mini_keeps_default_expert_recomputation_and_binds_block_mix():
    model = _model(
        name="inkling2_loop/Mini",
        compile=True,
        local_compile_regions=["inkling2_block_mix"],
        ac_recompute_regions=[_PROJ],
    )
    assert _spec(model).local_compile.regions == ["inkling2_block_mix"]
    policy = model.to_torchtitan_activation_checkpoint_config()
    assert policy.save_regions == ["*"]
    assert policy.recompute_regions == ["*routed_experts.w13.*", _PROJ]
    with pytest.raises(ValueError, match="Mini Grain requires"):
        validate_region_training(model, make_test_train_config(data_loading="streaming"))


def test_mini_block_mix_requires_the_implementing_block_on_every_layer():
    from torchtitan.models.common.decoder import TransformerBlock

    spec = _spec(_model(name="inkling2_loop/Mini", compile=True))
    model = _model(name="inkling2_loop/Mini", compile=True, local_compile_regions=["inkling2_block_mix"])
    names = list(spec.local_compile.regions)
    last = spec.layers[-1]
    # Keep the registered callback and both child modules, but remove the forward that mixes blocks.
    spec.layers[-1] = TransformerBlock.Config(
        attention=last.attention,
        feed_forward=last.feed_forward,
        attention_norm=last.attention_norm,
        ffn_norm=last.ffn_norm,
    )
    with pytest.raises(ValueError, match=rf"inkling2_block_mix.*layers\.{len(spec.layers) - 1}"):
        apply_model_regions(model, spec)
    assert spec.local_compile.regions == names


@pytest.mark.parametrize("backend", ["flex", "varlen"])
def test_renamed_dense_region_adapter_rechecks_transformed_mask(monkeypatch, backend):
    from torchtitan.models.common.attention import SlidingWindowFlexInnerAttention

    from titaninfra.config import _decoder

    model = _model(compile=True, attn_backend=backend, local_compile_regions=["rope"], ac_save_regions=[_ATTN])
    spec = _spec(_model(compile=True, attn_backend=backend))
    monkeypatch.setattr(_decoder, "region_layout", lambda _: "dense")
    alias = model.model_copy(update={"name": "fixture/renamed"})
    train = make_test_train_config(data_loading="streaming")
    with pytest.raises(ValueError, match="No Grain region adapter"):
        validate_region_training(alias, train)
    monkeypatch.setattr(_decoder, "grain_dense_regions", lambda _: True)
    validate_region_training(alias.model_copy(update={"ac_offload_regions": [_ATTN]}), train)
    inner = spec.layers[-1].attention.inner_attention
    spec.layers[-1].attention.inner_attention = SlidingWindowFlexInnerAttention.Config(sliding_window_size=8)
    original = spec.local_compile
    with pytest.raises(ValueError, match=rf"full {backend} attention at layers\.7"):
        apply_model_regions(alias, spec)
    assert spec.local_compile is original
    spec.layers[-1].attention.inner_attention = inner
    apply_model_regions(alias, spec)
    assert spec.local_compile.regions == ["rope"]


@pytest.mark.parametrize(
    "damage, reason",
    [("window", "sliding masks"), ("sink", "sink projections"), ("bias", "relative bias"), ("gate", "visits")],
)
def test_loop_region_binding_rejects_damaged_recurrent_attention_before_compiling(damage, reason):
    model = _model(name="inkling2_loop/Mini", compile=True, local_compile_regions=["inkling2_block_mix"])
    spec = _spec(_model(name=model.name, compile=True))
    layer = spec.layers[spec.loop.start]
    if damage == "window":
        layer.attention.inner_attention.sliding_window_size //= 2
    elif damage == "sink":
        layer.attention.wsink = None
    elif damage == "bias":
        layer.attention.wr.out_features //= 2
    else:
        layer.message_gate = None
    original = spec.local_compile
    with pytest.raises(ValueError, match=rf"{reason} at layers\.{spec.loop.start}"):
        apply_model_regions(model, spec)
    assert spec.local_compile is original


def test_reject_unreachable_region_before_mutating_compiler():
    spec = _spec(_model(compile=True))
    names = list(spec.local_compile.regions)
    model = _model(compile=True, ac_save_regions=[_UP], local_compile_regions=["rope"])
    spec.layers[-1].feed_forward.w13 = None
    with pytest.raises(ValueError, match="ac_save_regions.*layers"):
        apply_model_regions(model, spec)
    assert spec.local_compile.regions == names


@pytest.mark.parametrize("requested", [None, ["rope"]])
def test_only_requested_named_boundaries_reach_the_compiler(monkeypatch, requested):
    from torchtitan.components.loss import cross_entropy_loss
    from torchtitan.distributed import local_compile
    from torchtitan.models.common.activation import BinaryActivationFn
    from torchtitan.models.common.linear.hi_mid_lo_linear import _split_into_bf16_pieces
    from torchtitan.models.common.linear.linear import scale_rows_by_scores
    from torchtitan.models.common.norm import residual_sum_and_norm
    from torchtitan.models.common.rope import CosSinRoPE

    spec = _spec(_model(compile=True, local_compile_regions=requested))
    seen = []

    def record(reference, **kwargs):
        assert kwargs["fullgraph"] is True
        seen.append(reference)
        return reference

    # Exercise the wheel's actual bindings without invoking Inductor or
    # rebinding helpers that are compiled independently of named regions.
    monkeypatch.setattr(local_compile, "_ALWAYS_COMPILE_CALLBACKS", [])
    monkeypatch.setattr(local_compile.LocalCompileConfig, "_compile", staticmethod(record))
    try:
        spec.local_compile.apply()
        assert CosSinRoPE.forward.__wrapped__ in seen
        for fn in (
            cross_entropy_loss,
            BinaryActivationFn.__call__,
            _split_into_bf16_pieces,
            scale_rows_by_scores,
            residual_sum_and_norm,
        ):
            assert (fn.__wrapped__ in seen) is (requested is None)
    finally:
        local_compile.LocalCompileConfig().apply()


def test_ignore_unrelated_globally_registered_callbacks():
    from torchtitan.distributed.local_compile import LocalCompileConfig

    spec = _spec(_model(compile=True))
    spec.local_compile = LocalCompileConfig(regions=["loss"])
    with pytest.raises(ValueError, match="local_compile_regions.*rope"):
        apply_model_regions(_model(compile=True, local_compile_regions=["rope"]), spec)


def test_offload_only_targets_saved_regions_and_requires_cuda(monkeypatch):
    import torch

    model = _model(ac_recompute_regions=[_UP], ac_offload_regions=[_ATTN])
    validate_region_training(model, make_test_train_config(data_loading="streaming"))
    with pytest.raises(ValueError, match="ac_offload_regions"):
        model.to_torchtitan_activation_checkpoint_config()
    policy = model.to_torchtitan_activation_checkpoint_config(allow_block_input_offload=True)
    assert policy.offloads_activations and not policy.offload_block_input
    assert policy.block_policy("layers.0").offload_regions == [_ATTN]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="ac_offload_regions.*CUDA"):
        apply_model_regions(model, _spec(_model()))


def test_offload_rejected_before_ordinary_or_rl_workers_start(monkeypatch):
    from tests.rl.test_trainer_service import _config
    from titaninfra.engine import pretrain

    model = _model(ac_offload_regions=[_ATTN])
    monkeypatch.setattr(pretrain, "_run_train", lambda *a, **kw: pytest.fail("worker started"))
    with pytest.raises(ValueError, match="ac_offload_regions.*streaming"):
        pretrain.run_train(model, make_test_train_config(data_loading="full_preload"), [])
    with pytest.raises(ValidationError, match="ac_offload_regions.*streaming"):
        _config(model=model)


@pytest.fixture(params=["ac_offload_regions", "ac_offload_block_input"])
def offload_recipe(request):
    if request.param == "ac_offload_block_input":
        model = _model(
            name="inkling2_loop/Mini", ac_mode="full", attn_mask_type="block_causal", ac_offload_block_input=True
        )
    else:
        model = _model(ac_offload_regions=[_ATTN])
    return request.param, ModelConfig.model_validate_json(model.model_dump_json())


@pytest.mark.parametrize("loading,npu", [("full_preload", False), ("streaming", True)])
def test_offload_rejects_other_backends_without_probing_cuda(monkeypatch, offload_recipe, loading, npu):
    import torch

    from titaninfra.engine import pretrain

    field, model = offload_recipe
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: pytest.fail("device probed"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("CUDA probed"))
    train = make_test_train_config(data_loading=loading, use_torchtitan_npu=npu)
    disabled = model.model_copy(update={field: False if field == "ac_offload_block_input" else None})
    validate_region_training(disabled, train)
    validate_activation_offload_device(disabled)
    with pytest.raises(ValueError, match=rf"model\.{field}.*train\.data_loading='streaming'.*train\.use_torchtitan_npu"):
        pretrain.run_train(model, train, [])


@pytest.mark.parametrize(
    "accelerator,available,hip",
    [(None, False, None), ("cuda", False, None), ("cuda", True, "simulated"), ("xpu", True, None)],
)
def test_offload_preflight_precedes_output_and_workers(monkeypatch, offload_recipe, accelerator, available, hip):
    import torch

    from titaninfra.engine import pretrain
    from titaninfra.monitoring import ordinary

    field, model = offload_recipe
    train = make_test_train_config(data_loading="streaming")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(
        torch.accelerator, "current_accelerator", lambda: torch.device(accelerator) if accelerator else None
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(ordinary, "OrdinaryRunOutput", lambda *a, **kw: pytest.fail("run output opened"))
    monkeypatch.setattr(pretrain, "_run_train", lambda *a, **kw: pytest.fail("worker started"))
    validate_region_training(model, train)
    with pytest.raises(ValueError, match=rf"model\.{field}.*CUDA"):
        pretrain.run_train(model, train, [])


def test_offload_respects_masked_worker_devices(monkeypatch, offload_recipe):
    import torch
    from torchtitan.tools import utils

    field, model = offload_recipe
    monkeypatch.setenv("LOCAL_RANK", "7")
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(utils, "device_module", torch.cuda)
    monkeypatch.setattr(utils, "device_type", "cuda")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    validate_activation_offload_device(model)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(ValueError, match="LOCAL_RANK=7"):
        validate_activation_offload_device(model)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(utils, "device_type", "xpu")
    with pytest.raises(ValueError, match=rf"model\.{field}.*CUDA worker"):
        validate_activation_offload_device(model)


def test_rl_engine_receives_model_compiler_and_custom_remat(tmp_path, monkeypatch):
    from tests.rl.test_trainer_service import _config, _train
    from titaninfra.engine.train_step import TrainingEngine
    from titaninfra.rl.services.trainer import _default_engine_factory

    monkeypatch.setattr(TrainingEngine, "_initialize_distributed_runtime", lambda self: None)
    recipe = _config(
        model=_model(compile=True, local_compile_regions=["fused_binary_activation"], ac_save_regions=[_ATTN]),
        train=_train(
            dump_folder=str(tmp_path), ckpt_subdir=str(tmp_path / "ckpt"), freeze_params=None,
            global_batch_size=-1, local_batch_size=3,
        ),
    )
    engine = _default_engine_factory(recipe, "")
    assert recipe.train.global_batch_size == 4
    assert engine.config.training.num_tokens_per_train_step == -1
    assert engine.config.training.num_tokens_per_microbatch_per_dp_rank == 3 * recipe.train.seq_len
    assert engine.config.training.steps == recipe.train.steps
    assert engine.model_config.local_compile.regions == ["fused_binary_activation"]
    assert engine.config.activation_remat.save_regions == [_ATTN]
    assert engine.config.activation_remat.recompute_regions == []
