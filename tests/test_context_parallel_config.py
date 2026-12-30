"""Check CP preflight against the pinned decoder attention transforms."""

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import ModelConfig
from titaninfra.config._pipeline import validate_pipeline_batch


@pytest.mark.parametrize(
    "name",
    [
        "qwen2_5/32B-Instruct_titaninfra",
        "qwen3/8B_titaninfra",
        "llama3/8B",
        "gpt_oss/20b",
        "deepseek_v3/16B",
        "kimi_vl/A3B",
        "kimi_k2_7/Kimi-VL-A3B",
        "kimi_k3/debugmodel",
        "qwen3_6/27B",
        "qwen3_8/debugmodel",
    ],
)
def test_varlen_cannot_enter_the_flex_cp_transform(name):
    model = make_test_model_config(name=name, cp=2, context_parallel_load_balancer=None)
    before = model.model_dump_json()
    with pytest.raises(ValidationError, match="model.cp=2.*model.attn_backend='varlen'.*model.cp=1"):
        model.attn_backend = "varlen"
    with pytest.raises(ValidationError, match="model.attn_backend='flex'"):
        model.model_copy(update={"attn_backend": "varlen"})
    assert model.model_dump_json() == before


@pytest.mark.parametrize(
    "name",
    [
        "qwen3_5/4B",
        "qwen3_5/debugmodel_moe_titaninfra",
        "qwen3_8_flash_next/debugmodel",
        "qwen4/35B-A3B",
        "kimi_k3_1/debugmodel",
    ],
)
@pytest.mark.parametrize("balancer", ["ptrr", "headtail", None])
def test_unmapped_inner_kernels_cannot_be_fixed_by_balancing(name, balancer):
    model = make_test_model_config(name=name, context_parallel_load_balancer=balancer)
    with pytest.raises(ValidationError, match="model.cp=1.*load balancer"):
        model.cp = 2
    assert model.cp == 1


@pytest.mark.parametrize("reduce_dtype", ["fp32", "bf16"])
@pytest.mark.parametrize("balancer", ["ptrr", "headtail", None])
def test_v4_cp_support_depends_on_attention_not_reduction_or_balancing(reduce_dtype, balancer):
    model = make_test_model_config(
        name="deepseek_v4/16B-csa_titaninfra", reduce_dtype=reduce_dtype, context_parallel_load_balancer=balancer
    )
    with pytest.raises(ValidationError, match="model.cp=1.*CSA/HCA"):
        model.cp = 2
    assert model.cp == 1 and model.reduce_dtype == reduce_dtype
    sliding = model.model_copy(update={"name": "deepseek_v4/16B_titaninfra", "cp": 2})
    assert sliding.cp == 2 and sliding.reduce_dtype == reduce_dtype
    with pytest.raises(ValidationError, match="model.cp=1.*CSA/HCA"):
        sliding.model_copy(update={"name": "deepseek_v4/debugmodel-p3"})


@pytest.mark.parametrize("name", ["qwen3_6/debugmodel", "qwen3_8/debugmodel_moe", "kimi_k3/Kimi-K3"])
def test_hybrid_linear_attention_needs_an_explicit_cp_balancer_choice(name):
    model = make_test_model_config(name=name)
    assert model.context_parallel_load_balancer == "ptrr"
    with pytest.raises(ValidationError, match="context_parallel_load_balancer='ptrr'.*headtail.*None"):
        make_test_model_config(name=name, cp=2)
    for balancer in ("headtail", None):
        cp = model.model_copy(update={"cp": 2, "context_parallel_load_balancer": balancer})
        assert ModelConfig.model_validate_json(cp.model_dump_json()) == cp
        assert cp.context_parallel_load_balancer == balancer
        with pytest.raises(ValidationError, match="linear attention"):
            cp.context_parallel_load_balancer = "ptrr"
        assert cp.context_parallel_load_balancer == balancer


@pytest.mark.parametrize("stage", ["pretrain", "rl"])
def test_headtail_pairs_flattened_microbatch_positions(stage):
    train = make_test_train_config(seq_len=18)
    model = make_test_model_config(name="qwen3/8B", cp=2, context_parallel_load_balancer="headtail")
    with pytest.raises(ValueError, match=r"headtail.*18 tokens.*2 \* model.cp \(4\)"):
        validate_pipeline_batch(model, train, stage=stage)
    validate_pipeline_batch(model, train.model_copy(update={"local_batch_size": 2}), stage=stage)
    validate_pipeline_batch(model.model_copy(update={"context_parallel_load_balancer": None}), train, stage=stage)
    validate_pipeline_batch(model.model_copy(update={"cp": 1}), train, stage=stage)


def test_custom_cp_models_keep_their_own_backend_and_balancer_contracts():
    model = make_test_model_config(
        name="custom/decoder", cp=2, attn_backend="varlen", context_parallel_load_balancer="headtail"
    )
    validate_pipeline_batch(model, make_test_train_config(seq_len=18))
    assert model.attn_backend == "varlen"
    assert make_test_model_config(name="qwen3/8B", attn_backend="varlen").cp == 1


@pytest.mark.parametrize(
    ("family", "backend", "reason"),
    [
        ("qwen3", "varlen", "VarlenInnerAttention"),
        ("deepseek_v3", "varlen", "requires a FlexInnerAttention"),
        ("qwen3_5", "flex", "GatedDeltaKernel"),
    ],
)
def test_pinned_decoder_reproduces_the_preflight_blocker(family, backend, reason):
    pytest.importorskip("torchtitan")
    from titaninfra.engine.pretrain import _apply_attn_backend, _apply_context_parallel_transform, _load_model_spec

    spec = _load_model_spec(family, "debugmodel", attn_backend=backend)
    spec = _apply_attn_backend(spec, backend)
    with pytest.raises(ValueError, match=reason):
        _apply_context_parallel_transform(spec)


def test_v4_cp_preflight_matches_every_registered_attention():
    pytest.importorskip("torchtitan")
    from torchtitan.config.validation import validate_context_parallel
    from torchtitan.models.common.attention import SlidingWindowFlexInnerAttention

    from titaninfra.engine.pretrain import _apply_attn_backend, _apply_context_parallel_transform, _load_model_spec
    from titaninfra.models.deepseek_v4.attention import CompressedSparseAttention, HeavilyCompressedAttention
    from titaninfra.models.deepseek_v4.config_registry import deepseek_v4_configs

    parallelism = make_test_model_config(name="deepseek_v4/debugmodel", cp=2).to_torchtitan_parallelism_config()
    for flavor in deepseek_v4_configs:
        names = [f"deepseek_v4/{flavor}{suffix}" for suffix in ("", "_titaninfra")]
        spec = _load_model_spec("deepseek_v4", flavor)
        spec = _apply_attn_backend(spec, "flex")
        kernels = {type(layer.attention.inner_attention) for layer in spec.layers}
        if kernels & {CompressedSparseAttention.Config, HeavilyCompressedAttention.Config}:
            if getattr(spec, "released_layout", False):
                with pytest.raises(NotImplementedError, match="Context parallelism"):
                    _load_model_spec("deepseek_v4", flavor, parallelism=parallelism)
            with pytest.raises(
                ValueError, match="No CP inner attention configured for .*(Compressed|SlidingWindow).*Attention"
            ):
                _apply_context_parallel_transform(spec)
            for name in names:
                assert make_test_model_config(name=name).cp == 1
                with pytest.raises(ValidationError, match="model.cp=1.*CSA/HCA"):
                    make_test_model_config(name=name, cp=2)
        else:
            assert kernels == {SlidingWindowFlexInnerAttention.Config}, flavor
            spec = _load_model_spec("deepseek_v4", flavor, parallelism=parallelism)
            validate_context_parallel(_apply_context_parallel_transform(spec), parallelism)
            for name in names:
                assert make_test_model_config(name=name, cp=2).cp == 2


@pytest.mark.parametrize("family", ["qwen3_6", "qwen3_8", "kimi_k3"])
def test_hybrid_cp_paths_match_torchtitan_validation(family):
    pytest.importorskip("torchtitan")
    from torchtitan.config.validation import validate_context_parallel

    from titaninfra.engine.pretrain import _apply_attn_backend, _apply_context_parallel_transform, _load_model_spec

    model = make_test_model_config(name=f"{family}/debugmodel", cp=2, context_parallel_load_balancer="headtail")
    parallelism = model.to_torchtitan_parallelism_config()
    spec = _load_model_spec(family, "debugmodel", parallelism=parallelism, attn_backend="flex")
    spec = _apply_context_parallel_transform(_apply_attn_backend(spec, "flex"))
    validate_context_parallel(spec, parallelism)
    model.context_parallel_load_balancer = None
    validate_context_parallel(spec, model.to_torchtitan_parallelism_config())
    # Obtain the default PTRR config from a dense model to exercise upstream
    # validation without bypassing the hybrid ModelConfig validator.
    ptrr = make_test_model_config(name="qwen3/8B", cp=2).to_torchtitan_parallelism_config()
    with pytest.raises(ValueError, match="linear attention.*PTRR"):
        validate_context_parallel(spec, ptrr)
