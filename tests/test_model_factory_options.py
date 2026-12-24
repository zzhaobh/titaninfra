"""Check recipe choices against the pinned model factories without allocating weights."""

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config, make_test_train_config


@pytest.mark.parametrize("flavor", ["debugmodel", "7B-Instruct", "32B-Instruct"])
@pytest.mark.parametrize("backend", ["flex", "varlen"])
def test_qwen25_constructs_requested_attention_in_every_block(flavor, backend):
    from torchtitan.models.common.attention import FlexInnerAttention, VarlenInnerAttention

    from titaninfra.engine.pretrain import build_model_spec

    model = make_test_model_config(name=f"qwen2_5/{flavor}", attn_backend=backend)
    spec = build_model_spec(model, make_test_train_config(data_loading="full_preload"))
    expected = FlexInnerAttention.Config if backend == "flex" else VarlenInnerAttention.Config
    assert spec.layers and all(isinstance(layer.attention.inner_attention, expected) for layer in spec.layers)


@pytest.mark.parametrize("family", ["gemma4", "deepseek_v4"])
def test_sliding_window_families_reject_varlen_on_assignment_and_reload(family):
    model = make_test_model_config(name=f"{family}/debugmodel", attn_backend="flex")
    with pytest.raises(ValidationError, match="model.attn_backend='flex'"):
        model.attn_backend = "varlen"
    assert model.attn_backend == "flex"
    with pytest.raises(ValidationError, match="model.attn_backend='flex'"):
        type(model).model_validate({**model.model_dump(), "attn_backend": "varlen"})


@pytest.mark.parametrize("backend", ["deepep", "hybridep"])
def test_gemma_requires_standard_expert_dispatcher(backend):
    with pytest.raises(ValidationError, match="model.ep_backend='standard'"):
        make_test_model_config(name="gemma4/debugmodel", ep=2, ep_backend=backend)


@pytest.mark.parametrize(
    "name", ["gemma4/debugmodel", "qwen3/debugmodel_moe", "qwen3_5/debugmodel_moe", "gpt_oss/debugmodel"]
)
def test_moe_without_bias_rejects_a_freeze_request(name):
    from titaninfra.engine.pretrain import build_model_spec

    model = make_test_model_config(name=name)
    spec = build_model_spec(model, make_test_train_config(data_loading="full_preload", seq_len=128))
    layer = spec.layers[-1]
    moe = layer.moe if model.family == "gemma4" else layer.feed_forward
    assert moe.load_balance_coeff is None
    with pytest.raises(ValidationError, match="model.freeze_expert_bias=False"):
        make_test_model_config(name=name, freeze_expert_bias=True)
    with pytest.raises(ValidationError, match="model.freeze_expert_bias=False"):
        model.freeze_expert_bias = True
    assert not model.freeze_expert_bias


@pytest.mark.parametrize(
    "name,coefficient,frozen",
    [
        ("deepseek_v3/debugmodel", 0.002, False),
        ("deepseek_v4/debugmodel", 0.002, False),
        ("inkling2_loop/debugmodel", 0.002, False),
        ("deepseek_v3/debugmodel", None, True),
        ("deepseek_v4/debugmodel", None, True),
        ("inkling2_loop/debugmodel", None, True),
        ("kimi_vl/A3B", None, True),
    ],
)
def test_expert_bias_survives_moe_construction(name, coefficient, frozen):
    import torch
    from torchtitan.models.common.moe import MoE

    from titaninfra.engine.pretrain import build_model_spec

    model = make_test_model_config(
        name=name,
        moe_load_balance_coeff=coefficient,
        moe_aux_loss_coeff=0.0 if name.startswith("deepseek_") else None,
        freeze_expert_bias=frozen,
    )
    spec = build_model_spec(model, make_test_train_config(data_loading="full_preload", seq_len=128))
    # Use the last routed layer to skip dense prefixes and DeepSeek V4's hash router.
    with torch.device("meta"):
        moe = spec.layers[-1].feed_forward.build()
    assert isinstance(moe, MoE)
    assert moe.load_balance_coeff == (1e-3 if coefficient is None else coefficient)
    assert moe.freeze_expert_bias is frozen
    assert moe.expert_bias_E.is_meta and moe.expert_bias_E.shape == (moe.num_experts,)
    assert "expert_bias_E" in moe.state_dict()


@pytest.mark.parametrize(("flavor", "default"), [("debugmodel", 4), ("26B-A4B_titaninfra", 8)])
def test_gemma_top_k_updates_the_routed_branch_only(flavor, default):
    from titaninfra.engine.pretrain import _apply_moe_config, build_model_spec

    model = make_test_model_config(name=f"gemma4/{flavor}")
    train = make_test_train_config(data_loading="full_preload")
    original = build_model_spec(model, train)
    requested = build_model_spec(model.model_copy(update={"moe_top_k": 2}), train)
    assert len(requested.layers) == len(original.layers) > 0
    for layer in requested.layers:
        assert layer.moe.router.top_k == layer.moe.routed_experts.token_dispatcher.top_k == 2
    updated = _apply_moe_config(original, None, 2)
    for old, new in zip(original.layers, updated.layers, strict=True):
        assert old.feed_forward is new.feed_forward
        assert old.moe.router.top_k == old.moe.routed_experts.token_dispatcher.top_k == default
        assert new.moe.router.top_k == new.moe.routed_experts.token_dispatcher.top_k == 2
    with pytest.raises(ValueError, match="exceeds num_experts"):
        _apply_moe_config(original, None, original.layers[0].moe.num_experts + 1)


@pytest.mark.parametrize(("family", "maximum"), [("gpt_oss", 131072), ("kimi_k3", 16384)])
def test_family_checks_context_length_before_the_decoder_limit_can_be_replaced(family, maximum):
    from titaninfra.engine.pretrain import _load_model_spec

    with pytest.raises(ValueError, match=rf"seq_len {maximum + 1} exceeds max context length {maximum}"):
        _load_model_spec(family, "debugmodel", seq_len=maximum + 1, attn_backend="varlen")
