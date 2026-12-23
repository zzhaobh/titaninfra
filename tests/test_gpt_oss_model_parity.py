"""Regression tests for GPT-OSS model parity with torchtitan 429b33b9.

The GPT-OSS model must match upstream behavior on three points that were
broken in the pre-alignment TitanInfra fork:

1. ``softmax_scale`` folds in the YaRN attention magnitude factor through
   ``RoPE.Config.attention_factor()``. Typed scaling configs have no
   ``"yarn"`` string and no ``rope_factor`` attribute, so the old fork
   silently dropped the YaRN factor (about 1.813x at factor=32).
2. ``GptOssModel.parallelize`` rejects Ulysses context parallelism: GPT-OSS
   per-head attention sinks are not sharded over CP, so Ulysses CP would
   compute wrong outputs.
3. The transformer block fuses the attention residual add and FFN norm with
   ``residual_sum_and_norm``, and ``GptOssModel.Config.local_compile`` enables
   the ``score_scale`` and ``residual_sum_and_norm`` regions.

Tests resolve the active implementation from ``GptOssModel.__module__`` so
they cover both the in-tree fork (if present) and the upstream re-export.
"""

import dataclasses
import importlib
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchtitan.models.common.attention")

from torch import nn  # noqa: E402
from torchtitan.distributed.local_compile import _LOCAL_COMPILE_CALLBACKS  # noqa: E402
from torchtitan.distributed.parallelism_context import ParallelismContext  # noqa: E402
from torchtitan.models.common import (  # noqa: E402
    HiMidLoLinear,
    Softmax,
    VocabParallelEmbedding,
)
from torchtitan.models.common.activation import ClampedSwiGLU  # noqa: E402
from torchtitan.models.common.attention import QKVLinear  # noqa: E402
from torchtitan.models.common.attention.cp_attention import (  # noqa: E402
    AllGatherKVFlexInnerAttention,
    UlyssesInnerAttention,
)
from torchtitan.models.common.decoder import Decoder  # noqa: E402
from torchtitan.models.common.linear import Linear  # noqa: E402
from torchtitan.models.common.moe import (  # noqa: E402
    BatchWiseLoadBalanceLoss,
    MoE,
    RoutedExperts,
    TokenChoiceTopKRouter,
)
from torchtitan.models.common.moe.token_dispatcher import (  # noqa: E402
    AllToAllTokenDispatcher,
)
from torchtitan.models.common.nn_modules import RMSNorm  # noqa: E402
from torchtitan.models.common.norm import (  # noqa: E402
    residual_sum_and_norm as upstream_residual_sum_and_norm,
)
from torchtitan.models.common.rope import (  # noqa: E402
    CosSinRoPE,
    Llama3ScalingConfig,
    YaRNScalingConfig,
)
from torchtitan.models.gpt_oss.moe import GptOssGroupedLinear  # noqa: E402

from titaninfra.models.gpt_oss import GptOssModel  # noqa: E402

_MODEL_MODULE = importlib.import_module(GptOssModel.__module__)
_ATTENTION_CLS = (
    _MODEL_MODULE.GptOssAttention
    if hasattr(_MODEL_MODULE, "GptOssAttention")
    else _MODEL_MODULE.Attention
)
_GPTOSS_TRANSFORMER_BLOCK = _MODEL_MODULE.GptOssTransformerBlock

_DIM = 64
_VOCAB = 32
_N_HEADS = 4
_N_KV_HEADS = 2
_HEAD_DIM = 16
_N_EXPERTS = 2
_TOP_K = 1
_HIDDEN_DIM = 32
_MAX_CONTEXT = 32


def _rope_config(scaling=None, *, config_cls=CosSinRoPE.Config):
    return config_cls(
        dim=_HEAD_DIM,
        max_context_length=_MAX_CONTEXT,
        theta=150000.0,
        scaling=scaling,
    )


def _make_attention_config(*, rope=None, inner_attention=None):
    qkv = QKVLinear.Config(
        head_dim=_HEAD_DIM,
        n_heads=_N_HEADS,
        n_kv_heads=_N_KV_HEADS,
        wqkv=Linear.Config(
            in_features=_DIM,
            out_features=(_N_HEADS + 2 * _N_KV_HEADS) * _HEAD_DIM,
            bias=True,
        ),
    )
    kwargs = {}
    if inner_attention is not None:
        kwargs["inner_attention"] = inner_attention
    return _ATTENTION_CLS.Config(
        n_heads=_N_HEADS,
        n_kv_heads=_N_KV_HEADS,
        head_dim=_HEAD_DIM,
        dim=_DIM,
        qkv_linear=qkv,
        wo=Linear.Config(
            in_features=_N_HEADS * _HEAD_DIM,
            out_features=_DIM,
            bias=True,
        ),
        rope=rope if rope is not None else _rope_config(),
        **kwargs,
    )


def _make_block_config(*, inner_attention=None):
    experts = RoutedExperts.Config(
        w13=GptOssGroupedLinear.Config(
            group_size=_N_EXPERTS,
            in_features=_DIM,
            out_features=_HIDDEN_DIM,
            num_linears=2,
        ),
        w2=GptOssGroupedLinear.Config(
            group_size=_N_EXPERTS,
            in_features=_HIDDEN_DIM,
            out_features=_DIM,
        ),
        activation_fn=ClampedSwiGLU.Config(),
        token_dispatcher=AllToAllTokenDispatcher.Config(
            num_experts=_N_EXPERTS,
            top_k=_TOP_K,
        ),
    )
    moe = MoE.Config(
        num_experts=_N_EXPERTS,
        load_balance_coeff=None,
        routed_experts=experts,
        router=TokenChoiceTopKRouter.Config(
            num_experts=_N_EXPERTS,
            score_func=Softmax.Config(),
            route_norm=True,
            gate=HiMidLoLinear.Config(
                in_features=_DIM,
                out_features=_N_EXPERTS,
                backward_mode="hi_mid_lo",
                bias=True,
            ),
            top_k=_TOP_K,
            aux_loss=BatchWiseLoadBalanceLoss.Config(
                coeff=1e-3, num_experts=_N_EXPERTS
            ),
        ),
    )
    return _GPTOSS_TRANSFORMER_BLOCK.Config(
        attention=_make_attention_config(inner_attention=inner_attention),
        attention_norm=RMSNorm.Config(normalized_shape=_DIM),
        ffn_norm=RMSNorm.Config(normalized_shape=_DIM),
        feed_forward=moe,
    )


def _make_model_config():
    return _MODEL_MODULE.GptOssModel.Config(
        dim=_DIM,
        vocab_size=_VOCAB,
        max_context_length=_MAX_CONTEXT,
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=_VOCAB,
            embedding_dim=_DIM,
        ),
        norm=RMSNorm.Config(normalized_shape=_DIM),
        lm_head=Linear.Config(in_features=_DIM, out_features=_VOCAB),
        layers=[_make_block_config()],
    )


def _cp_context(cp: int) -> ParallelismContext:
    return ParallelismContext(
        dp_replicate=1,
        dp_shard=1,
        cp=cp,
        tp=1,
        pp=1,
        ep=1,
        world_size=cp,
        enable_sequence_parallel=False,
    )


def _parallelize_kwargs(context: ParallelismContext) -> dict:
    return dict(
        parallelism_context=context,
        precision=None,
        parallelism=None,
        local_compile=None,
        activation_remat=None,
        dump_folder="/tmp",
    )


def _set_inner_attention(model, inner_attention) -> None:
    layer = model.config.layers[0]
    model.config.layers[0] = dataclasses.replace(
        layer,
        attention=dataclasses.replace(
            layer.attention, inner_attention=inner_attention
        ),
    )


def test_yarn_softmax_scale_uses_attention_factor():
    factor = 32.0
    rope = _rope_config(
        YaRNScalingConfig(
            factor=factor,
            beta_fast=32.0,
            beta_slow=1.0,
            original_seq_len=4096,
            truncate=False,
        )
    )
    config = _make_attention_config(rope=rope)

    mscale = 0.1 * math.log(factor) + 1.0
    base = 1.0 / math.sqrt(_HEAD_DIM)
    expected = base * mscale * mscale

    assert rope.attention_factor() == pytest.approx(mscale)
    assert mscale * mscale > 1.8

    # The pre-fix fork compared config.rope.scaling to the string "yarn" and
    # never applied mscale, leaving the scale at base.
    if config.softmax_scale is not None:
        assert config.softmax_scale == pytest.approx(expected)
        assert config.softmax_scale != pytest.approx(base)
    attn = config.build()
    assert attn.softmax_scale == pytest.approx(expected)
    assert attn.softmax_scale != pytest.approx(base)


@pytest.mark.parametrize(
    "scaling",
    [
        None,
        Llama3ScalingConfig(factor=8.0),
        YaRNScalingConfig(factor=1.0),
    ],
    ids=["none", "llama3", "yarn_factor_1"],
)
def test_softmax_scale_unchanged_without_yarn(scaling):
    rope = _rope_config(scaling)
    config = _make_attention_config(rope=rope)
    base = 1.0 / math.sqrt(_HEAD_DIM)

    assert rope.attention_factor() == pytest.approx(1.0)
    if config.softmax_scale is not None:
        assert config.softmax_scale == pytest.approx(base)
    if not isinstance(scaling, Llama3ScalingConfig):
        # CosSinRoPE rejects Llama3 frequency scaling when building its cache.
        assert config.build().softmax_scale == pytest.approx(base)


def test_ulysses_cp_is_rejected():
    model = _MODEL_MODULE.GptOssModel(_make_model_config())
    _set_inner_attention(model, UlyssesInnerAttention.Config())

    with pytest.raises(NotImplementedError, match="GPT-OSS.*Ulysses.*CP"):
        model.parallelize(**_parallelize_kwargs(_cp_context(2)))


def test_ulysses_allowed_without_cp(monkeypatch):
    calls = []
    monkeypatch.setattr(
        Decoder,
        "parallelize",
        lambda self, **kwargs: calls.append(kwargs) or self,
    )
    model = _MODEL_MODULE.GptOssModel(_make_model_config())
    _set_inner_attention(model, UlyssesInnerAttention.Config())

    result = model.parallelize(**_parallelize_kwargs(_cp_context(1)))

    assert result is model
    assert len(calls) == 1


def test_non_ulysses_cp_inner_attention_is_allowed(monkeypatch):
    calls = []
    monkeypatch.setattr(
        Decoder,
        "parallelize",
        lambda self, **kwargs: calls.append(kwargs) or self,
    )
    model = _MODEL_MODULE.GptOssModel(_make_model_config())
    _set_inner_attention(model, AllGatherKVFlexInnerAttention.Config())

    result = model.parallelize(**_parallelize_kwargs(_cp_context(2)))

    assert result is model
    assert len(calls) == 1


def test_default_local_compile_regions_cover_residual_and_score_scale():
    config_cls = _MODEL_MODULE.GptOssModel.Config
    field = next(
        f for f in dataclasses.fields(config_cls) if f.name == "local_compile"
    )
    regions = field.default_factory().regions

    expected = {
        "loss",
        "fused_binary_activation",
        "rope",
        "fp32_to_bf16_split",
        "score_scale",
        "residual_sum_and_norm",
    }
    assert expected <= set(regions)
    assert len(regions) == len(set(regions))
    unknown = [name for name in regions if name not in _LOCAL_COMPILE_CALLBACKS]
    assert unknown == []


def test_block_uses_upstream_residual_sum_and_norm_operator():
    assert _MODEL_MODULE.residual_sum_and_norm is upstream_residual_sum_and_norm


class _RecordingAttention(nn.Module):
    def __init__(self, out_value: float):
        super().__init__()
        self.out_value = out_value
        self.inputs = []

    def forward(self, x, attention_metadata, positions=None):
        self.inputs.append(x)
        return torch.full_like(x, self.out_value)


class _RecordingFFN(nn.Module):
    def __init__(self, out_value: float):
        super().__init__()
        self.out_value = out_value
        self.inputs = []

    def forward(self, x, padding_mask_T=None, aux_loss_denominator=None):
        self.inputs.append(x)
        return torch.full_like(x, self.out_value)


def test_block_forward_fuses_residual_sum_and_norm(monkeypatch):
    block = _make_block_config().build()
    attn = _RecordingAttention(0.5)
    ffn = _RecordingFFN(0.25)
    block.attention = attn
    block.feed_forward = ffn
    with torch.no_grad():
        block.attention_norm.weight.fill_(1.0)
        block.ffn_norm.weight.fill_(1.0)

    calls = []
    upstream = _MODEL_MODULE.residual_sum_and_norm

    def spy(residual, delta, norm):
        calls.append((residual, delta, norm))
        return upstream(residual, delta, norm)

    monkeypatch.setattr(_MODEL_MODULE, "residual_sum_and_norm", spy)

    x = torch.randn(5, _DIM)
    out = block(x, None)

    assert len(calls) == 1
    residual_in, delta_in, norm_arg = calls[0]
    assert torch.equal(residual_in, x)
    assert torch.equal(delta_in, torch.full_like(x, 0.5))
    assert norm_arg is block.ffn_norm
    assert len(attn.inputs) == 1
    assert torch.allclose(attn.inputs[0], block.attention_norm(x))
    expected_residual = x + 0.5
    assert len(ffn.inputs) == 1
    assert torch.allclose(ffn.inputs[0], block.ffn_norm(expected_residual))
    assert torch.allclose(out, expected_residual + 0.25)
