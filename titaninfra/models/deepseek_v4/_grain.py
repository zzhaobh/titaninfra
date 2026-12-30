"""Packed text and hash-table ownership for the original V4 decoder."""

from torchtitan.models.common import DenseFeedForward, MoE
from torchtitan.models.common.attention import SlidingWindowFlexInnerAttention

from titaninfra.models.moe_balance import resolve_balance

from .attention import CompressedSparseAttention, HeavilyCompressedAttention
from .compressor import CSACompressor, HCACompressor
from .config_registry import _LAYER_TYPE_TO_RATE, _layer_types
from .indexer import LightningIndexer
from .model import DeepSeekV4Attention, DeepSeekV4Model, DeepSeekV4TransformerBlock
from .moe import DeepSeekV4Router


def _packed_attention(attn, kind: str, *, tp: int, width: int) -> bool:
    """Require the native metadata owner for each window and compressed pool."""
    rate = _LAYER_TYPE_TO_RATE[kind]
    if (
        type(attn) is not DeepSeekV4Attention.Config or attn.layer_type != kind
        or attn.compress_rate != rate or attn.max_seq_len < width
        or attn.n_heads % tp or attn.o_groups % tp
    ):
        return False
    inner = attn.inner_attention
    if not rate:
        return (
            type(inner) is SlidingWindowFlexInnerAttention.Config and inner.sliding_window_size == attn.sliding_window
            and attn.compressor is None and attn.indexer is None and not attn.use_gather_kernel
        )
    sparse = kind == "compressed_sparse_attention"
    if sparse:
        if (
            type(attn.indexer) is not LightningIndexer.Config or attn.indexer.compress_rate != rate
            or attn.indexer.max_seq_len < width or attn.indexer_loss_coeff != 0 or (tp > 1 and attn.use_gather_kernel)
        ):
            return False
    elif attn.indexer is not None:
        return False
    return (
        type(inner) is (CompressedSparseAttention.Config if sparse else HeavilyCompressedAttention.Config)
        and inner.compress_ratio == rate and inner.window_size == attn.sliding_window and inner.aux_loss is None
        and type(attn.compressor) is (CSACompressor.Config if sparse else HCACompressor.Config)
        and attn.compressor.compress_rate == rate and attn.compressor.max_seq_len >= width
    )


def verify_hash_decoder(model, train, spec: DeepSeekV4Model.Config) -> None:
    """Bind the transformed layers before data opens. DCP checks the materialized, replicated tables."""
    balance = resolve_balance(model.family, model)
    if (
        type(spec) is not DeepSeekV4Model.Config or spec.released_layout
        or balance.aux_coeff != 0 or train.optimizer.name != "AdamW"
        or model.cp != 1 or model.tp not in (1, 2) or model.ep < 2
        or train.val_streams or train.freeze_params or train.moe_bias_schedule
        or model.freeze_expert_bias or train.accelerator_graph not in ("auto", "off")
        or spec.vocab_size != spec.tok_embeddings.num_embeddings or spec.vocab_size != spec.lm_head.out_features
        or len(spec.layers) < 2 or type(spec.layers[0].feed_forward) is not DenseFeedForward.Config
        or not all(isinstance(layer.feed_forward, MoE.Config) for layer in spec.layers[1:])
    ):
        raise ValueError(
            "Grain hash routing tables require the dense-prefix AdamW decoder with moe_aux_loss_coeff off, "
            "TP=1/2, CP=1 and EP>=2 without freezing, calibration, validation or graph capture"
        )

    # Router IDs count only MoE layers. DCP keys count the dense prefix too.
    first = spec.layers[1].feed_forward
    compressed = any(getattr(layer.attention, "compress_rate", 0) for layer in spec.layers)
    kinds = _layer_types(len(spec.layers)) if compressed else ["sliding_attention"] * len(spec.layers)
    for i, (layer, kind) in enumerate(zip(spec.layers, kinds, strict=True)):
        if (
            type(layer) is not DeepSeekV4TransformerBlock.Config
            or not _packed_attention(layer.attention, kind, tp=model.tp, width=train.seq_len)
            or layer.attention.sliding_window != spec.layers[0].attention.sliding_window
        ):
            raise ValueError(f"Grain hash routing requires native packed V4 attention at layers.{i}")
        if i == 0:
            continue
        ff = layer.feed_forward
        router = ff.router
        if (
            type(router) is not DeepSeekV4Router.Config
            or (router.layer_id, router.n_hash_layers, router.vocab_size) != (i - 1, 1, spec.vocab_size)
            or (ff.num_experts, router.top_k) != (first.num_experts, first.router.top_k)
            or (model.moe_top_k is not None and model.moe_top_k != router.top_k)
            or ff.freeze_expert_bias or ff.load_balance_coeff != balance.bias_gamma
        ):
            raise ValueError(f"Grain hash routing tables require consistent native MoE routing at layers.{i}")
