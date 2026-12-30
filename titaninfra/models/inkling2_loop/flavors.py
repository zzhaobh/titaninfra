# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native Inkling 2 shared-depth Mini decoder configurations."""

from functools import partial

from torch import nn
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import Linear, Sigmoid, VocabParallelEmbedding
from torchtitan.models.common.attention import (
    FlexInnerAttention,
    SlidingWindowFlexInnerAttention,
)
from torchtitan.models.common.decoder_sharding import (
    lm_head_sharding_config,
    norm_sharding_config,
    replicated_state_sharding_config,
    token_embedding_sharding_config,
)
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.moe import MoE, RoutedExperts, TokenChoiceTopKRouter
from torchtitan.models.common.moe.sharding import (
    moe_sharding_config,
    routed_expert_linear_sharding_config,
    routed_experts_sharding_config,
    router_gate_sharding_config,
    router_sharding_config,
)
from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher

from titaninfra.config._inkling2 import MINI_MAX_CONTEXT, _Shape
from titaninfra.config._inkling2 import MODEL_FLAVORS as MODEL_FLAVORS
from titaninfra.config._moe_balance import get_moe_balance

from .attention import Inkling2Attention
from .model import (
    Inkling2Block,
    Inkling2LMHead,
    Inkling2MessageGate,
    Inkling2Mini,
    Inkling2RMSNorm,
)
from .moe import Inkling2RouterGate, expert_activation
from .sharding import validate_parallelism
from .vision_encoder import vision_config

_NORMAL = partial(nn.init.normal_, std=0.02)
_CONV_KERNEL = 4


def _linear(in_features: int, out_features: int, *, preserve_dtype: bool = False) -> Linear.Config:
    return Linear.Config(
        in_features=in_features,
        out_features=out_features,
        param_init={"weight": _NORMAL},
        preserve_dtype_params=("weight",) if preserve_dtype else (),
        sharding_config=replicated_state_sharding_config("weight"),
    )


def _norm(dim: int) -> Inkling2RMSNorm.Config:
    return Inkling2RMSNorm.Config(
        normalized_shape=dim,
        eps=1e-6,
        param_init={"weight": nn.init.ones_},
        sharding_config=norm_sharding_config(enable_sp=False),
    )


def _attention(shape: _Shape, *, full: bool) -> Inkling2Attention.Config:
    dim = shape.dim
    q_width = shape.num_heads * shape.head_dim
    kv_width = shape.num_kv_heads * shape.head_dim
    num_taps = shape.num_kv_heads * _CONV_KERNEL
    init = {
        "q_scale": nn.init.ones_,
        "rel_scale": nn.init.ones_,
        "rel_proj": _NORMAL,
        "k_conv_weight": nn.init.zeros_ if full else _NORMAL,
        "v_conv_weight": nn.init.zeros_ if full else _NORMAL,
    }
    return Inkling2Attention.Config(
        n_heads=shape.num_heads,
        n_kv_heads=shape.num_kv_heads,
        head_dim=shape.head_dim,
        d_rel=shape.d_rel,
        rel_extent=shape.rel_extent if full else shape.sliding_window,
        log_scaling_n_floor=shape.log_scaling_n_floor,
        inner_attention=(
            FlexInnerAttention.Config()
            if full
            else SlidingWindowFlexInnerAttention.Config(sliding_window_size=shape.sliding_window)
        ),
        wq=_linear(dim, q_width),
        wk=_linear(dim, kv_width),
        wv=_linear(dim, kv_width),
        wo=_linear(q_width, dim),
        wr=_linear(dim, shape.num_heads * shape.d_rel),
        wgate=_linear(dim, q_width),
        wsink=_linear(dim, shape.num_heads),
        wk_taps=_linear(dim, num_taps) if full else None,
        wv_taps=_linear(dim, num_taps) if full else None,
        conv_kernel_size=_CONV_KERNEL,
        param_init=init,
        preserve_dtype_params=() if full else ("k_conv_weight", "v_conv_weight"),
        sharding_config=replicated_state_sharding_config(*init),
    )


def _moe(shape: _Shape, *, enable_ep: bool) -> MoE.Config:
    expert_layout = routed_expert_linear_sharding_config(enable_ep=enable_ep)
    return MoE.Config(
        num_experts=shape.num_experts,
        load_balance_coeff=get_moe_balance("inkling2_loop").bias_gamma,
        router=TokenChoiceTopKRouter.Config(
            num_experts=shape.num_experts,
            gate=Inkling2RouterGate.Config(
                in_features=shape.dim,
                out_features=shape.num_experts,
                param_init={"weight": _NORMAL},
                sharding_config=router_gate_sharding_config(),
            ),
            score_func=Sigmoid.Config(),
            top_k=shape.top_k,
            route_norm=True,
            route_scale=8.0,
            sharding_config=router_sharding_config(),
        ),
        routed_experts=RoutedExperts.Config(
            w13=GroupedLinear.Config(
                group_size=shape.num_experts,
                in_features=shape.dim,
                out_features=shape.expert_hidden_dim,
                num_linears=2,
                param_init={"weight": _NORMAL},
                sharding_config=expert_layout,
            ),
            w2=GroupedLinear.Config(
                group_size=shape.num_experts,
                in_features=shape.expert_hidden_dim,
                out_features=shape.dim,
                param_init={"weight": _NORMAL},
                sharding_config=expert_layout,
            ),
            token_dispatcher=AllToAllTokenDispatcher.Config(num_experts=shape.num_experts, top_k=shape.top_k),
            activation_fn=expert_activation(),
            sharding_config=routed_experts_sharding_config(),
        ),
        sharding_config=moe_sharding_config(enable_sp=False),
    )


def _full_attention(shape: _Shape, index: int) -> bool:
    return (index + 1) % shape.full_attention_every == 0


def _block(shape: _Shape, *, index: int, enable_ep: bool) -> Inkling2Block.Config:
    message_gate = None
    if shape.loop.start <= index < shape.loop.end:
        rank = shape.message_gate_rank
        message_gate = Inkling2MessageGate.Config(
            down_proj=_linear(2 * shape.dim, rank),
            forget_gate_proj=_linear(rank, shape.dim, preserve_dtype=True),
            message_gate_proj=_linear(rank, shape.dim, preserve_dtype=True),
        )
    init = {"mlp_query": nn.init.zeros_, "attention_conv": _NORMAL, "ffn_conv": _NORMAL}
    if index > 0:
        init["attn_query"] = nn.init.zeros_
    return Inkling2Block.Config(
        layer_idx=index,
        block_size=shape.block_size,
        conv_kernel_size=_CONV_KERNEL,
        message_gate=message_gate,
        attention=_attention(shape, full=_full_attention(shape, index)),
        attention_norm=_norm(shape.dim),
        ffn_norm=_norm(shape.dim),
        feed_forward=_moe(shape, enable_ep=enable_ep),
        param_init=init,
        preserve_dtype_params=tuple(init),
        sharding_config=replicated_state_sharding_config(*init),
    )


def verify_region_layers(spec: Inkling2Mini.Config, *, flavor: str, attn_backend: str) -> None:
    """Verify recurrent blocks and their attention masks after worker transforms."""
    shape = MODEL_FLAVORS.get(flavor)
    if (
        shape is None
        or not isinstance(spec, Inkling2Mini.Config)
        or spec.loop != shape.loop
        or len(spec.layers) != shape.num_layers
        or attn_backend != "flex"
    ):
        raise ValueError("Loop regions require the complete recurrent model spec with Flex attention")
    for i, layer in enumerate(spec.layers):
        if not isinstance(layer, Inkling2Block.Config):
            raise ValueError(f"inkling2_block_mix requires an Inkling2Block at layers.{i}")
        recurrent = shape.loop.start <= i < shape.loop.end
        if layer.layer_idx != i or (layer.message_gate is not None) != recurrent:
            raise ValueError(f"Loop regions require the declared recurrent visits at layers.{i}")
        attn = layer.attention
        if not isinstance(attn, Inkling2Attention.Config):
            raise ValueError(f"Loop regions require relative attention at layers.{i}")
        full = _full_attention(shape, i)
        inner = attn.inner_attention
        if full:
            mask_matches = type(inner) is FlexInnerAttention.Config
        else:
            mask_matches = (
                type(inner) is SlidingWindowFlexInnerAttention.Config
                and inner.sliding_window_size == shape.sliding_window
            )
        if (
            not mask_matches
            or attn.rel_extent != (shape.rel_extent if full else shape.sliding_window)
            or (attn.wk_taps is not None) != full
            or (attn.wv_taps is not None) != full
        ):
            raise ValueError(f"Loop regions require the declared full and sliding masks at layers.{i}")
        if (
            (attn.n_heads, attn.d_rel) != (shape.num_heads, shape.d_rel)
            or not isinstance(attn.wr, Linear.Config)
            or attn.wr.in_features != shape.dim
            or attn.wr.out_features != shape.num_heads * shape.d_rel
        ):
            raise ValueError(f"Loop regions require relative bias at layers.{i}")
        if (
            not isinstance(attn.wsink, Linear.Config)
            or attn.wsink.in_features != shape.dim
            or attn.wsink.out_features != shape.num_heads
        ):
            raise ValueError(f"Loop regions require per-head sink projections at layers.{i}")


def model_registry(flavor: str, *, parallelism: ParallelismConfig | None = None) -> Inkling2Mini.Config:
    shape = MODEL_FLAVORS[flavor]
    parallelism = parallelism or ParallelismConfig()
    validate_parallelism(parallelism, shape.num_experts)
    ep = parallelism.expert_parallel_degree
    init = {"final_query": nn.init.zeros_, "message_query": nn.init.zeros_}
    return Inkling2Mini.Config(
        vision_encoder=vision_config(text_dim=shape.dim, debug=flavor != "Mini"),
        image_token_id=200054 if flavor == "Mini" else shape.vocab_size - 1,
        loop=shape.loop,
        reference_revision=shape.reference_revision,
        dim=shape.dim,
        vocab_size=shape.vocab_size,
        max_context_length=MINI_MAX_CONTEXT,
        layers=[_block(shape, index=i, enable_ep=ep > 1) for i in range(shape.num_layers)],
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=shape.vocab_size,
            embedding_dim=shape.dim,
            param_init={"weight": _NORMAL},
            sharding_config=token_embedding_sharding_config(enable_sp=False),
        ),
        embed_norm=_norm(shape.dim),
        norm=_norm(shape.dim),
        lm_head=Inkling2LMHead.Config(
            in_features=shape.dim,
            out_features=shape.output_vocab_size,
            softcap=30.0,
            param_init={"weight": _NORMAL},
            sharding_config=lm_head_sharding_config(),
        ),
        param_init=init,
        sharding_config=replicated_state_sharding_config(*init),
    )
