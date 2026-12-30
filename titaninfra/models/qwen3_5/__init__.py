# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import copy
from collections.abc import Iterable
from dataclasses import replace
from functools import partial

import torch.nn as nn
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import Linear
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.common.attention.gdn import GDN
from torchtitan.models.common.config_utils import fused_grouped_gate_up_param_init
from torchtitan.models.common.moe import MoE

from titaninfra.models._tt_compat import make_token_dispatcher_config
from titaninfra.models.deepseek_v3.mtp import MTPTransformerBlock
from titaninfra.models.deepseek_v3.sharding import mtp_block_sharding_config, mtp_projection_sharding_config

from .flavors import (
    _LINEAR_INIT,
    MODEL_FLAVORS,
    QWEN3_5_SPECIAL_TOKENS,
    QWEN3_5_VISION_PROCESSOR_KWARGS,
    _depth_experts_init,
    build_model_config,
    make_qwen35_deltanet_config,
)
from .model import GatedDeltaKernel, Qwen35Attention, Qwen35Model, Qwen35MultimodalModel
from .sharding import inner_gated_delta_net_sharding_config
from .state_dict_adapter import Qwen35StateDictAdapter

__all__ = [
    "Qwen35StateDictAdapter",
    "enable_mtp",
    "has_mtp_weights",
    "model_registry",
    "qwen3_5_configs",
    "REGISTRY_FLAVORS",
    "MODEL_FLAVORS",
    "QWEN3_5_SPECIAL_TOKENS",
    "QWEN3_5_VISION_PROCESSOR_KWARGS",
    "Qwen35Model",
    "Qwen35MultimodalModel",
    "build_model_config",
]


# A bare TitanInfra name has always selected the language and vision towers.
# The exact upstream names remain available from build_model_config().
REGISTRY_FLAVORS = {
    public: canonical
    for name in MODEL_FLAVORS
    if name.endswith("_mm")
    for public, canonical in (
        (name.removesuffix("_mm"), name),
        (name, name),
        (name.removesuffix("_mm") + "-text", name.removesuffix("_mm")),
    )
}


def _legacy_a_log_init(param: nn.Parameter) -> None:
    param.data.uniform_(1e-6, 16.0).log_()


def _legacy_layout(
    config: Qwen35MultimodalModel.Config,
    *,
    debug: bool,
    enable_sp: bool,
) -> Qwen35MultimodalModel.Config:
    """Keep the original GDN weight shapes and head ownership for old training checkpoints."""
    layers = []
    for index, layer in enumerate(config.layers):
        attention = layer.attention
        if isinstance(attention, GDN.Config):
            # The small CPU model predates the 128-wide CUDA kernel requirement.
            if debug:
                attention = make_qwen35_deltanet_config(
                    dim=config.dim,
                    n_key_heads=attention.n_key_heads,
                    n_value_heads=attention.n_heads,
                    key_head_dim=64,
                    value_head_dim=64,
                    layer_id=index,
                    enable_sp=enable_sp,
                )
            attention = replace(
                attention,
                param_init={**attention.param_init, "A_log": _legacy_a_log_init},
                inner_attention=GatedDeltaKernel.Config(
                    conv_kernel_size=attention.conv_kernel_size,
                    sharding_config=inner_gated_delta_net_sharding_config(),
                ),
            )
        ffn = layer.feed_forward
        if isinstance(ffn, MoE.Config):
            # Original recipes apply depth scaling to the up and down projections.
            initializers = _depth_experts_init(index)
            initializers["w3_EFD"] = initializers["w2_EDF"]
            experts = ffn.routed_experts
            w13 = replace(experts.w13, param_init=fused_grouped_gate_up_param_init(initializers))
            # The engine installs the configured auxiliary objective later.
            ffn = replace(
                ffn,
                router=replace(ffn.router, aux_loss=None),
                routed_experts=replace(experts, w13=w13),
            )
        layers.append(replace(layer, attention=attention, feed_forward=ffn))
    vision = config.vision_encoder
    attention = vision.block.attn
    flex = FlexInnerAttention.Config(sharding_config=attention.inner_attention.sharding_config)
    block = replace(vision.block, attn=replace(attention, inner_attention=flex))
    return replace(
        config,
        layers=layers,
        vision_encoder=replace(vision, block=block),
        hf_tie_word_embeddings=config.enable_weight_tying,
        enable_weight_tying=False,
    )


def model_registry(
    flavor: str,
    attn_backend: str = "flex",
    moe_comm_backend: str | None = None,
    parallelism: ParallelismConfig | None = None,
    seq_len: int | None = None,
) -> Qwen35Model.Config:
    """Resolve historical multimodal names and exact text or multimodal variants."""
    if parallelism is None:
        parallelism = ParallelismConfig(enable_sequence_parallel=False)
    config = build_model_config(
        REGISTRY_FLAVORS[flavor],
        parallelism=parallelism,
        attn_backend=attn_backend,
        seq_len=seq_len,
    )
    if flavor in qwen3_5_configs:
        assert isinstance(config, Qwen35MultimodalModel.Config)
        config = _legacy_layout(
            config, debug=flavor in {"debugmodel", "debugmodel_moe"}, enable_sp=parallelism.enable_sequence_parallel
        )
    if moe_comm_backend is None:
        return config
    layers = []
    for layer in config.layers:
        ffn = layer.feed_forward
        if not isinstance(ffn, MoE.Config):
            raise ValueError("moe_comm_backend requires a routed expert layer")
        dispatcher = make_token_dispatcher_config(
            num_experts=ffn.num_experts,
            top_k=ffn.router.top_k,
            hidden_dim=config.dim,
            comm_backend=moe_comm_backend,
        )
        experts = replace(ffn.routed_experts, token_dispatcher=dispatcher)
        layers.append(replace(layer, feed_forward=replace(ffn, routed_experts=experts)))
    return replace(config, layers=layers)


qwen3_5_configs = {name: partial(model_registry, name) for name in MODEL_FLAVORS if not name.endswith("_mm")}


def has_mtp_weights(spec: Qwen35Model.Config, keys: Iterable[str], *, hf: bool) -> bool:
    """Detect partial heads as well as complete ones during checkpoint conversion."""
    prefix = "mtp." if hf else "mtp_layers."
    return any(key.startswith(prefix) for key in keys)


def enable_mtp(
    spec: Qwen35MultimodalModel.Config, *, flavor: str | None = None, enable_sp: bool = False
) -> Qwen35MultimodalModel.Config:
    """Attach the pretrained one-step Qwen3.5 text predictor after backend selection."""
    if flavor is not None and flavor.removesuffix("_titaninfra") not in REGISTRY_FLAVORS:
        raise ValueError(f"Qwen3.5 flavor {flavor!r} has no built-in MTP weights")
    if spec.mtp_layers:
        raise ValueError("Qwen3.5 prediction layer already configured")
    if not spec.layers or not isinstance(spec.layers[-1].attention, Qwen35Attention.Config):
        raise ValueError("Qwen3.5 MTP needs a final full-attention block")
    # The predictor is always full attention, even though the next trunk slot
    # in the hybrid schedule would use GDN. It owns independent parameters.
    inner = copy.deepcopy(spec.layers[-1])
    block = MTPTransformerBlock.Config(
        attention=inner.attention,
        feed_forward=inner.feed_forward,
        attention_norm=inner.attention_norm,
        ffn_norm=inner.ffn_norm,
        enorm=replace(spec.norm),
        hnorm=replace(spec.norm),
        mtp_norm=replace(spec.norm),
        eh_proj=Linear.Config(
            in_features=2 * spec.dim,
            out_features=spec.dim,
            bias=False,
            param_init=_LINEAR_INIT,
            sharding_config=mtp_projection_sharding_config(enable_sp=enable_sp),
        ),
        sharding_config=mtp_block_sharding_config(enable_sp=enable_sp),
    )
    return replace(
        spec, mtp_layers=[block], enable_weight_tying=spec.enable_weight_tying or spec.hf_tie_word_embeddings
    )
