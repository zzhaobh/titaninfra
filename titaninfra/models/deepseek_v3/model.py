# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass, field

import torch
import torch_remat as remat
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.base.module import ModuleList
from torchtitan.models.common.attention import (
    FlexAttentionMetadata,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.decoder import TransformerBlock
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.norm import residual_sum_and_norm

from .attention import DeepSeekMLAAttention
from .mtp import DeepSeekV3MTPBlock, MTPDecoder
from .state_dict_adapter import DeepSeekV3StateDictAdapter

# Re-exported for backward compatibility: callers that imported `Attention`
# from this module (titaninfra's pre-migration convention — every family's
# model.py defines its own `Attention` class) now get the upstream MLA
# attention class under its new split-file name.
Attention = DeepSeekMLAAttention


class DeepSeekV3TransformerBlock(TransformerBlock):
    """
    DeepSeek V3 Transformer block with attention and feed-forward layers.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        attention: DeepSeekMLAAttention.Config  # pyrefly: ignore [bad-override]

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()

        self.feed_forward = config.feed_forward.build()

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata | None,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ):
        attn_out = self.attention(self.attention_norm(x), attention_metadata, positions)
        # The residual add reads the attention output with bare ops.
        remat.recompute_needs_tensor(attn_out)
        x, ffn_input = residual_sum_and_norm(x, attn_out, self.ffn_norm)
        if isinstance(self.feed_forward, MoE):
            ffn_out = self.feed_forward(
                ffn_input,
                padding_mask_T=padding_mask,
                aux_loss_denominator=aux_loss_denominator,
            )
        else:
            ffn_out = self.feed_forward(ffn_input)
        # Trailing add, always saved: it saves nothing for backward, so replay skips
        # it and its inputs need no persisting, matching checkpoint early stop.
        return remat.region(
            torch.add, self.remat_region_name("ffn_residual"), recompute=False
        )(x, ffn_out)


class DeepSeekV3Model(MTPDecoder):
    """The shared MTP decoder seeds V3 prediction blocks before final norm."""

    state_dict_adapter_cls = DeepSeekV3StateDictAdapter
    mtp_layers: ModuleList[DeepSeekV3MTPBlock] | None

    @dataclass(kw_only=True, slots=True)
    class Config(MTPDecoder.Config):
        dim: int = 2048
        vocab_size: int = 102400
        # pyrefly: ignore [bad-override]
        layers: list[DeepSeekV3TransformerBlock.Config]
        mtp_layers: list[DeepSeekV3MTPBlock.Config] = field(default_factory=list)
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(
                regions=[
                    "loss",
                    "fused_binary_activation",
                    "fp32_to_bf16_split",
                    "moe_aux_loss",
                    "rope",
                    "mla_qk",
                    "score_scale",
                    "mla_kv",
                    "residual_sum_and_norm",
                ]
            )
        )

    def __init__(self, config: Config):
        super().__init__(config)

    @classmethod
    def _register_optimizer_hooks(
        cls, optimizers, model_parts, parallelism_context
    ) -> None:
        from torchtitan.models.common.aux_loss import register_aux_loss_zero_hook
        from torchtitan.models.common.moe import register_moe_load_balancing_hook

        register_moe_load_balancing_hook(optimizers, model_parts, parallelism_context)
        register_aux_loss_zero_hook(optimizers, model_parts, parallelism_context)
