# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import spmd_types as spmd
import torch
import torch_remat as remat
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import MeshAxisName, ParallelismContext
from torchtitan.distributed.spmd_types import (
    spmd_dense_sp_enabled,
    spmd_mesh_group,
)
from torchtitan.models.common.attention import (
    AttentionMetadataMap,
    FlexAttentionMetadata,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.decoder import TransformerBlock
from torchtitan.models.common.linear import Linear, maybe_gather_tp_input
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.mtp import MTPDecoder as TorchTitanMTPDecoder
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.norm import residual_sum_and_norm

from titaninfra.speculative.builtin import MTPCrossEntropyLoss as MTPCrossEntropyLoss
from titaninfra.speculative.builtin import preprocess_mtp_inputs, roll_mtp_sequence


def get_mtp_token_counts(
    *,
    target_mask: torch.Tensor,
    positions: torch.Tensor,
    padding_mask: torch.Tensor,
    num_mtp_layers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return loss-token and routed-token counts for the main and MTP depths."""
    loss_token_counts = [target_mask.sum()]
    routing_token_counts = [(~padding_mask).sum()]
    for depth in range(1, num_mtp_layers + 1):
        shifted_target_mask = roll_mtp_sequence(
            target_mask,
            shift=depth,
            positions=positions,
            padding_mask=padding_mask,
            fill_value=False,
        )
        assert isinstance(shifted_target_mask, torch.Tensor)
        _, routing_mask = roll_mtp_sequence(
            padding_mask,
            shift=depth,
            positions=positions,
            padding_mask=padding_mask,
            fill_value=True,
            return_valid_mask=True,
        )
        loss_token_counts.append(shifted_target_mask.sum())
        routing_token_counts.append(routing_mask.sum())
    return torch.stack(loss_token_counts), torch.stack(routing_token_counts)


class MTPTransformerBlock(TransformerBlock):
    """Generic MTP block for decoder-only transformer models.

    The block implements the DeepSeek-V3 style fusion:

    ``eh_proj(cat(enorm(shifted_embedding), hnorm(previous_hidden)))``

    followed by one regular transformer block.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        enorm: RMSNorm.Config
        hnorm: RMSNorm.Config
        eh_proj: Linear.Config
        mtp_norm: RMSNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.enorm = config.enorm.build()
        self.hnorm = config.hnorm.build()
        self.eh_proj = config.eh_proj.build()
        self.mtp_norm = config.mtp_norm.build()

        self.feed_forward = config.feed_forward.build()

    def forward(
        self,
        mtp_input_embed: torch.Tensor,
        prev_embed: torch.Tensor,
        mtp_input_valid_mask: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata | None,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mtp_padding_mask_T = ~mtp_input_valid_mask
        if padding_mask is not None:
            mtp_padding_mask_T = mtp_padding_mask_T | padding_mask
        # Under SP, prev_embed already arrives Shard(0) from the preceding
        # decoder or MTP block, while the validity mask arrives replicated.
        # The old module boundary implicitly sharded only this mask; do that
        # explicitly here. The MoE owns padding-mask sharding for its branch.
        local_mtp_input_valid_mask_T = self._maybe_shard_mtp_valid_mask_across_tp(
            mtp_input_valid_mask
        )
        prev_embed = prev_embed * local_mtp_input_valid_mask_T.unsqueeze(-1).to(
            dtype=prev_embed.dtype
        )
        h = self.eh_proj(
            torch.cat([self.enorm(mtp_input_embed), self.hnorm(prev_embed)], dim=-1)
        )
        # Bare residual additions read the projection and both sublayer outputs.
        remat.recompute_needs_tensor(h)
        attn_out = self.attention(self.attention_norm(h), attention_metadata, positions)
        remat.recompute_needs_tensor(attn_out)
        h, ffn_input = residual_sum_and_norm(h, attn_out, self.ffn_norm)
        if isinstance(self.feed_forward, MoE):
            ffn_out = self.feed_forward(
                ffn_input,
                padding_mask_T=mtp_padding_mask_T,
                aux_loss_denominator=aux_loss_denominator,
            )
        else:
            ffn_out = self.feed_forward(ffn_input)
        remat.recompute_needs_tensor(ffn_out)
        h = h + ffn_out
        return h, maybe_gather_tp_input(self.mtp_norm, self.mtp_norm(h))

    def _maybe_shard_mtp_valid_mask_across_tp(
        self, mtp_input_valid_mask_T: torch.Tensor
    ) -> torch.Tensor:
        """Shard the validity mask to match sequence-parallel MTP activations."""
        if not spmd_dense_sp_enabled():
            return mtp_input_valid_mask_T
        tp_group = spmd_mesh_group(MeshAxisName.TP)
        if tp_group is None:
            return mtp_input_valid_mask_T
        return spmd.redistribute(
            mtp_input_valid_mask_T,
            tp_group,
            src=spmd.R,
            dst=spmd.S(0),
            backward_options={"op_dtype": mtp_input_valid_mask_T.dtype},
        )


# Qwen3.5 and V3 share the same predictor. Keep both public names on one class.
DeepSeekV3MTPBlock = MTPTransformerBlock


class MTPDecoder(TorchTitanMTPDecoder):
    """Use the pinned FSDP and rematerialization lifecycle for prediction layers."""

    @dataclass(kw_only=True, slots=True)
    class Config(TorchTitanMTPDecoder.Config):
        mtp_layers: list[MTPTransformerBlock.Config] = field(default_factory=list)

    def __init__(self, config: Config):
        if not all(isinstance(layer, MTPTransformerBlock.Config) for layer in config.mtp_layers):
            raise ValueError("MTPDecoder requires MTPTransformerBlock.Config layers")
        super().__init__(config)
        if not config.mtp_layers:
            # Preserve the original headless model's attribute and module tree.
            del self.mtp_layers
            self.mtp_layers = None

    def preprocess_inputs(
        self,
        input_dict: dict[str, Any],
        *,
        parallelism_context: ParallelismContext,
        parallelism: ParallelismConfig,
        max_num_documents: int | None = None,
        global_routing_token_counts: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[
        torch.Tensor | tuple[torch.Tensor, ...],
        torch.Tensor | tuple[torch.Tensor, ...],
        dict[str, Any],
        dict[str, Any],
    ]:
        return preprocess_mtp_inputs(
            self,
            input_dict,
            parallelism_context=parallelism_context,
            parallelism=parallelism,
            max_num_documents=max_num_documents,
            global_routing_token_counts=global_routing_token_counts,
            **kwargs,
        )

    def _embed_mtp_main_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Allow multimodal decoders to attach vision work only to the main stream."""
        return self.tok_embeddings(tokens)

    def _mtp_seed_hidden(self, before_norm: torch.Tensor, normalized: torch.Tensor) -> torch.Tensor:
        """V3 seeds the predictor from the final transformer residual stream."""
        return before_norm

    def _forward_layers(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None,
        attention_metadata: AttentionMetadataMap | None,
        *,
        padding_mask: torch.Tensor | None,
        aux_loss_denominators: torch.Tensor | None,
    ) -> torch.Tensor:
        """Embed ``tokens`` and run the main decoder layers.

        Returns the hidden state before the final norm. On a later PP stage,
        ``tokens`` is already the previous stage's hidden state.
        """
        h = self._embed_mtp_main_tokens(tokens) if self.tok_embeddings is not None else tokens
        with spmd.no_typecheck():
            main_aux_loss_denominator = (
                None if aux_loss_denominators is None else aux_loss_denominators[0]
            )
        for layer in self.layers.values():
            layer_attention_metadata = (
                None
                if attention_metadata is None
                else attention_metadata.get(type(layer.attention.inner_attention))
            )
            h = layer(
                h,
                layer_attention_metadata,
                positions,
                padding_mask=padding_mask,
                aux_loss_denominator=main_aux_loss_denominator,
            )
        return h

    def forward(
        self,
        tokens: torch.Tensor | tuple[torch.Tensor, ...],
        positions: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        mtp_input_valid_masks: tuple[torch.Tensor, ...] | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        # Reference-policy scoring needs just the main branch of an enabled model.
        if self.mtp_layers is None or (isinstance(tokens, torch.Tensor) and mtp_input_valid_masks is None):
            if not isinstance(tokens, torch.Tensor):
                raise ValueError("A decoder without MTP expects one token tensor.")
            return super().forward(
                tokens,
                positions,
                attention_metadata,
                padding_mask=padding_mask,
                aux_loss_denominators=aux_loss_denominators,
            )
        if self.tok_embeddings is None:
            raise ValueError("MTP decoder forward requires token embeddings.")
        if not isinstance(tokens, tuple) or len(tokens) != len(self.mtp_layers) + 1:
            raise ValueError(
                "MTP decoder requires one main token tensor and one prepared "
                "token tensor per MTP layer."
            )
        if mtp_input_valid_masks is None or len(mtp_input_valid_masks) != len(
            self.mtp_layers
        ):
            raise ValueError("MTP decoder requires one validity mask per MTP layer.")

        main_tokens, *mtp_input_tokens = tokens

        if (
            aux_loss_denominators is not None
            and aux_loss_denominators.numel() != len(self.mtp_layers) + 1
        ):
            raise ValueError("Expected one aux-loss denominator per MTP objective.")
        before_norm = self._forward_layers(
            main_tokens,
            positions,
            attention_metadata,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
        )
        h = self._pre_lm_head_norm_and_gather(before_norm)
        prev_depth_hidden = self._mtp_seed_hidden(before_norm, h)

        mtp_outputs = []
        for depth, (layer, depth_tokens, mtp_input_valid_mask) in enumerate(
            zip(
                self.mtp_layers,
                mtp_input_tokens,
                mtp_input_valid_masks,
                strict=True,
            ),
            1,
        ):
            mtp_input_embed = self.tok_embeddings(depth_tokens)
            layer_attention_metadata = (
                None
                if attention_metadata is None
                else attention_metadata.get(type(layer.attention.inner_attention))
            )
            with spmd.no_typecheck():
                aux_loss_denominator = (
                    None
                    if aux_loss_denominators is None
                    else aux_loss_denominators[depth]
                )
            prev_depth_hidden, mtp_output = layer(
                mtp_input_embed,
                prev_depth_hidden,
                mtp_input_valid_mask,
                layer_attention_metadata,
                positions,
                padding_mask=padding_mask,
                aux_loss_denominator=aux_loss_denominator,
            )
            mtp_outputs.append(mtp_output)

        outputs = (h, *mtp_outputs)
        if self._skip_lm_head or self.lm_head is None:
            return outputs
        # Run the shared projection once to avoid FSDP gathering it per depth.
        return self.lm_head(torch.cat(outputs)).split(outputs[0].shape[0])
