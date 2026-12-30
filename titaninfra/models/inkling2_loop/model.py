# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Self

import torch
import torch_remat as remat
from torch import nn
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.local_compile import LocalCompileConfig, local_compile
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.spmd_types import annotate_input_spmd_types, spmd_local_context
from torchtitan.models.base.model import FlopsEstimator
from torchtitan.models.base.module import Module, ModuleDict
from torchtitan.models.common.attention import (
    AttentionMetadataMap,
    FlexAttentionMetadata,
)
from torchtitan.models.common.attn_gym import causal_conv1d, require_attn_gym
from torchtitan.models.common.decoder import TransformerBlock
from torchtitan.models.common.flops import active_parameter_flops_per_token
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.moe import MoE, register_moe_load_balancing_hook
from torchtitan.models.common.multimodal import (
    MultimodalModel,
    add_zero_vision_dependency,
    build_dummy_vision_inputs,
    get_vision_positions,
    scatter_vision_embeds,
)
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.vision_encoder_sharding import multimodal_input_sharding

from titaninfra.config._inkling2 import Inkling2Loop as Inkling2Loop
from titaninfra.models._packed_attention import short_conv_offsets
from titaninfra.models.vision_training import INKLING2_VISION_LAYOUT

from .attention import Inkling2Attention, short_convolution
from .draft_taps import DraftTapFrame, begin_draft_tap_frame
from .moe import expert_activation
from .sharding import validate_parallelism
from .state_dict_adapter import Inkling2StateDictAdapter
from .vision_encoder import InklingVisionEncoder

if TYPE_CHECKING:
    from .route_health import InklingRouteHealth

# T = tokens, D = hidden width, B = residual blocks, Q = learned queries,
# G = message gate rank, V = output vocabulary.


def _normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


class Inkling2RMSNorm(RMSNorm):
    """Accept FP32 block-mix inputs with BF16 weights, as HF does."""

    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        pass

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        assert self.eps is not None
        return (self.weight * _normalize(input, self.eps)).to(input.dtype)


class Inkling2LMHead(Linear):
    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        softcap: float

    def __init__(self, config: Config):
        super().__init__(config)
        self.softcap = config.softcap

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # Chunked loss calls this module directly; it must see the same logits.
        logits_TV = super().forward(input).float()
        return self.softcap * torch.tanh(logits_TV / self.softcap)


@local_compile(
    "inkling2_block_mix",
    batch_invariant=True,
    dynamic=True,
    recompile_limit=64,
)
def _mix_blocks(
    query: torch.Tensor,
    partial_TD: torch.Tensor,
    *blocks: torch.Tensor,
    eps: float,
    observer=None,
) -> torch.Tensor:
    """Mix block snapshots and the current partial block at each token.

    blocks are normalized FP32 [T, D] snapshots; partial_TD is normalized here.
    """
    with torch.autocast(partial_TD.device.type, enabled=False):
        tokens, dim = partial_TD.shape
        normalized_partial_TD = _normalize(partial_TD, eps)
        states_TBD = torch.stack((*blocks, normalized_partial_TD), dim=1)
        if observer is not None:
            observer(("mix_normalized_partial", normalized_partial_TD))
        # Keep the original temporary lifetime even when no observer is attached.
        del normalized_partial_TD
        query_TQD = query.reshape(1, -1, dim).expand(tokens, -1, -1)
        scores_TQB = query_TQD @ states_TBD.transpose(1, 2)
        weights_TQB = (scores_TQB * dim**-0.5).softmax(-1)
        mixed_TQD = weights_TQB @ states_TBD
        if observer is not None:
            observer(
                ("mix_scores", scores_TQB),
                ("mix_softmax", weights_TQB),
            )
        return mixed_TQD


class Inkling2MessageGate(Module):
    """Mix one previous-pass message into a recurrent layer's input."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        down_proj: Linear.Config
        forget_gate_proj: Linear.Config
        message_gate_proj: Linear.Config
        eps: float = 1e-6

    def __init__(self, config: Config):
        super().__init__()
        self.down_proj = config.down_proj.build()
        self.forget_gate_proj = config.forget_gate_proj.build().float()
        self.message_gate_proj = config.message_gate_proj.build().float()
        self.eps = config.eps

    def forward(self, x_TD: torch.Tensor, message_TD: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat((_normalize(x_TD, self.eps), _normalize(message_TD, self.eps)), -1)
        gate_TG = self.down_proj(inputs.to(self.down_proj.weight.dtype))
        remat.recompute_needs_tensor(gate_TG)
        with torch.autocast(x_TD.device.type, enabled=False):
            gate_TG = gate_TG.float()
            forget_TD = self.forget_gate_proj(gate_TG)
            gain_TD = self.message_gate_proj(gate_TG)
            remat.recompute_needs_tensor(forget_TD, gain_TD)
            return (1 - forget_TD.tanh()) * x_TD.float() + gain_TD.tanh() * message_TD.float()


class Inkling2Block(TransformerBlock):
    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        attention: Inkling2Attention.Config  # pyrefly: ignore[bad-override]
        attention_norm: Inkling2RMSNorm.Config  # pyrefly: ignore[bad-override]
        ffn_norm: Inkling2RMSNorm.Config  # pyrefly: ignore[bad-override]
        feed_forward: MoE.Config  # pyrefly: ignore[bad-override]
        layer_idx: int
        block_size: int
        conv_kernel_size: int
        message_gate: Inkling2MessageGate.Config | None = None

        def __post_init__(self) -> None:
            if self.block_size < 1 or self.conv_kernel_size < 1:
                raise ValueError("block_size and conv_kernel_size must be positive")
            if self.feed_forward.routed_experts.activation_fn != expert_activation():
                raise ValueError("Inkling 2 experts require SiTU-GLU with the checkpoint's gate and up soft-caps")

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.feed_forward = config.feed_forward.build()
        self.message_gates = (
            ModuleDict({stream: config.message_gate.build() for stream in ("q", "k", "v", "mlp")})
            if config.message_gate is not None
            else None
        )
        self.is_boundary = config.layer_idx % config.block_size == 0
        self.eps = config.attention_norm.eps
        dim = config.attention_norm.normalized_shape
        full = config.attention.inner_attention.is_full_attention
        self.k_norm = config.attention_norm.build() if full else None
        self.v_norm = config.attention_norm.build() if full else None
        self.attn_query = (
            nn.Parameter(torch.empty((3, dim) if full else (dim,), dtype=torch.float32))
            if config.layer_idx > 0
            else None
        )
        self.mlp_query = nn.Parameter(torch.empty(dim, dtype=torch.float32))
        self.attention_conv = nn.Parameter(torch.empty(dim, 1, config.conv_kernel_size, dtype=torch.float32))
        self.ffn_conv = nn.Parameter(torch.empty_like(self.attention_conv))

    def forward(
        self,
        x_TD: torch.Tensor,
        *blocks: torch.Tensor,
        positions_T: torch.Tensor,
        attention_metadata: AttentionMetadataMap,
        conv_cu_seqlens: torch.Tensor | None,
        messages_TQD: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Return the layer output followed by the block snapshots.

        Snapshots pass in and out as flat tensors: torch_remat rejects nested
        outputs, and only positional tensors reach saved-tensor hooks such as
        block-input offload.
        """
        q_TD = k_TD = v_TD = x_TD
        if self.attn_query is not None:
            sources_TQD = _mix_blocks(
                self.attn_query,
                x_TD,
                *blocks,
                eps=self.eps,
            )
            if self.k_norm is None:
                q_TD = k_TD = v_TD = sources_TQD[:, 0]
            else:
                q_TD, k_TD, v_TD = sources_TQD.unbind(1)

        if messages_TQD is not None:
            assert self.message_gates is not None
            q_TD = self.message_gates["q"](q_TD, messages_TQD[:, 0])
            k_TD = self.message_gates["k"](k_TD, messages_TQD[:, 1])
            v_TD = self.message_gates["v"](v_TD, messages_TQD[:, 2])
        q_TD = self.attention_norm(q_TD).to(x_TD.dtype)
        if self.k_norm is not None:
            assert self.v_norm is not None
            k_TD = self.k_norm(k_TD).to(x_TD.dtype)
            v_TD = self.v_norm(v_TD).to(x_TD.dtype)
        elif messages_TQD is not None:
            k_TD = self.attention_norm(k_TD).to(x_TD.dtype)
            v_TD = self.attention_norm(v_TD).to(x_TD.dtype)
        else:
            k_TD = v_TD = q_TD
        attention_mask = attention_metadata[type(self.attention.inner_attention)]
        assert isinstance(attention_mask, FlexAttentionMetadata)
        attn_TD = self.attention(
            q_TD, k_TD, v_TD, positions_T, attention_mask, conv_cu_seqlens=conv_cu_seqlens
        )
        partial_TD = short_convolution(
            attn_TD, self.attention_conv, positions_T, cu_seqlens=conv_cu_seqlens
        ).float()
        observe_mix = None
        if self.is_boundary:
            # Reusing the FP32 snapshot also accumulates its mix gradients in FP32.
            blocks = (*blocks, _normalize(x_TD, self.eps))
            if self.attn_query is None:
                observe_mix = getattr(self, "_titaninfra_first_mix_observer", None)
                if observe_mix is not None:
                    observe_mix(
                        ("mix_input", x_TD),
                        ("attention_conv_weight", self.attention_conv),
                        ("attention_conv_partial", partial_TD),
                        ("mix_block0", blocks[-1]),
                        ("mlp_query_weight", self.mlp_query),
                    )
        else:
            partial_TD = partial_TD + x_TD.float()
        mlp_TD = _mix_blocks(
            self.mlp_query,
            partial_TD,
            *blocks,
            eps=self.eps,
            observer=observe_mix,
        )[:, 0]
        if messages_TQD is not None:
            assert self.message_gates is not None
            mlp_TD = self.message_gates["mlp"](mlp_TD, messages_TQD[:, 3])
        mlp_TD = self.feed_forward(
            self.ffn_norm(mlp_TD).to(x_TD.dtype),
            padding_mask_T=padding_mask,
            aux_loss_denominator=aux_loss_denominator,
        )
        mlp_TD = short_convolution(mlp_TD, self.ffn_conv, positions_T, cu_seqlens=conv_cu_seqlens)
        return (partial_TD + mlp_TD.float()).to(x_TD.dtype), *blocks


class Inkling2Mini(MultimodalModel):
    state_dict_adapter_cls = Inkling2StateDictAdapter
    multimodal_encoder_fqns = ("vision_encoder",)
    vision_parameter_layout = INKLING2_VISION_LAYOUT

    def parallelize(
        self, *, parallelism_context: ParallelismContext, parallelism: ParallelismConfig, **kwargs: Any
    ) -> Self:
        validate_parallelism(parallelism, self.config.layers[0].feed_forward.num_experts)
        return super().parallelize(parallelism_context=parallelism_context, parallelism=parallelism, **kwargs)

    def pipeline(self, **kwargs: Any):
        raise ValueError("Inkling 2 does not support pipeline parallelism.")

    @dataclass(kw_only=True, slots=True)
    class Config(MultimodalModel.Config):
        layers: list[Inkling2Block.Config]  # pyrefly: ignore[bad-override]
        embed_norm: Inkling2RMSNorm.Config
        lm_head: Inkling2LMHead.Config  # pyrefly: ignore[bad-override]
        loop: Inkling2Loop
        reference_revision: str | None = None
        vision_encoder: InklingVisionEncoder.Config
        image_token_id: int
        preserve_dtype_params: tuple[str, ...] = ("final_query", "message_query")
        local_compile: LocalCompileConfig = field(
            default_factory=lambda: LocalCompileConfig(
                regions=["loss", "fused_binary_activation", "inkling2_block_mix"]
            )
        )

        def __post_init__(self) -> None:
            MultimodalModel.Config.__post_init__(self)
            loop = self.loop
            if not 0 < loop.start < loop.end <= len(self.layers) or loop.passes != 3:
                raise ValueError("Inkling 2 Mini needs a nonempty recurrent core and three passes")
            if (
                not isinstance(self.norm, Inkling2RMSNorm.Config)
                or not isinstance(self.embed_norm, Inkling2RMSNorm.Config)
                or self.embed_norm.eps != self.norm.eps
            ):
                raise ValueError("Inkling 2 requires matching FP32 RMS normalization at input and output")
            for i, layer in enumerate(self.layers):
                norms = (layer.attention_norm, layer.ffn_norm)
                matching = all(isinstance(norm, Inkling2RMSNorm.Config) and norm.eps == self.norm.eps for norm in norms)
                if not matching or (layer.message_gate is not None and layer.message_gate.eps != self.norm.eps):
                    raise ValueError(f"Inkling 2 layers.{i} requires the same FP32 RMS normalization and epsilon")
                top_k = layer.feed_forward.router.top_k
                if top_k != layer.feed_forward.routed_experts.token_dispatcher.top_k or (
                    self.reference_revision and top_k != 8
                ):
                    raise ValueError("Inkling 2 Mini requires matching router and dispatcher top_k=8")
                if (layer.message_gate is not None) != (loop.start <= i < loop.end):
                    raise ValueError("Only layers in the recurrent core require message gates")
            block_size = self.layers[loop.start].block_size
            if loop.start % block_size or loop.end % block_size:
                raise ValueError("The recurrent core must start and end on residual block boundaries")

        @property
        def effective_layers(self) -> int:
            return len(self.layers) + (self.loop.end - self.loop.start) * (self.loop.passes - 1)

        def validate_training_config(self, *, seq_len: int | None, attn_backend: str, enable_compile: bool) -> None:
            if seq_len is not None and not 1 <= seq_len <= self.max_context_length:
                raise ValueError(f"seq_len must be in [1, {self.max_context_length}]")
            if attn_backend != "flex":
                raise ValueError("Inkling 2 requires flex attention")
            if not enable_compile:
                self.local_compile = LocalCompileConfig()
            layer = self.layers[self.loop.start]
            assert layer.message_gate is not None
            logging.getLogger(__name__).info(
                "Inkling2 physical=%d effective=%d loop=%s gate_rank=%d block_size=%d reference_revision=%s",
                len(self.layers),
                self.effective_layers,
                self.loop,
                layer.message_gate.down_proj.out_features,
                layer.block_size,
                self.reference_revision,
            )

        def validate_text_config(self, text_config: Mapping[str, Any]) -> None:
            raw = text_config.get("loop_config") or {}
            if raw.get("is_varloop", False) is not False or text_config.get("is_varloop", False) is not False:
                raise ValueError("Inkling 2 Mini requires is_varloop=false")
            layer = self.layers[self.loop.start]
            assert layer.message_gate is not None
            for raw_key, key, expected in (
                ("core_start", "loop_layer_index_start", self.loop.start),
                ("core_end", "loop_layer_index_end", self.loop.end),
                ("num_passes", "loop_num_passes", self.loop.passes),
                ("gate_rank", "loop_gate_rank", layer.message_gate.down_proj.out_features),
            ):
                if raw.get(raw_key, text_config.get(key)) != expected or text_config.get(key, expected) != expected:
                    raise ValueError(f"Expected loop_config.{raw_key} / {key} = {expected}")
            activation = expert_activation()
            for key, expected in (
                ("num_hidden_layers", len(self.layers)),
                ("n_layers_per_attn_res_block", layer.block_size),
                ("num_experts_per_tok", layer.feed_forward.router.top_k),
                ("rms_norm_eps", self.norm.eps),
                ("mlp_gate_softcap", activation.beta),
                ("mlp_up_softcap", activation.linear_beta),
                ("final_logit_softcapping", self.lm_head.softcap),
            ):
                if text_config.get(key, expected) != expected:
                    raise ValueError(f"Expected {key} = {expected}")

        def build_flops_estimator(
            self,
            model: Module,
            *,
            seq_len: int,
            excluded_submodules: tuple[Module | None, ...] = (),
        ) -> FlopsEstimator:
            assert isinstance(model, Inkling2Mini)
            first_pass = MultimodalModel.Config.build_flops_estimator(
                self,
                model,
                seq_len=seq_len,
                excluded_submodules=excluded_submodules,
            )
            loop = self.loop
            repeated = 0
            # The base estimate counts every gate once. Gates are used on all
            # passes except the first; all remaining core weights run every pass.
            gate_flops = 0 if model in excluded_submodules else 6 * model.message_query.numel()
            for i in range(loop.start, loop.end):
                block = model.layers[str(i)]
                assert isinstance(block, Inkling2Block) and block.message_gates is not None
                repeated += active_parameter_flops_per_token(
                    block,
                    excluded_submodules=(*excluded_submodules, block.message_gates),
                )
                gate_flops += active_parameter_flops_per_token(
                    block.message_gates, excluded_submodules=excluded_submodules
                )
            extra = repeated * (loop.passes - 1) + gate_flops * (loop.passes - 2)
            core_attentions = [c.attention for c in self.layers[loop.start : loop.end]]

            def estimate(batch: Mapping[str, Any]) -> int:
                positions_T = batch["positions"][~batch["padding_mask"]]
                attention = sum(config.flops(positions_T) for config in core_attentions)
                return first_pass(batch) + extra * positions_T.numel() + (loop.passes - 1) * attention

            return estimate

    def __init__(self, config: Config):
        if torch.cuda.is_available():
            require_attn_gym(causal_conv1d)
        super().__init__(config)
        self.vision_encoder = config.vision_encoder.build()
        self.embed_norm = config.embed_norm.build()
        self.eps = config.embed_norm.eps
        self.final_query = nn.Parameter(torch.empty(config.dim, dtype=torch.float32))

        self.loop = config.loop
        self.message_query = nn.Parameter(
            torch.empty(self.loop.end - self.loop.start, 4, config.dim, dtype=torch.float32)
        )

    def _run_layers(
        self,
        h_TD: torch.Tensor,
        positions_T: torch.Tensor,
        padding_mask: torch.Tensor | None,
        denominator: torch.Tensor | None,
        attention_metadata: AttentionMetadataMap,
        draft_taps: DraftTapFrame | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        loop = self.loop
        kwargs = {
            # Compute once before entering the recurrent core, including draft training.
            "conv_cu_seqlens": (
                short_conv_offsets(positions_T, padding_mask, self.config.max_context_length) if h_TD.is_cuda else None
            ),
            "padding_mask": padding_mask,
            "aux_loss_denominator": denominator,
            "attention_metadata": attention_metadata,
        }
        blocks: list[torch.Tensor] = []
        for i in range(loop.start):
            if draft_taps is not None:
                draft_taps.record(i, h_TD)
            h_TD, *blocks = self.layers[str(i)](h_TD, *blocks, positions_T=positions_T, **kwargs)
        prelude_TD, prelude_blocks = h_TD, blocks
        for loop_pass in range(loop.passes):
            # The first block appended in the core is the shared prelude, not
            # a message. Only completed core blocks and its final partial recur.
            message_blocks = blocks[len(prelude_blocks) + 1 :]
            message_partial_TD = h_TD
            h_TD, blocks = prelude_TD, prelude_blocks
            for i in range(loop.start, loop.end):
                if draft_taps is not None:
                    visit = i + loop_pass * (loop.end - loop.start)
                    # The serving ABI captures the partial before the visit and
                    # after any prelude reset, not the mixed attention inputs.
                    draft_taps.record(visit, h_TD)
                messages_TQD = (
                    _mix_blocks(
                        self.message_query[i - loop.start],
                        message_partial_TD,
                        *message_blocks,
                        eps=self.eps,
                    )
                    if loop_pass
                    else None
                )
                h_TD, *blocks = self.layers[str(i)](
                    h_TD,
                    *blocks,
                    positions_T=positions_T,
                    messages_TQD=messages_TQD,
                    **kwargs,
                )
        for i in range(loop.end, len(self.layers)):
            h_TD, *blocks = self.layers[str(i)](h_TD, *blocks, positions_T=positions_T, **kwargs)
        return h_TD, blocks

    def forward_embeddings(
        self,
        h: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if positions is None:
            raise ValueError("Inkling 2 requires positions within each packed document.")
        if attention_metadata is None:
            raise ValueError("Inkling 2 requires packed-document attention metadata.")
        draft_taps = begin_draft_tap_frame(self, h, positions, padding_mask)
        h_TD, blocks = self._run_layers(
            h,
            positions,
            padding_mask,
            None if aux_loss_denominators is None else aux_loss_denominators[0],
            attention_metadata,
            draft_taps,
        )
        final_TD = _mix_blocks(
            self.final_query,
            h_TD,
            *blocks,
            eps=self.eps,
        )[:, 0]
        final_TD = self._pre_lm_head_norm_and_gather(final_TD).to(h_TD.dtype)
        if draft_taps is not None:
            draft_taps.finish(final_TD)
        return final_TD if self._skip_lm_head else self.lm_head(final_TD)

    @classmethod
    def _register_optimizer_hooks(cls, optimizers, model_parts, parallelism_context) -> None:
        register_moe_load_balancing_hook(optimizers, model_parts, parallelism_context)

    def build_local_route_health(
        self, *, parallel_dims: ParallelismContext | None, loop_drift: bool
    ) -> "InklingRouteHealth":
        """Bind whole-model hooks only when route diagnostics are enabled."""
        if any(getattr(parallel_dims, f"{axis}_enabled", False) for axis in ("tp", "cp", "pp")):
            raise ValueError("Inkling route health requires TP1, CP1 and PP1")
        from .route_health import InklingRouteHealth

        return InklingRouteHealth(self, loop_drift=loop_drift)

    def preprocess_inputs(self, input_dict, *, parallelism_context, **kwargs):
        layout = multimodal_input_sharding()
        vision = {k: input_dict.pop(k) for k in layout if k in input_dict}
        inputs, labels, model_kwargs, loss_kwargs = super().preprocess_inputs(
            input_dict, parallelism_context=parallelism_context, **kwargs
        )
        if vision:
            model_kwargs.update(annotate_input_spmd_types(parallelism_context, vision, layout))
        return inputs, labels, model_kwargs, loss_kwargs

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        *,
        pixel_values: torch.Tensor | None = None,
        grid_thw: torch.Tensor | None = None,
        special_tokens: dict[str, int] | None = None,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (pixel_values is None) != (grid_thw is None):
            raise ValueError("pixel_values and grid_thw must be provided together")
        image_id = self.config.image_token_id
        if special_tokens is not None and special_tokens.get("image_id") != image_id:
            raise ValueError(f"Expected image_id={image_id}")
        if pixel_values is None and (tokens == image_id).any():
            raise ValueError("Image placeholder without pixel_values")
        h = self.embed_norm(self.tok_embeddings(tokens))
        with spmd_local_context("dp"):
            if pixel_values is not None:
                spans = get_vision_positions(tokens, grid_thw.prod(-1), image_id)
                features = self.vision_encoder(pixel_values, grid_thw=grid_thw)
                h = scatter_vision_embeds(h, vision_embeds=features, vision_positions=spans)
            elif special_tokens is not None:
                # Text-only ranks in a mixed batch must also participate in the vision FSDP collectives.
                pixels, grid = build_dummy_vision_inputs(patch_dim=4800, grid_thw=(1, 1, 1), device=h.device)
                features = self.vision_encoder(pixels.view(1, 40, 40, 3), grid_thw=grid)
                h = add_zero_vision_dependency(h, features)
        return self.forward_embeddings(
            h, positions, attention_metadata, padding_mask=padding_mask, aux_loss_denominators=aux_loss_denominators
        )
