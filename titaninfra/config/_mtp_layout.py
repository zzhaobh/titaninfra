"""Lightweight predictor declarations for the model factories. No runtime imports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NamedTuple

from ._decoder import DecoderShape, v4_matrix_layout

if TYPE_CHECKING:
    from .model import ModelConfig


class PredictionLayout(NamedTuple):
    decoder: DecoderShape
    block: Literal["routed_tail", "hybrid_full_attention"]


def detached_draft(model: ModelConfig) -> bool:
    """The separate draft reader verifies the Mini decoder and its own checkpoint."""
    return model.name == "inkling2_loop/Mini"


def prediction_layout(model: ModelConfig, base: DecoderShape | None) -> PredictionLayout:
    """Resolve the exact factory variant. Similar sizes alone cannot establish a predictor."""
    flavor = model.flavor.removesuffix("_titaninfra")
    if model.family == "deepseek_v3":
        # V2 derivatives in this registry ship no prediction weights.
        # MLA uses separate QK and V dimensions.
        if flavor == "debugmodel":
            return PredictionLayout(DecoderShape(6, 256, 16, None, None, 8, 3), "routed_tail")
        if flavor == "671B":
            return PredictionLayout(DecoderShape(61, 7168, 128, None, None, 256, 8), "routed_tail")
    elif model.family == "deepseek_v4":
        # Compressed and sliding variants share geometry. Each factory keeps
        # its own attention and expert schedule when constructing the block.
        if flavor in ("debugmodel", "debugmodel-p3", "debugmodel-p3-gather", "debugmodel-p3-32k"):
            return PredictionLayout(DecoderShape(6, 256, 4, None, 64, 8, 3), "routed_tail")
        if flavor in ("16B", "16B-csa"):
            return PredictionLayout(DecoderShape(27, 2048, 16, None, 512, 64, 6), "routed_tail")
        if shape := v4_matrix_layout(model):
            return PredictionLayout(
                DecoderShape(
                    len(shape.compression), shape.dim, shape.heads, None, shape.head_dim, shape.experts, shape.top_k
                ),
                "routed_tail",
            )
    elif model.family == "qwen3_5":
        # The predictor copies the final full-attention block of these hybrid
        # stacks. The worker rechecks that block and the actual HF embedding tie.
        if base is None or flavor not in (
            "debugmodel", "debugmodel_moe", "0.8B", "2B", "4B", "9B", "27B", "35B-A3B", "122B-A10B", "397B-A17B"
        ):
            raise ValueError(f"Unknown Qwen3.5 mtp flavor: {model.name!r}")
        tied = flavor in ("0.8B", "2B", "4B")
        return PredictionLayout(base._replace(tied=tied), "hybrid_full_attention")
    raise ValueError(f"mtp requires a model with trainable prediction heads, got {model.name!r}")
