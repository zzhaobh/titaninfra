"""CPU-only facts shared by configuration validation, planning and worker checks.

A known geometry does not imply an optimizer, loader or region implementation.
These facts come from the model adapters and never from recipe overrides.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NamedTuple

from ._inkling2 import MODEL_FLAVORS
from ._pipeline import KIMI_VL_A3B_NUM_EXPERTS

if TYPE_CHECKING:
    from .model import ModelConfig


class DecoderShape(NamedTuple):
    layers: int
    dim: int
    heads: int
    kv_heads: int | None
    head_dim: int | None
    experts: int = 0
    top_k: int | None = None
    tied: bool = False
    ffn: int = 0


# These local factories import the runtime stack. Keep just the dimensions
# needed for arithmetic here. The planner derives physical layouts separately.
_QWEN3 = {
    "debugmodel": DecoderShape(8, 256, 16, 8, 128, tied=True, ffn=3072),
    "0.6B": DecoderShape(28, 1024, 16, 8, 128, tied=True, ffn=3072),
    "1.7B": DecoderShape(28, 2048, 16, 8, 128, tied=True, ffn=6144),
    "4B": DecoderShape(36, 2560, 32, 8, 128, tied=True, ffn=9728),
    "8B": DecoderShape(36, 4096, 32, 8, 128, ffn=12288),
    "14B": DecoderShape(40, 5120, 40, 8, 128, ffn=17408),
    "32B": DecoderShape(64, 5120, 64, 8, 128, ffn=25600),
    "debugmodel_moe": DecoderShape(8, 256, 16, 8, 128, 64, 8, ffn=768),
    "30B-A3B": DecoderShape(48, 2048, 32, 4, 128, 128, 8, ffn=768),
    "235B-A22B": DecoderShape(94, 4096, 64, 4, 128, 128, 8, ffn=1536),
}
_QWEN35 = {
    "debugmodel": DecoderShape(8, 256, 4, 2, 64),
    "debugmodel_moe": DecoderShape(4, 256, 4, 2, 64, 8, 2),
    "0.8B": DecoderShape(24, 1024, 8, 2, 256),
    "2B": DecoderShape(24, 2048, 8, 2, 256),
    "4B": DecoderShape(32, 2560, 16, 4, 256),
    "9B": DecoderShape(32, 4096, 16, 4, 256),
    "27B": DecoderShape(64, 5120, 24, 4, 256),
    "35B-A3B": DecoderShape(40, 2048, 16, 2, 256, 256, 8),
    "122B-A10B": DecoderShape(48, 3072, 32, 2, 256, 256, 8),
    "397B-A17B": DecoderShape(60, 4096, 32, 2, 256, 512, 10),
}
# Moonlight MLA has separate QK/V widths and a latent KV projection.
_KIMI_VL = DecoderShape(27, 2048, 16, None, None, KIMI_VL_A3B_NUM_EXPERTS, 6)


def decoder_shape(model: ModelConfig) -> DecoderShape | None:
    """Return the base decoder geometry. Unknown factories still need worker inspection."""
    family, flavor = model.family, model.flavor.removesuffix("_titaninfra")
    if family == "inkling2_loop":
        mini = MODEL_FLAVORS.get(flavor)
        if mini is not None:
            return DecoderShape(
                mini.num_layers,
                mini.dim,
                mini.num_heads,
                mini.num_kv_heads,
                mini.head_dim,
                mini.num_experts,
                mini.top_k,
            )
    elif family == "qwen3":
        return _QWEN3.get(flavor)
    elif family == "qwen3_5":
        return _QWEN35.get(flavor)
    elif model.name == "kimi_k2_7/Kimi-VL-A3B" or (family == "kimi_vl" and flavor == "A3B"):
        return _KIMI_VL
    return None


class ExpertLayout(NamedTuple):
    """Each of these Grain adapters has uniform routed feed-forward blocks."""

    adapter: Literal["qwen3", "gpt_oss"]
    layers: int
    experts: int
    top_k: int

    def verify(self, *, layer_count: int, routers: tuple[tuple[int, int], ...]) -> None:
        if layer_count != self.layers or len(routers) != self.layers:
            raise ValueError(
                f"Grain expected {self.layers} routed layers, got {len(routers)} routers in {layer_count} layers."
            )
        for index, actual in enumerate(routers):
            if actual != (self.experts, self.top_k):
                raise ValueError(
                    f"Grain layers.{index} expected (num_experts, top_k)=({self.experts}, {self.top_k}), got {actual}."
                )


def grain_expert_layout(model: ModelConfig) -> ExpertLayout | None:
    """Only adapters with a checked uniform layout can use the text MoE loader."""
    if model.name == "gpt_oss/20b_titaninfra":
        return ExpertLayout("gpt_oss", 24, 32, 4)
    if model.name == "qwen3/30B-A3B_titaninfra":
        shape = _QWEN3["30B-A3B"]
        assert shape.top_k is not None
        return ExpertLayout("qwen3", shape.layers, shape.experts, shape.top_k)
    return None


def dist_muon_layout(model: ModelConfig) -> Literal["loop", "mla_kda", "kimi_vl"] | None:
    """Identify the matrix adapter. The optimizer still verifies each logical matrix."""
    if getattr(model, "name", None) == "inkling2_loop/Mini":
        return "loop"
    if getattr(model, "name", None) == "kimi_k2_7/Kimi-VL-A3B":
        return "kimi_vl"
    if getattr(model, "family", None) == "kimi_k3":
        return "mla_kda"
    return None


def region_layout(model: ModelConfig) -> Literal["loop", "dense"] | None:
    """Region names also require matching modules in the transformed model spec."""
    if model.name == "inkling2_loop/Mini":
        return "loop"
    if model.family in ("qwen2_5", "qwen3", "llama3") and not model.is_moe_model():
        return "dense"
    return None
