"""CPU-only facts shared by configuration validation, planning and worker checks.

A known geometry does not imply an optimizer, loader or region implementation.
These facts come from the model adapters and never from recipe overrides.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple

from ._inkling2 import MODEL_FLAVORS, Inkling2Loop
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


class ReplayLayout(NamedTuple):
    """Validated wire layouts. A known decoder shape alone never enables R3."""

    decoder: DecoderShape
    first_router: int
    loop: Inkling2Loop | None = None


# The first physical column travels on the Kimi wire but has no MoE router.
KIMI_VL_REPLAY = ReplayLayout(_KIMI_VL, first_router=1)


@dataclass(frozen=True, slots=True)
class RLWorker:
    """Independent contracts checked on the managed RL worker, never inferred from one another."""

    weight_export: Literal["kimi_vl", "qwen3_chat"] | None = None
    replay: ReplayLayout | None = None
    vllm_moe_jit: Literal["flashinfer_trtllm"] | None = None
    qwen3_chat: bool = False


def rl_worker(model: ModelConfig) -> RLWorker:
    """Declare only verified wire formats, router visits and worker-side implementations.

    Adding an export alone must not authorize a renderer, replay or a JIT build.
    New workers need their own binding checks on the actual decoder and provider.
    """
    if model.name == "kimi_k2_7/Kimi-VL-A3B":
        return RLWorker(weight_export="kimi_vl", replay=KIMI_VL_REPLAY, vllm_moe_jit="flashinfer_trtllm")
    if model.name == "inkling2_loop/Mini":
        shape = decoder_shape(model)
        assert shape is not None
        return RLWorker(replay=ReplayLayout(shape, first_router=0, loop=MODEL_FLAVORS[model.flavor].loop))
    if model.name == "qwen3/0.6B":
        return RLWorker(weight_export="qwen3_chat", qwen3_chat=True)
    return RLWorker()


def rl_weight_export(model: ModelConfig) -> Literal["kimi_vl", "qwen3_chat"] | None:
    return rl_worker(model).weight_export


def replay_layout(model: ModelConfig) -> ReplayLayout | None:
    return rl_worker(model).replay


def muon_layer_lr_loop(model: ModelConfig) -> Inkling2Loop | None:
    """Layer LR needs verified parameter names and recurrent owners, independently of EP.

    Extend after checking disjoint group assignment and scheduled rates across restore.
    """
    if model.name == "inkling2_loop/Mini":
        return MODEL_FLAVORS["Mini"].loop
    return None


class ExpertLayout(NamedTuple):
    """Each of these Grain adapters has uniform routed feed-forward blocks."""

    adapter: Literal["qwen3", "gpt_oss", "parallel_moe"]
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
    if model.name == "gemma4/debugmodel":
        from ._model_manifest import GEMMA4_TOP_K

        return ExpertLayout("parallel_moe", 6, 16, GEMMA4_TOP_K["debugmodel"])
    if model.name in ("gpt_oss/20b", "gpt_oss/20b_titaninfra"):
        shape = _GPT_OSS["20b"]
        assert shape.top_k is not None
        return ExpertLayout("gpt_oss", shape.layers, shape.experts, shape.top_k)
    if model.name == "qwen3/30B-A3B_titaninfra":
        shape = _QWEN3["30B-A3B"]
        assert shape.top_k is not None
        return ExpertLayout("qwen3", shape.layers, shape.experts, shape.top_k)
    return None


# These adapters use TorchTitan GQA, stacked gate/up and (where present)
# grouped expert projections. Keep this declaration independent of decoder_shape:
# it does not extend planning, input, attention or replay support.
_QWEN2_5 = {
    "debugmodel": DecoderShape(8, 256, 16, 8, 128, ffn=3072),
    "7B-Instruct": DecoderShape(28, 3584, 28, 4, 128, ffn=18944),
    "32B-Instruct": DecoderShape(64, 5120, 40, 8, 128, ffn=27648),
}
_GPT_OSS = {
    "debugmodel": DecoderShape(4, 256, 64, 8, 64, 8, 4, ffn=2880),
    "20b": DecoderShape(24, 2880, 64, 8, 64, 32, 4, ffn=2880),
    "120b": DecoderShape(36, 2880, 64, 8, 64, 128, 4, ffn=2880),
}


def matrix_decoder_shape(model: ModelConfig) -> DecoderShape | None:
    """Declare text projection structure at the factory boundary, before runtime imports."""
    # Hybrid attention, MLA/KDA and vision factories need their own projection
    # boundaries. Add a text adapter here only after checking its linear axes.
    family = getattr(model, "family", None)
    flavor = getattr(model, "flavor", "").removesuffix("_titaninfra")
    if family == "qwen3":
        return _QWEN3.get(flavor)
    if family == "qwen2_5":
        return _QWEN2_5.get(flavor)
    if family == "gpt_oss":
        return _GPT_OSS.get(flavor)
    return None


class V4MatrixLayout(NamedTuple):
    """The released factories expose a different matrix inventory from the legacy debug and 16B layouts."""

    dim: int
    heads: int
    head_dim: int
    groups: int
    experts: int
    top_k: int
    hash_layers: int
    vocab: int
    compression: tuple[int, ...]

    def hash_routes(self) -> dict[str, int]:
        return {"layers": self.hash_layers, "vocab": self.vocab, "experts": self.experts, "top_k": self.top_k}


_V4_FLASH = V4MatrixLayout(4096, 64, 512, 8, 256, 6, 3, 129280, (0, 0) + (4, 128) * 20 + (4,))
_V4_PRO = V4MatrixLayout(7168, 128, 512, 16, 384, 6, 3, 129280, (128,) + (128, 4) * 30)
_V4_MATRICES = {
    "Flash": _V4_FLASH,
    "deepseek_v4_flash": _V4_FLASH,
    "Pro": _V4_PRO,
    "deepseek_v4_pro": _V4_PRO,
    "torchtitan_debugmodel": V4MatrixLayout(256, 16, 256, 2, 4, 3, 2, 2048, (0, 0, 4, 128)),
}


def v4_routes_match(routes: object) -> bool:
    return (
        isinstance(routes, dict)
        and all(type(value) is int for value in routes.values())
        and any(routes == layout.hash_routes() for layout in _V4_MATRICES.values())
    )


def v4_matrix_layout(model: ModelConfig) -> V4MatrixLayout | None:
    if getattr(model, "family", None) == "deepseek_v4":
        return _V4_MATRICES.get(model.flavor.removesuffix("_titaninfra"))
    return None


DistMuonLayout = Literal["loop", "mla_kda", "kimi_vl", "matrix", "qkv", "v4_hybrid"]


def dist_muon_layout(model: ModelConfig) -> DistMuonLayout | None:
    """Identify the structural adapter. Text update boundaries are resolved with the optimizer recipe."""
    if getattr(model, "name", None) == "inkling2_loop/Mini":
        return "loop"
    if getattr(model, "name", None) == "kimi_k2_7/Kimi-VL-A3B":
        return "kimi_vl"
    if getattr(model, "family", None) == "kimi_k3":
        return "mla_kda"
    if v4_matrix_layout(model) is not None:
        return "v4_hybrid"
    text = matrix_decoder_shape(model)
    if (
        text is not None
        and text.kv_heads is not None
        and text.head_dim is not None
        and min(text.layers, text.dim, text.ffn, text.heads, text.kv_heads, text.head_dim) > 0
        and text.heads % text.kv_heads == 0
        and ((text.experts == 0 and text.top_k is None) or (text.top_k is not None and 0 < text.top_k <= text.experts))
    ):
        return "matrix"
    return None


def dense_gqa_decoder(model: ModelConfig) -> bool:
    """The full-attention text factories backed by dense TorchTitan GQA blocks."""
    return model.family in ("qwen2_5", "qwen3", "llama3") and not model.is_moe_model()


def region_layout(model: ModelConfig) -> Literal["loop", "dense"] | None:
    """Region names also require matching modules in the transformed model spec."""
    if model.name == "inkling2_loop/Mini":
        return "loop"
    if dense_gqa_decoder(model):
        return "dense"
    return None


def grain_dense_regions(model: ModelConfig) -> bool:
    """Only these dense region adapters also support the CUDA Grain worker."""
    return dense_gqa_decoder(model) and region_layout(model) == "dense"


def fused_swiglu_layout(model: ModelConfig) -> DecoderShape | None:
    """The worker verifies each dense gate/up projection and exact activation owner."""
    if model.family != "qwen3":
        return None
    shape = decoder_shape(model)
    return shape if shape is not None and not shape.experts else None


def moonvit_sdpa_depth(model: ModelConfig) -> int | None:
    """Only the upstream tower has the checked split-QKV and packed image mask contract."""
    if model.name == "kimi_k2_7/Kimi-VL-A3B":
        return 27
    return None


def custom_kernel_targets(model: ModelConfig) -> tuple[str, ...]:
    """Legacy forward seams on the local factories, separate from typed replacements."""
    if model.family == "deepseek_v4":
        return ("hc_pre", "hc_post", "hc_head")
    if model.family == "kimi_vl":
        return ("moonvit_rope", "moonvit_patch_merge")
    return ()
