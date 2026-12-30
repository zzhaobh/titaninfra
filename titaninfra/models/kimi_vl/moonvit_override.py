"""Worker-only SDPA binding for the local Kimi-VL-A3B image encoder."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import spmd_types as spmd
import torch
from torchtitan.config import Configurable, OverrideConfig, apply_overrides, derive, override
from torchtitan.distributed.spmd_types import disable_dense_sp
from torchtitan.models.common.attention import DeterministicVarlenInnerAttention, FlexInnerAttention, MLAAttention
from torchtitan.models.common.vision_encoder import VisionAttention, VisionTransformerBlock

from titaninfra.config._kernels import MOONVIT_SDPA_IMPLEMENTATION
from titaninfra.models.kimi_k2_7 import KimiK25Model, KimiK25VisionEncoder
from titaninfra.models.kimi_k2_7.qk_clip import QKClipFlexInnerAttention
from titaninfra.models.kimi_k2_7.vision_encoder import _tpool_patch_merger
from titaninfra.models.kimi_vl.vision_encoder import _sdpa_block_attn

if TYPE_CHECKING:
    from torchtitan.training_engine import TrainingEngine


class MoonViTInnerSDPA(FlexInnerAttention):
    """Preserve TorchTitan's local SPMD boundary and the existing MoonViT SDPA math."""

    @dataclass(kw_only=True, slots=True)
    class Config(FlexInnerAttention.Config):
        pass

    def forward(
        self,
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        *,
        attention_metadata: tuple[int, ...],
    ) -> torch.Tensor:
        if not q_THK.shape == k_THK.shape == v_THV.shape == (attention_metadata[-1], 16, 72):
            raise ValueError("MoonViTSDPA requires complete Kimi-VL-A3B image heads and patch coverage")
        with spmd.no_typecheck():
            out = _sdpa_block_attn(q_THK, k_THK, v_THV, attention_metadata)
        if spmd.is_type_checking():
            spmd.assert_type(out, spmd.get_local_type(q_THK), spmd.get_partition_spec(q_THK))
        return out


class MoonViTSDPAEncoder(KimiK25VisionEncoder):
    """The tower owns mask construction, so it and its attention change together."""

    @dataclass(kw_only=True, slots=True)
    class Config(KimiK25VisionEncoder.Config):
        pass

    @disable_dense_sp()
    def forward(self, pixel_values: torch.Tensor, *, grid_thw: torch.Tensor) -> torch.Tensor:
        # Read the same host grids used for both position encodings once. Pass
        # immutable patch boundaries through remat for the SDPA mask.
        if grid_thw.ndim != 2 or grid_thw.shape[1] != 3 or not grid_thw.shape[0]:
            raise ValueError("MoonViTSDPA requires a nonempty image grid [N, 3]")
        grids = grid_thw.tolist()
        kh, kw = self.merge_kernel_size
        offsets = [0]
        for t, h, w in grids:
            if not all(type(x) is int for x in (t, h, w)) or t != 1 or min(h, w) <= 0 or h % kh or w % kw:
                raise ValueError(f"MoonViTSDPA invalid image grid {(t, h, w)} for merge kernel {(kh, kw)}")
            offsets.append(offsets[-1] + h * w)
        if offsets[-1] != pixel_values.shape[0]:
            raise ValueError("MoonViTSDPA image grids do not cover the packed patches")
        cuts = tuple(offsets)
        learned_pos, positions = self.compute_position_embeddings(grids)
        x = self.patch_embed(pixel_values) + learned_pos
        for block in self.layers.values():
            x = block(x, positions=positions, attention_mask=cuts)
        merged = _tpool_patch_merger(self.final_norm(x), grids, self.merge_kernel_size)
        return self.projector(merged)


@override(target=KimiK25VisionEncoder.Config, fqns=["vision_encoder"], exact=True)
def moonvit_sdpa(config: KimiK25VisionEncoder.Config) -> MoonViTSDPAEncoder.Config:
    """Claim a single tower config, shared as a template for its 27 blocks."""
    if (
        (config.num_layers, config.num_heads, config.dim, config.text_hidden_size) != (27, 16, 1152, 2048)
        or config.merge_kernel_size != [2, 2]
        or type(config.block) is not VisionTransformerBlock.Config
        or type(config.block.attn) is not VisionAttention.Config
    ):
        raise ValueError("MoonViTSDPA requires the Kimi-VL-A3B vision_encoder layout")
    attention = config.block.attn
    inner = attention.inner_attention
    # The decoder's Flex backend is independent of the tower. The imported
    # tower defaults to deterministic varlen. Older specs used plain Flex.
    legacy_flex = (
        type(inner) is FlexInnerAttention.Config
        and inner.kernel_options == {}
        and inner.block_size == FlexInnerAttention.Config().block_size
    )
    if (
        (attention.dim, attention.num_heads) != (config.dim, config.num_heads)
        or attention.rope is None
        or (type(inner) is not DeterministicVarlenInnerAttention.Config and not legacy_flex)
    ):
        raise ValueError("MoonViTSDPA expected unmodified deterministic varlen or legacy Flex vision attention")
    sdpa = derive(inner, MoonViTInnerSDPA.Config)
    block = replace(config.block, attn=replace(attention, inner_attention=sdpa))
    return derive(config, MoonViTSDPAEncoder.Config, block=block)


def bind_moonvit_sdpa(spec: Configurable.Config, *, attn_backend: str) -> KimiK25Model.Config:
    """Bind before partitioning. No alias or decoder may own the vision override."""
    if (
        type(spec) is not KimiK25Model.Config
        or attn_backend != "flex"
        or len(spec.layers) != 27
        or type(spec.vision_encoder) is not KimiK25VisionEncoder.Config
    ):
        raise ValueError("MoonViTSDPA requires an unmodified Kimi-VL-A3B model with Flex text attention")
    towers = [path for path, *_ in spec.traverse(KimiK25VisionEncoder.Config)]
    if towers != ["vision_encoder"]:
        raise ValueError(f"MoonViTSDPA expected one vision_encoder, found {towers}")
    for layer in spec.layers:
        mla = layer.attention.inner_attention
        if type(mla) is not MLAAttention.Config or type(mla.inner_attention) is not QKClipFlexInnerAttention.Config:
            raise ValueError("MoonViTSDPA requires the original text MLA and QK-Clip")
    candidate = deepcopy(spec)
    factory = f"{moonvit_sdpa.__module__}.{moonvit_sdpa.__name__}"
    changes = apply_overrides(OverrideConfig(imports=[factory]), candidate)
    paths = [path for path, *_ in candidate.traverse(MoonViTInnerSDPA.Config)]
    if (
        len(changes) != 1
        or type(candidate.vision_encoder) is not MoonViTSDPAEncoder.Config
        or paths != ["vision_encoder.block.attn.inner_attention"]
    ):
        raise ValueError(f"MoonViTSDPA expected one scoped vision attention replacement, found {paths}")
    return candidate


def _vision_freeze(engine: TrainingEngine, encoder: MoonViTSDPAEncoder) -> str:
    """Distinguish disabled gradients from an optimizer group frozen at zero LR."""
    parameters = list(encoder.parameters())
    if not parameters:
        raise ValueError("MoonViTSDPA expected vision parameters")
    if not any(p.requires_grad for p in parameters):
        return "requires_grad_false"
    if not all(p.requires_grad for p in parameters):
        raise ValueError("MoonViTSDPA requires a uniform freeze of vision_encoder")
    vision = {id(p) for p in parameters}
    pending = vision.copy()
    for optimizer in engine.optim.optimizers:
        for group in optimizer.param_groups:
            owners = [id(p) for p in group["params"] if id(p) in vision]
            if owners:
                if len(set(owners)) != len(owners) or not pending.issuperset(owners):
                    raise ValueError("MoonViTSDPA found overlapping vision optimizer ownership")
                if float(group["lr"]) != 0 or float(group.get("initial_lr", group["lr"])) != 0:
                    raise ValueError("MoonViTSDPA found a nonzero vision learning rate")
                pending.difference_update(owners)
    if pending:
        raise ValueError("MoonViTSDPA cannot verify all vision optimizer groups")
    return "zero_lr"


def observe_moonvit_sdpa(engine: TrainingEngine, *, rank: int) -> dict[str, object]:
    """Inspect physical layers after construction and again on checkpoint reload."""
    if len(engine.model_parts) != 1 or not isinstance(engine.model_config.vision_encoder, MoonViTSDPAEncoder.Config):
        raise ValueError("MoonViTSDPA expected one complete trainer model")
    model = engine.model_parts[0]
    tower = model.vision_encoder
    if not isinstance(tower, MoonViTSDPAEncoder) or list(tower.layers) != [str(i) for i in range(27)]:
        raise ValueError("MoonViTSDPA requires all 27 physical vision layers")
    if any(isinstance(module, MoonViTInnerSDPA) for module in model.layers.modules()):
        raise ValueError("MoonViTSDPA must not reach the text decoder")
    observed = []
    seen = set()
    for index, block in tower.layers.items():
        path = f"vision_encoder.layers.{index}.attn.inner_attention"
        inner = block.attn.inner_attention
        if type(inner) is not MoonViTInnerSDPA or id(inner) in seen:
            raise ValueError(f"MoonViTSDPA expected an independent attention at {path}")
        seen.add(id(inner))
        device = block.attn.wq.weight.device
        if device != engine.device or device.type == "meta":
            raise ValueError(f"MoonViTSDPA rank {rank} expected materialized {path} on {engine.device}, got {device}")
        observed.append(
            {
                "path": path,
                "implementation": MOONVIT_SDPA_IMPLEMENTATION,
                "device": str(device),
            }
        )
    return {"role": "trainer", "rank": rank, "vision_freeze": _vision_freeze(engine, tower), "observed": observed}
