"""Apply explicit component replacements on the worker before model construction."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torchtitan.config.configurable import Configurable

    from titaninfra.config import ModelConfig
    from titaninfra.config._decoder import DecoderShape


def _check_targets(
    spec: Configurable.Config, shape: DecoderShape, expected: tuple[str, ...], activation: type
) -> None:
    from torchtitan.models.common.activation import BinaryActivationFn
    from torchtitan.models.common.feed_forward import DenseFeedForward
    from torchtitan.models.common.linear import ColumnParallelLinear, RowParallelLinear

    from titaninfra.models.qwen3.model import Qwen3Model, Qwen3TransformerBlock

    if type(spec) is not Qwen3Model.Config or not expected or len(spec.layers) != len(expected):
        raise ValueError("FusedSwiGLU requires a complete dense Qwen3 config before pipeline partitioning")

    if spec.dim != shape.dim:
        raise ValueError(f"FusedSwiGLU expected decoder width {shape.dim}, got {spec.dim}")

    # The official factory claims every exact SwiGLU. Reject unrelated paths,
    # partial layouts and transformed parents before letting it mutate a copy.
    targets = list(spec.traverse(BinaryActivationFn.Config))
    paths = tuple(path for path, *_ in targets)
    if paths != expected:
        raise ValueError(f"FusedSwiGLU expected {expected}, found {paths}")
    activations: set[int] = set()
    for layer, (path, node, owner, _) in zip(spec.layers, targets, strict=True):
        if (
            type(layer) is not Qwen3TransformerBlock.Config
            or type(owner) is not DenseFeedForward.Config
            or owner is not layer.feed_forward
            or id(node) in activations
            or type(node) is not activation
        ):
            raise ValueError(
                f"FusedSwiGLU requires a dense owner and unshared exact {activation.__qualname__} at {path}"
            )
        activations.add(id(node))
        # Backward overwrites the gate/up intermediate produced by this projection.
        if (
            type(owner.w13) is not ColumnParallelLinear.Config
            or type(owner.w2) is not RowParallelLinear.Config
            or owner.w13.num_linears != 2
            or owner.w2.num_linears != 1
            or owner.w13.out_features != shape.ffn
            or owner.w2.in_features != shape.ffn
            or owner.w13.in_features != spec.dim
            or owner.w2.out_features != spec.dim
        ):
            raise ValueError(f"Unsupported FusedSwiGLU gate/up projection layout at {path}")


def apply_kernel_overrides(model_config: ModelConfig, model_spec: Configurable.Config) -> Configurable.Config:
    """Return the original spec when unset, or a fully checked independent replacement."""
    requests = model_config.kernels.overrides
    if not requests:
        return model_spec

    from titaninfra.config import FusedSwiGLU, MoonViTSDPA
    from titaninfra.config._kernels import resolve_fused_swiglu, validate_kernel_selection

    if len(requests) == 1 and type(requests[0]) is MoonViTSDPA:
        validate_kernel_selection(model_config)
        from titaninfra.models.kimi_vl.moonvit_override import bind_moonvit_sdpa

        return bind_moonvit_sdpa(model_spec, attn_backend=model_config.attn_backend)

    if len(requests) != 1 or type(requests[0]) is not FusedSwiGLU:
        raise ValueError("model.kernels.overrides requires a single supported component choice without duplicates")
    validate_kernel_selection(model_config)
    shape, expected = resolve_fused_swiglu(model_config)

    from torchtitan.config import OverrideConfig, apply_overrides
    from torchtitan.models.common.activation import SwiGLU

    _check_targets(model_spec, shape, expected, SwiGLU.Config)
    from torchtitan_recipes.overrides.fused_swiglu import FusedSwiGLU as FusedActivation
    from torchtitan_recipes.overrides.fused_swiglu import fused_swiglu

    candidate = deepcopy(model_spec)
    factory = f"{fused_swiglu.__module__}.{fused_swiglu.__name__}"
    apply_overrides(OverrideConfig(imports=[factory]), candidate)
    _check_targets(candidate, shape, expected, FusedActivation.Config)
    return candidate
