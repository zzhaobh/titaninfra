"""Exact TorchTitan 0.5 block-relative names and component compilation boundaries."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

from . import _decoder

if TYPE_CHECKING:
    from torchtitan.distributed.activation_remat import ActivationRematConfig

    from titaninfra.config.model import ModelConfig
    from titaninfra.config.train import TrainConfig

# Only names that the corresponding forward actually queries. In particular,
# ffn_residual is saved unconditionally, and weighted CE can bypass "loss".
_ATTENTION = {"attention.inner_attention", "attention.wo.linear"}
_DENSE = _ATTENTION | {"attention.qkv_linear.wqkv.linear", "feed_forward.w13.linear", "feed_forward.w2.linear"}
_REMAT = ("ac_save_regions", "ac_recompute_regions", "ac_offload_regions")


def _requested(model: ModelConfig) -> bool:
    return any(getattr(model, field, None) is not None for field in (*_REMAT, "local_compile_regions"))


def planned_compile_regions(model: ModelConfig) -> tuple[str, ...] | None:
    """Return only optional regions known before the transformed model exists.

    The loop adapter clears its list in validate_training_config. Other
    factories retain their own defaults, which can vary by implementation.
    """
    if model.local_compile_regions is not None:
        return model.local_compile_regions
    if not model.compile and _decoder.region_layout(model) == "loop":
        return ()
    return None


def _require_region_layout(model: ModelConfig) -> Literal["loop", "dense"]:
    layout = _decoder.region_layout(model)
    if layout is None:
        raise ValueError(
            f"model.name={model.name!r} does not support explicit regions. "
            "Use dense qwen2_5, qwen3, llama3 or inkling2_loop/Mini, or omit the region lists."
        )
    return layout


def validate_region_model(model: ModelConfig) -> None:
    """Validate exact names and policy semantics without loading the model or torch."""
    if not _requested(model):
        return
    mini = _require_region_layout(model) == "loop"
    if mini and model.attn_backend != "flex":
        raise ValueError("Loop regions require model.attn_backend='flex' for relative bias, sinks and sliding windows")
    for field in (*_REMAT, "local_compile_regions"):
        names = getattr(model, field)
        if names is None:
            continue
        if not names or len(set(names)) != len(names):
            raise ValueError(f"model.{field} requires a nonempty list of unique names or None")
        if field == "local_compile_regions":
            if not model.compile:
                raise ValueError("model.local_compile_regions requires model.compile=True or omit the list")
            supported = {"fused_binary_activation", "inkling2_block_mix" if mini else "rope"}
        else:
            if model.ac_mode != "selective":
                raise ValueError(f"model.{field} requires model.ac_mode='selective' or omit the list")
            supported = _ATTENTION if mini else _DENSE
        if unknown := set(names) - supported:
            raise ValueError(
                f"model.{field} contains unsupported regions {sorted(unknown)} for model.name={model.name!r}. "
                f"Choose exact names from {sorted(supported)}."
            )

    if model.ac_save_regions and model.ac_recompute_regions:
        raise ValueError("Choose only one of model.ac_save_regions and model.ac_recompute_regions")
    if model.ac_offload_regions:
        if not _decoder.grain_dense_regions(model):
            raise ValueError("model.ac_offload_regions requires a dense qwen2_5 or qwen3 CUDA Grain profile")
        saved = set(model.ac_save_regions or _DENSE) - set(model.ac_recompute_regions or ())
        if missing := set(model.ac_offload_regions) - saved:
            raise ValueError(
                f"model.ac_offload_regions can only include saved regions. Check model.ac_save_regions "
                f"and model.ac_recompute_regions for {sorted(missing)}."
            )


def _offload_field(model: ModelConfig) -> str | None:
    # Full block inputs and named selective regions are mutually exclusive.
    if getattr(model, "ac_offload_block_input", False):
        return "model.ac_offload_block_input"
    if getattr(model, "ac_offload_regions", None):
        return "model.ac_offload_regions"
    return None


def validate_region_training(model: ModelConfig, train: TrainConfig, *, stage: str = "pretrain") -> None:
    """Check the recipe without importing the accelerator runtime."""
    field = _offload_field(model)
    if field and (stage == "rl" or not train.uses_grain or train.use_torchtitan_npu):
        raise ValueError(
            f"{field} requires ordinary Grain training on CUDA with train.data_loading='streaming' "
            f"and train.use_torchtitan_npu=False. Omit {field} for RL or other backends."
        )
    if _requested(model) and train.uses_grain and not _decoder.grain_dense_regions(model):
        # A Loop override can change which expert dispatches replay during
        # backward. Extend test_region_controls' default block-mix check with
        # an explicit-region Grain update and restart before admitting it.
        raise ValueError(
            f"No Grain region adapter for model.name={model.name!r}. "
            "Explicit regions require dense Qwen2.5, Qwen3 or Llama3 on Grain. "
            "Mini Grain requires the model's default regions."
        )


def validate_activation_offload_device(model: ModelConfig, *, stage: str = "pretrain") -> None:
    """Check the worker's actual accelerator before opening output or applying a region policy."""
    field = _offload_field(model)
    if not field:
        return
    from titaninfra.utils.distributed import require_activation_offload_device

    require_activation_offload_device(field, stage=stage)


def region_remat_config(model: ModelConfig, *, allow_offload: bool) -> ActivationRematConfig | None:
    """Return None to leave all existing policies, including full block-input offload, untouched."""
    if not any(getattr(model, field) for field in _REMAT):
        return None
    if model.ac_offload_regions:
        if not allow_offload:
            raise ValueError("model.ac_offload_regions requires ordinary CUDA Grain training")
        from torch_remat import current_saved_tensor_info  # noqa: F401 - required by ActivationOffloader._pack

    from torchtitan.distributed.activation_remat import ActivationRematConfig, DefaultActivationRematConfig

    # DefaultActivationRematConfig enforces fixed lists, including its MoE exclusion.
    # A save list replaces that policy. A recompute list extends its exclusions.
    default = DefaultActivationRematConfig()
    exclusions = [] if model.ac_save_regions else [*default.recompute_regions, *(model.ac_recompute_regions or ())]
    return ActivationRematConfig(
        save_regions=list(model.ac_save_regions or default.save_regions),
        recompute_regions=exclusions,
        offload_regions=list(model.ac_offload_regions or ()),
    )


def dense_inner_attention(model: ModelConfig) -> type:
    """Match the backend after the worker's context-parallel transform."""
    from torchtitan.models.common.attention import FlexInnerAttention, VarlenInnerAttention

    if model.cp > 1:
        from torchtitan.models.common.attention.cp_attention import AllGatherKVFlexInnerAttention

        return AllGatherKVFlexInnerAttention.Config
    return FlexInnerAttention.Config if model.attn_backend == "flex" else VarlenInnerAttention.Config


def apply_model_regions(model: ModelConfig, model_spec: Any, *, stage: str = "pretrain") -> None:
    """Check the final transformed spec before binding the engine's local compiler."""
    if not _requested(model):
        return
    mini = _require_region_layout(model) == "loop"
    validate_activation_offload_device(model, stage=stage)

    from torchtitan.models.common.activation import BinaryActivationFn
    from torchtitan.models.common.attention import GQAttention
    from torchtitan.models.common.feed_forward import DenseFeedForward
    from torchtitan.models.common.linear import Linear
    from torchtitan.models.common.rope import ComplexRoPE, CosSinRoPE

    expected_attention = None if mini else dense_inner_attention(model)
    if mini:
        from titaninfra.models.inkling2_loop.flavors import verify_region_layers

        verify_region_layers(model_spec, flavor=model.flavor, attn_backend=model.attn_backend)
    if not model_spec.layers:
        raise ValueError("Explicit regions require at least one decoder block")
    for i, layer in enumerate(model_spec.layers):
        attn, ff = layer.attention, layer.feed_forward
        if expected_attention is not None:
            if not isinstance(attn, GQAttention.Config) or type(attn.inner_attention) is not expected_attention:
                raise ValueError(f"Dense regions require full {model.attn_backend} attention at layers.{i}")
            if not isinstance(ff, DenseFeedForward.Config):
                raise ValueError(f"Explicit dense regions require a dense feed-forward block at layers.{i}")
        for field in _REMAT:
            for name in getattr(model, field) or ():
                module = layer
                for attr in name.removesuffix(".linear").split("."):
                    module = getattr(module, attr, None)
                if module is None or (name.endswith(".linear") and not isinstance(module, Linear.Config)):
                    raise ValueError(f"model.{field}={name!r} has no matching region at layers.{i}")
        if model.local_compile_regions:
            if "rope" in model.local_compile_regions and not isinstance(
                attn.rope, (ComplexRoPE.Config, CosSinRoPE.Config)
            ):
                raise ValueError(f"model.local_compile_regions includes rope but layers.{i} has no supported RoPE")
            if "fused_binary_activation" in model.local_compile_regions:
                activation = (ff.routed_experts if mini else ff).activation_fn
                if not isinstance(activation, BinaryActivationFn.Config):
                    raise ValueError(f"model.local_compile_regions requires a binary activation at layers.{i}")

    if model.local_compile_regions:
        # LocalCompileConfig.apply only verifies global registrations. A callback
        # registered by an unrelated family may never run on this model.
        compiler = model_spec.local_compile
        if missing := set(model.local_compile_regions) - set(compiler.regions):
            raise ValueError(f"model.local_compile_regions {sorted(missing)} absent from {model.name!r} compiler")
        model_spec.local_compile = replace(compiler, regions=list(model.local_compile_regions))
