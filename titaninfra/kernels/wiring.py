"""Wire opt-in kernels into model forward seams without changing state_dict.

No replacement occurs when ModelConfig.kernel_impls is empty. Enabled kernels
are resolved through the registry and swapped only on existing bound impl
methods, preserving module structure and DCP checkpoint compatibility.

FSDP2 pure-DP forwards may expose plain Parameters, while SP/TP paths can still
expose DTensor. Kernels that require plain tensors must use an appropriate
to_local/from_local boundary rather than silently accepting the wrong layout.
"""

from __future__ import annotations

import logging

from titaninfra.config._kernels import validate_kernel_selection

from .config import validate_enabled
from .registry import get_kernel

logger = logging.getLogger(__name__)


def preflight_custom_kernels(model_config) -> None:
    """Check requirements before opening run output or constructing an engine."""
    enabled = model_config.kernel_impls
    if not enabled:
        return
    # Pipeline ownership can only be determined after splitting the model.
    # Non-owner ranks need no implementation or CUDA capability for this op.
    if model_config.pp > 1:
        return

    import torch

    validate_enabled(enabled)
    device = None
    if torch.cuda.is_available():
        from torchtitan.tools.utils import get_local_device

        device = get_local_device()
    for name in enabled:
        get_kernel(name, enabled, device=device)


def _local_targets(model_parts, model_config, pp_has_first_stage):
    """Find only forward paths owned by this rank, including wrapped blocks."""
    modules = [module for part in model_parts for module in part.modules()]
    requested = set(model_config.kernel_impls)
    if requested <= {"moonvit_rope", "moonvit_patch_merge"}:
        if model_config.pp > 1 and pp_has_first_stage is False:
            return {name: None for name in requested}
        targets = {}
        if "moonvit_rope" in requested:
            from titaninfra.models.kimi_vl.vision_encoder import VisionEncoderLayer

            targets["moonvit_rope"] = ([m for m in modules if isinstance(m, VisionEncoderLayer)], "_rope_impl")
        if "moonvit_patch_merge" in requested:
            from titaninfra.models.kimi_vl.vision_encoder import PatchMerger

            targets["moonvit_patch_merge"] = ([m for m in modules if isinstance(m, PatchMerger)], "_merge_impl")
        return targets

    if not requested <= {"hc_head", "hc_pre", "hc_post"}:
        raise ValueError(f"No verified custom kernel binding for model.kernel_impls={model_config.kernel_impls!r}")

    from titaninfra.models.deepseek_v4.model import DeepSeekV4Model, DeepSeekV4TransformerBlock

    roots = [m for m in modules if isinstance(m, DeepSeekV4Model)]
    targets = {"hc_head": (roots, "_hc_head_impl")}
    # A split can legally put only embeddings or the head on this rank.
    # DeepSeek V4 also builds dormant MTP copies outside its active layers.
    if roots:
        layers = [layer for root in roots for layer in root.layers.values()]
        if model_config.pp > 1 and not layers:
            return {**targets, "hc_pre": None, "hc_post": None}
        modules = [module for layer in layers for module in layer.modules()]
    blocks = [m for m in modules if isinstance(m, DeepSeekV4TransformerBlock)]
    targets.update(hc_pre=(blocks, "_hc_pre_impl"), hc_post=(blocks, "_hc_post_impl"))
    return targets


def wire_custom_kernels(model_parts, model_config, *, pp_has_first_stage=True, device=None) -> None:
    """Check every requested implementation and target before replacing any callable."""
    enabled = getattr(model_config, "kernel_impls", None)
    if not enabled:
        return
    validate_kernel_selection(model_config)
    targets = _local_targets(model_parts, model_config, pp_has_first_stage)
    validate_enabled([name for name in enabled if targets[name] is not None])
    replacements = {}
    for name in enabled:
        if targets[name] is None:
            continue  # The operator belongs to a different pipeline stage.
        hosts, attr = targets[name]
        if not hosts or any(not callable(getattr(module, attr, None)) for module in hosts):
            raise ValueError(
                f"model.kernel_impls requested {name!r}, but model.name={model_config.name!r} "
                f"has no complete set of callable {attr} targets on this rank."
            )
        replacements[name] = get_kernel(name, enabled, device=device)
    for name, impl in replacements.items():
        hosts, attr = targets[name]
        for module in hosts:
            setattr(module, attr, impl)
    logger.info("Installed custom kernels on this rank: %s", {name: len(targets[name][0]) for name in replacements})
