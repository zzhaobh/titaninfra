"""Model and training routes that expose replaceable forward operations."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from titaninfra.config.model import ModelConfig
    from titaninfra.config.train import TrainConfig


_KERNELS = {
    "deepseek_v4": ("hc_pre", "hc_post", "hc_head"),
    "kimi_vl": ("moonvit_rope", "moonvit_patch_merge"),
}


def validate_kernel_selection(model: ModelConfig, train: TrainConfig | None = None) -> None:
    """Validate the request without loading Torch or probing the driver host."""
    enabled = getattr(model, "kernel_impls", None)
    if not enabled:
        return
    supported = _KERNELS.get(model.family, ())
    for name in enabled:
        if name == "csa_gather":
            raise ValueError(
                "model.kernel_impls cannot select csa_gather. Remove it and use a DeepSeek V4 flavor "
                "with use_gather_kernel=True. Read historical runs with their original code."
            )
        if name not in supported:
            raise ValueError(
                f"model.kernel_impls={enabled!r} cannot install {name!r} on model.name={model.name!r}. "
                f"Choose from {list(supported)!r} or use [] for native implementations. "
                "Read historical runs with their original code."
            )
    # An in-place list edit can bypass ModelConfig's field validators.
    if len(set(enabled)) != len(enabled):
        raise ValueError("model.kernel_impls must contain each kernel name at most once")
    if train is not None and train.use_torchtitan_npu:
        raise ValueError(
            "model.kernel_impls requires CUDA. Set model.kernel_impls=[] for NPU training. "
            "Read historical runs with their original code."
        )
