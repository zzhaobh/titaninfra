# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek V3 training configs, including the Kimi-VL and Moonlight language towers."""

import dataclasses
from collections.abc import Iterable

from torchtitan.config.parallelism import ParallelismConfig

from .flavors import MODEL_FLAVORS, _build_mtp_layers, build_model_config, deepseekv3_configs
from .model import DeepSeekV3Model
from .moe import DeepSeekV3Router
from .mtp import DeepSeekV3MTPBlock, MTPTransformerBlock
from .state_dict_adapter import DeepSeekV3StateDictAdapter, KimiVLLanguageStateDictAdapter

__all__ = [
    "DeepSeekV3Model",
    "DeepSeekV3MTPBlock",
    "DeepSeekV3Router",
    "DeepSeekV3StateDictAdapter",
    "KimiVLLanguageStateDictAdapter",
    "MODEL_FLAVORS",
    "MTPTransformerBlock",
    "build_model_config",
    "deepseekv3_configs",
    "enable_mtp",
    "has_mtp_weights",
    "model_registry",
]


def has_mtp_weights(spec: DeepSeekV3Model.Config, keys: Iterable[str], *, hf: bool) -> bool:
    """Detect even a partial prediction layer before constructing conversion targets."""
    if not hf:
        return any(key.startswith("mtp_layers.") for key in keys)
    for key in keys:
        if key.startswith("model.layers."):
            index = key.split(".", 3)[2]
            if index.isdecimal() and int(index) >= len(spec.layers):
                return True
    return False


def enable_mtp(
    spec: DeepSeekV3Model.Config, *, flavor: str, enable_sp: bool = False
) -> DeepSeekV3Model.Config:
    """Attach V3's one next-token block after backend and topology transforms."""
    if flavor.removesuffix("_titaninfra") not in {"671B", "debugmodel"}:
        raise ValueError(f"DeepSeek V3 flavor {flavor!r} has no built-in MTP weights")
    if spec.mtp_layers:
        raise ValueError("DeepSeek V3 prediction layers already configured")

    # Only the token embedding and output projection share parameters. The
    # predictor owns its own copy of the transformed final MLA and MoE config.
    layers = _build_mtp_layers(
        spec.layers[-1],
        dim=spec.dim,
        num_mtp_layers=1,
        enable_sp=enable_sp,
        final_norm=spec.norm,
    )
    return dataclasses.replace(spec, mtp_layers=layers)


def model_registry(
    flavor: str,
    attn_backend: str = "flex",
    moe_comm_backend: str = "standard",
    non_blocking_capacity_factor: float | None = None,
    parallelism: ParallelismConfig | None = None,
) -> DeepSeekV3Model.Config:
    """Derive SP and EP layouts from the actual training topology."""
    return deepseekv3_configs[flavor](
        attn_backend=attn_backend,
        moe_comm_backend=moe_comm_backend,
        non_blocking_capacity_factor=non_blocking_capacity_factor,
        parallelism=parallelism,
    )
