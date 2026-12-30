# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from torchtitan.config.parallelism import ParallelismConfig

from .flavors import (
    KIMI_K3_SPECIAL_TOKENS,
    KIMI_K3_VISION_PROCESSOR_KWARGS,
    MODEL_FLAVORS,
    KimiK3Model,
    KimiK3MultimodalModel,
    KimiK3VisionEncoder,
    build_model_config,
)

kimi_k3_configs = MODEL_FLAVORS

__all__ = [
    "kimi_k3_configs",
    "model_registry",
    "KIMI_K3_SPECIAL_TOKENS",
    "KIMI_K3_VISION_PROCESSOR_KWARGS",
    "KimiK3Model",
    "KimiK3MultimodalModel",
    "KimiK3VisionEncoder",
    "MODEL_FLAVORS",
    "build_model_config",
]


def model_registry(
    flavor: str,
    attn_backend: str = "varlen",
    parallelism: ParallelismConfig | None = None,
    seq_len: int | None = None,
) -> KimiK3Model.Config:
    """Keep the original text registry's implicit context while allowing the full explicit limit."""
    if seq_len is None and flavor == "Kimi-K3":
        seq_len = 262_144
    return build_model_config(
        flavor,
        attn_backend=attn_backend,
        parallelism=ParallelismConfig() if parallelism is None else parallelism,
        seq_len=seq_len,
    )
