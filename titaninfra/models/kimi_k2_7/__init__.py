# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from .flavors import (
    KIMI_K2_5_SPECIAL_TOKENS,
    KIMI_K2_5_VISION_PROCESSOR_KWARGS,
    MODEL_FLAVORS,
    KimiK2Model,
    KimiK25Model,
    KimiK25VisionEncoder,
    VisionProjector,
    build_model_config,
)

kimi_k2_7_configs = MODEL_FLAVORS

__all__ = [
    "kimi_k2_7_configs",
    "model_registry",
    "KIMI_K2_5_SPECIAL_TOKENS",
    "KIMI_K2_5_VISION_PROCESSOR_KWARGS",
    "KimiK25Model",
    "KimiK25VisionEncoder",
    "KimiK2Model",
    "MODEL_FLAVORS",
    "VisionProjector",
    "build_model_config",
]

model_registry = build_model_config
