# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from .flavors import (
    MODEL_FLAVORS,
    MUSE_GLIMMER_30B_SPECIAL_TOKENS,
    MUSE_GLIMMER_30B_VISION_PROCESSOR_KWARGS,
    MUSE_GLIMMER_DEBUG_SPECIAL_TOKENS,
    MUSE_GLIMMER_DEBUG_VISION_PROCESSOR_KWARGS,
    MuseGlimmerModel,
    MuseGlimmerMultimodalModel,
    build_model_config,
    muse_glimmer_vision_configs,
)

model_registry = build_model_config

__all__ = [
    "MODEL_FLAVORS",
    "MUSE_GLIMMER_30B_SPECIAL_TOKENS",
    "MUSE_GLIMMER_30B_VISION_PROCESSOR_KWARGS",
    "MUSE_GLIMMER_DEBUG_SPECIAL_TOKENS",
    "MUSE_GLIMMER_DEBUG_VISION_PROCESSOR_KWARGS",
    "MuseGlimmerModel",
    "MuseGlimmerMultimodalModel",
    "build_model_config",
    "model_registry",
    "muse_glimmer_vision_configs",
]
