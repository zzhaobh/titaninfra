# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from titaninfra.models.qwen3_5.model import Qwen35Model

from .flavors import (
    MODEL_FLAVORS,
    QWEN3_6_SPECIAL_TOKENS,
    QWEN3_6_VISION_PROCESSOR_KWARGS,
    build_model_config,
)

model_registry = build_model_config
qwen3_6_configs = {name: factory for name, (factory, _) in MODEL_FLAVORS.items()}


__all__ = [
    "model_registry",
    "qwen3_6_configs",
    "MODEL_FLAVORS",
    "QWEN3_6_SPECIAL_TOKENS",
    "QWEN3_6_VISION_PROCESSOR_KWARGS",
    "Qwen35Model",
    "build_model_config",
]
