# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from titaninfra.models.qwen3_8_flash_next.model import (
    Qwen38FlashNextModel,
    Qwen38FlashNextMultimodalModel,
)

from .flavors import MODEL_FLAVORS, build_model_config

model_registry = build_model_config
qwen4_configs = {name: factory for name, (factory, _) in MODEL_FLAVORS.items()}


__all__ = [
    "model_registry",
    "qwen4_configs",
    "MODEL_FLAVORS",
    "build_model_config",
    "Qwen38FlashNextModel",
    "Qwen38FlashNextMultimodalModel",
]
