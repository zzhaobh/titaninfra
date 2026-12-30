# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from titaninfra.models.kimi_k3.model import KimiK3Model, KimiK3MultimodalModel

from .flavors import MODEL_FLAVORS, build_model_config

kimi_k3_1_configs = MODEL_FLAVORS

__all__ = [
    "kimi_k3_1_configs",
    "model_registry",
    "KimiK3Model",
    "KimiK3MultimodalModel",
    "MODEL_FLAVORS",
    "build_model_config",
]

model_registry = build_model_config
