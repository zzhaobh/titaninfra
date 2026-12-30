# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from .flavors import MODEL_FLAVORS, build_model_config
from .model import Inkling2, Inkling2Mini

inkling2_configs = MODEL_FLAVORS

__all__ = [
    "inkling2_configs",
    "model_registry",
    "Inkling2",
    "Inkling2Mini",
    "MODEL_FLAVORS",
    "build_model_config",
]

model_registry = build_model_config
