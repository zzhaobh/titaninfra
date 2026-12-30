# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from .flavors import MODEL_FLAVORS, FluxModel, build_model_config

model_registry = build_model_config

__all__ = ["FluxModel", "MODEL_FLAVORS", "build_model_config", "model_registry"]
