# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# The isolated engine builds this directory under the canonical namespace.
# A second import path would create different classes for dispatch and sharding.
if __name__ != "torchtitan.models.base":
    raise ImportError("Import torchtitan.models.base from the TorchTitan engine.")

from torchtitan.config import Configurable

from .model import BaseModel
from .module import Module
from .state_dict_adapter import BaseStateDictAdapter, StateDictAdapter

__all__ = [
    "BaseModel",
    "Configurable",
    "Module",
    "StateDictAdapter",
    "BaseStateDictAdapter",
]
