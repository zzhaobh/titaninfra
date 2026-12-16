# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from titaninfra.models.moe_balance import MoEBalanceSpec, register_moe_balance

from .flavors import MODEL_FLAVORS as inkling2_loop_configs
from .flavors import model_registry
from .model import Inkling2Loop, Inkling2Mini
from .state_dict_adapter import Inkling2StateDictAdapter

register_moe_balance("inkling2_loop", MoEBalanceSpec(bias_gamma=1e-3))

__all__ = ["Inkling2Loop", "Inkling2Mini", "Inkling2StateDictAdapter", "inkling2_loop_configs", "model_registry"]
