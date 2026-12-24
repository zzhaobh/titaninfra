# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import TYPE_CHECKING

from titaninfra.config._inkling2 import MODEL_FLAVORS as inkling2_loop_configs
from titaninfra.config._inkling2 import Inkling2Loop

if TYPE_CHECKING:
    from .flavors import model_registry
    from .model import Inkling2Mini
    from .state_dict_adapter import Inkling2StateDictAdapter

__all__ = ["Inkling2Loop", "Inkling2Mini", "Inkling2StateDictAdapter", "inkling2_loop_configs", "model_registry"]


def __getattr__(name: str):
    """Recipes only need the architectural constants, including on CPU-only hosts."""
    if name == "model_registry":
        from .flavors import model_registry

        return model_registry
    if name == "Inkling2Mini":
        from .model import Inkling2Mini

        return Inkling2Mini
    if name == "Inkling2StateDictAdapter":
        from .state_dict_adapter import Inkling2StateDictAdapter

        return Inkling2StateDictAdapter
    raise AttributeError(name)
