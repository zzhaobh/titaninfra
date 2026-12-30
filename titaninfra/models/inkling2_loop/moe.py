# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inkling 2 keeps the router gate in FP32 and delegates expert combination to TorchTitan."""

from dataclasses import dataclass

import torch
from torchtitan.models.common.activation import SiTUGLU
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.tools.utils import set_default_dtype


def expert_activation() -> SiTUGLU.Config:
    """Create an independent activation spec for each physical projection."""
    return SiTUGLU.Config(beta=4.0, linear_beta=25.0)


class Inkling2RouterGate(HiMidLoLinear):
    """Keep the router weight in FP32 even with BF16 master weights."""

    @dataclass(kw_only=True, slots=True)
    class Config(HiMidLoLinear.Config):
        preserve_dtype_params: tuple[str, ...] = ("weight",)
        freeze_router: bool = False

    def __init__(self, config: Config):
        with set_default_dtype(torch.float32):
            super().__init__(config)
        if config.freeze_router:
            # Exclude this parameter from optimizer state and weight decay.
            # The router still propagates gradients to its input.
            self.weight.requires_grad_(False)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        with torch.autocast(input.device.type, enabled=False):
            return super().forward(input)
