# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Llama 3 flavors and the topology-aware TitanInfra registry."""

from functools import partial

from torchtitan.config.parallelism import ParallelismConfig

from .flavors import MODEL_FLAVORS, build_model_config
from .model import Llama3Model

__all__ = ["Llama3Model", "MODEL_FLAVORS", "build_model_config", "llama3_configs", "model_registry"]


def _build_flavor(flavor: str, attn_backend: str, *, enable_sp: bool) -> Llama3Model.Config:
    # Keep the original small debug context for callers of the TitanInfra API.
    return build_model_config(
        flavor,
        parallelism=ParallelismConfig(enable_sequence_parallel=enable_sp),
        seq_len=2048 if flavor == "debugmodel" else None,
        attn_backend=attn_backend,
    )


llama3_configs = {name: partial(_build_flavor, name) for name in MODEL_FLAVORS}


def model_registry(
    flavor: str,
    attn_backend: str = "flex",
    *,
    enable_sp: bool | None = None,
    parallelism=None,
) -> Llama3Model.Config:
    """Build Llama3 model configuration with topology-aware SP declarations.

    enable_sp defaults to parallelism.enable_sequence_parallel when supplied.
    An explicit enable_sp argument overrides that derived value for backward
    compatibility. Llama3 is dense and has no expert-parallel layout.
    """
    if enable_sp is None:
        enable_sp = (
            parallelism.enable_sequence_parallel if parallelism is not None else False
        )
    config = llama3_configs[flavor](attn_backend=attn_backend, enable_sp=enable_sp)
    return config
