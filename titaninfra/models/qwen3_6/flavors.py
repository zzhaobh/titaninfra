# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3.6 model flavors."""

from torchtitan.config.parallelism import ParallelismConfig

from titaninfra.models.qwen3_5.flavors import (
    QWEN3_5_SPECIAL_TOKENS,
    QWEN3_5_VISION_PROCESSOR_KWARGS,
    Qwen35Model,
    _27b,
    _35b_a3b,
    _debugmodel,
    _debugmodel_moe,
)

__all__ = [
    "build_model_config",
    "QWEN3_6_SPECIAL_TOKENS",
    "QWEN3_6_VISION_PROCESSOR_KWARGS",
    "Qwen35Model",
    "MODEL_FLAVORS",
]

QWEN3_6_SPECIAL_TOKENS = dict(QWEN3_5_SPECIAL_TOKENS)
QWEN3_6_VISION_PROCESSOR_KWARGS = dict(QWEN3_5_VISION_PROCESSOR_KWARGS)

MODEL_FLAVORS = {
    "debugmodel": (_debugmodel, 4096),
    "debugmodel_moe": (_debugmodel_moe, 4096),
    "27B": (_27b, 262144),
    "35B-A3B": (_35b_a3b, 262144),
}


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig | None = None,
    seq_len: int | None = None,
    attn_backend: str = "varlen",
) -> Qwen35Model.Config:
    if parallelism is None:
        parallelism = ParallelismConfig(enable_sequence_parallel=False)
    get_config, max_context_len = MODEL_FLAVORS[flavor]
    context_len = max_context_len if seq_len is None else seq_len
    if context_len <= 0 or context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} outside the supported interval 1 to "
            f"{max_context_len} for flavor {flavor}"
        )
    config = get_config(
        attn_backend=attn_backend,
        seq_len=context_len,
        parallelism=parallelism,
    )
    return config
