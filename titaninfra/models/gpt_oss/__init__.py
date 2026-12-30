# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GPT-OSS with TitanInfra parallelism checks.

GPT-OSS-20B and GPT-OSS-120B both use hidden_size=2880 and per-expert
intermediate_size=2880. Since 2880 % 256 == 64, they violate the DeepEP /
HybridEP combine kernel static assertion (kHidden % 256 == 0 in combine.cuh
and hybrid_combine.cuh) and must run ep_backend="standard" (NCCL AllToAll).
GPT-OSS has no tensor-parallel path: tp must stay 1 (EP / FSDP / CP only).
"""

from .flavors import MODEL_FLAVORS, build_model_config
from .model import GptOssModel

__all__ = [
    "GptOssModel",
    "MODEL_FLAVORS",
    "build_model_config",
    "gpt_oss_configs",
    "gptoss_configs",
    "model_registry",
]

# titaninfra.models.load_model_spec lists these keys when a flavor is unknown.
gpt_oss_configs = MODEL_FLAVORS
# Backward-compatible name used by older flavor-discovery tooling.
gptoss_configs = MODEL_FLAVORS


def model_registry(
    flavor: str,
    attn_backend: str = "flex",
    parallelism=None,
    seq_len: int | None = None,
) -> GptOssModel.Config:
    """Build a topology-aware GPT-OSS config with TitanInfra's Flex default."""
    if parallelism is None:
        from torchtitan.config.parallelism import ParallelismConfig

        parallelism = ParallelismConfig()
    return build_model_config(
        flavor,
        parallelism=parallelism,
        seq_len=seq_len,
        attn_backend=attn_backend,
    )
