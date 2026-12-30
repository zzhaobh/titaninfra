# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek V4 model family (titaninfra-maintained).

Native V4 architecture (Hyper-Connections, low-rank compressed attention with
CSA/HCA KV compression + Lightning Indexer + grouped output + attention
sinks, sqrtsoftplus + hash MoE router, optional MTP), trainable from
scratch in bf16 with dense/sliding-window + compressed attention. HF weight
loading via the state_dict adapter is supported (see state_dict_adapter.py);
enable_mtp attaches the prediction layers declared by the model config.
"""

from titaninfra.models.deepseek_v4.config_registry import (
    deepseek_v4_configs,
    enable_mtp,
    model_registry,
)
from titaninfra.models.deepseek_v4.model import (
    DeepSeekV4Attention,
    DeepSeekV4Model,
    DeepSeekV4MTPBlock,
    DeepSeekV4TransformerBlock,
)
from titaninfra.models.deepseek_v4.mtp_weights import has_mtp_weights

from .flavors import MODEL_FLAVORS, build_model_config

__all__ = [
    "MODEL_FLAVORS",
    "build_model_config",
    "DeepSeekV4Attention",
    "DeepSeekV4Model",
    "DeepSeekV4MTPBlock",
    "DeepSeekV4TransformerBlock",
    "deepseek_v4_configs",
    "enable_mtp",
    "has_mtp_weights",
    "model_registry",
]
