# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Signature and symbol contracts tying TitanInfra to torchtitan 429b33b9 and torch 2.16.

Pure inspection tests: they never instantiate models or touch storage, so a
renamed keyword argument in upstream fails fast on CPU instead of surfacing
mid-way through a distributed checkpoint load on GPU.
"""

from __future__ import annotations

import importlib
import inspect

import pytest


def test_grain_loader_accepts_all_upstream_dataloader_kwargs():
    from torchtitan.rl.trainer.training_batch_builder import TrainingBatchBuilder

    from titaninfra.data.grain_loader import GrainLoader
    from titaninfra.rl.services.supervision import MessageBatcher
    from titaninfra.rl.vision_batcher import VisionBatcher

    sig = inspect.signature(GrainLoader.__init__)
    dummy = object()
    bound = sig.bind(
        None,
        dummy,  # config
        dp_world_size=1,
        dp_rank=0,
        tokenizer=dummy,
        max_context_length=128,
        num_tokens_per_microbatch=128,
        vision_processor=None,
        build_mrope_positions=False,
        dp_ranks=[0],
    )
    bound.apply_defaults()
    assert issubclass(MessageBatcher, TrainingBatchBuilder)
    assert issubclass(VisionBatcher, TrainingBatchBuilder)


@pytest.mark.parametrize(
    "module_path,class_name",
    [
        ("titaninfra.models.deepseek_v3.state_dict_adapter", "DeepSeekV3StateDictAdapter"),
        ("titaninfra.models.deepseek_v4.state_dict_adapter", "DeepSeekV4StateDictAdapter"),
        ("titaninfra.models.gemma4.state_dict_adapter", "Gemma4StateDictAdapter"),
        ("titaninfra.models.gpt_oss.state_dict_adapter", "GptOssStateDictAdapter"),
        ("titaninfra.models.inkling2_loop.state_dict_adapter", "Inkling2StateDictAdapter"),
        ("titaninfra.models.kimi_k3.state_dict_adapter", "KimiK3StateDictAdapter"),
        ("titaninfra.models.kimi_vl.state_dict_adapter", "KimiVLStateDictAdapter"),
        ("titaninfra.models.llama3.state_dict_adapter", "Llama3StateDictAdapter"),
        ("titaninfra.models.qwen2_5.state_dict_adapter", "Qwen2_5StateDictAdapter"),
        ("titaninfra.models.qwen3.state_dict_adapter", "Qwen3StateDictAdapter"),
        ("titaninfra.models.qwen3_5.state_dict_adapter", "Qwen35StateDictAdapter"),
    ],
)
def test_state_dict_adapter_binds_upstream_dcp_calls(module_path: str, class_name: str):
    cls = getattr(importlib.import_module(module_path), class_name)
    sentinel = object()
    inspect.signature(cls.to_hf).bind(None, sentinel, to_quantized_layout=False)
    inspect.signature(cls.from_hf).bind(None, sentinel, is_quantized_layout=False)
    # Upstream dcp.py calls get_hf_storage_reader(checkpoint_id, from_quantized).
    inspect.signature(cls.get_hf_storage_reader).bind(None, "/nonexistent/path", False)
    # dcp.py duck-types adapters; method binds above are the exact contract.


def test_storage_sharding_and_optimizer_context_contracts():
    from torchtitan.config.parallelism import ParallelismConfig

    from titaninfra.optimizers.mixed_optimizer import MixedOptimizersContainer

    p = ParallelismConfig()
    assert hasattr(p, "storage_sharding")
    ss = p.storage_sharding
    for attr in (
        "apply_to_decoder",
        "unshard_in_current_stream",
        "reshard_after_forward",
        "enable_cpu_offloading",
    ):
        assert hasattr(ss, attr), attr
    assert isinstance(ss.unshard_in_current_stream, bool)
    assert "parallelism_context" in inspect.signature(MixedOptimizersContainer.__init__).parameters


def test_upstream_rl_and_metrics_entrypoints_exist():
    from torchtitan.observability.metrics import MetricsProcessor
    from torchtitan.rl.trainer.training_batch_builder import TrainingBatchBuilder

    assert callable(getattr(MetricsProcessor, "log_async", None))
    assert callable(getattr(MetricsProcessor, "flush", None))
    assert inspect.isclass(TrainingBatchBuilder)

    import torch

    # torch 2.16 native capabilities used by our engine / config paths.
    assert hasattr(torch.optim, "Muon")
    assert hasattr(torch.optim, "preserve_state_dtype_on_load")
    assert hasattr(torch.nn.attention, "activate_flash_attention_impl")
