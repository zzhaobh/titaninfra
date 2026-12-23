# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Signature and symbol contracts tying TitanInfra to torchtitan 0.5.0 and torch 2.16.

Pure inspection tests: they never instantiate models or touch storage, so a
renamed keyword argument in upstream fails fast on CPU instead of surfacing
mid-way through a distributed checkpoint load on GPU.
"""

from __future__ import annotations

import importlib
import inspect

import pytest


def test_grain_loader_accepts_all_upstream_dataloader_kwargs():
    from torchtitan.rl.trainer.batcher import Batcher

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
        dp_ranks=[0],
    )
    # TitanInfra can additionally pass this option for multimodal batches.
    sig.bind(*bound.args, **{**bound.kwargs, "build_mrope_positions": False})
    for cls in (Batcher, MessageBatcher, VisionBatcher):
        assert issubclass(cls, Batcher)
        inspect.signature(cls.__init__).bind(
            None,
            dummy,
            num_tokens_per_microbatch_per_dp_rank=128,
            max_context_length=128,
            num_prompts_per_train_step=2,
            dp_degree=1,
            num_pp_microbatches=1,
            pad_id=0,
            temperature=1.0,
            register_rdma_microbatch=None,
            vision_processor=None,
        )
        inspect.signature(cls._pack_training_samples).bind(None, training_samples=[])


@pytest.mark.parametrize(
    "module_path,class_name",
    [
        ("titaninfra.models.deepseek_v3.state_dict_adapter", "DeepSeekV3StateDictAdapter"),
        ("titaninfra.models.deepseek_v4.state_dict_adapter", "DeepSeekV4StateDictAdapter"),
        ("titaninfra.models.gemma4.state_dict_adapter", "Gemma4StateDictAdapter"),
        ("titaninfra.models.gpt_oss.state_dict_adapter", "GptOssStateDictAdapter"),
        ("titaninfra.models.inkling2_loop.state_dict_adapter", "Inkling2StateDictAdapter"),
        ("titaninfra.models.kimi_k3.state_dict_adapter", "KimiK3StateDictAdapter"),
        ("torchtitan.models.kimi_k2_7.state_dict_adapter", "KimiK25StateDictAdapter"),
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
    inspect.signature(cls.get_hf_storage_reader).bind(None, "/nonexistent/path", False, thread_count=2)
    # Consolidation uses the global DCP inventory, including other ranks' experts.
    adapter = object.__new__(cls)
    adapter.fqn_to_index_mapping = {"text": 1, "expert": 2, "unused": 3}
    assert adapter.fqn_to_index_mapping_for_save({"text": None, "expert": None}) == {"text": 1, "expert": 2}
    assert adapter.fqn_to_index_mapping["unused"] == 3


def test_storage_sharding_and_optimizer_context_contracts():
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed.fsdp import apply_fsdp_to_decoder
    from torchtitan.distributed.parallelism_context import DistributedTopology, ParallelismContext

    from tests.conftest import make_test_model_config
    from titaninfra.optimizers.mixed_optimizer import MixedOptimizersContainer

    model = make_test_model_config(
        name="kimi_k2_7/Kimi-VL-A3B",
        dp_shard=4,
        ep=4,
        fsdp_reshard_after_forward="always",
        cpu_offload=True,
    )
    p = model.to_torchtitan_parallelism_config()
    assert isinstance(p, ParallelismConfig)
    assert p.fsdp_reshard_after_forward == "always"
    assert p.fsdp_enable_cpu_offloading is True
    assert p.fsdp_unshard_in_current_stream is False
    assert p.fsdp_defer_gradient_reduction is False
    ctx = ParallelismContext.from_config(p, DistributedTopology(world_size=4), dump_folder=".")
    assert (ctx.dp_shard, ctx.ep, ctx.tp, ctx.cp, ctx.pp) == (4, 4, 1, 1, 1)
    inspect.signature(apply_fsdp_to_decoder).bind(
        object(),
        object(),
        param_dtype=None,
        reduce_dtype=None,
        pp_enabled=ctx.pp_enabled,
        cpu_offload=p.fsdp_enable_cpu_offloading,
        reshard_after_forward_policy=p.fsdp_reshard_after_forward,
        ep_degree=ctx.ep,
        edp_mesh=None,
        dp_mesh_dims=None,
        edp_mesh_dims=None,
        symm_mem_scope=p.fsdp_symm_mem_scope,
        unshard_in_current_stream=p.fsdp_unshard_in_current_stream,
    )
    assert "parallelism_context" in inspect.signature(MixedOptimizersContainer.__init__).parameters


def test_upstream_rl_and_metrics_entrypoints_exist():
    from torchtitan.observability.metrics import MetricsProcessor
    from torchtitan.rl.trainer.batcher import Batcher

    assert callable(getattr(MetricsProcessor, "log_async", None))
    assert callable(getattr(MetricsProcessor, "flush", None))
    assert inspect.isclass(Batcher)
    assert callable(Batcher.add_group)
    assert callable(Batcher.add_training_samples)

    import torch

    # torch 2.16 native capabilities used by our engine / config paths.
    assert hasattr(torch.optim, "Muon")
    assert hasattr(torch.optim, "preserve_state_dtype_on_load")
    assert hasattr(torch.nn.attention, "activate_flash_attention_impl")
