"""GPT-OSS must use local attention, expert projections and checkpoint mappings."""

import pytest
import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.decoder import Decoder

from titaninfra.models import gpt_oss
from titaninfra.models.gpt_oss.model import GptOssAttention, GptOssTransformerBlock
from titaninfra.models.gpt_oss.moe import GptOssGroupedLinear
from titaninfra.models.gpt_oss.state_dict_adapter import GptOssStateDictAdapter


@pytest.mark.parametrize("flavor,depth,experts", [("debugmodel", 4, 8), ("20b", 24, 32), ("120b", 36, 128)])
def test_local_gpt_oss_layout(flavor, depth, experts):
    assert gpt_oss.MODEL_FLAVORS is gpt_oss.gptoss_configs is gpt_oss.gpt_oss_configs
    config = gpt_oss.model_registry(flavor, seq_len=1024)
    assert isinstance(config, Decoder.Config)
    assert gpt_oss.GptOssModel.__module__ == "titaninfra.models.gpt_oss.model"
    assert GptOssStateDictAdapter.__module__ == "titaninfra.models.gpt_oss.state_dict_adapter"
    assert gpt_oss.GptOssModel.state_dict_adapter_cls is GptOssStateDictAdapter
    assert config.max_context_length == 1024 and len(config.layers) == depth
    for index, layer in enumerate(config.layers):
        assert type(layer) is GptOssTransformerBlock.Config
        assert type(layer.attention) is GptOssAttention.Config
        assert layer.attention.sliding_window_size == (None if index % 2 else 128)
        assert layer.feed_forward.num_experts == experts
        projections = layer.feed_forward.routed_experts
        assert type(projections.w13) is type(projections.w2) is GptOssGroupedLinear.Config


def test_local_projection_identity_on_meta():
    config = gpt_oss.model_registry("debugmodel", seq_len=1024)
    with torch.device("meta"):
        model = config.build()
    layer = next(iter(model.layers.values()))
    assert isinstance(layer, GptOssTransformerBlock)
    assert isinstance(layer.feed_forward.routed_experts.w13, GptOssGroupedLinear)


@pytest.mark.parametrize("factory", [gpt_oss.model_registry, gpt_oss.build_model_config])
def test_gpt_oss_rejects_unsupported_layouts_before_build(factory):
    with pytest.raises(ValueError, match="tensor_parallel_degree=2"):
        factory("20b", parallelism=ParallelismConfig(tensor_parallel_degree=2))
    with pytest.raises(ValueError, match="exceeds max context"):
        factory("120b", parallelism=ParallelismConfig(), seq_len=131073)
    with pytest.raises(KeyError):
        factory("missing", parallelism=ParallelismConfig())
