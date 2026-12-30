"""Local DeepSeek V3 builders share the trained adapter and prediction block."""

from dataclasses import replace

import pytest
import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import Sigmoid, Softmax
from torchtitan.models.common.moe import MoE

from titaninfra.models import deepseek_v3
from titaninfra.models.deepseek_v3.attention import DeepSeekMLAAttention
from titaninfra.models.deepseek_v3.model import Attention, DeepSeekV3TransformerBlock
from titaninfra.models.deepseek_v3.mtp import MTPTransformerBlock


@pytest.mark.parametrize(
    "name,dim,depth,experts",
    [
        ("debugmodel", 256, 6, 8),
        ("16B", 2048, 27, 64),
        ("236B", 5120, 60, 160),
        ("671B", 7168, 61, 256),
        ("kimi_vl_a3b", 2048, 27, 64),
        ("moonlight_16b_a3b", 2048, 27, 64),
    ],
)
def test_local_flavor(name, dim, depth, experts):
    assert set(deepseek_v3.MODEL_FLAVORS) == set(deepseek_v3.deepseekv3_configs)
    config = deepseek_v3.model_registry(name)
    assert type(config) is deepseek_v3.DeepSeekV3Model.Config
    assert deepseek_v3.DeepSeekV3Model.__module__ == "titaninfra.models.deepseek_v3.model"
    assert (config.dim, len(config.layers), config.max_context_length) == (dim, depth, 16384)
    assert config.tok_embeddings.param_init["weight"].keywords["std"] == 0.02
    assert not config.mtp_layers
    last = config.layers[-1]
    assert type(last) is DeepSeekV3TransformerBlock.Config
    assert type(last.attention) is DeepSeekMLAAttention.Config
    assert Attention is DeepSeekMLAAttention
    assert isinstance(last.feed_forward, MoE.Config)
    assert last.feed_forward.num_experts == experts
    assert last.feed_forward.load_balance_coeff == 1e-3
    assert type(last.feed_forward.router) is deepseek_v3.DeepSeekV3Router.Config
    assert last.feed_forward.router.aux_loss is None
    if name in {"debugmodel", "16B"}:
        assert isinstance(last.feed_forward.router.score_func, Softmax.Config)
        assert not last.feed_forward.router.route_norm
    assert config.norm.eps == last.attention.kv_norm.eps == last.ffn_norm.eps == 1e-5


def test_reference_builder_uses_local_layers_and_one_predictor_type():
    config = deepseek_v3.build_model_config(
        "debugmodel",
        parallelism=ParallelismConfig(enable_sequence_parallel=False),
        seq_len=128,
        attn_backend="flex",
        num_mtp_layers=2,
    )
    assert config.max_context_length == config.layers[-1].attention.rope.max_context_length == 128
    router = config.layers[-1].feed_forward.router
    assert isinstance(router.score_func, Sigmoid.Config) and router.route_norm
    assert router.aux_loss.coeff == 1e-3
    assert config.norm.eps == config.layers[-1].attention.kv_norm.eps == 1e-6
    assert deepseek_v3.DeepSeekV3MTPBlock is MTPTransformerBlock
    first, second = config.mtp_layers
    assert first.attention is not second.attention
    assert first.feed_forward is not config.layers[-1].feed_forward
    with torch.device("meta"):
        model = config.build()
    assert model.state_dict_adapter_cls is deepseek_v3.DeepSeekV3StateDictAdapter
    assert isinstance(model.mtp_layers[0], MTPTransformerBlock)
    assert model.mtp_layers[0].eh_proj.weight.shape == (256, 512)
    with pytest.raises(ValueError, match="num_expert_groups"):
        replace(router, num_expert_groups=0)


@pytest.mark.parametrize("flavor", ["kimi_vl_a3b", "moonlight_16b_a3b"])
def test_lite_checkpoint_has_no_prediction_weights(flavor):
    with pytest.raises(ValueError, match="no built-in MTP"):
        deepseek_v3.build_model_config(flavor, parallelism=ParallelismConfig(), num_mtp_layers=1)
