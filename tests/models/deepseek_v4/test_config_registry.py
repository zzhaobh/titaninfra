"""DeepSeek V4 flavor scalars and topology-aware sharding contracts.

torchtitan needs triton (absent on this Mac), so tests exercising real configs
skip locally and run on the GPU node. Pure layer-schedule helpers run anywhere.
"""

import pytest


@pytest.mark.parametrize(
    "flavor,dim,layers,experts",
    [
        ("debugmodel", 256, 6, 8),
        ("16B", 2048, 27, 64),
        ("Flash", 4096, 43, 256),
        ("Pro", 7168, 61, 384),
    ],
)
def test_flavor_scalars(flavor, dim, layers, experts):
    pytest.importorskip("triton")
    pytest.importorskip("torchtitan.models.common.attention")
    pytest.importorskip("torchtitan.models.common.moe")
    from torchtitan.models.common.moe import MoE

    from titaninfra.models.deepseek_v4.config_registry import model_registry

    cfg = model_registry(flavor)
    assert cfg.dim == dim
    assert len(cfg.layers) == layers
    moe_layer = next(layer for layer in cfg.layers if isinstance(layer.feed_forward, MoE.Config))
    assert moe_layer.feed_forward.num_experts == experts


def test_layer_types_default_schedule():
    from titaninfra.models.deepseek_v4.config_registry import _layer_types

    types = _layer_types(8)
    assert types[0] == "heavily_compressed_attention"
    assert types[1] == "heavily_compressed_attention"
    assert types[2] == "heavily_compressed_attention"  # i=0 in interior -> HCA
    assert types[3] == "compressed_sparse_attention"  # i=1 in interior -> CSA
    assert len(types) == 8


def test_csa_attn_config_carries_compress_rate():
    from titaninfra.models.deepseek_v4.config_registry import _debugmodel_csa_attn_config

    cfg = _debugmodel_csa_attn_config()
    assert cfg.layer_type == "compressed_sparse_attention"
    assert cfg.compress_rate == 4
    assert cfg.index_topk == 512


def test_hca_attn_config_no_index_semantics():
    from titaninfra.models.deepseek_v4.config_registry import _debugmodel_hca_attn_config

    cfg = _debugmodel_hca_attn_config()
    assert cfg.layer_type == "heavily_compressed_attention"
    assert cfg.compress_rate == 128


def _parallelism(*, enable_sp=True, ep=2):
    pytest.importorskip("triton")
    from torchtitan.config.parallelism import ParallelismConfig

    return ParallelismConfig(
        data_parallel_replicate_degree=1,
        data_parallel_shard_degree=2,
        tensor_parallel_degree=2,
        expert_parallel_degree=ep,
        enable_sequence_parallel=enable_sp,
    )


def test_decoder_sharding_matches_upstream_sequence_parallel_contract():
    """Regression: the five decoder boundaries must not drop their SP contract."""
    from torchtitan.models.common.decoder_sharding import (
        lm_head_sharding_config,
        norm_sharding_config,
        token_embedding_sharding_config,
    )

    from titaninfra.models.deepseek_v4.config_registry import model_registry

    cfg = model_registry("debugmodel", parallelism=_parallelism(enable_sp=True))
    expected_norm = norm_sharding_config(enable_sp=True)
    assert cfg.tok_embeddings.sharding_config == token_embedding_sharding_config(enable_sp=True)
    assert cfg.norm.sharding_config == expected_norm
    assert cfg.lm_head.sharding_config == lm_head_sharding_config()
    assert cfg.layers[0].attention_norm.sharding_config == expected_norm
    assert cfg.layers[0].ffn_norm.sharding_config == expected_norm


@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel-p3", "16B", "16B-csa"])
def test_every_direct_state_has_a_declared_tp_ep_placement(flavor):
    """Regression: Module._parallelize rejects undeclared direct state under TP/EP."""
    import torch

    from titaninfra.models.deepseek_v4.config_registry import model_registry

    cfg = model_registry(flavor, parallelism=_parallelism())
    with torch.device("meta"):
        model = cfg.build()

    missing = {}
    for fqn, module in model.named_modules():
        direct_params = [name for name, _ in module.named_parameters(recurse=False)]
        direct_buffers = [name for name, _ in module.named_buffers(recurse=False)]
        sharding = getattr(module, "_sharding_config", None)
        declared = set() if sharding is None else set(sharding.state_shardings)
        required = set(direct_params)
        if sharding is not None:
            required.update(direct_buffers)
        undeclared = sorted(required - declared)
        if undeclared:
            missing[fqn] = undeclared
    assert missing == {}


def test_routed_expert_layout_follows_runtime_ep_degree():
    """Regression: EP=1 HSDP needs dense expert layouts, not hardcoded sparse ones."""
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.config.validation import _validate_declared_parallel_axes
    from torchtitan.models.common.moe.sharding import routed_expert_weight_placement

    from titaninfra.models.deepseek_v4.config_registry import model_registry

    for ep in (1, 2):
        parallelism = ParallelismConfig(
            data_parallel_replicate_degree=2,
            data_parallel_shard_degree=2,
            expert_parallel_degree=ep,
            enable_sequence_parallel=False,
        )
        cfg = model_registry("debugmodel", parallelism=parallelism)
        routed = cfg.layers[1].feed_forward.routed_experts
        assert routed.w13.sharding_config.state_shardings["weight"] == routed_expert_weight_placement(enable_ep=ep > 1)
        _validate_declared_parallel_axes(cfg, parallelism)


def test_shared_experts_use_moe_partial_output_contract_without_sp():
    """Regression: dense FFN w2 reduces too early when shared experts run without SP."""
    from torchtitan.models.common import Linear, RowParallelLinear
    from torchtitan.models.common.moe.sharding import shared_experts_output_placement

    from titaninfra.models.deepseek_v4.config_registry import model_registry

    cfg = model_registry("debugmodel", parallelism=_parallelism(enable_sp=False))
    shared = cfg.layers[1].feed_forward.shared_experts
    assert isinstance(shared.w2, Linear.Config)
    assert not isinstance(shared.w2, RowParallelLinear.Config)
    assert shared.sharding_config is not None
    assert shared.sharding_config.output_shardings == shared_experts_output_placement(enable_sp=False)


@pytest.mark.parametrize(
    "flavor,depth,experts,scale,index_topk,start",
    [
        ("Flash", 43, 256, 1.5, 512, (0, 0)),
        ("Pro", 61, 384, 2.5, 1024, (128, 128)),
    ],
)
def test_official_backbone_and_separate_prediction_entry(flavor, depth, experts, scale, index_topk, start):
    from torchtitan.models.common.activation import LimitedSwiGLU, SqrtSoftplus
    from torchtitan.models.common.moe import MoE

    from titaninfra.models.deepseek_v4 import enable_mtp, model_registry
    from titaninfra.models.deepseek_v4.attention import (
        CompressedSparseAttention,
        HeavilyCompressedAttention,
        SlidingWindowAttention,
    )

    # The last released ratio is for the next-token predictor, not the trunk.
    expected = (*start, *(4 if i % 2 == 0 else 128 for i in range(2, depth)), 0)
    for name in (flavor, f"deepseek_v4_{flavor.lower()}"):
        base = model_registry(name)
        assert not base.mtp_layers
        assert base.num_nextn_predict_layers == 1 and len(base.layers) == depth
        cfg = enable_mtp(base)
        (prediction,) = cfg.mtp_layers
        for index, (block, ratio) in enumerate(zip([*cfg.layers, prediction], expected, strict=True)):
            attention = block.attention
            assert attention.compress_rate == ratio
            assert attention.layer_id == index
            assert attention.head_dim == 512 and attention.rope_head_dim == 64
            assert attention.inner_attention.window_size == 128
            assert attention.n_heads == (64 if flavor == "Flash" else 128)
            assert attention.n_groups == (8 if flavor == "Flash" else 16)
            assert attention.q_lora_rank == (1024 if flavor == "Flash" else 1536)
            assert attention.o_lora_rank == 1024
            assert (attention.compressor is not None) is (ratio == 4)
            assert (attention.compressor_128 is not None) is (ratio == 128)
            cls = {0: SlidingWindowAttention, 4: CompressedSparseAttention, 128: HeavilyCompressedAttention}[ratio]
            assert isinstance(attention.inner_attention, cls.Config)
            assert attention.rope.theta == (160000 if ratio else 10000)
            assert (attention.rope.scaling is not None) is bool(ratio)
            if ratio:
                scaling = attention.rope.scaling
                assert (scaling.factor, scaling.original_seq_len, scaling.beta_fast, scaling.beta_slow) == (
                    16,
                    65536,
                    32,
                    1,
                )
            assert (attention.indexer is not None) is (ratio == 4)
            if ratio == 4:
                assert attention.indexer.inner_indexer.topk == index_topk
            ffn = block.feed_forward
            assert isinstance(ffn, MoE.Config)
            assert ffn.num_experts == ffn.router.num_experts == experts
            assert ffn.router.top_k == 6 and ffn.router.ordered_topk
            assert ffn.router.route_norm_epsilon == 0.0
            assert ffn.router.n_hash_layers == 3 and ffn.router.layer_id == index
            assert ffn.router.route_norm and ffn.router.route_scale == scale
            assert isinstance(ffn.router.score_func, SqrtSoftplus.Config)
            assert ffn.shared_experts.w13.out_features == ffn.routed_experts.w13.out_features
            assert ffn.routed_experts.w13.out_features == (2048 if flavor == "Flash" else 3072)
            for branch in (ffn.shared_experts, ffn.routed_experts):
                assert isinstance(branch.activation_fn, LimitedSwiGLU.Config)
                assert branch.activation_fn.limit == 10.0


def test_debug_and_16b_identities_do_not_silently_change():
    from torchtitan.models.common.moe import MoE

    from titaninfra.models.deepseek_v4 import build_model_config, model_registry

    for name, count in (("debugmodel", 6), ("16B", 27)):
        cfg = model_registry(name)
        assert len(cfg.layers) == count
        assert not isinstance(cfg.layers[0].feed_forward, MoE.Config)
        assert cfg.layers[1].feed_forward.router.layer_id == 0
    assert len(model_registry("torchtitan_debugmodel").layers) == 4
    assert len(build_model_config("debugmodel").layers) == 4
    with pytest.raises((KeyError, ValueError)):
        model_registry("unregistered_v4")


def test_native_topology_restrictions():
    from torchtitan.config.parallelism import ParallelismConfig

    from titaninfra.models.deepseek_v4 import build_model_config

    with pytest.raises(NotImplementedError, match="Context parallelism"):
        build_model_config("debugmodel", parallelism=ParallelismConfig(context_parallel_degree=2))
    with pytest.raises(ValueError, match="pipeline|Pipeline"):
        build_model_config("debugmodel", n_mtp_layers=1, parallelism=ParallelismConfig(pipeline_parallel_degree=2))
