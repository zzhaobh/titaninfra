"""V4 receiver, ordered route and cached prefix contracts on the pinned vLLM API.

These component tests do not establish worker KV, logprob, live publication or
training parity. The synthetic wire fixture never enters a learner.
"""

import base64
import io
from dataclasses import replace
from importlib.metadata import version

import numpy as np
import pytest
import torch

from tests.conftest import make_test_model_config
from tests.rl.vllm_response_support import _config, _FakeTransport, _tokens_response
from titaninfra.config import ExpertReplayConfig
from titaninfra.config._decoder import rl_worker
from titaninfra.rl.backends.vllm.client import VLLMGenerateClient
from titaninfra.rl.backends.vllm.errors import VLLMResponseError, VLLMVersionMismatchError

_PROMPT = (31, 0, 1, 9, 31)
_ACTIONS = (2, 0, 17)
_INPUTS = _PROMPT + _ACTIONS[:-1]


@pytest.fixture(params=["Flash", "Pro"])
def release(request):
    pytest.importorskip("torchtitan.models.common.moe")
    from titaninfra.models.deepseek_v4 import model_registry

    return request.param, model_registry(request.param)


@pytest.fixture
def pinned_vllm():
    pytest.importorskip("vllm")
    assert version("vllm").split("+")[0] == "0.35.0"


def test_router_geometry_alone_cannot_enable_managed_v4_replay(release):
    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    flavor, spec = release
    expected = (43, 256, 6) if flavor == "Flash" else (61, 384, 6)
    replay = ExpertReplayConfig.from_model_config(spec)
    assert (replay.num_route_layers, replay.num_experts, replay.top_k) == expected
    model = make_test_model_config(name=f"deepseek_v4/{flavor}")
    assert rl_worker(model).weight_export is None
    with pytest.raises(ValueError, match="No verified R3 topology"):
        replay.resolve_policy(model)
    routers = [layer.feed_forward.router for layer in spec.layers]
    with pytest.raises(ValueError, match=r"unsupported router config subclass .*layers\.0\.feed_forward\.router"):
        apply_expert_replay_transform(spec, replay)
    assert all(layer.feed_forward.router is old for layer, old in zip(spec.layers, routers, strict=True))


def test_internal_fixed_replay_requires_explicit_aux_free_policy(release):
    from titaninfra.models.deepseek_v4 import build_model_config
    from titaninfra.models.expert_replay.router import DeepSeekV4ReplayRouter
    from titaninfra.rl.expert_replay.transform import _apply_v4_fixed_replay_transform

    flavor, spec = release
    replay = ExpertReplayConfig.from_model_config(spec)
    with pytest.raises(ValueError, match="auxiliary losses"):
        _apply_v4_fixed_replay_transform(spec, replay)
    fixed = build_model_config(f"deepseek_v4_{flavor.lower()}", indexer_loss_coeff=0)
    slots = _apply_v4_fixed_replay_transform(fixed, replay)
    assert slots == tuple(range(len(spec.layers)))
    for index, layer in enumerate(fixed.layers):
        router = layer.feed_forward.router
        assert type(router) is DeepSeekV4ReplayRouter.Config
        assert router.layer_id == index and router.n_hash_layers == 3
        assert router.replay_layers == len(spec.layers)
        assert router.route_norm and router.route_scale == spec.layers[index].feed_forward.router.route_scale


@pytest.fixture
def predictor_checkpoint():
    pytest.importorskip("torchtitan.models.common.moe")
    from titaninfra.models.deepseek_v4 import build_model_config
    from titaninfra.models.deepseek_v4.state_dict_adapter import DeepSeekV4StateDictAdapter

    spec = build_model_config("debugmodel", seq_len=128, n_mtp_layers=1)
    adapter = DeepSeekV4StateDictAdapter(spec)
    with torch.device("meta"):
        state = spec.build().state_dict()
        weights = adapter.to_hf(state)
    assert "mtp.0.e_proj.weight" in weights
    return state, adapter, weights


def test_legacy_policy_scope_blocks_the_new_receiver(predictor_checkpoint):
    from titaninfra.rl.weights.hf_source import KimiHFWeightSource
    from titaninfra.rl.weights.policy import policy_export

    state, adapter, weights = predictor_checkpoint
    policy, serving, scope, expected = policy_export(
        "deepseek_v4", state, adapter, weights, "test-v1", expected_enabled=True
    )
    assert not any(key.startswith("mtp.") for key in (*policy, *expected))
    assert set(serving.to_hf(policy)) == set(expected) == {k for k in weights if not k.startswith("mtp.")}
    source = KimiHFWeightSource(
        state_dict=policy,
        adapter=serving,
        transfer_dtype=torch.bfloat16,
        scope=scope,
        expected_hf_keys=expected,
        collect_ulp_metrics=False,
    )
    assert {"embed.weight", "layers.0.ffn.gate.tid2eid", "head.weight"} <= set(source.completeness().missing)
    with pytest.raises(ValueError, match="export scope"):
        _ = source.metadata


def test_pinned_policy_mapper_preserves_tables_and_excludes_draft(pinned_vllm, predictor_checkpoint):
    from vllm.models.deepseek_v4 import DeepseekV4ForCausalLM

    _, _, weights = predictor_checkpoint
    mapper = DeepseekV4ForCausalLM.hf_to_vllm_mapper
    targets = mapper.apply_dict(weights)
    # Packed releases have different scale destinations for MXFP4 experts
    # and block-FP8 projections. The logical trainer export has no scales.
    assert not any(key.endswith(".scale") for key in weights)
    assert mapper.apply_list(["layers.0.ffn.experts.1.w1.scale", "layers.0.attn.wq_a.scale"]) == [
        "model.layers.0.ffn.experts.1.w1.weight_scale",
        "model.layers.0.attn.wq_a.weight_scale_inv",
    ]
    assert len(targets) == sum(not key.startswith("mtp.") for key in weights)
    assert not any("mtp." in key for key in targets)
    for source, target in (
        ("embed.weight", "model.embed_tokens.weight"),
        ("head.weight", "lm_head.weight"),
        ("hc_head_base", "model.hc_head_base"),
        ("layers.0.ffn.gate.tid2eid", "model.layers.0.ffn.gate.tid2eid"),
        ("layers.2.ffn.gate.bias", "model.layers.2.ffn.gate.e_score_correction_bias"),
    ):
        assert targets[target] is weights[source]


def test_pinned_config_keeps_absolute_hash_and_compression_slots(release, pinned_vllm):
    from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
    from vllm.transformers_utils.deepseek_v4_utils import get_compress_ratios

    flavor, spec = release
    ratios = [0, 0] + [4, 128] * 20 + [4] if flavor == "Flash" else [128] + [128, 4] * 30
    hf = DeepseekV4Config(
        num_hidden_layers=len(spec.layers),
        n_routed_experts=256 if flavor == "Flash" else 384,
        routed_scaling_factor=1.5 if flavor == "Flash" else 2.5,
        num_hash_layers=3,
        compress_ratios=[*ratios, 0],
        num_nextn_predict_layers=1,
    )
    assert get_compress_ratios(hf) == [*spec.compress_ratios, 0]
    assert hf.mlp_layer_types == ["hash_moe"] * 3 + ["moe"] * (len(spec.layers) - 3)
    for layer, kind in zip(spec.layers, hf.mlp_layer_types, strict=True):
        router = layer.feed_forward.router
        assert (router.layer_id < router.n_hash_layers) == (kind == "hash_moe")
        assert router.num_experts == hf.n_routed_experts and router.top_k == hf.num_experts_per_tok
        assert router.route_scale == hf.routed_scaling_factor and router.route_norm == hf.norm_topk_prob


def _parse_routes(replay, rows, last_version="1"):
    """Use the native token response parser, including sampled-version coverage."""
    response = _tokens_response(
        token_ids=_ACTIONS,
        logprobs=(-0.3, -0.2, -0.1),
        weight_versions=[
            {"start": 0, "end": 1, "version": "1"},
            {"start": 1, "end": len(_ACTIONS), "version": last_version},
        ],
    )
    data = io.BytesIO()
    np.save(data, rows, allow_pickle=False)
    response["choices"][0]["routed_experts"] = base64.b64encode(data.getvalue()).decode("ascii")
    client = VLLMGenerateClient(
        _config(policy_version=1, expected_weight_version="1"), transport=_FakeTransport(response), expert_replay=replay
    )
    choice = client._parse_choice("req-1", response, len(_PROMPT))
    assert choice["weight_version_spans"] == ((0, 1, 1), (1, len(_ACTIONS), 1))
    return choice["routed_experts"].to_numpy()


def test_pinned_aux_store_preserves_chunked_prefill_and_incremental_route_order(release, pinned_vllm):
    from vllm.distributed.aux_output_connector.routed_experts import (
        RoutedExpertsBuffer,
        materialize_routed_experts,
        publish_routed_experts,
        routed_experts_keys,
    )
    from vllm.distributed.aux_output_connector.store import BlockObjectStore, BlockObjectStoreError

    flavor, spec = release
    replay = ExpertReplayConfig.from_model_config(spec)
    shape = (replay.num_route_layers, replay.top_k)
    dtype = np.dtype("uint8" if flavor == "Flash" else "uint16")
    # Position, absolute layer and slot sentinels. In Pro, include IDs above 255.
    position, layer, slot = np.indices((len(_INPUTS), *shape))
    rows = ((17 * position + 7 * layer - 11 * slot - 1) % replay.num_experts).astype(dtype)
    assert int(rows[0, 0, 0]) == replay.num_experts - 1
    blocks = RoutedExpertsBuffer(
        dtype, shape, block_size=4, max_num_seqs=2, max_num_batched_tokens=8, max_concurrent_batches=1
    )
    assert not blocks.capture("first", 0, rows[:3])
    prefix = blocks.capture("first", 3, rows[3:5])
    assert len(prefix) == 1 and prefix[0][0] == 0
    block_bytes = rows[:4].nbytes
    store = BlockObjectStore(max_bytes=2 * block_bytes, object_nbytes=block_bytes)
    try:
        # The caller supplies a revision namespace. Equal token hashes alone
        # cannot establish that a running worker invalidates KV on publication.
        keys = routed_experts_keys([b"prefix"], "v1")
        publish_routed_experts(store, batches=[(keys, prefix)], block_size=4)
        blocks.release_block(prefix[0][1])
        blocks.discard("first")
        with pytest.raises(BlockObjectStoreError):
            materialize_routed_experts(
                store, routed_experts_keys([b"prefix"], "v2"), shape_per_token=shape, dtype=dtype
            )
        hit = materialize_routed_experts(store, keys, shape_per_token=shape, dtype=dtype)
        for i in range(4, len(rows)):
            assert not blocks.capture("hit", i, rows[i : i + 1])
        tail = blocks.read("hit", 4, len(rows), [])
        restored = np.concatenate((hit, tail))
        np.testing.assert_array_equal(_parse_routes(replay, restored), rows, strict=True)
        with pytest.raises(VLLMResponseError, match="routed_experts shape"):
            _parse_routes(replay, tail)
        with pytest.raises(VLLMVersionMismatchError):
            _parse_routes(replay, restored, last_version="2")
    finally:
        store.close()


def _small_router(config):
    """Keep released expert counts and scales. Shrink only the input axes."""
    config = replace(config, vocab_size=32, gate=replace(config.gate, in_features=16))
    router = config.build().eval()
    # Distinct scores, a large correction for an otherwise low-scoring expert,
    # and table order unrelated to both score order and numeric ID order.
    bias = None
    with torch.no_grad():
        e = torch.arange(config.num_experts)
        router.gate.weight.zero_()
        router.gate.weight[:, 0] = (e - config.num_experts // 2) / 64
        if router.hash:
            offsets = torch.tensor([1, 17, 5, 29, 3, 7])
            ids = 13 * torch.arange(32)[:, None] - offsets + config.layer_id
            router.tid2eid.copy_(ids % config.num_experts)
        else:
            bias = torch.zeros(config.num_experts)
            bias[0] = 4
    x = torch.zeros(len(_INPUTS), 16)
    x[:, 0] = torch.arange(1, len(_INPUTS) + 1) / 8
    return router, x, bias


@torch.no_grad()
def test_train_gate_uses_token_rows_and_unbiased_weights(release):
    _, spec = release
    tokens = torch.tensor(_INPUTS)
    for layer in spec.layers[:4]:
        config = layer.feed_forward.router
        router, x, bias = _small_router(config)
        scores = torch.nn.functional.softplus(router.gate(x)).sqrt()
        weights, order, _ = router(x, bias, input_ids_T=tokens)
        if router.hash:
            with pytest.raises(ValueError, match="input_ids_T"):
                router(x, bias)
            expected = router.tid2eid[tokens]
            assert torch.equal(order[0], order[4]) and torch.equal(order[1], order[-1])
        else:
            expected = (scores + bias).topk(6, dim=-1).indices
            assert (expected[:, 0] == 0).all()
        torch.testing.assert_close(order, expected, rtol=0, atol=0)
        selected = scores.gather(1, expected)
        torch.testing.assert_close(weights, selected / selected.sum(-1, keepdim=True) * config.route_scale)


@pytest.mark.xdist_group("dsv4_cuda_kernels")
@torch.no_grad()
def test_cuda_fused_router_capture_matches_training_under_chunking(release, pinned_vllm):
    """Exercise the real non-monolithic FusedMoE callback, without launching a worker."""
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("requires the NVIDIA vLLM gate kernels")
    from functools import partial
    from types import SimpleNamespace

    from vllm.forward_context import override_forward_context
    from vllm.model_executor.layers.fused_moe.routed_experts_capturer import RoutedExpertsCapturer
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import FusedTopKBiasRouter
    from vllm.model_executor.layers.fused_moe.router.router_factory import create_fused_moe_router
    from vllm.models.deepseek_v4 import DeepseekV4ForCausalLM

    assert DeepseekV4ForCausalLM.requires_raw_input_tokens
    flavor, spec = release
    replay = ExpertReplayConfig.from_model_config(spec)
    # Supply only the geometry that a worker would resolve. No DP or TP simulation.
    geometry = SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type="deepseek_v4"),
        get_total_num_hidden_layers=lambda: replay.num_hidden_layers,
        get_num_experts=lambda: replay.num_experts,
        get_num_experts_per_tok=lambda: replay.top_k,
    )
    capture = RoutedExpertsCapturer(
        max_num_batched_tokens=len(_INPUTS),
        vllm_config=SimpleNamespace(
            model_config=geometry, parallel_config=SimpleNamespace(data_parallel_rank=0, tensor_parallel_size=1)
        ),
    )
    assert capture.output_dtype == (torch.uint8 if flavor == "Flash" else torch.uint16)
    tokens = torch.tensor(_INPUTS)
    context = SimpleNamespace(dp_metadata=None, batch_descriptor=None, is_padding=None)
    for layer_id in range(4):
        config = spec.layers[layer_id].feed_forward.router
        router, x, bias = _small_router(config)
        expected_weights, expected_order, _ = router(x, bias, input_ids_T=tokens)
        logits = router.gate(x).cuda()
        gate = create_fused_moe_router(
            top_k=config.top_k,
            global_num_experts=config.num_experts,
            scoring_func="sqrtsoftplus",
            renormalize=config.route_norm,
            routed_scaling_factor=config.route_scale,
            hash_indices_table=router.tid2eid.to(device="cuda", dtype=torch.int32) if router.hash else None,
            e_score_correction_bias=bias.cuda() if bias is not None else None,
        )
        assert isinstance(gate, FusedTopKBiasRouter)
        gate.set_capture_fn(partial(capture.capture, layer_id))
        # Full input, split prefill, then single-token forwards. The last
        # sampled token is never consumed, so it must not get a route row.
        for start, end in ((0, 7), (0, 3), (3, 5), (5, 6), (6, 7)):
            capture.device_buffer.fill_(-1)
            with override_forward_context(context):
                weights, order = gate.select_experts(
                    x[start:end].cuda(), logits[start:end], torch.int32, input_ids=tokens[start:end].cuda()
                )
            snapshot = capture.snapshot_routing_data(end - start)[:, layer_id]
            torch.testing.assert_close(snapshot.cpu().long(), expected_order[start:end], rtol=0, atol=0)
            torch.testing.assert_close(order.cpu().long(), expected_order[start:end], rtol=0, atol=0)
            torch.testing.assert_close(weights.cpu(), expected_weights[start:end], rtol=1e-5, atol=1e-6)


@pytest.mark.xdist_group("dsv4_cuda_kernels")
def test_cuda_v4_cache_layout_and_compressed_prefill_decode_indices(release, pinned_vllm):
    """Check live metadata kernels at both compression boundaries, without a K/V payload."""
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("requires NVIDIA Triton")
    from vllm.models.deepseek_v4.attention import _resolve_dsv4_kv_cache_dtype, fill_short_context_topk_indices
    from vllm.models.deepseek_v4.nvidia.flashmla import DeepseekV4FlashMLAAttention
    from vllm.models.deepseek_v4.sparse_mla import build_c128a_topk_metadata

    layout = DeepseekV4FlashMLAAttention.use_fp8_ds_mla_layout
    assert _resolve_dsv4_kv_cache_dtype(layout, "auto", None) == ("fp8_ds_mla", torch.uint8)
    with pytest.raises(ValueError, match="only supports fp8"):
        _resolve_dsv4_kv_cache_dtype(layout, "bfloat16", None)

    _, spec = release
    positions = torch.arange(384)
    query = torch.tensor([0, 2, 3, 4, 126, 127, 128, 254, 255, 256, 382, 383])
    csa = next(layer.attention for layer in spec.layers if layer.attention.compress_ratio == 4)
    groups = csa.inner_attention.build_attention_metadata(positions).group_start
    # All completed short-context groups fit. Compare the candidate set only,
    # since the trainer may reorder those keys by predicted indexer score.
    width = csa.indexer.inner_indexer.topk
    assert len(groups) <= width and width.bit_count() == 1
    candidates = torch.empty((len(query), width), dtype=torch.int32, device="cuda")
    fill_short_context_topk_indices[(len(query),)](
        candidates, query.cuda(), TOP_K=width, COMPRESS_RATIO=4, PADDED_TOP_K=width, num_warps=8
    )
    ends = groups + 3
    visible = torch.searchsorted(ends.long(), query, right=True)
    local = torch.arange(width, dtype=torch.int32)
    expected = torch.where(local < visible[:, None], local, -1)
    torch.testing.assert_close(candidates.cpu(), expected, rtol=0, atol=0)

    # Decode uses physical slots in 256-token pages, prefill uses local
    # compressed indices. A nonidentity page table catches offset mistakes.
    hca = next(layer.attention for layer in spec.layers if layer.attention.compress_ratio == 128)
    train = hca.inner_attention.build_attention_metadata(positions).compressed_causal_indices[query]
    page = torch.tensor([11, 3], dtype=torch.int32)
    n = len(query)
    global_slots, counts, prefill = build_c128a_topk_metadata(
        torch.cat((query, query)).cuda(),
        compress_ratio=128,
        num_decode_tokens=n,
        token_to_req_indices=torch.arange(2 * n, device="cuda", dtype=torch.int32),
        block_table=page.repeat(2 * n, 1).cuda(),
        block_size=2,
        slot_mapping=torch.arange(2 * n, device="cuda"),
        global_decode_buffer=torch.empty((n, 128), dtype=torch.int32, device="cuda"),
        decode_lens_buffer=torch.empty(n, dtype=torch.int32, device="cuda"),
        prefill_buffer=torch.empty((n, 128), dtype=torch.int32, device="cuda"),
        max_compressed_tokens=128,
    )
    valid = train >= 0
    physical = torch.where(valid, page[train.clamp_min(0) // 2] * 2 + train % 2, -1)
    torch.testing.assert_close(counts.cpu(), valid.sum(1, dtype=torch.int32), rtol=0, atol=0)
    for actual, expected in ((prefill, train), (global_slots, physical)):
        torch.testing.assert_close(actual[:, : train.shape[1]].cpu(), expected, rtol=0, atol=0)
        assert (actual[:, train.shape[1] :] == -1).all()
