"""Mini Base image R3 admission, ordered packing and native loop replay."""

import base64
import hashlib
import io
from dataclasses import replace

import numpy as np
import pytest
import torch
from torchtitan.rl.rollout.types import RolloutTurnID

from tests.rl.test_inkling2_base_image_batcher import NATIVE, PAD, REPLAY, _assets, _kwargs, _sample
from titaninfra.rl.errors import RolloutPolicyError
from titaninfra.rl.expert_replay.artifact import RoutedExpertsArtifact, decode_routed_experts
from titaninfra.rl.expert_replay.engine import _ReplayStepAccumulator, replay_microbatch
from titaninfra.rl.inkling_base_routes import check_mini_image_capture, check_mini_image_packing
from titaninfra.rl.services.trainer import _mini_base_image_batcher
from titaninfra.rl.types import Completion
from titaninfra.rl.vision_batcher import InklingVisionExpertReplayBatcher


@pytest.fixture
def batcher(tmp_path):
    factory = _mini_base_image_batcher(tmp_path, supervision_format=NATIVE, assets=_assets(tmp_path))
    return factory(**_kwargs(tmp_path))


def _npy(routes):
    stream = io.BytesIO()
    np.save(stream, routes, allow_pickle=False)
    return stream.getvalue()


def _capture(artifact):
    # Three prompt tokens and two generated tokens need four routing rows.
    completion = Completion(
        (4, 5), (-0.3, -0.2), "stop", 0, {"role": "assistant", "content": "x"}, "req", routed_experts=artifact
    )
    check_mini_image_capture(completion, prompt_length=3)


@pytest.mark.parametrize("fault", ["uint16", "duplicate"])
def test_base_rejects_routes_still_legal_for_generic_replay(fault):
    routes = np.tile(np.arange(8, dtype=np.uint8), (4, 48, 1))
    if fault == "uint16":
        routes = routes.astype(np.uint16)
    else:
        routes[-1, 47, 7] = routes[-1, 47, 0]
    artifact = decode_routed_experts(base64.b64encode(_npy(routes)).decode("ascii"), rows=4, spec=REPLAY)
    np.testing.assert_array_equal(artifact.to_numpy(), routes)
    with pytest.raises(RolloutPolicyError, match="uint8|eight distinct"):
        _capture(artifact)


@pytest.mark.parametrize("fault", ["missing", "rows", "visits", "top_k", "dtype", "expert"])
def test_artifact_metadata_cannot_hide_malformed_route_bytes(fault):
    routes = np.tile(np.arange(8, dtype=np.uint8), (4, 48, 1))
    data = routes.copy()
    if fault == "rows":
        data = data[:-1]
    elif fault == "visits":
        data = data[:, :-1]
    elif fault == "top_k":
        data = data[:, :, :-1]
    elif fault == "dtype":
        data = data.astype(np.uint16)
    elif fault == "expert":
        data[-1, 47, 7] = 128
    artifact = None if fault == "missing" else RoutedExpertsArtifact(_npy(data), routes.shape, "uint8")
    with pytest.raises(RolloutPolicyError, match="Mini Base R3"):
        _capture(artifact)
    _capture(RoutedExpertsArtifact(_npy(routes), routes.shape, "uint8"))


@pytest.mark.parametrize("fault", ["uint16", "duplicate"])
def test_replayed_documents_cannot_bypass_admission(batcher, fault):
    sample, _, routes = _sample()
    if fault == "uint16":
        routes = routes.astype(np.uint16)
    else:
        routes[-1, 47, 7] = routes[-1, 47, 0]
    with pytest.raises(RolloutPolicyError, match="int16|eight distinct"):
        batcher._pack_training_samples([replace(sample, routed_experts=routes)])


@pytest.mark.parametrize("fault", ["top_k", "repeat_visit", "token", "mask", "padding"])
def test_independent_comparison_rejects_reordering_or_padding_corruption(batcher, fault):
    sample, _, routes = _sample()
    batch = batcher._pack_training_samples([sample])
    packed = batch.model_kwargs["routed_experts"].tensor
    if fault == "top_k":
        packed[0, 47] = packed[0, 47].flip(0)
    elif fault == "repeat_visit":
        # Layer 6, passes 1 and 3. The physical layer and all expert IDs still exist.
        packed[0, [6, 30]] = packed[0, [30, 6]]
    elif fault == "token":
        # Even two identical image placeholder tokens carry different route rows.
        assert batch.input[2].item() == batch.input[3].item() == 200054
        packed[[2, 3]] = packed[[3, 2]]
    elif fault == "mask":
        batch.padding_mask[len(routes) - 1] = True
    else:
        packed[len(routes), 0] = packed[0, 0]
    with pytest.raises(RolloutPolicyError, match="order|mask|padding"):
        check_mini_image_packing([sample], batch)


@pytest.mark.parametrize("fault", ["exchange", "gap"])
def test_identical_sibling_tokens_keep_their_own_routes_across_document_padding(fault):
    batcher = InklingVisionExpertReplayBatcher.Config(
        hf_assets_path="",
        rdma_min_tensor_bytes=None,
        per_sample_pad_multiple=4,
        max_num_documents=2,
        expert_replay=REPLAY,
    ).build(
        pad_id=PAD,
        temperature=0.5,
        num_prompts_per_train_step=1,
        num_tokens_per_microbatch_per_dp_rank=64,
        max_context_length=64,
        dp_degree=1,
    )
    sample, _, routes = _sample()
    samples = [
        replace(
            sample,
            rollout_id=RolloutTurnID(group_id=0, rollout_id=i, turn_id=0),
            routed_experts=np.roll(routes, i, axis=-1),
        )
        for i in (1, 0)
    ]
    batch = batcher._pack_training_samples(samples)
    packed = batch.model_kwargs["routed_experts"].tensor
    assert batch.padding_mask[17:20].all() and packed[17:20].eq(-1).all()
    if fault == "exchange":
        packed[:17], packed[20:37] = packed[20:37].clone(), packed[:17].clone()
    else:
        packed[18] = packed[0]
    with pytest.raises(RolloutPolicyError, match="order|padding"):
        check_mini_image_packing(samples, batch)


def test_mini_replay_router_consumes_48_ordered_visits_and_hashes_actual_padding(batcher):
    from titaninfra.engine.pretrain import _load_model_spec
    from titaninfra.models.expert_replay.router import ExpertReplayRouter
    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    model = _load_model_spec("inkling2_loop", "Mini")
    slots = apply_expert_replay_transform(model, REPLAY)
    assert slots == tuple(range(48))
    routers = {
        cfg.replay_layer_index: ExpertReplayRouter(cfg) for _, cfg, _, _ in model.traverse(ExpertReplayRouter.Config)
    }
    assert len(routers) == 24
    sample, _, routes = _sample()
    batch = batcher._pack_training_samples([sample])
    scores = torch.arange(128, dtype=torch.float32).repeat(32, 1)
    counts = _ReplayStepAccumulator(compare_native_routes=False)
    order = [*range(6), *list(range(6, 18)) * 3, *range(18, 24)]
    with replay_microbatch(batch.input, dict(batch.model_kwargs), slots, counts):
        for visit, physical in enumerate(order):
            selected = routers[physical]._select_experts(scores, padding_mask_T=batch.padding_mask)
            np.testing.assert_array_equal(selected[: len(routes)].numpy(), routes[:, visit, :])
    reference = np.full((32, 48, 8), -1, dtype=np.int16)
    reference[: len(routes)] = routes
    assert counts.snapshot() == {
        "expert_replay/num_route_rows": 32,
        "expert_replay/num_padding_rows": 32 - len(routes),
        "expert_replay/num_consumed_layers": 48,
        "expert_replay/routes_sha256": hashlib.sha256(reference.tobytes()).hexdigest(),
    }
