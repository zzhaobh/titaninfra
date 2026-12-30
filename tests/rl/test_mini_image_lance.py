"""Real CPU Mini vision packing with joint request origins and Lance document extents."""

from dataclasses import replace

import pytest
import torch
from torchtitan.rl.rollout.types import RolloutTurnID

from tests.rl.test_inkling2_base_image_batcher import PAD, REPLAY, _sample
from titaninfra.config import RolloutParityConfig
from titaninfra.rl.diagnostics.lance_records import capture_column
from titaninfra.rl.diagnostics.parity import check_parity
from titaninfra.rl.diagnostics.response_origin import PackedResponseSpan
from titaninfra.rl.expert_replay.sample import ResponseOriginRange
from titaninfra.rl.services.supervision import MessageBatcher, MessageMicrobatch
from titaninfra.rl.training import rollout_to_training_sample
from titaninfra.rl.types import Completion, Rollout, RolloutStatus, Turn
from titaninfra.rl.vision_batcher import InklingVisionExpertReplayBatcher


def _batcher():
    return InklingVisionExpertReplayBatcher.Config(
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


def test_real_image_r3_preserves_both_host_coordinate_systems_and_all_visits():
    sample, first, routes = _sample()
    rows = len(routes)
    assert (first, rows) == (8, 17)
    # Two identical prompts with different request IDs, reversed sibling order
    # and 3 padding rows between shifted documents.
    samples = [
        replace(
            sample,
            rollout_id=RolloutTurnID(group_id=0, rollout_id=i, turn_id=0),
            response_origins=(ResponseOriginRange(f"r{i}", first, rows, 0, 0, 0),),
        )
        for i in (1, 0)
    ]
    batcher = _batcher()
    plain = batcher._pack_training_samples(samples)
    assert not isinstance(plain, MessageMicrobatch)
    batcher.record_lance = True
    recorded = batcher._pack_training_samples(samples)
    assert isinstance(recorded, MessageMicrobatch)
    assert (
        recorded.response_spans
        == plain.response_spans
        == (
            PackedResponseSpan(8, 17, "r1", turn_index=0, segment_index=0, behavior_version=0),
            PackedResponseSpan(28, 37, "r0", turn_index=0, segment_index=0, behavior_version=0),
        )
    )
    assert recorded.lance_spans == ((samples[0].rollout_id, 0, 17), (samples[1].rollout_id, 20, 17))
    column = capture_column(0, 1, {"group": 0}, [[recorded]], recorded.loss_token_counts)
    assert column["tokens"] == column["global_tokens"] == 18
    assert [doc[:5] for doc in column["documents"]] == [[0, 1, 0, 0, 17], [0, 0, 0, 20, 17]]
    for name in ("input", "labels", "positions", "loss_mask", "padding_mask", "generator_logprobs", "advantages"):
        torch.testing.assert_close(getattr(recorded, name), getattr(plain, name), equal_nan=True)

    leaf = recorded.preprocess_images()
    assert leaf.response_spans == recorded.response_spans and leaf.lance_spans == recorded.lance_spans
    values = leaf.to_input_dict(device="cpu")
    assert values["grid_thw"].tolist() == [[1, 1, 2], [1, 1, 2]]
    packed = values["routed_experts"].tensor
    assert torch.equal(packed, plain.model_kwargs["routed_experts"].tensor)
    for offset in (0, 20):
        torch.testing.assert_close(packed[offset : offset + rows], torch.tensor(routes, dtype=torch.int16))
    assert packed[17:20].eq(-1).all() and packed[37:].eq(-1).all()
    assert not {"response_spans", "lance_spans"} & (values.keys() | leaf.as_input_dict()["loss_kwargs"].keys())

    result = check_parity(
        RolloutParityConfig(mode="report"),
        leaf.generator_logprobs,
        leaf.generator_logprobs,
        leaf.loss_mask,
        response_spans=leaf.response_spans,
    )
    assert result["parity"]["numeric_drift_by_behavior_version"]["0"]["count"] == column["tokens"]
    assert result["parity"]["max_abs_difference"]["request_id"] == "r1"


def test_lance_preserves_no_origin_and_empty_rank_and_rejects_invalid_r3_origins():
    sample, first, routes = _sample()
    batcher = _batcher()
    batcher.record_lance = True
    leaf = batcher._pack_training_samples([sample])
    assert leaf.response_spans == ()
    assert leaf.lance_spans == ((sample.rollout_id, 0, len(routes)),)
    empty = batcher._pack_training_samples([])
    assert empty.response_spans == empty.lance_spans == ()
    assert empty.padding_mask.all() and not empty.loss_mask.any()
    assert empty.model_kwargs["routed_experts"].tensor.eq(-1).all()
    invalid = replace(sample, response_origins=(ResponseOriginRange("r", first, len(routes) + 1, 0, 0, 0),))
    with pytest.raises(ValueError, match="response origin"):
        batcher._pack_training_samples([invalid])


def test_text_message_weights_do_not_create_response_origins():
    batcher = MessageBatcher.Config(rdma_min_tensor_bytes=None).build(
        pad_id=0,
        temperature=1.0,
        num_prompts_per_train_step=1,
        num_tokens_per_microbatch_per_dp_rank=16,
        max_context_length=16,
        dp_degree=1,
    )
    completion = Completion((3, 4), (-0.5, -0.2), "stop", 0, {"role": "assistant", "content": "A"}, "text")
    turn = Turn(completion, (1, 2), token_scales=(0.25, 1.0))
    sample = rollout_to_training_sample(Rollout("s", 0, RolloutStatus.COMPLETED, (turn,)), 1.0)
    plain = batcher._pack_training_samples([sample])
    batcher.record_lance = True
    logged = batcher._pack_training_samples([sample])
    assert plain.response_spans == logged.response_spans == plain.lance_spans == ()
    assert logged.lance_spans == ((sample.rollout_id, 0, 3),)
    assert torch.equal(plain.loss_weight, logged.loss_weight)
    assert logged.as_input_dict()["loss_kwargs"]["loss_weight"][logged.loss_mask].tolist() == [0.25, 1.0]
