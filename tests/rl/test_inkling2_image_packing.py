"""Trainer-side Inkling image packing under the existing public config gate."""

import io

import numpy as np
import pytest
import torch
from PIL import Image
from torchtitan.rl.trainer.training_sample_builder import TrainingSampleGroup

from titaninfra.rl.expert_replay import ExpertReplayConfig
from titaninfra.rl.expert_replay.artifact import RoutedExpertsArtifact
from titaninfra.rl.expert_replay.container import RoutedExpertsReplayInput
from titaninfra.rl.services.trainer import _default_batcher_factory
from titaninfra.rl.training import rollout_to_training_sample
from titaninfra.rl.types import Completion, Rollout, RolloutStatus, Turn
from titaninfra.rl.vision import prepare_images

FAMILY = "inkling2_loop"
MARKER = 200005
IMAGE_ID = 200054
STOP = 200006
MICROBATCH_TOKENS = 32
REPLAY = ExpertReplayConfig(enabled=True, num_hidden_layers=2, num_experts=16, top_k=1)


def _image_sample(index, *, width, color, replay):
    with io.BytesIO() as png:
        Image.new("RGB", (width, 40), color).save(png, "PNG")
        blocks = [{"type": "image", "source": {"type": "bytes", "data": png.getvalue()}}]
    images = prepare_images([{"role": "user", "blocks": blocks}], FAMILY)
    # Start at the expanded prompt boundary so the packer test needs no tokenizer assets.
    prompt = (10 + index, MARKER, *(IMAGE_ID for _ in range(width // 40)), 20)
    artifact = None
    if replay:
        rows = len(prompt) + 1
        routes = (np.arange(rows * 2, dtype=np.uint8).reshape(rows, 2, 1) + index) % 16
        with io.BytesIO() as wire:
            np.save(wire, routes, allow_pickle=False)
            artifact = RoutedExpertsArtifact(wire.getvalue(), routes.shape, "uint8")
    completion = Completion(
        (30 + index, STOP),
        (-0.25, -0.5),
        "stop",
        0,
        {"role": "assistant", "content": "ok"},
        f"request-{index}",
        routed_experts=artifact,
    )
    rollout = Rollout(f"sample-{index}", 0, RolloutStatus.COMPLETED, (Turn(completion, prompt, images=images),))
    return rollout_to_training_sample(rollout, 1.0, rollout_index=index)


def _pack(samples, *, dp_degree, replay):
    batcher = _default_batcher_factory(
        num_tokens_per_microbatch_per_dp_rank=MICROBATCH_TOKENS,
        max_context_length=MICROBATCH_TOKENS,
        num_prompts_per_train_step=1,
        dp_degree=dp_degree,
        pad_id=0,
        temperature=1.0,
        rdma_min_tensor_bytes=None,
        hf_assets_path="",
        image_inputs=True,
        image_family=FAMILY,
        **({"expert_replay": REPLAY} if replay else {}),
    )
    batch, _ = batcher.add_training_samples(
        training_sample_group=TrainingSampleGroup(group_id=0, training_samples=samples, metrics=[])
    )
    assert batch is not None
    ((row,),) = batch.microbatch_groups
    return row


@pytest.mark.parametrize("replay", [False, True], ids=["image-only", "image-replay"])
def test_inkling_packs_each_image_occurrence_in_token_order(replay):
    samples = [
        _image_sample(0, width=80, color="red", replay=replay),
        _image_sample(1, width=80, color="red", replay=replay),
        _image_sample(2, width=40, color="blue", replay=replay),
    ]
    assert samples[0].images[0].hash_value == samples[1].images[0].hash_value
    (leaf,) = _pack(samples, dp_degree=1, replay=replay)
    leaf = leaf.preprocess_images()
    inputs = leaf.to_input_dict(device="cpu")
    assert inputs["special_tokens"]["image_id"] == IMAGE_ID

    sample_by_start = {sample.token_ids[0]: sample for sample in samples}
    starts = (leaf.positions.eq(0) & ~leaf.padding_mask).nonzero().flatten().tolist()
    assert len(starts) == len(samples)
    assert set(leaf.input[starts].tolist()) == set(sample_by_start)
    grids = []
    patch_colors = []
    expected_routes = torch.full((MICROBATCH_TOKENS, 2, 1), -1, dtype=torch.int16)
    for start in starts:
        sample = sample_by_start[leaf.input[start].item()]
        width = 1 if sample.token_ids[0] == 12 else 2
        grids.append([1, 1, width])
        patch_colors.extend([[-1.0, -1.0, 1.0] if width == 1 else [1.0, -1.0, -1.0]] * width)
        rows = sample.token_ids.size - 1
        torch.testing.assert_close(leaf.input[start : start + rows], torch.from_numpy(sample.token_ids[:-1]))
        assert leaf.input[start + 1 : start + width + 2].tolist() == [MARKER] + [IMAGE_ID] * width
        assert leaf.loss_mask[start : start + rows].tolist() == [False] * (rows - 2) + [True, True]
        if replay:
            expected_routes[start : start + rows] = torch.tensor(sample.routed_experts, dtype=torch.int16)

    assert inputs["grid_thw"].tolist() == grids
    assert inputs["pixel_values"].shape == (5, 40, 40, 3)
    torch.testing.assert_close(inputs["pixel_values"][:, 0, 0], torch.tensor(patch_colors))
    assert not leaf.loss_mask[leaf.padding_mask].any()
    if replay:
        routes = inputs["routed_experts"]
        assert isinstance(routes, RoutedExpertsReplayInput)
        torch.testing.assert_close(routes.tensor, expected_routes)


def test_inkling_image_replay_keeps_empty_dp_rank_in_vision_and_routing():
    sample = _image_sample(0, width=40, color="blue", replay=True)
    row = _pack([sample], dp_degree=2, replay=True)
    (active,) = (leaf for leaf in row if leaf.loss_mask.any())
    (empty,) = (leaf for leaf in row if not leaf.loss_mask.any())
    image = active.preprocess_images().to_input_dict(device="cpu")
    padding = empty.preprocess_images().to_input_dict(device="cpu")

    assert image["special_tokens"]["image_id"] == padding["special_tokens"]["image_id"] == IMAGE_ID
    assert "pixel_values" not in padding
    assert "grid_thw" not in padding
    assert empty.padding_mask.all()
    routes = padding["routed_experts"]
    assert isinstance(routes, RoutedExpertsReplayInput)
    assert routes.tensor.shape == (MICROBATCH_TOKENS, 2, 1)
    assert routes.tensor.eq(-1).all()
