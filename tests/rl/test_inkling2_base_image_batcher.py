"""Private Base image batcher. These tests make no claim about an online policy."""

import hashlib
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from torchtitan.rl.trainer.training_sample_builder import TrainingSampleGroup

from titaninfra.config import ExpertReplayConfig
from titaninfra.rl.expert_replay.artifact import RoutedExpertsArtifact
from titaninfra.rl.services.trainer import RLTrainerService, _mini_base_image_batcher
from titaninfra.rl.training import rollout_to_training_sample
from titaninfra.rl.types import Completion, Rollout, RolloutStatus, Turn
from titaninfra.rl.vision import prepare_images
from titaninfra.rl.vision_batcher import InklingVisionExpertReplayBatcher

PAD, EOS = 199998, 199999
PROFILE = "inkling2-base/geometry3k-v1"
NATIVE = "inkling2-base/geometry3k-shared-v3"
REPLAY = ExpertReplayConfig(
    enabled=True, num_hidden_layers=24, top_k=8, num_experts=128, loop_start=6, loop_end=18, loop_passes=3
)


def _assets(root, *, profile=PROFILE, pad=PAD, eos=EOS):
    stops = {"pad_token_id": pad, "eos_token_id": eos}
    files = {
        "config.json": {"model_type": "inkling2_loop", "text_config": stops, **stops},
        "generation_config.json": stops,
        "tokenizer_config.json": {
            "message_recipe": profile,
            "pad_token": "<|unused|>",
            "eos_token": "<|endoftext|>",
        },
        "tokenizer.json": {},
        "special_tokens_map.json": {},
        "processor_config.json": {},
    }
    for name, config in files.items():
        (root / name).write_text(json.dumps(config))
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}


def _kwargs(root):
    return dict(
        hf_assets_path=str(root),
        pad_id=None,
        rdma_min_tensor_bytes=None,
        temperature=0.5,
        num_tokens_per_microbatch_per_dp_rank=32,
        max_context_length=32,
        num_prompts_per_train_step=1,
        dp_degree=2,
        max_num_documents=1,
        expert_replay=REPLAY,
    )


def _sample(*, replay=True, marker=200005):
    with io.BytesIO() as stream:
        Image.new("RGB", (80, 40), "red").save(stream, "PNG")
        block = {"type": "image", "source": {"type": "bytes", "data": stream.getvalue()}}
    images = prepare_images([{"role": "user", "blocks": [block]}], "inkling2_loop")
    prompt = (200000, marker, 200054, 200054, 200010, 200000, 200004, 31, 200010)
    action = (200001, 200008, 32, 200010, 200001, 200004, 33, 200010, EOS)
    rows = len(prompt) + len(action) - 1
    # Different positions, visits and top-k slots must remain in order, even for repeated layers.
    a = np.indices((rows, 48, 8))
    routes = ((a[0] * 11 + a[1] + a[2] * 13) % 128).astype(np.uint8)
    with io.BytesIO() as stream:
        np.save(stream, routes, allow_pickle=False)
        artifact = RoutedExpertsArtifact(stream.getvalue(), routes.shape, "uint8")
    completion = Completion(
        action,
        tuple(-i / 16 for i in range(1, len(action) + 1)),
        "stop",
        0,
        {"role": "assistant", "content": "x"},
        "request",
        stop_reason=EOS,
        routed_experts=artifact if replay else None,
    )
    rollout = Rollout("id", 0, RolloutStatus.COMPLETED, (Turn(completion, prompt, images=images),))
    return rollout_to_training_sample(rollout, 1.0), len(prompt) - 1, routes


def test_mini_base_packs_native_action_image_and_ordered_routes_on_partial_batch(tmp_path):
    factory = _mini_base_image_batcher(tmp_path, supervision_format=NATIVE, assets=_assets(tmp_path))
    options = {**_kwargs(tmp_path), "num_prompts_per_train_step": 4}
    service = SimpleNamespace(
        _config=SimpleNamespace(algorithm=SimpleNamespace(num_prompts_per_step=4)),
        _batcher_factory=factory,
        _batcher_kwargs=options,
        _batcher=factory(**options),
    )
    assert service._batcher.pad_id == PAD
    batcher = RLTrainerService._batcher_for_group_count(service, 1)
    assert isinstance(batcher, InklingVisionExpertReplayBatcher)
    assert batcher is not service._batcher and batcher.pad_id == PAD
    sample, offset, ordered = _sample()
    batch, _ = batcher.add_training_samples(
        training_sample_group=TrainingSampleGroup(group_id=0, training_samples=[sample], metrics=[])
    )
    ((row,),) = batch.microbatch_groups
    (active,) = (leaf for leaf in row if leaf.loss_mask.any())
    (empty,) = (leaf for leaf in row if not leaf.loss_mask.any())
    n = len(ordered)
    assert active.input[:n].tolist() == sample.token_ids[:-1].tolist()
    assert active.labels[:n].tolist() == sample.token_ids[1:].tolist()
    assert active.labels[n - 1].item() == EOS and active.labels[n:].eq(PAD).all()
    assert active.input[n:].eq(PAD).all()
    assert active.loss_mask.tolist() == [False] * offset + [True] * (n - offset) + [False] * (32 - n)
    assert torch.equal(active.generator_logprobs[:n], torch.from_numpy(sample.logprobs[1:]))
    values = active.preprocess_images().to_input_dict(device="cpu")
    assert values["grid_thw"].tolist() == [[1, 1, 2]]
    assert values["pixel_values"].shape == (2, 40, 40, 3)
    assert values["pixel_values"][:, 0, 0].tolist() == [[1, -1, -1]] * 2
    actual = values["routed_experts"].tensor
    torch.testing.assert_close(actual[:n], torch.tensor(ordered, dtype=torch.int16))
    assert actual[n:].eq(-1).all()
    dummy = empty.preprocess_images().to_input_dict(device="cpu")
    assert values["special_tokens"]["image_id"] == dummy["special_tokens"]["image_id"] == 200054
    assert empty.padding_mask.all() and empty.input.eq(PAD).all() and empty.labels.eq(PAD).all()
    assert "pixel_values" not in dummy and "grid_thw" not in dummy
    assert dummy["routed_experts"].tensor.shape == (32, 48, 8)
    assert dummy["routed_experts"].tensor.eq(-1).all()


def test_rejects_legacy_supervision_chat_assets_and_changed_pins(tmp_path):
    assets = _assets(tmp_path)
    for legacy in (PROFILE, "inkling2-base/geometry3k-native-v2"):
        with pytest.raises(ValueError, match="shared-v3"):
            _mini_base_image_batcher(tmp_path, supervision_format=legacy, assets=assets)
    (tmp_path / "processor_config.json").write_text("null")
    with pytest.raises(ValueError, match="inventory"):
        _mini_base_image_batcher(tmp_path, supervision_format=NATIVE, assets=assets)
    with pytest.raises(ValueError, match="profile"):
        _mini_base_image_batcher(tmp_path, supervision_format=NATIVE, assets=_assets(tmp_path, profile=NATIVE))
    assets = _assets(tmp_path, pad=199999, eos=200006)
    with pytest.raises(ValueError, match="PAD"):
        _mini_base_image_batcher(tmp_path, supervision_format=NATIVE, assets=assets)
    assets = _assets(tmp_path)
    (tmp_path / "chat_template.jinja").touch()
    with pytest.raises(ValueError, match="Chat"):
        _mini_base_image_batcher(tmp_path, supervision_format=NATIVE, assets=assets)


def test_rejects_ambiguous_or_missing_image_replay(tmp_path):
    factory = _mini_base_image_batcher(tmp_path, supervision_format=NATIVE, assets=_assets(tmp_path))
    options = _kwargs(tmp_path)
    shifted = REPLAY.model_copy(update={"loop_start": 5, "loop_end": 17})
    assert shifted.num_route_layers == REPLAY.num_route_layers
    for bad in (
        {"hf_assets_path": str(tmp_path.parent)},
        {"pad_id": EOS},
        {"image_inputs": False},
        {"image_family": "kimi_vl"},
        {"expert_replay": None},
        {"expert_replay": shifted},
    ):
        with pytest.raises(ValueError, match="Mini Base image batcher"):
            factory(**{**options, **bad})
    with pytest.raises(ValueError, match="image marker"):
        _sample(marker=200004)
    missing, _, _ = _sample(replay=False)
    with pytest.raises(ValueError, match="missing routed_experts"):
        factory(**options)._pack_training_samples([missing])
