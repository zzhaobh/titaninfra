"""Compare Mini Base image GRPO layouts on the native replicated CPU pack grid."""

from dataclasses import replace

import numpy as np
import torch
from torchtitan.rl.rollout.types import RolloutTurnID
from torchtitan.rl.trainer.training_sample_builder import TrainingSampleGroup

from recipes.inkling2_mini.grpo import geometry3k_config
from tests.rl.test_inkling2_base_image_batcher import NATIVE, PAD, _assets, _sample
from titaninfra.rl.diagnostics.response_origin import PackedResponseSpan
from titaninfra.rl.expert_replay.sample import ResponseOriginRange
from titaninfra.rl.services.packed_trim import trim_rank_column
from titaninfra.rl.services.trainer import _mini_base_image_batcher
from titaninfra.rl.vision_batcher import InklingVisionExpertReplayBatcher


def _batcher(cfg, root, factory):
    if factory is None:
        factory = _mini_base_image_batcher(root, supervision_format=NATIVE, assets=_assets(root))
    batcher = factory(
        hf_assets_path=str(root),
        pad_id=None,
        temperature=cfg.rollout.temperature,
        rdma_min_tensor_bytes=None,
        num_tokens_per_microbatch_per_dp_rank=cfg.train.seq_len,
        max_context_length=cfg.train.seq_len,
        num_prompts_per_train_step=cfg.algorithm.num_prompts_per_step,
        dp_degree=cfg.model.dp_shard,
        max_num_documents=cfg.max_num_documents,
        expert_replay=cfg.algorithm.expert_replay,
    )
    assert isinstance(batcher, InklingVisionExpertReplayBatcher)
    return batcher


def _pack(cfg, root, factory=None):
    batcher = _batcher(cfg, root, factory)
    original, first, routes = _sample()
    assert (first, routes.shape) == (8, (17, 48, 8))
    expected = {}
    # Three admitted siblings per question. Identical images and token IDs
    # must still retain separate image grids, request spans and ordered routes.
    for group in range(4):
        siblings = []
        for slot in (3, 0, 2):
            request = f"request-{group}-{slot}"
            sample = replace(
                original,
                rollout_id=RolloutTurnID(group_id=group, rollout_id=slot, turn_id=0),
                response_origins=(ResponseOriginRange(request, first, len(routes), 0, 0, 0),),
                routed_experts=((routes.astype(np.int16) + group * 4 + slot) % 128).astype(np.uint8),
            )
            siblings.append(sample)
            expected[request] = sample
        batch, _ = batcher.add_training_samples(
            training_sample_group=TrainingSampleGroup(group_id=group, training_samples=siblings, metrics=[])
        )
    assert batch is not None
    assert int(batch.global_loss_token_counts) == 12 * 9
    assert int(batch.global_routing_token_counts) == 12 * 17
    return batch, expected


def _column(cfg, batch, rank):
    grid = batch.microbatch_groups
    if cfg.packed_trim_alignment is None:
        return [[row[rank]] for (row,) in grid]
    column, metrics = trim_rank_column(
        grid,
        dp_rank=rank,
        dp_degree=cfg.model.dp_shard,
        alignment=cfg.packed_trim_alignment,
        width=cfg.train.seq_len,
        expect_r3=cfg.algorithm.expert_replay.enabled,
        model_family=cfg.renderer.family,
        global_loss_token_counts=batch.global_loss_token_counts,
        global_routing_token_counts=batch.global_routing_token_counts,
    )
    assert metrics["packing/executed_slots_per_rank"] == sum(len(leaf.input) for (leaf,) in column)
    return column


def _check_leaf(leaf, expected):
    values = leaf.preprocess_images().to_input_dict(device="cpu")
    real = ~leaf.padding_mask
    starts = (real & leaf.positions.eq(0)).nonzero().flatten().tolist()
    spans = getattr(leaf, "response_spans", ())
    routes = values["routed_experts"].tensor
    assert routes.shape == (len(leaf.input), 48, 8)
    assert routes[~real].eq(-1).all() and leaf.input[~real].eq(PAD).all()
    assert not leaf.loss_mask[~real].any()
    assert int(real.sum()) == int(leaf.routing_token_counts) == 17 * len(starts)
    assert int(leaf.loss_mask.sum()) == int(leaf.loss_token_counts) == 9 * len(starts)
    assert values["special_tokens"]["image_id"] == 200054
    if starts:
        assert values["grid_thw"].tolist() == [[1, 1, 2]] * len(starts)
        assert values["pixel_values"][:, 0, 0].tolist() == [[1, -1, -1]] * (2 * len(starts))
    else:
        assert "grid_thw" not in values and "pixel_values" not in values
    for start, span in zip(starts, spans, strict=True):
        sample = expected.pop(span.request_id)
        stop = start + 17
        assert span == PackedResponseSpan(start + 8, stop, span.request_id, 0, 0, 0)
        assert leaf.positions[start:stop].tolist() == list(range(17))
        assert leaf.input[start:stop].tolist() == sample.token_ids[:-1].tolist()
        assert leaf.labels[start:stop].tolist() == sample.token_ids[1:].tolist()
        assert leaf.loss_mask[start:stop].tolist() == [False] * 8 + [True] * 9
        assert torch.equal(leaf.generator_logprobs[start:stop], torch.from_numpy(sample.logprobs[1:]))
        torch.testing.assert_close(routes[start:stop], torch.tensor(sample.routed_experts, dtype=torch.int16))
    return len(starts)


def _mini_routers(cfg):
    from titaninfra.engine.pretrain import _load_model_spec
    from titaninfra.models.expert_replay.router import ExpertReplayRouter
    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    model = _load_model_spec("inkling2_loop", "Mini", enable_compile=cfg.model.compile)
    assert apply_expert_replay_transform(model, cfg.algorithm.expert_replay) == tuple(range(48))
    routers = {
        spec.replay_layer_index: ExpertReplayRouter(spec) for _, spec, _, _ in model.traverse(ExpertReplayRouter.Config)
    }
    assert set(routers) == set(range(24))
    return routers


def _check_visits(leaf, routers):
    from titaninfra.rl.expert_replay.engine import _ReplayStepAccumulator, replay_microbatch

    counts = _ReplayStepAccumulator()
    scores = torch.arange(128, dtype=torch.float32).repeat(len(leaf.input), 1)
    routes = leaf.model_kwargs["routed_experts"].tensor
    real = ~leaf.padding_mask
    order = [*range(6), *list(range(6, 18)) * 3, *range(18, 24)]
    with replay_microbatch(leaf.input, dict(leaf.model_kwargs), tuple(range(48)), counts):
        for visit, physical in enumerate(order):
            selected = routers[physical]._select_experts(scores, padding_mask_T=leaf.padding_mask)
            assert torch.equal(selected[real], routes[real, visit].long())
    observed = counts.snapshot()
    assert observed["expert_replay/num_consumed_layers"] == 48
    assert observed["expert_replay/num_native_route_rows"] == 48 * int(real.sum())
    assert observed["expert_replay/num_route_rows"] == len(leaf.input)
    assert observed["expert_replay/num_padding_rows"] == int(leaf.padding_mask.sum())


def _layout(cfg, root, routers=None, *, factory=None):
    batch, expected = _pack(cfg, root, factory)
    widths = []
    documents = []
    visited = set()
    for rank in range(8):
        column = _column(cfg, batch, rank)
        for (row,), (leaf,) in zip(batch.microbatch_groups, column, strict=True):
            longest = max(
                int((~raw.padding_mask).nonzero()[-1, 0]) + 1 if (~raw.padding_mask).any() else 0 for raw in row
            )
            width = ((longest + 127) // 128) * 128 if cfg.packed_trim_alignment else cfg.train.seq_len
            assert len(leaf.input) == width
            widths.append(width)
            count = _check_leaf(leaf, expected)
            documents.append(count)
            # Replay a representative trimmed leaf of each occupancy, including empty ranks.
            if routers is not None and count not in visited:
                _check_visits(leaf, routers)
                visited.add(count)
    assert not expected and sum(documents) == 12
    if cfg.max_num_documents == 1:
        assert max(documents) == 1 and 0 in documents
    else:
        assert max(documents) > 1
    return widths, documents


def test_mini_image_layout_preserves_all_admitted_actions_and_visits(tmp_path):
    base = geometry3k_config(
        path=str(tmp_path / "geometry"),
        train_ids=[f"geometry3k:train:{i}" for i in range(4)],
        output=str(tmp_path / "run"),
    )
    assert base.model.dp_shard == 8 and base.model.dp_replicate == 1
    routers = _mini_routers(base)
    for limit in (1, None):
        cfg = base.model_copy(update={"max_num_documents": limit, "packed_trim_alignment": None})
        fixed, original = _layout(cfg, tmp_path)
        trimmed, actual = _layout(cfg.model_copy(update={"packed_trim_alignment": 128}), tmp_path, routers)
        assert actual == original
        assert sum(trimmed) < sum(fixed)
