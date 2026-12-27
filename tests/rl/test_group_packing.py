"""Exercise the T25 group adapter against the pinned in-process Batcher."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from torchtitan.rl.rollout.types import RolloutTurnID
from torchtitan.rl.trainer.training_sample_builder import TrainingSampleGroup

from titaninfra.config import ExpertReplayConfig
from titaninfra.rl.expert_replay.batcher import ExpertReplayBatcher
from titaninfra.rl.expert_replay.sample import ExpertReplayTrainingSample
from titaninfra.rl.services.group_packing import (
    GroupPackingInput,
    LocalGroupBatchBuilder,
    validate_packed_rank_batch,
)

_SPEC = ExpertReplayConfig(enabled=True)
_LAYOUT = {
    "num_tokens_per_microbatch_per_dp_rank": 8,
    "max_context_length": 8,
    "num_prompts_per_train_step": 4,
    "dp_degree": 4,
    "num_pp_microbatches": 1,
    "pad_id": 0,
    "temperature": 0.8,
    "rdma_min_tensor_bytes": None,
    "expert_replay": _SPEC,
}
_FIELDS = (
    "input",
    "labels",
    "positions",
    "loss_mask",
    "padding_mask",
    "generator_logprobs",
    "advantages",
    "temperature",
    "loss_token_counts",
    "routing_token_counts",
)


def _batcher(**kwargs):
    return ExpertReplayBatcher.Config(
        expert_replay=kwargs.pop("expert_replay"),
        rdma_min_tensor_bytes=kwargs.pop("rdma_min_tensor_bytes"),
    ).build(**kwargs)


def _group(index: int, version: int = 1, *, tokens: int = 5, invalid_logprob: bool = False) -> GroupPackingInput:
    token_ids = np.arange(index * 10 + 1, index * 10 + tokens + 1)
    routes = np.broadcast_to(
        np.arange(1, tokens, dtype=np.uint8)[:, None, None], (tokens - 1, _SPEC.num_route_layers, _SPEC.top_k)
    ).copy()
    logprobs = np.zeros(tokens, dtype=np.float32)
    if invalid_logprob:
        logprobs[-1] = np.nan
    sample = ExpertReplayTrainingSample(
        min_policy_version=version,
        max_policy_version=version,
        rollout_id=RolloutTurnID(group_id=index, rollout_id=0, turn_id=0),
        token_ids=token_ids,
        loss_mask=np.arange(tokens) > 0,
        logprobs=logprobs,
        advantage=np.ones(tokens, dtype=np.float32),
        routed_experts=routes,
    )
    return GroupPackingInput(f"group-{index}", version, TrainingSampleGroup(index, [sample], []))


def test_one_global_build_matches_pinned_local_columns_including_r3_padding():
    groups = (_group(5), _group(2, version=2, invalid_logprob=True))
    direct = _batcher(**{**_LAYOUT, "num_prompts_per_train_step": len(groups)})
    direct_batch = None
    for group in groups:
        direct_batch, _ = direct.add_training_samples(training_sample_group=group.sample_group)
    assert direct_batch is not None

    constructed = []

    def count_built(**kwargs):
        constructed.append(kwargs["num_prompts_per_train_step"])
        return _batcher(**kwargs)

    adapter = LocalGroupBatchBuilder(batcher_factory=count_built, batcher_kwargs=_LAYOUT)
    packed = adapter.build(update_key="update-2", batch_index=3, groups=groups)
    manifest = packed.manifest
    assert manifest.update_key == "update-2"
    assert manifest.batch_index == 3
    assert manifest.group_ids == ("group-5", "group-2")
    assert manifest.behavior_versions == (1, 2)
    assert manifest.packed_group_ids == ("group-2", "group-5")
    assert manifest.loss_tokens == 7
    assert manifest.loss_tokens_by_behavior_version == ((1, 4), (2, 3))
    assert manifest.routing_tokens == 8
    assert manifest.rank_routing_tokens.count(0) >= 2
    assert manifest.layout.num_microbatch_groups == len(direct_batch.microbatch_groups)

    for rank in range(manifest.layout.dp_degree):
        column = packed.column(rank)
        assert column.manifest is manifest
        assert column.dp_rank == rank
        assert torch.equal(column.global_loss_token_counts, direct_batch.global_loss_token_counts)
        assert torch.equal(column.global_routing_token_counts, direct_batch.global_routing_token_counts)
        direct_groups = direct_batch.microbatch_groups
        assert len(column.microbatch_groups) == len(direct_groups)
        for group_index, (local_group, direct_group) in enumerate(
            zip(column.microbatch_groups, direct_groups, strict=True)
        ):
            for row_index, (leaf, row) in enumerate(zip(local_group, direct_group, strict=True)):
                expected = row[rank]
                assert leaf is packed.microbatch_groups[group_index][row_index][rank]
                assert all(leaf is not row[other_rank] for other_rank in range(len(row)) if other_rank != rank)
                for field in _FIELDS:
                    torch.testing.assert_close(
                        getattr(leaf, field), getattr(expected, field), rtol=0, atol=0, equal_nan=True
                    )
                routes = leaf.model_kwargs["routed_experts"].tensor
                assert torch.equal(routes, expected.model_kwargs["routed_experts"].tensor)
                assert (routes[leaf.padding_mask] == -1).all()
                if not leaf.padding_mask.all():
                    starts = leaf.positions[~leaf.padding_mask] == 0
                    assert (routes[~leaf.padding_mask][starts] == 1).all()
    assert constructed == [2]

    second = adapter.build(update_key="update-2", batch_index=3, groups=groups)
    assert second.manifest == manifest
    with pytest.raises(ValueError, match="DP rank"):
        packed.column(manifest.layout.dp_degree)


@pytest.mark.parametrize(
    ("invalid", "match"),
    (
        ("duplicate", "duplicate or invalid admitted group ID"),
        ("behavior_version", "disagrees with its behavior version"),
        ("empty", "needs unique, nonempty training samples"),
        ("oversized", "outside the packed context"),
    ),
)
def test_reject_dispatch_without_losing_or_relabeling_samples(invalid, match):
    first = _group(1)
    second = _group(2)
    if invalid == "duplicate":
        second = replace(second, group_id=first.group_id)
    elif invalid == "behavior_version":
        second = replace(second, behavior_version=0)
    elif invalid == "empty":
        second = replace(second, sample_group=replace(second.sample_group, training_samples=[]))
    elif invalid == "oversized":
        second = _group(2, tokens=10)

    adapter = LocalGroupBatchBuilder(batcher_factory=_batcher, batcher_kwargs=_LAYOUT)
    with pytest.raises(ValueError, match=match):
        adapter.build(update_key="update-1", batch_index=0, groups=(first, second))
    assert adapter.build(update_key="update-2", batch_index=0, groups=(first,)).manifest.group_ids == ("group-1",)


def test_explicit_rdma_requires_a_different_transport():
    with pytest.raises(ValueError, match="rdma_min_tensor_bytes=None"):
        LocalGroupBatchBuilder(batcher_factory=_batcher, batcher_kwargs={**_LAYOUT, "rdma_min_tensor_bytes": 1024})


def test_reject_r3_expert_out_of_range():
    group = _group(1)
    group.sample_group.training_samples[0].routed_experts[0, 0, 0] = _SPEC.num_experts
    adapter = LocalGroupBatchBuilder(batcher_factory=_batcher, batcher_kwargs=_LAYOUT)
    with pytest.raises(ValueError, match=rf"expert ID {_SPEC.num_experts} outside \[0, {_SPEC.num_experts}\)"):
        adapter.build(update_key="update-1", batch_index=0, groups=(group,))


def test_received_column_checks_rank_padding_routes_and_global_denominators():
    adapter = LocalGroupBatchBuilder(batcher_factory=_batcher, batcher_kwargs=_LAYOUT)
    packed = adapter.build(update_key="update-1", batch_index=0, groups=(_group(1),))
    rank = packed.manifest.rank_routing_tokens.index(0)
    padded = packed.column(rank)
    validate = {
        "dp_rank": rank,
        "dp_degree": 4,
        "num_pp_microbatches": 1,
        "slots_per_rank": 8,
        "expert_replay": _SPEC,
    }
    validate_packed_rank_batch(padded, **validate)
    for counts in (((2, 4),), ((1, 2), (1, 2)), ((1, 5),), ((1, True),), ((True, 4),), ((1, 4.0),)):
        broken = replace(padded.manifest, loss_tokens_by_behavior_version=counts)
        with pytest.raises(ValueError, match="behavior version"):
            validate_packed_rank_batch(replace(padded, manifest=broken), **validate)
    with pytest.raises(ValueError, match="local trainer rank"):
        validate_packed_rank_batch(replace(padded, dp_rank=(rank + 1) % 4), **validate)
    with pytest.raises(ValueError, match="received loss counts"):
        validate_packed_rank_batch(
            replace(padded, global_loss_token_counts=padded.global_loss_token_counts + 1), **validate
        )
    ((leaf,),) = padded.microbatch_groups
    invalid_mask = leaf.loss_mask.clone()
    invalid_mask[0] = True
    with pytest.raises(ValueError, match="invalid packed loss and padding masks"):
        validate_packed_rank_batch(
            replace(padded, microbatch_groups=((replace(leaf, loss_mask=invalid_mask),),)), **validate
        )
    active_rank = next(rank for rank, count in enumerate(packed.manifest.rank_loss_tokens) if count)
    active = packed.column(active_rank)
    ((active_leaf,),) = active.microbatch_groups
    action_mask = active_leaf.loss_mask.clone()
    supervised_actions = (
        active_leaf.loss_mask & (~active_leaf.padding_mask) & torch.isfinite(active_leaf.generator_logprobs)
    )
    action_index = int(torch.nonzero(supervised_actions, as_tuple=False)[0])
    action_mask[action_index] = False
    active_validate = {**validate, "dp_rank": active_rank}
    with pytest.raises(ValueError, match="packed loss count disagrees with the effective action mask"):
        validate_packed_rank_batch(
            replace(active, microbatch_groups=((replace(active_leaf, loss_mask=action_mask),),)),
            **active_validate,
        )

    replay = leaf.model_kwargs["routed_experts"]
    routes = replay.tensor.clone()
    routes[0, 0, 0] = 0
    bad_route_leaf = replace(leaf, model_kwargs={"routed_experts": replace(replay, tensor=routes)})
    with pytest.raises(ValueError, match="padding requires sentinel"):
        validate_packed_rank_batch(replace(padded, microbatch_groups=((bad_route_leaf,),)), **validate)
