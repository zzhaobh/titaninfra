"""Deferred loss normalization and the trainer service's split update boundary."""

from __future__ import annotations

import asyncio
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from titaninfra.rl.services.policy_age import LOSS_TOKENS_BY_POLICY_AGE
from titaninfra.rl.services.trainer import RLTrainerService, TrainerStateError


class _Engine:
    def __init__(self):
        self.parameter = torch.nn.Parameter(torch.tensor(0.5))
        self.optimizer = torch.optim.AdamW([self.parameter], lr=0.01)
        self.num_completed_steps = 0
        self.optimizer_calls = 0
        self.calls = []
        self.parallelism_context = SimpleNamespace(get_optional_mesh=lambda name: None)
        self.model_parts = []

    def begin_update(self, denominator):
        self.calls.append("begin")
        self.optimizer.zero_grad()
        self.denominator = denominator

    def accumulate(self, *, microbatch_groups, global_routing_token_counts):
        self.calls.append("backward")
        leaves = [leaf for group in microbatch_groups for leaf in group]
        count = sum(leaf.count for leaf in leaves)
        assert global_routing_token_counts.item() == count + len(leaves)
        loss = sum((self.parameter - leaf.target).square() * leaf.count for leaf in leaves) / self.denominator
        loss.backward()
        return SimpleNamespace(
            loss=loss.detach(),
            loss_metrics=[[{"loss/mean": loss.detach(), "ratio/max": torch.tensor(1.5)}]],
        )

    def finalize_gradients(self, count):
        self.calls.append("normalize")
        self.parameter.grad.mul_(self.denominator / count)

    def optim_step(self):
        self.calls.append("optimizer")
        self.optimizer_calls += 1
        norm = torch.nn.utils.clip_grad_norm_([self.parameter], 0.25)
        self.optimizer.step()
        self.num_completed_steps += 1
        return norm

    def finish_update(self):
        self.calls.append("finish")

    def abort_update(self):
        self.calls.append("abort")
        self.optimizer.zero_grad()


def _service():
    service = object.__new__(RLTrainerService)
    service._initialized = True
    service._closed = False
    service._version = 0
    service._stream_update = None
    service._stream_failed = False
    service._config = SimpleNamespace(
        algorithm=SimpleNamespace(name="grpo", loss_reduction="token_mean", tis=None, num_prompts_per_step=2),
        generator=SimpleNamespace(image_inputs=False),
        schedule=SimpleNamespace(max_policy_age=0),
        train=SimpleNamespace(seq_len=16),
        resources=SimpleNamespace(
            trainer_cache_release_free_fraction=None, trainer_tail_cache_release_free_fraction=None,
        ),
    )
    service._engine = _Engine()
    service._mtp = None
    service._logprob_observer = None
    service._muon_expert_probe = None
    service._plan = SimpleNamespace(rl=SimpleNamespace(block_metrics=False, inkling2_muon_runtime_probe=False))
    service._current_lr_metrics = lambda: {}

    released = []

    async def release():
        released.append("release")

    service._batcher_for_group_count = lambda count, *, fresh: SimpleNamespace(maybe_release_oldest_batch=release)

    def pack_groups(batcher, groups):
        leaves = [[SimpleNamespace(count=group.count, target=group.target)] for group in groups]
        for (leaf,) in leaves:
            leaf.preprocess_images = lambda leaf=leaf: leaf
        by_version = Counter()
        for group in groups:
            by_version[group.rollouts[0].policy_version] += group.count
        counts = sum(by_version.values())
        return SimpleNamespace(
            global_loss_token_counts=torch.tensor([counts]),
            global_routing_token_counts=torch.tensor([counts + len(groups)]),
            microbatch_groups=leaves,
        ), dict(by_version)

    service._pack_training_groups = pack_groups
    service._packed_rank_column = lambda batch, version, metrics: (0, batch.microbatch_groups)
    return service, released


def _group(group_id, count, target, *versions):
    return SimpleNamespace(
        group_id=group_id,
        count=count,
        target=target,
        rollouts=tuple(SimpleNamespace(policy_version=v) for v in (versions or (0, 0))),
    )


def test_stream_update_matches_uneven_token_weighted_adamw():
    service, released = _service()
    whole, _ = _service()
    groups = (
        _group("few", 1, -2),
        _group("many", 9, 1),
    )
    split_result = asyncio.run(service.train_stream_with_metrics(((groups[0],), (groups[1],)), 0))
    whole_result = asyncio.run(whole.train_stream_with_metrics((groups,), 0))

    assert split_result.policy_version == whole_result.policy_version == 1
    assert split_result.metrics["batch/num_loss_tokens"] == whole_result.metrics["batch/num_loss_tokens"] == 10
    assert split_result.metrics["loss"] == pytest.approx(0.85)
    assert split_result.metrics["loss/mean"] == pytest.approx(whole_result.metrics["loss/mean"])
    assert split_result.metrics["ratio/max"] == 1.5
    assert split_result.metrics["grad_norm"] == pytest.approx(whole_result.metrics["grad_norm"])
    assert service._engine.optimizer_calls == whole._engine.optimizer_calls == 1
    torch.testing.assert_close(service._engine.parameter, whole._engine.parameter)
    for name, value in service._engine.optimizer.state[service._engine.parameter].items():
        torch.testing.assert_close(value, whole._engine.optimizer.state[whole._engine.parameter][name])
    assert service._engine.calls == ["begin", "backward", "backward", "normalize", "optimizer", "finish"]
    assert released == ["release", "release"]


def test_stream_abort_after_early_backward_releases_batch_and_leaves_version():
    service, released = _service()
    group = (_group("first", 3, 2),)

    async def exercise():
        await service.begin_stream(0)
        receipt = await service.accumulate_stream(group, 0)
        assert receipt["loss_tokens"] == 3
        assert service._engine.parameter.grad is not None
        await service.abort_stream(0)
        await service.abort_stream(0)

    asyncio.run(exercise())
    assert released == ["release"]
    assert service._engine.parameter.grad is None
    assert service._version == 0
    assert service._engine.optimizer_calls == 0
    result = asyncio.run(service.train_stream_with_metrics(((_group("next", 5, 3),),), 0))
    assert result.metrics[LOSS_TOKENS_BY_POLICY_AGE] == {"0": 5}


def test_duplicate_group_discards_open_update_before_optimizer():
    service, released = _service()
    group = (_group("duplicate", 3, 2),)
    with pytest.raises(TrainerStateError, match="duplicate rollout group"):
        asyncio.run(service.train_stream_with_metrics((group, group), 0))
    assert service._engine.parameter.grad is None
    assert service._version == 0
    assert service._engine.calls == ["begin", "backward", "abort"]
    assert released == ["release"]


@pytest.mark.parametrize("versions, reason", [((0, 1), "mixed"), ((1, 1), "invalid")])
def test_stream_refuses_group_with_invalid_policy_provenance(versions, reason):
    service, released = _service()
    with pytest.raises(TrainerStateError, match=reason):
        asyncio.run(service.train_stream_with_metrics(((_group("wrong", 2, 1, *versions),),), 0))
    assert service._engine.calls == ["begin", "abort"]
    assert not released


def test_age_one_ppo_clip_stream_preserves_ordered_r3_routes_in_one_update():
    """Age-one admissions retain each sibling's R3 payload across dispatches."""
    from titaninfra.rl.expert_replay import RoutedExpertsArtifact
    from titaninfra.rl.types import Completion

    service, released = _service()
    service._version = 2
    service._engine.num_completed_steps = 2
    service._config.algorithm = SimpleNamespace(
        name="grpo",
        loss_reduction="token_mean",
        tis=None,
        num_prompts_per_step=2,
        off_policy_correction="ppo_clip",
        expert_replay=SimpleNamespace(enabled=True),
    )
    service._config.schedule = SimpleNamespace(max_policy_age=1)

    def group(group_id, route_markers):
        siblings = tuple(
            SimpleNamespace(
                policy_version=1,
                turns=(SimpleNamespace(completion=Completion(
                    token_ids=(10, 11),
                    behavior_logprobs=(-0.1, -0.2),
                    finish_reason="stop",
                    policy_version=1,
                    message={"role": "assistant", "content": "answer"},
                    request_id=f"{group_id}-{index}",
                    routed_experts=RoutedExpertsArtifact(
                        data=marker, shape=(1, 27, 6), dtype="uint8",
                    ),
                )),),
            )
            for index, marker in enumerate(route_markers)
        )
        return SimpleNamespace(group_id=group_id, count=len(siblings), target=0.25, rollouts=siblings)

    first = group("age-one-first", (b"r3-a0", b"r3-a1"))
    second = group("age-one-second", (b"r3-b0", b"r3-b1"))
    packed_routes = []

    def pack_groups(batcher, groups):
        leaves = []
        for item in groups:
            for rollout in item.rollouts:
                leaf = SimpleNamespace(count=1, target=item.target)
                leaf.route_marker = rollout.turns[0].completion.routed_experts.data
                leaf.preprocess_images = lambda leaf=leaf: leaf
                leaves.append(leaf)
                packed_routes.append(leaf.route_marker)
        counts = len(leaves)
        return SimpleNamespace(
            global_loss_token_counts=torch.tensor([counts]),
            global_routing_token_counts=torch.tensor([counts + len(leaves)]),
            microbatch_groups=[[leaf] for leaf in leaves],
        ), {1: counts}

    service._pack_training_groups = pack_groups
    original_accumulate = service._engine.accumulate
    observed_dispatch_routes = []

    def accumulate(**kwargs):
        observed_dispatch_routes.append(
            [leaf.route_marker for group_rows in kwargs["microbatch_groups"] for leaf in group_rows]
        )
        return original_accumulate(**kwargs)

    service._engine.accumulate = accumulate
    result = asyncio.run(service.train_stream_with_metrics(((first,), (second,)), 2))

    assert service._config.algorithm.off_policy_correction == "ppo_clip"
    assert service._config.algorithm.expert_replay.enabled
    assert packed_routes == [b"r3-a0", b"r3-a1", b"r3-b0", b"r3-b1"]
    assert observed_dispatch_routes == [[b"r3-a0", b"r3-a1"], [b"r3-b0", b"r3-b1"]]
    assert result.policy_version == 3
    assert result.metrics["stream/num_dispatches"] == 2
    assert service._engine.optimizer_calls == 1
    assert service._engine.calls.count("optimizer") == 1
    assert service._version == 3
    assert released == ["release", "release"]


def test_stream_reports_complete_token_weighted_age_partition():
    service, _ = _service()
    service._version = service._engine.num_completed_steps = 1
    service._config.schedule.max_policy_age = 1
    groups = (_group("fresh", 2, 1, 1), _group("stale", 7, 1, 0))
    result = asyncio.run(service.train_stream_with_metrics(((groups[0],), (groups[1],)), 1))
    assert result.metrics[LOSS_TOKENS_BY_POLICY_AGE] == {"0": 2, "1": 7}
    assert result.metrics["batch/num_loss_tokens"] == 9


def test_stream_age_denominator_mismatch_aborts_before_update():
    service, _ = _service()
    pack = service._pack_training_groups

    def inconsistent(batcher, groups):
        batch, _ = pack(batcher, groups)
        return batch, {0: 1}

    service._pack_training_groups = inconsistent
    with pytest.raises(ValueError, match="global loss denominator"):
        asyncio.run(service.train_stream_with_metrics(((_group("first", 3, 2),),), 0))
    assert service._engine.calls == ["begin", "abort"]
    assert service._version == 0
