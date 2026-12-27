"""Exercise column dispatch through the Monarch mesh endpoint contract."""

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from titaninfra.rl.services.group_distribution import PackedGroupDistributor


@dataclass
class Replies:
    results: tuple

    def values(self):
        return iter(self.results)


class Mesh:
    def __init__(self, ranks, call=None):
        self.ranks = ranks
        self.call = call

    def size(self):
        return len(self.ranks)

    def flatten(self, name):
        assert name == "rank"
        return self

    def split(self, *, rank, pp, dp):
        assert rank == ("pp", "dp", "cp_tp")
        assert (pp, dp) == (2, 2)
        return self

    def slice(self, *, dp):
        ids = (0, 1, 4, 5) if dp == 0 else (2, 3, 6, 7)
        return Mesh(tuple(self.ranks[i] for i in ids), self.call)

    @property
    def get_dp_rank(self):
        async def call():
            return Replies(self.ranks)

        return SimpleNamespace(call=call)

    @property
    def accumulate_packed_stream(self):
        return SimpleNamespace(call=self.call)


def _mesh(call=None):
    return Mesh((0, 0, 1, 1, 0, 0, 1, 1), call)


async def _bind(mesh):
    return await PackedGroupDistributor.bind(mesh, dp_degree=2, pp_degree=2, num_pp_microbatches=2)


def _batch():
    manifest = SimpleNamespace(
        layout=SimpleNamespace(dp_degree=2, num_pp_microbatches=2),
        behavior_versions=(2,),
        group_ids=("g1",),
        batch_index=1,
        loss_tokens=3,
        routing_tokens=4,
    )
    columns = (
        SimpleNamespace(dp_rank=0, padding_only=True),
        SimpleNamespace(dp_rank=1, padding_only=False),
    )
    return SimpleNamespace(manifest=manifest, column=columns.__getitem__), columns


def _receipt():
    return {"group_ids": ("g1",), "batch_index": 1, "loss_tokens": 3, "routing_tokens": 4}


def test_bind_rejects_a_runtime_dp_rank_mismatch():
    with pytest.raises(RuntimeError, match="trainer DP shard 1 reported ranks"):
        asyncio.run(_bind(Mesh((0, 0, 1, 0, 0, 0, 1, 1))))


def test_every_dp_shard_gets_its_own_column_and_checks_all_trainer_replies():
    batch, columns = _batch()
    entered = []

    async def call(column, version):
        assert version == 2
        entered.append(column)
        await asyncio.sleep(0)
        assert len(entered) == 2  # Both shards can enter the trainer collective.
        return Replies((_receipt(),) * 4)

    async def run():
        distributor = await _bind(_mesh(call))
        receipt = await distributor.dispatch(batch, expected_version=2)
        assert receipt.loss_tokens == 3
        assert entered == list(columns)

    asyncio.run(run())


@pytest.mark.parametrize("cancel", (True, False))
def test_dispatch_waits_for_the_other_shard_after_failure_or_cancellation(cancel):
    async def run():
        started = asyncio.Event()
        release = asyncio.Event()
        batch, _ = _batch()

        async def call(column, version):
            if column.dp_rank == 0:
                replies = (_receipt(),) * 3
                return Replies((*replies, {**_receipt(), "loss_tokens": 99}))
            started.set()
            await release.wait()
            return Replies((_receipt(),) * 4)

        distributor = await _bind(_mesh(call))
        task = asyncio.create_task(distributor.dispatch(batch, expected_version=2))
        await started.wait()
        if cancel:
            task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        with pytest.raises(RuntimeError, match="already in flight"):
            await distributor.dispatch(batch, expected_version=2)
        release.set()
        if cancel:
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(RuntimeError, match="different packed dispatch receipt"):
                await task

    asyncio.run(run())


def test_adapter_binds_and_routes_group_dispatches_only_when_enabled():
    from unittest.mock import AsyncMock

    from titaninfra.rl.runtime.monarch import _TrainerServiceAdapter

    actor = SimpleNamespace(
        packed_stream_options=SimpleNamespace(
            call=AsyncMock(return_value=Replies(({
                "batcher_kwargs": {
                    "dp_degree": 2,
                    "num_pp_microbatches": 2,
                    "num_tokens_per_microbatch_per_dp_rank": 16,
                    "max_context_length": 16,
                    "num_prompts_per_train_step": 2,
                    "pad_id": 0,
                    "hf_assets_path": None,
                    "rdma_min_tensor_bytes": None,
                },
                "pp_degree": 1,
                "dp_shard": 1,
                "spread_sparse": False,
            },) * 4)),
        ),
        begin_stream=SimpleNamespace(call=AsyncMock(return_value=Replies((None,) * 4))),
    )
    adapter = _TrainerServiceAdapter(actor, trainer_ranks=4)
    assert adapter._packed_stream is None
    assert actor.packed_stream_options.call.await_count == 0


def test_packed_stream_builds_one_indexed_batch_and_advances_after_receipt(monkeypatch):
    from types import SimpleNamespace

    import titaninfra.rl.services.trainer as trainer
    from titaninfra.rl.runtime.monarch import _PackedStream

    calls = []

    class Builder:
        def build(self, **kwargs):
            calls.append(("build", kwargs))
            return kwargs

    class Distributor:
        async def dispatch(self, batch, *, expected_version):
            calls.append(("dispatch", batch, expected_version))

    monkeypatch.setattr(
        trainer,
        "_build_training_sample_group",
        lambda group, algorithm, index, **kwargs: SimpleNamespace(group_id=index),
    )
    stream = _PackedStream(
        Builder(),
        Distributor(),
        SimpleNamespace(algorithm=object(), schedule=SimpleNamespace(max_policy_age=1)),
        version=4,
    )
    groups = (
        SimpleNamespace(group_id="g-a", rollouts=(SimpleNamespace(policy_version=3),)),
        SimpleNamespace(group_id="g-b", rollouts=(SimpleNamespace(policy_version=4),)),
    )

    async def exercise():
        await stream.accumulate(groups, 4)
        await stream.accumulate(groups[:1], 4)

    asyncio.run(exercise())
    assert calls[0][1]["update_key"] == 4
    assert calls[0][1]["batch_index"] == 0
    assert tuple(item.group_id for item in calls[0][1]["groups"]) == ("g-a", "g-b")
    assert tuple(item.sample_group.group_id for item in calls[0][1]["groups"]) == (0, 1)
    assert calls[1][2] == 4
    assert calls[2][1]["batch_index"] == 1
    assert calls[2][1]["groups"][0].sample_group.group_id == 0
    assert stream.group_count == 3
