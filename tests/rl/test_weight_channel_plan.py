"""Dense transfer agreement tests without a live process group."""

import asyncio
import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from titaninfra.rl.weights.hf_source import HFWeightMeta


def _source():
    return SimpleNamespace(
        metadata=[
            HFWeightMeta(name="x", dtype=torch.float32, shape=(2,), owners=(0, 1)),
            HFWeightMeta(name="y", dtype=torch.bfloat16, shape=(3,)),
        ],
        collective_plan=(("layer", ("x", "y")),),
        iter_full=Mock(),
    )


def _preflight(source, *, rank=0, **kwargs):
    from titaninfra.rl.weights.channel_plan import preflight_channels

    return preflight_channels(
        source, rank=rank, replicas=("http://first", "http://second"), base_port=29500, workers=4, **kwargs
    )


def _distributed(monkeypatch, rank=0, mutate=lambda x: x):
    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)

    def gather(output, local):
        output[rank] = local
        output[1 - rank] = mutate(replace(local, rank=1 - rank))

    monkeypatch.setattr(dist, "all_gather_object", gather)


@pytest.mark.parametrize("rank", [0, 1])
def test_channel_plan_sender_and_non_sender(monkeypatch, rank):
    _distributed(monkeypatch, rank)
    source = _source()
    plans = _preflight(source, rank=rank)
    assert [p.replica for p in plans] == ["http://first", "http://second"]
    assert [p.port for p in plans] == [29500, 29501]
    for plan in plans:
        assert plan.trainers == (0,)
        assert plan.rank_offset == 1 and plan.world_size == 5
        assert plan.worker_rank(dp_index=1, model_world_size=2, rank=1) == 4
    source.iter_full.assert_not_called()


def _source_with_placements():
    source = _source()
    source.collective_plan = (
        (
            "layer",
            (
                ("sharded", (2,), "torch.float32", (0, 1), ("S(0)",), (2,), True),
                ("replicated", (3,), "torch.bfloat16", None, (), None, False),
            ),
            ("x", "y"),
        ),
    )
    return source


def test_channel_plan_writes_initial_agreement_evidence(monkeypatch, tmp_path):
    _distributed(monkeypatch, mutate=lambda peer: replace(peer, host="peer", device="cuda:1"))
    path = tmp_path / "weight-transfer-plan.json"
    source = _source_with_placements()
    _preflight(source, evidence_path=path)

    original = path.read_bytes()
    receipt = json.loads(original)
    assert receipt["wire_metadata"] == [
        ["x", "torch.float32", [2], [0, 1]],
        ["y", "torch.bfloat16", [3], None],
    ]
    assert receipt["collective_plan"] == json.loads(json.dumps(source.collective_plan))
    assert receipt["planned_counts"] == {
        "components": 1,
        "input_tensors": 2,
        "wire_tensors": 2,
        "full_tensor_calls": 1,
    }
    wire_and_components = [receipt["wire_metadata"], receipt["collective_plan"]]
    digest = hashlib.sha256(json.dumps(wire_and_components, separators=(",", ":")).encode()).hexdigest()
    assert [(row["rank"], row["digest"]) for row in receipt["trainers"]] == [(0, digest), (1, digest)]
    assert receipt["trainers"][1]["host"] == "peer"
    assert receipt["trainers"][1]["device"] == "cuda:1"

    source.metadata.reverse()
    _preflight(source, evidence_path=path)
    assert path.read_bytes() == original
    source.iter_full.assert_not_called()


def test_channel_plan_nonzero_rank_does_not_write_evidence(monkeypatch, tmp_path):
    _distributed(monkeypatch, rank=1)
    path = tmp_path / "weight-transfer-plan.json"
    _preflight(_source_with_placements(), rank=1, evidence_path=path)
    assert not path.exists()


def test_channel_plan_mismatch_does_not_write_evidence(monkeypatch, tmp_path):
    _distributed(monkeypatch, mutate=lambda peer: replace(peer, digest="different"))
    path = tmp_path / "weight-transfer-plan.json"
    with pytest.raises(ValueError, match="disagree"):
        _preflight(_source_with_placements(), evidence_path=path)
    assert not path.exists()


def test_channel_plan_evidence_write_failure_keeps_agreement(monkeypatch, tmp_path, caplog):
    _distributed(monkeypatch)
    path = tmp_path / "missing-directory" / "weight-transfer-plan.json"
    plans = _preflight(_source_with_placements(), evidence_path=path)
    assert len(plans) == 2
    assert not path.exists()
    assert "weight transfer plan evidence" in caplog.text.lower()


@pytest.mark.parametrize("change", ["reverse", "missing", "owners", "component", "replicas"])
def test_channel_plan_disagreement_before_gather(monkeypatch, change):
    source = _source()
    peer = _source()
    if change == "reverse":
        peer.metadata.reverse()
    elif change == "missing":
        peer.metadata.pop()
    elif change == "owners":
        peer.metadata[0] = replace(peer.metadata[0], owners=(0,))
    elif change == "component":
        peer.collective_plan = (("layer", ("y", "x")),)
    captured = []
    _distributed(monkeypatch, rank=1, mutate=lambda x: captured.append(x) or x)
    _preflight(peer, rank=1)
    other = replace(captured[0], rank=1)
    if change == "replicas":
        other = replace(other, replicas=other.replicas[::-1])
    _distributed(monkeypatch, mutate=lambda _: other)
    with pytest.raises(ValueError, match="disagree"):
        _preflight(source)
    source.iter_full.assert_not_called()


@pytest.mark.parametrize("change", ["placement", "full_tensor"])
def test_channel_plan_disagrees_on_input_materialization_with_identical_wire(monkeypatch, change):
    source = _source_with_placements()
    peer = _source_with_placements()
    ((component, (shard, plain), outputs),) = peer.collective_plan
    if change == "placement":
        shard = (*shard[:4], ("R",), *shard[5:])
    else:
        shard = (*shard[:-1], False)
    peer.collective_plan = ((component, (shard, plain), outputs),)

    captured = []
    _distributed(monkeypatch, rank=1, mutate=lambda row: captured.append(row) or row)
    _preflight(peer, rank=1)
    _distributed(monkeypatch, mutate=lambda _: replace(captured[0], rank=1))

    with pytest.raises(ValueError, match="disagree"):
        _preflight(source)
    source.iter_full.assert_not_called()
    peer.iter_full.assert_not_called()


@pytest.mark.parametrize("owners", [(1, 0), (0, 2)])
def test_channel_plan_invalid_ownership_still_joins_preflight(monkeypatch, owners):
    calls = []
    _distributed(monkeypatch, mutate=lambda x: calls.append(x) or x)
    source = _source()
    source.metadata[0] = replace(source.metadata[0], owners=owners)
    with pytest.raises(ValueError, match="owner"):
        _preflight(source)
    assert len(calls) == 1


def test_channel_plan_rejects_node_local_zero(monkeypatch):
    _distributed(monkeypatch, rank=1)
    with pytest.raises(ValueError, match="global rank"):
        _preflight(_source(), rank=0)


def test_channel_plan_worker_readback(monkeypatch):
    import os

    from titaninfra.rl.backends.vllm.digest_extension import DigestWorker
    from titaninfra.rl.weights.channel_plan import ChannelPlan

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(uuid=f"GPU-{device.index}"))
    plan = ChannelPlan("http://first", 29500, 4, (0,))
    worker = DigestWorker()
    worker.parallel_config = SimpleNamespace(data_parallel_index=0, world_size=2, rank=0)
    worker.device = torch.device("cuda:0")
    engine = worker.weight_transfer_engine = SimpleNamespace(model_update_group=None, rank_offset=1)
    rows = []
    for index in range(4):
        worker.parallel_config.data_parallel_index, worker.parallel_config.rank = divmod(index, 2)
        worker.device = torch.device(f"cuda:{index}")
        rows.append(worker.titaninfra_weight_channel())
        assert rows[-1]["gpu_uuid"] == f"GPU-{index}"
        assert rows[-1]["pid"] == os.getpid()
    plan.check_workers(rows, initialized=False)
    with pytest.raises(ValueError, match="worker"):
        plan.check_workers(rows[:-1], initialized=False)
    for index, row in enumerate(rows):
        worker.parallel_config.data_parallel_index, worker.parallel_config.rank = divmod(index, 2)
        worker.device = torch.device(row["device"])
        engine.model_update_group = SimpleNamespace(rank=1 + index, world_size=5)
        rows[index] = worker.titaninfra_weight_channel()
    plan.check_workers(rows[::-1], initialized=True)
    for bad in (
        {"channel_rank": 1},
        {"rank_offset": 2},
        {"world_size": 6},
        {"rank": 2},
        {"pid": False},
        {"pid": -1},
        {"gpu_uuid": None},
        {"gpu_uuid": ""},
    ):
        with pytest.raises(ValueError, match="worker"):
            plan.check_workers([*rows[:-1], rows[-1] | bad], initialized=True)


def test_channel_plan_colocation_keeps_stable_identity_without_requiring_exclusive_devices():
    from unittest.mock import AsyncMock

    from titaninfra.rl.weights.channel_plan import ChannelPlan, read_channel_workers

    plans = [ChannelPlan(f"http://replica-{i}", 29500 + i, 1, (0,)) for i in range(2)]
    clients = []
    for i in range(2):
        row = dict(
            host="gpu-host", device="cuda:0", gpu_uuid="GPU-shared", pid=200 + i, dp_index=0, model_world_size=1, rank=0
        )
        clients.append(
            SimpleNamespace(
                weight_channel=AsyncMock(
                    side_effect=[
                        [row | dict(channel_rank=None, rank_offset=None, world_size=None)],
                        [row | dict(channel_rank=1, rank_offset=1, world_size=2)],
                    ]
                )
            )
        )
    before = asyncio.run(read_channel_workers(plans, clients, disjoint=False))
    live = asyncio.run(read_channel_workers(plans, clients, disjoint=False, previous=before))
    assert [(row["pid"], row["gpu_uuid"]) for row in live] == [(200, "GPU-shared"), (201, "GPU-shared")]


@pytest.mark.parametrize("failed", [False, True])
def test_channel_worker_inventory_reads_overlap_and_drain(failed):
    from titaninfra.rl.weights.channel_plan import ChannelPlan, read_channel_workers

    async def exercise():
        started = [asyncio.Event(), asyncio.Event()]
        release = asyncio.Event()
        error = RuntimeError("inventory unavailable")

        async def read(index):
            started[index].set()
            if index == 0:
                await release.wait()
            elif failed:
                raise error
            return [{
                "host": "gpu-host", "device": f"cuda:{index}", "gpu_uuid": f"GPU-{index}", "pid": 200 + index,
                "dp_index": 0, "model_world_size": 1, "rank": 0,
                "channel_rank": None, "rank_offset": None, "world_size": None,
            }]

        async def first():
            return await read(0)

        async def second():
            return await read(1)

        plans = [ChannelPlan(f"http://replica-{i}", 29500 + i, 1, (0,)) for i in range(2)]
        clients = [SimpleNamespace(weight_channel=first), SimpleNamespace(weight_channel=second)]
        inventory = asyncio.create_task(read_channel_workers(plans, clients, disjoint=True))
        try:
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in started)), timeout=2)
            assert not inventory.done()
            release.set()
            if failed:
                with pytest.raises(RuntimeError, match="replica 1") as caught:
                    await inventory
                assert caught.value.__cause__ is error
            else:
                assert [row["gpu_uuid"] for row in await inventory] == ["GPU-0", "GPU-1"]
        finally:
            if not inventory.done():
                inventory.cancel()
                await asyncio.gather(inventory, return_exceptions=True)

    asyncio.run(exercise())
