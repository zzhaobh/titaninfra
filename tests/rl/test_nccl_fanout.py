"""CPU contract tests for the trainer side of NCCL fanout."""

from __future__ import annotations

import asyncio
import logging
import sys
from dataclasses import dataclass, field
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from titaninfra.rl.services.trainer import VLLMWeightSyncClientAdapter
from titaninfra.rl.weights.nccl_fanout import can_fanout, send_weights_fanout


@dataclass
class _Info:
    names: list = field(default_factory=list)
    dtype_names: list = field(default_factory=list)
    shapes: list = field(default_factory=list)


class _Source:
    def __init__(self):
        self.metadata = [SimpleNamespace(name=k, dtype="torch.uint8", shape=(1,)) for k in "cabd"]
        self.passes = 0

    def iter_full(self):
        self.passes += 1
        for item in self.metadata:
            yield item.name, item.name.encode()


def _engine(source, *, sender=True, packed=True, device="cuda:0"):
    group = None
    if sender:
        group = SimpleNamespace(broadcast=Mock(), device=device)
    client = Mock()
    # Make this a faithful narrow client fake. Bare Mock otherwise fabricates
    # an _inner/current_version attribute and returns another Mock as the
    # observed version, which looks like a real mismatch to the fanout code.
    client._inner = client
    client.pending_weight_version = None
    client.current_version.return_value = None
    return SimpleNamespace(
        source=source,
        client=client,
        is_sender=sender,
        packed=packed,
        packed_buffer_size_bytes=2,
        packed_num_buffers=3,
        model_update_group=group,
        _sent_meta=None,
        _checked_iter=Mock(side_effect=lambda src, meta: src.iter_full()),
        _post_send_sync=Mock(),
    )


@pytest.fixture
def producer(monkeypatch):
    def pack(*, iterator, group, src, post_iter_func, buffer_size_bytes, num_buffers):
        assert (buffer_size_bytes, num_buffers) == (2, 3)
        buf = b""
        for item in iterator:
            buf += post_iter_func(item)
            if len(buf) == buffer_size_bytes:
                group.broadcast(buf, src=src)
                buf = b""
        assert not buf

    producer = Mock(side_effect=pack)
    prefix = "vllm.distributed.weight_transfer."
    monkeypatch.setitem(
        sys.modules, prefix + "nccl_engine", SimpleNamespace(NCCLWeightTransferUpdateInfo=_Info)
    )
    monkeypatch.setitem(
        sys.modules, prefix + "packed_tensor", SimpleNamespace(packed_nccl_broadcast_producer=producer)
    )
    return producer


def test_can_fanout():
    source = _Source()
    engines = [_engine(source) for _ in range(4)]
    assert not can_fanout([])
    assert not can_fanout(engines[:1])
    assert not can_fanout([SimpleNamespace(send_weights=Mock()), engines[0]])
    assert can_fanout(engines[:2]) and can_fanout(engines)
    assert not can_fanout([engines[0], _engine(_Source())])
    assert not can_fanout([engines[0], _engine(source, packed=False)])
    assert not can_fanout([engines[0], _engine(source, sender=False)])
    engines[-1].packed_num_buffers += 1
    assert not can_fanout(engines)
    for attr in vars(engines[0]):
        partial = _engine(source)
        delattr(partial, attr)
        assert not can_fanout([engines[0], partial])


@pytest.mark.parametrize("packed", [True, False])
def test_four_receivers_share_one_pass_and_version(producer, packed, caplog):
    source = _Source()
    engines = [_engine(source, packed=packed) for _ in range(4)]
    clients = [Mock() for _ in engines]
    barrier = Barrier(4, timeout=10)
    version_barrier = Barrier(4, timeout=10)
    for engine, client in zip(engines, clients, strict=True):
        client.update_weights.side_effect = lambda info: barrier.wait()
        async def current_version():
            version_barrier.wait()
            return "17"

        client.current_version.side_effect = current_version
        engine.client = VLLMWeightSyncClientAdapter(client)
        engine.client.pending_weight_version = "17"
    with caplog.at_level(logging.INFO, logger="titaninfra.rl.weights.nccl_fanout"):
        send_weights_fanout(engines, source)
    records = [line.split() for line in caplog.messages if line.startswith("rl_weight_replica_publish ")]
    assert len(records) == len(engines)
    for index, record in enumerate(records):
        fields = dict(field.split("=", 1) for field in record[1:])
        assert fields["generator_index"] == str(index)
        assert fields["weight_version"] == "17"
        assert float(fields["update_rpc_seconds"]) > 0
        assert float(fields["finish_rpc_seconds"]) > 0
        assert float(fields["version_rpc_seconds"]) > 0
    # The gather is a collective between the trainer ranks, so the receivers
    # share one pass over the source.
    assert source.passes == 1
    # The packed producer allocates its buffers on the group's device. Every
    # replica's trainer-side group lives on the trainer's own card, so one
    # producer over the fan-out view packs once and broadcasts the same
    # chunks to every group; the unpacked path sends every tensor to every
    # group with one broadcast each and needs no packed producer at all.
    assert producer.call_count == (1 if packed else 0)
    engines[0]._checked_iter.assert_called_once_with(source, source.metadata)
    chunks = [b"ca", b"bd"] if packed else [b"c", b"a", b"b", b"d"]
    # The fan-out view forwards the stream argument to every group; the
    # packed producer leaves it unset and relies on the current stream.
    sends = [call(chunk, src=0, stream=None) for chunk in chunks]
    for i, (engine, client) in enumerate(zip(engines, clients, strict=True)):
        assert engine.model_update_group.broadcast.call_args_list == sends
        client.start_update.assert_called_once_with()
        client.update_weights.assert_called_once_with(
            {"names": list("cabd"), "dtype_names": ["uint8"] * 4, "shapes": [[1]] * 4}
        )
        client.finish_update.assert_called_once_with("17")
        client.current_version.assert_called_once_with()
        assert engine.client.pending_weight_version is None
        assert engine._post_send_sync.call_count == int(i == 0)


def test_packed_fallback_when_replica_groups_differ_in_device(producer):
    """Groups on different cards cannot share one packed buffer."""
    source = _Source()
    engines = [
        _engine(source, device="cuda:0"),
        _engine(source, device="cuda:1"),
    ]
    send_weights_fanout(engines, source)
    # One producer per replica group, and the source is still walked once.
    assert producer.call_count == len(engines)
    assert source.passes == 1
    for engine in engines:
        # The fallback hands the real group to the producer, so the stream
        # argument is left unset.
        assert engine.model_update_group.broadcast.call_args_list == [
            call(b"ca", src=0),
            call(b"bd", src=0),
        ]


def test_non_sender_only_gathers_and_syncs():
    source = _Source()
    engines = [_engine(source, sender=False) for _ in range(4)]
    assert can_fanout(engines)
    send_weights_fanout(engines, source)
    assert source.passes == 1
    for i, engine in enumerate(engines):
        assert not engine.client.mock_calls
        assert engine._post_send_sync.call_count == int(i == 0)


def test_failed_sync_preserves_previous_metadata(producer):
    source = _Source()
    engines = [_engine(source), _engine(source)]
    previous = engines[0]._sent_meta = source.metadata[:1]
    engines[0]._post_send_sync.side_effect = RuntimeError("sync failed")
    with pytest.raises(RuntimeError, match="sync failed"):
        send_weights_fanout(engines, source)
    assert engines[0]._sent_meta is previous
    assert engines[1]._sent_meta is None


def test_metadata_cache_is_per_receiver(producer):
    source = _Source()
    engines = [_engine(source), _engine(source)]
    send_weights_fanout(engines, source)
    send_weights_fanout(engines, source)
    for engine in engines:
        assert engine.client.update_weights.call_args.args[0]["names"] == []
    engines[1]._sent_meta = None
    send_weights_fanout(engines, source)
    assert engines[0].client.update_weights.call_args.args[0]["names"] == []
    assert engines[1].client.update_weights.call_args.args[0]["names"] == list("cabd")
    assert source.passes == 3


@pytest.mark.parametrize("failure", ["update", "broadcast"])
def test_failure_skips_all_finishes_and_cache_updates(producer, failure, caplog):
    source = _Source()
    engines = [_engine(source) for _ in range(4)]
    target = engines[2]
    method = target.client.update_weights if failure == "update" else target.model_update_group.broadcast
    error = RuntimeError(failure)
    method.side_effect = error
    with caplog.at_level(logging.INFO, logger="titaninfra.rl.weights.nccl_fanout"), pytest.raises(RuntimeError) as caught:
        send_weights_fanout(engines, source)
    assert all(not line.startswith("rl_weight_replica_publish ") for line in caplog.messages)
    assert caught.value is error
    for engine in engines:
        engine.client.finish_weight_update.assert_not_called()
        engine._post_send_sync.assert_not_called()
        assert engine._sent_meta is None


@dataclass
class _SparseInfo(_Info):
    num_updates_list: list = field(default_factory=list)


@pytest.fixture
def sparse_chunk(monkeypatch):
    import torch

    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.weight_transfer.sparse_nccl_engine",
        SimpleNamespace(SparseNCCLWeightTransferUpdateInfo=_SparseInfo),
    )
    stream = object()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    engines = [
        SimpleNamespace(
            client=Mock(), is_sender=True, model_update_group=Mock(),
            _prepare_patches=Mock(side_effect=list), _post_send_sync=Mock(),
        )
        for _ in range(4)
    ]
    patches = [
        SimpleNamespace(
            name=name, indices=torch.arange(n, dtype=torch.int32),
            values=torch.ones(n, dtype=torch.bfloat16), full_shape=(n, 4),
        )
        for n, name in enumerate("ab", 1)
    ]
    return engines, patches, stream


def test_sparse_fanout_concurrent_receivers(sparse_chunk):
    from titaninfra.rl.weights.nccl_fanout import can_sparse_fanout, send_sparse_chunk_fanout

    engines, patches, stream = sparse_chunk
    assert can_sparse_fanout(engines)
    barrier = Barrier(len(engines), timeout=10)
    for engine in engines:
        engine.client.update_weights.side_effect = lambda info: barrier.wait()
    send_sparse_chunk_fanout(engines, iter(patches))
    for i, engine in enumerate(engines):
        engine._prepare_patches.assert_called_once_with(patches)
        engine.client.update_weights.assert_called_once_with({
            "names": ["a", "b"], "dtype_names": ["bfloat16"] * 2,
            "shapes": [[1, 4], [2, 4]], "num_updates_list": [1, 2],
        })
        assert engine.model_update_group.broadcast.call_args_list == [
            call(tensor, src=0, stream=stream)
            for p in patches for tensor in (p.indices, p.values)
        ]
        assert engine._post_send_sync.call_count == int(i == 0)


@pytest.mark.parametrize("sender", [True, False])
def test_sparse_fanout_empty_or_non_sender(sparse_chunk, sender):
    from titaninfra.rl.weights.nccl_fanout import send_sparse_chunk_fanout

    engines, patches, _ = sparse_chunk
    for engine in engines:
        engine.is_sender = sender
    send_sparse_chunk_fanout(engines, [] if sender else patches)
    for engine in engines:
        assert engine._prepare_patches.call_count == int(sender)
        engine.client.update_weights.assert_not_called()
        engine.model_update_group.broadcast.assert_not_called()
        engine._post_send_sync.assert_not_called()


@pytest.mark.parametrize("failure", ["update", "broadcast"])
def test_sparse_fanout_failure_skips_sync(sparse_chunk, failure, monkeypatch):
    from concurrent.futures import Future

    from titaninfra.rl.weights import nccl_fanout

    engines, patches, _ = sparse_chunk
    error = RuntimeError(failure)
    if failure == "update":
        # Make the failed RPC observable before the first broadcast, independent of scheduling.
        failed = Future()
        failed.set_exception(error)
        executor = Mock()
        executor.submit.return_value = failed
        monkeypatch.setattr(nccl_fanout, "ThreadPoolExecutor", Mock(return_value=executor))
    else:
        engines[2].model_update_group.broadcast.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        nccl_fanout.send_sparse_chunk_fanout(engines, patches)
    assert caught.value is error
    for engine in engines:
        engine._post_send_sync.assert_not_called()
        if failure == "update":
            engine.model_update_group.broadcast.assert_not_called()


@pytest.mark.parametrize('size,expected', [(255, False), (256, True)])
def test_expert_transfer_boundary(size, expected):
    import torch

    from titaninfra.rl.weights.nccl_fanout import fits_pack_buffer

    expert = SimpleNamespace(shape=(4, 8, 4), dtype=torch.bfloat16)
    assert fits_pack_buffer([expert], size) is expected
    assert not fits_pack_buffer([SimpleNamespace(shape=(128, 2304, 2304), dtype=torch.bfloat16)], 1 << 30)


def test_direct_gathered_experts(producer):
    import torch

    from titaninfra.rl.weights.hf_source import _materialize_full
    from titaninfra.rl.weights.nccl_fanout import fits_pack_buffer

    original = torch.arange(128, dtype=torch.float32).reshape(4, 2, 4, 4).bfloat16()
    shards = original.chunk(4)
    distributed = SimpleNamespace(full_tensor=Mock(side_effect=lambda: torch.cat(shards)))
    meta = SimpleNamespace(name='model.llm.layers.0.mlp.experts.w13_weight', shape=(4, 8, 4), dtype=original.dtype)
    source = SimpleNamespace(
        metadata=[meta], iter_full=lambda: iter([(meta.name, _materialize_full(distributed).flatten(1, 2))])
    )
    engines = [_engine(source, packed=fits_pack_buffer(source.metadata, 2)) for _ in range(4)]
    send_weights_fanout(engines, source)
    distributed.full_tensor.assert_called_once()
    producer.assert_not_called()
    for engine in engines:
        tensor = engine.model_update_group.broadcast.call_args.args[0]
        assert tensor.shape == meta.shape
        assert torch.equal(tensor.view(torch.uint8), original.flatten(1, 2).view(torch.uint8))


def test_channel_plan_wrong_sender_does_not_contact_receivers(producer):
    source = _Source()
    engines = [_engine(source), _engine(source)]
    for engine in engines:
        engine.rank = 1
    with pytest.raises(ValueError, match="sender"):
        send_weights_fanout(engines, source)
    assert source.passes == 0
    for engine in engines:
        assert not engine.client.mock_calls


def test_channel_plan_second_finish_failure_invalidates_both_caches(producer):
    source = _Source()
    engines = [_engine(source), _engine(source)]
    send_weights_fanout(engines, source)
    finished = []

    def fail_second_finish():
        assert finished == [0]
        raise RuntimeError("receiver two")

    engines[0].client.finish_weight_update.side_effect = lambda: finished.append(0)
    engines[1].client.finish_weight_update.side_effect = fail_second_finish
    with pytest.raises(RuntimeError, match="receiver two"):
        send_weights_fanout(engines, source)
    assert all(engine._sent_meta is None for engine in engines)
    assert engines[0]._post_send_sync.call_count == 1


@pytest.mark.parametrize("failure", ["mismatch", "rpc", "missing", "malformed"])
def test_finished_version_readback_is_concurrent_and_failure_invalidates_caches(
    producer, failure
):
    source = _Source()
    engines = [_engine(source) for _ in range(3)]
    clients = [Mock() for _ in engines]
    barrier = Barrier(len(engines), timeout=10)
    for index, (engine, client) in enumerate(zip(engines, clients, strict=True)):
        async def current_version(replica=index):
            # The barrier proves all readbacks were launched before any was
            # awaited to completion by the sender.
            if failure in {"mismatch", "rpc"}:
                barrier.wait()
            if failure == "rpc" and replica == 1:
                raise ConnectionError("receiver unavailable")
            if failure == "malformed" and replica == 1:
                return 5
            return "4" if failure == "mismatch" and replica == 2 else "5"

        client.current_version.side_effect = current_version
        if failure == "missing" and index == 1:
            client.current_version = None
        engine.client = VLLMWeightSyncClientAdapter(client)
        engine.client.pending_weight_version = "5"

    expected = {
        "mismatch": "stale version",
        "rpc": "Failed to read weight version",
        "missing": "invalid weight version",
        "malformed": "invalid weight version",
    }[failure]
    with pytest.raises(RuntimeError, match=expected):
        send_weights_fanout(engines, source)
    for index, client in enumerate(clients):
        if failure == "missing" and index == 1:
            assert client.current_version is None
        else:
            assert client.current_version.call_count == 1
    assert all(engine._sent_meta is None for engine in engines)


def test_native_version_readback_timeout_reaches_all_training_ranks(monkeypatch, producer, caplog):
    import torch.distributed as dist

    from titaninfra.config import VLLMConfig
    from titaninfra.rl.backends.vllm.http import HttpResponse
    from titaninfra.rl.backends.vllm.weights import VLLMWeightClient

    source = _Source()
    engines = [_engine(source) for _ in range(2)]
    cancelled = False
    version_reads = []

    class Transport:
        def __init__(self, replica):
            self.replica = replica

        async def request(self, method, path, *, json_body=None, query=None):
            nonlocal cancelled
            if method == "GET":
                assert path == "/weight_info"
                version_reads.append(self.replica)
                if self.replica == 1:
                    try:
                        # If fanout never enforces its deadline, return the
                        # correct version later so the assertion fails cleanly.
                        await asyncio.sleep(0.5)
                    except asyncio.CancelledError:
                        cancelled = True
                        raise
                body = b'{"weight_version":"5"}'
            else:
                body = b"{}"
            return HttpResponse(200, {}, body)

    for replica, engine in enumerate(engines):
        config = VLLMConfig(
            base_url="http://127.0.0.1:1", request_timeout_seconds=None, weight_request_timeout_seconds=0.05
        )
        engine.client = VLLMWeightSyncClientAdapter(VLLMWeightClient(config, Transport(replica)))
        engine.client.pending_weight_version = "5"
        engine._sent_meta = source.metadata

    errors = []

    def agreement(output, local_error):
        errors.append(local_error)
        output[:] = [local_error, None]

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "all_gather_object", agreement)
    with (
        caplog.at_level(logging.INFO, logger="titaninfra.rl.weights.nccl_fanout"),
        pytest.raises(RuntimeError, match=r"receiver completion failed on global rank 0: .*replica 1.*0\.05"),
    ):
        send_weights_fanout(engines, source)
    assert cancelled
    assert sorted(version_reads) == [0, 1]
    assert errors[0] is None and "replica 1" in errors[1]
    assert not any(line.startswith("rl_weight_replica_publish ") for line in caplog.messages)
    for engine in engines:
        assert engine._sent_meta is None
        assert engine.client.pending_weight_version is None
        engine._post_send_sync.assert_not_called()


def test_channel_plan_unpacked_transfer_sends_contiguous_values(producer):
    import torch

    tensor = torch.arange(12).reshape(3, 4).T
    meta = SimpleNamespace(name="transpose", dtype=tensor.dtype, shape=tensor.shape)
    source = SimpleNamespace(metadata=[meta], iter_full=lambda: iter([(meta.name, tensor)]))
    engines = [_engine(source, packed=False) for _ in range(2)]
    send_weights_fanout(engines, source)
    for engine in engines:
        sent = engine.model_update_group.broadcast.call_args.args[0]
        assert sent.is_contiguous()
        assert torch.equal(sent, tensor)


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("sender", [False, True])
@pytest.mark.parametrize("failure", ["start", "early_update", "finish", None])
def test_channel_failure_order(monkeypatch, producer, count, sender, failure):
    """Both roles must agree before gathering and again before synchronizing."""
    from concurrent.futures import Future

    import torch.distributed as dist

    from titaninfra.rl.weights import nccl_fanout

    events = []
    source = _Source()
    original = source.iter_full

    def gather():
        events.append("gather")
        yield from original()

    source.iter_full = gather
    engines = [_engine(source, sender=sender, packed=False) for _ in range(count)]
    engines[0]._post_send_sync.side_effect = lambda: events.append("sync")
    if sender:
        if failure == "start":
            engines[-1].client.start_weight_update.side_effect = RuntimeError("start")
        elif failure == "early_update":
            executor = Mock()
            futures = [Future() for _ in engines]
            futures[-1].set_exception(RuntimeError("early_update"))
            executor.submit.side_effect = futures
            monkeypatch.setattr(nccl_fanout, "ThreadPoolExecutor", Mock(return_value=executor))
        elif failure == "finish":
            engines[-1].client.finish_weight_update.side_effect = RuntimeError("finish")

    def agreement(output, local_error):
        events.append("agreement")
        at_failure = (failure in ("start", "early_update") and source.passes == 0) or (
            failure == "finish" and source.passes == 1
        )
        if sender:
            assert bool(local_error) == at_failure
        else:
            assert local_error is None
        output[:] = [f"RuntimeError: {failure}" if at_failure else None, None]

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "all_gather_object", agreement)
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            send_weights_fanout(engines, source)
        assert all(e._sent_meta is None for e in engines)
    else:
        send_weights_fanout(engines, source)
    expected = ["agreement"]
    if failure not in ("start", "early_update"):
        expected += ["gather", "agreement"]
    if not failure:
        expected.append("sync")
    assert events == expected
