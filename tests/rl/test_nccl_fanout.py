"""CPU contract tests for the trainer side of NCCL fanout."""

from __future__ import annotations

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


def _engine(source, *, sender=True, packed=True):
    return SimpleNamespace(
        source=source,
        client=Mock(),
        is_sender=sender,
        packed=packed,
        packed_buffer_size_bytes=2,
        packed_num_buffers=3,
        model_update_group=Mock() if sender else None,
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
def test_four_receivers_share_one_pass_and_version(producer, packed):
    source = _Source()
    engines = [_engine(source, packed=packed) for _ in range(4)]
    clients = [Mock() for _ in engines]
    barrier = Barrier(4, timeout=10)
    for engine, client in zip(engines, clients, strict=True):
        client.update_weights.side_effect = lambda info: barrier.wait()
        engine.client = VLLMWeightSyncClientAdapter(client)
        engine.client.pending_weight_version = "17"
    send_weights_fanout(engines, source)
    assert source.passes == 1
    assert producer.call_count == int(packed)
    engines[0]._checked_iter.assert_called_once_with(source, source.metadata)
    chunks = [b"ca", b"bd"] if packed else [b"c", b"a", b"b", b"d"]
    for i, (engine, client) in enumerate(zip(engines, clients, strict=True)):
        assert engine.model_update_group.broadcast.call_args_list == [
            call(chunk, src=0, stream=None) for chunk in chunks
        ]
        client.start_update.assert_called_once_with()
        client.update_weights.assert_called_once_with(
            {"names": list("cabd"), "dtype_names": ["uint8"] * 4, "shapes": [[1]] * 4}
        )
        client.finish_update.assert_called_once_with("17")
        assert engine.client.pending_weight_version is None
        assert engine._post_send_sync.call_count == int(i == 0)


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
def test_failure_skips_all_finishes_and_cache_updates(producer, failure):
    source = _Source()
    engines = [_engine(source) for _ in range(4)]
    target = engines[2]
    method = target.client.update_weights if failure == "update" else target.model_update_group.broadcast
    error = RuntimeError(failure)
    method.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        send_weights_fanout(engines, source)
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
