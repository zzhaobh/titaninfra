"""Sparse checkpoint coordinates and transactional BF16 publication on CPU."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor import Shard
from torch.distributed.tensor.placement_types import _StridedShard

from titaninfra.rl.weights.hf_source import ExportScope
from titaninfra.rl.weights.sparse_delta import SparseDeltaWeightSource


@pytest.mark.parametrize('mode', ['fanout', 'single', 'mixed', 'failure'])
def test_publish_sparse_dispatch(mode, monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from titaninfra.rl.services.trainer import RLTrainerService
    from titaninfra.rl.weights import nccl_fanout

    patches = [object()]
    engines = [
        SimpleNamespace(
            client=Mock(), is_sender=True, model_update_group=Mock(),
            _prepare_patches=Mock(), _post_send_sync=Mock(), send_weight_chunk=Mock(),
        )
        for _ in range(1 if mode == 'single' else 2)
    ]
    if mode == 'mixed':
        del engines[-1]._prepare_patches
    source = SimpleNamespace(
        seeded=True, rank=0, collective_step=nullcontext,
        diff=lambda: (chunk for chunk in [patches]), consume_last_delta_metrics=dict,
    )
    service = SimpleNamespace(
        _transfer_source=source, _transfer_engines=engines,
        _transfer_clients=[e.client for e in engines], _stage_pending_weight_version=Mock(),
    )
    send = Mock()
    monkeypatch.setattr(nccl_fanout, 'send_sparse_chunk_fanout', send)
    if mode == 'failure':
        send.side_effect = RuntimeError('failed fanout')
        with pytest.raises(RuntimeError, match='failed fanout'):
            RLTrainerService._publish_sparse(service, 1, {})
        for engine in engines:
            engine.client.finish_weight_update.assert_not_called()
            engine.send_weight_chunk.assert_not_called()
        return

    RLTrainerService._publish_sparse(service, 1, {})
    if mode == 'fanout':
        send.assert_called_once_with(engines, patches)
    else:
        send.assert_not_called()
    for engine in engines:
        engine.client.start_weight_update.assert_called_once_with()
        engine.client.finish_weight_update.assert_called_once_with()
        if mode == 'fanout':
            engine.send_weight_chunk.assert_not_called()
        else:
            engine.send_weight_chunk.assert_called_once_with(patches)


def test_sparse_transfer_factory_real_init_info(monkeypatch):
    from importlib.util import find_spec
    from unittest.mock import create_autospec

    if find_spec('vllm') is None:
        pytest.skip('requires vLLM')
    from vllm.distributed.weight_transfer.sparse_nccl_engine import (
        SparseNCCLTrainerInitInfo,
        SparseNCCLTrainerWeightTransferEngine,
    )

    from titaninfra.rl.services.trainer import _default_transfer_factory

    init = create_autospec(SparseNCCLTrainerWeightTransferEngine.trainer_init)
    monkeypatch.setattr(SparseNCCLTrainerWeightTransferEngine, 'trainer_init', init)
    monkeypatch.setenv('TITANINFRA_RL_NCCL_INFERENCE_WORKERS', '2')
    client = object()
    engine = _default_transfer_factory(
        backend='sparse_nccl', rank=1, client=client, source=None, master_port=29517,
        generator_config=SimpleNamespace(base_url='http://inference.test:18091'),
    )
    assert engine is init.return_value
    init.assert_called_once()
    info, = init.call_args.args
    assert type(info) is SparseNCCLTrainerInitInfo
    assert type(info).__name__ == 'SparseNCCLTrainerInitInfo'
    assert (info.master_address, info.master_port) == ('inference.test', 29517)
    assert (info.world_size, info.rank) == (3, 1)
    assert init.call_args.kwargs['client'] is client


class Adapter:
    def to_hf(self, state, *, to_quantized_layout=False):
        assert to_quantized_layout is False
        out = {}
        for key, value in state.items():
            if value.is_meta:
                assert value.dtype == torch.bfloat16
            if key == 'group':
                for i, expert in enumerate(value.unbind()):
                    gate, up = expert.chunk(2)
                    out[f'lm.experts.{i}.gate_proj.weight'] = gate
                    out[f'lm.experts.{i}.up_proj.weight'] = up
            elif key == 'w13':
                out['lm.gate_proj.weight'], out['lm.up_proj.weight'] = value.unbind()
            elif key == 'fused':
                out['lm.a'], out['lm.b'] = value.chunk(2, dim=1)
            else:
                out['lm.' + key] = value
        return out

    def _caculate_indices_from_placements(self, dim, dim_size, dtensor_placements, device_mesh):
        assert dim == 0 and dtensor_placements[0].split_factor == 2
        outer, inner = device_mesh.get_coordinate()
        start = inner * device_mesh.mesh.size(0) + outer
        return start, start + 1


class Local:
    def __init__(self, tensor, rank, expert=False):
        self.shape = tensor.shape
        self.dtype = tensor.dtype
        self.tensor = tensor
        self.local = tensor.chunk(2)[rank]
        self.placements = (_StridedShard(0, split_factor=2), Shard(0)) if expert else (Shard(0),)
        self.device_mesh = SimpleNamespace(
            mesh=torch.arange(2).reshape(1, 2) if expert else torch.arange(2),
            get_coordinate=lambda: [0, rank] if expert else [rank],
        )

    def to_local(self):
        return self.local

    def full_tensor(self):
        return self.tensor


def source(state, keys):
    return SparseDeltaWeightSource(
        state_dict=state, adapter=Adapter(), transfer_dtype=torch.bfloat16,
        scope=ExportScope(('lm.',), ('vision.',), 'rev'), expected_hf_keys=[*keys, 'vision.x'],
    )


def test_adapter_runtime_error_propagates(monkeypatch):
    error = RuntimeError('device failure')

    def fail(self, state, *, to_quantized_layout):
        assert to_quantized_layout is False
        raise error

    monkeypatch.setattr(Adapter, 'to_hf', fail)
    with pytest.raises(RuntimeError) as caught:
        source({'x': torch.ones(2)}, ['lm.x'])
    assert caught.value is error


def test_rollback_includes_ulp_and_signed_zero():
    x = torch.tensor([0., 1., 2.])
    s = source({'x': x}, ['lm.x'])
    assert s.completeness().frozen == ('vision.x',)
    with s.publish_transaction():
        list(s.prime())
    assert s.consume_last_ulp_metrics()['version'] == 1
    assert s.consume_last_delta_metrics()['changed_bf16_elements'] == 3
    x[:] = torch.tensor([-0., 1.00001, 7.])
    with pytest.raises(RuntimeError, match='finish'):
        with s.publish_transaction():
            list(s.diff())
            raise RuntimeError('finish')
    assert s.consume_last_ulp_metrics() is s.consume_last_delta_metrics() is None
    with s.publish_transaction():
        [[patch]] = list(s.diff())
    assert patch.indices.tolist() == [0, 2]
    assert torch.equal(patch.values.view(torch.int16), x[::2].bfloat16().view(torch.int16))
    assert s.consume_last_ulp_metrics()['version'] == 2
    assert s.consume_last_delta_metrics()['sparse_wire_bytes'] == 12
    assert list(s.diff()) == []
    assert s.consume_last_delta_metrics()['zero_change_keys'] == 1


def test_reject_column_and_unknown_fusion():
    x = Local(torch.ones(4, 4), 0)
    x.placements = (Shard(1),)
    with pytest.raises(ValueError, match='row'):
        source({'x': x}, ['lm.x'])
    with pytest.raises(ValueError, match='fused'):
        source({'fused': x.tensor}, ['lm.a', 'lm.b'])


def _stacked_worker(rank, rendezvous):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import distribute_tensor

    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=45))
    try:
        mesh = init_device_mesh('cpu', (4,), mesh_dim_names=('dp_shard',))
        full = torch.arange(48.).reshape(2, 8, 3)
        shard = distribute_tensor(full, mesh, [Shard(1)])
        reference = Adapter().to_hf({'w13': full})
        s = source({'w13': shard}, reference)
        served = {k: torch.empty_like(v, dtype=torch.bfloat16) for k, v in reference.items()}
        for step, count in enumerate((48, 2, 0)):
            if step == 1:
                full[0, 0, 0], full[1, 7, 1] = -0., 99.
                shard.to_local().copy_(full.chunk(4, dim=1)[rank])
            chunks = list(s.diff() if step else s.prime())
            assert s.consume_last_delta_metrics()['changed_bf16_elements'] == count
            if rank:
                assert all(not chunk for chunk in chunks)
                continue
            seen = set()
            for chunk in chunks:
                for p in chunk:
                    served[p.name].view(-1)[p.indices.long()] = p.values
                    seen.update((p.name, i) for i in p.indices.tolist())
            assert len(seen) == count
            if step == 1:
                assert seen == {('lm.gate_proj.weight', 0), ('lm.up_proj.weight', 22)}
            for k, v in reference.items():
                assert torch.equal(served[k].view(torch.int16), v.bfloat16().view(torch.int16))
    finally:
        dist.destroy_process_group()


def test_stacked_shard1_matches_full_export(tmp_path):
    torch.multiprocessing.spawn(_stacked_worker, args=((tmp_path / 'init').as_uri(),), nprocs=4)


def _worker(rank, rendezvous):
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=45))
    try:
        state = {
            'w': Local(torch.arange(12.).reshape(4, 3), rank),
            'norm': Local(torch.arange(4.), rank),
            'group': Local(torch.arange(24.).reshape(2, 4, 3), rank, True),
        }
        reference = Adapter().to_hf({k: v.full_tensor() for k, v in state.items()})
        s = source(state, reference)
        served = {k: torch.empty_like(v, dtype=torch.bfloat16) for k, v in reference.items()}
        for step, expected in enumerate([40, 3, 0]):
            if step == 1:
                state['w'].tensor[3, 1] = 70
                state['norm'].tensor[0] = 80
                state['group'].tensor[1, 3, 2] = 90
            with s.publish_transaction():
                chunks = list(s.diff() if step else s.prime())
            assert s.consume_last_delta_metrics()['changed_bf16_elements'] == expected
            if rank:
                assert all(chunk == [] for chunk in chunks)
                continue
            seen = set()
            for chunk in chunks:
                for patch in chunk:
                    assert patch.indices.dtype == torch.int32 and patch.values.dtype == torch.bfloat16
                    assert patch.full_shape == tuple(served[patch.name].shape)
                    served[patch.name].view(-1)[patch.indices.long()] = patch.values
                    seen.update((patch.name, i) for i in patch.indices.tolist())
            assert len(seen) == expected
            if step == 1:
                assert seen == {('lm.w', 10), ('lm.norm', 0), ('lm.experts.1.up_proj.weight', 5)}
            for key, value in reference.items():
                assert torch.equal(served[key].view(torch.int16), value.bfloat16().view(torch.int16))
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo_matches_full_export(tmp_path):
    torch.multiprocessing.spawn(_worker, args=((tmp_path / 'init').as_uri(),), nprocs=2)


def _regression_worker(rank, rendezvous, failure):
    from unittest.mock import Mock, patch

    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import distribute_tensor

    from titaninfra.rl.services.trainer import RLTrainerService
    from titaninfra.rl.weights import sparse_delta

    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=15))
    try:
        mesh = init_device_mesh('cpu', (2,))
        for rows in ((5,) if failure else (5, 1)):
            full = torch.arange(rows * 3, dtype=torch.float32).reshape(rows, 3)
            shard = distribute_tensor(full, mesh, [Shard(0)])
            start, end, owner = sparse_delta._rows(shard, Adapter(), False, rank)
            mid = (rows + 1) // 2
            assert (start, end) == ((mid, rows) if rank else (0, mid))
            assert owner and torch.equal(shard.to_local(), full[start:end])
            s = source({'w': shard}, ['lm.w'])
            if not failure:
                [chunk] = list(s.prime())
                if rank:
                    assert chunk == []
                else:
                    [p] = chunk
                    assert p.indices.tolist() == list(range(full.numel()))
                    assert torch.equal(p.values, full.flatten().bfloat16())
                continue

            send = Mock(side_effect=[None, RuntimeError('failed chunk 2')])
            client = Mock()
            service = SimpleNamespace(
                _transfer_source=s, _transfer_clients=[client], _stage_pending_weight_version=Mock(),
                _transfer_engines=[SimpleNamespace(send_weight_chunk=send)],
            )
            with (
                patch.object(sparse_delta, '_BUCKET', 6),
                patch.object(dist, 'gather', wraps=dist.gather) as gather,
                patch.object(dist, 'all_reduce', wraps=dist.all_reduce) as reduce,
                patch.object(dist, 'all_gather', wraps=dist.all_gather) as counts,
            ):
                error = 'another trainer rank' if rank else 'failed chunk 2'
                with pytest.raises(RuntimeError, match=error), s.publish_transaction():
                    RLTrainerService._publish_sparse(service, 0, {})
                assert send.call_count == (0 if rank else 2)
                assert counts.call_count == 1 and gather.call_count == 4
                assert reduce.call_count == 6  # start, component, two build/send pairs
                client.finish_weight_update.assert_not_called()
                assert not s.seeded and s.consume_last_ulp_metrics() is None
            dist.monitored_barrier(timeout=timedelta(seconds=5))
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo_chunk_send_failure_converges(tmp_path):
    import time

    ctx = torch.multiprocessing.spawn(
        _regression_worker, args=((tmp_path / 'failure').as_uri(), True), nprocs=2, join=False,
    )
    deadline = time.monotonic() + 60
    try:
        while not ctx.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail('sparse send failure did not converge within 60 seconds')
    finally:
        for process in ctx.processes:
            if process.is_alive():
                process.kill()
            process.join(timeout=5)


def test_two_rank_dtensor_uneven_and_empty_rows(tmp_path):
    torch.multiprocessing.spawn(_regression_worker, args=((tmp_path / 'mesh').as_uri(), False), nprocs=2)
