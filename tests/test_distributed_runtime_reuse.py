"""Exercise the pinned engine initialization, timeout and seeding code on CPU.

The device and transport calls are isolated. Real rank views are covered by
test_grain_unified_layout_gloo.py. This is not an accelerator RNG test.
"""

import os
from datetime import timedelta
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from torchtitan import training_engine as native
from torchtitan.config.configs import CommConfig, DebugConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import DistributedTopology, ParallelismContext

from titaninfra.compile_cache.observations import LAUNCH_ID_ENV
from titaninfra.engine import train_step


@pytest.fixture
def runtime(monkeypatch):
    state = NS(rank=0, size=4, contexts=[], barrier=Mock(), timeout=Mock(), dtensor_seed=Mock())
    world = NS(WORLD=None)

    def init(*args, **kwargs):
        if world.WORLD is None:
            world.WORLD = object()
        return DistributedTopology(world_size=state.size)

    def axis(size, index):
        group = object()
        return NS(ndim=1, size=lambda: size, get_local_rank=lambda: index, get_group=lambda: group)

    def build(context):
        state.contexts.append(context)
        context._world_mesh = object()
        context._single_axis_meshes = {
            "pp": axis(context.pp, state.rank // context.dp_shard),
            "dp_shard": axis(context.dp_shard, state.rank % context.dp_shard),
        }
        return context._world_mesh

    def broadcast(tensor, src):
        assert src == 0
        if state.rank:
            tensor.copy_(torch.Generator().manual_seed(311).get_state()[:8])

    state.broadcast = Mock(side_effect=broadcast)
    state.cpu_seed = Mock(wraps=torch.random.default_generator.manual_seed)
    monkeypatch.setenv(LAUNCH_ID_ENV, "a" * 32)
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setattr(train_step, "_PARALLELISM_CONTEXTS", {})
    monkeypatch.setattr(ParallelismContext, "build_mesh", build)
    monkeypatch.setattr(native, "utils", NS(
        device_type="cpu", device_module=Mock(), get_local_device=lambda: torch.device("cpu"),
    ))
    monkeypatch.setattr(native, "maybe_apply_numa_binding", Mock())
    monkeypatch.setattr(native, "set_batch_invariance", Mock())
    monkeypatch.setattr(native, "build_device_memory_monitor", Mock())
    monkeypatch.setattr(native.dist_utils, "init_distributed", init)
    monkeypatch.setattr(native.dist_utils, "device_module", Mock())
    monkeypatch.setattr(dist, "group", world)
    monkeypatch.setattr(dist, "is_initialized", lambda: world.WORLD is not None)
    monkeypatch.setattr(dist, "barrier", state.barrier)
    monkeypatch.setattr(dist, "set_timeout", state.timeout, raising=False)
    monkeypatch.setattr(dist, "broadcast", state.broadcast)
    monkeypatch.setattr(dist.distributed_c10d, "get_rank", lambda: state.rank)
    monkeypatch.setattr(dist.tensor._random, "manual_seed", state.dtensor_seed)
    monkeypatch.setattr(torch, "manual_seed", state.cpu_seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(311)
        yield state


def _start(runtime, seed, *, timeout=301, offload=False):
    pp = min(2, runtime.size)
    engine = object.__new__(train_step.TrainingEngine)
    engine.output_dir = ""
    engine.model_config = NS()
    engine.config = NS(
        comm=CommConfig(init_timeout_seconds=timeout),
        debug=DebugConfig(seed=seed, distinct_seed_mesh_axes=["pp", "dp_shard"] if offload else ["pp"]),
        parallelism=ParallelismConfig(
            pipeline_parallel_degree=pp, num_pp_microbatches=pp, fsdp_enable_cpu_offloading=offload,
        ),
        garbage_collector=Mock(),
    )
    engine._initialize_distributed_runtime()
    return engine


@pytest.mark.parametrize("seed", [42, None])
@pytest.mark.parametrize("rank,offload,offset", [(0, False, 0), (3, False, 1), (3, True, 3)])
def test_fresh_runtime_uses_native_initialization_once(runtime, seed, rank, offload, offset):
    runtime.rank = rank
    if rank:
        torch.random.default_generator.manual_seed(787)
    engine = _start(runtime, seed, offload=offload)
    expected = (311 if seed is None else seed) + offset
    runtime.barrier.assert_called_once()
    runtime.cpu_seed.assert_called_once_with(expected)
    runtime.dtensor_seed.assert_called_once_with(expected, engine.parallelism_context.world_mesh)
    assert runtime.broadcast.call_count == int(seed is None)
    assert engine.compiler_seed_change.after == str(expected)
    assert torch.initial_seed() == expected
    before = torch.get_rng_state()

    # Replay the old redundant seed call using the pinned implementation.
    debug = engine.config.debug
    native.dist_utils.set_determinism(engine.parallelism_context, engine.device, debug, debug.distinct_seed_mesh_axes)
    assert torch.equal(torch.get_rng_state(), before)
    assert os.environ["PYTHONHASHSEED"] == str(expected)
    assert runtime.broadcast.call_count == 2 * int(seed is None)
    assert len(runtime.contexts) == 1


def test_single_worker_without_seed_preserves_advanced_rng(runtime):
    runtime.size = 1
    torch.rand(7)
    before = torch.get_rng_state()
    assert _start(runtime, None).compiler_seed_change is None
    assert torch.equal(torch.get_rng_state(), before)
    runtime.broadcast.assert_not_called()
    runtime.cpu_seed.assert_not_called()
    runtime.barrier.assert_called_once()


def test_cached_context_resets_its_timeout_without_reseeding(runtime):
    first = _start(runtime, 42).parallelism_context
    native.dist_utils.set_pg_timeouts(timedelta(seconds=10), first)
    runtime.timeout.reset_mock()
    runtime.cpu_seed.reset_mock()
    second = _start(runtime, None, timeout=601)
    assert second.parallelism_context is first
    for mesh in first.get_all_one_dimensional_meshes().values():
        runtime.timeout.assert_any_call(timedelta(seconds=601), mesh.get_group())
    runtime.cpu_seed.assert_called_once_with(42)
    runtime.broadcast.assert_called_once()


@pytest.mark.parametrize("failure", ["timeout", "broadcast"])
def test_native_failure_is_not_cached_or_retried(runtime, failure):
    call = getattr(runtime, failure)
    call.side_effect = RuntimeError(failure)
    with pytest.raises(RuntimeError, match=failure):
        _start(runtime, None)
    call.assert_called_once()
    assert not train_step._PARALLELISM_CONTEXTS
