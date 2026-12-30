"""CPU checks of the masks handed to Monarch and the resulting TP1 service factories."""

from __future__ import annotations

import dataclasses
import sys
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from tests.rl.test_runtime import _make_config, _make_runtime, _make_seams
from titaninfra.config import ColocatedGPUConfig, DisjointGPUConfig, PipelinedConfig, VLLMConfig
from titaninfra.rl.runtime import monarch

_CACHE_KEYS = (
    "CUDA_CACHE_PATH", "FLASHINFER_AUTOTUNE_CACHE_DIR", "FLASHINFER_CACHE_DIR",
    "FLASHINFER_WORKSPACE_BASE", "NUMBA_CACHE_DIR", "PYTORCH_KERNEL_CACHE_PATH", "TORCH_EXTENSIONS_DIR",
    "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT",
    "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", "XDG_CACHE_HOME",
)
_CACHE_CONTROLS = {
    "TITANINFRA_COMPILE_CACHE_MODE": "warm",
    "TITANINFRA_COMPILE_CACHE_LAUNCH_ID": "ab" * 16,
    "PYTHONHASHSEED": "0",
    "TORCH_COMPILE_ON_ONE_RANK": "1",
    "TORCH_DISTRIBUTED_COMPILE_ON_ONE_RANK": "0",
    "CUDA_CACHE_DISABLE": "1",
    "USE_PYTORCH_KERNEL_CACHE": "0",
    "TORCH_COMPILE_FORCE_DISABLE_CACHES": "1",
    "TORCHINDUCTOR_FORCE_DISABLE_CACHES": "1",
    "TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE": "0",
    "VLLM_DISABLE_COMPILE_CACHE": "1",
    "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
    "TORCHINDUCTOR_AUTOGRAD_CACHE": "0",
    "VLLM_COMPILE_ON_ONE_RANK": "0",
}
_LOGICAL = ("3", "0", "6", "7", "5", "4", "2", "1")
_MASK = "6,1,0,3,5,7,2,4"
_PHYSICAL = ["3", "6", "2", "4", "7", "5", "0", "1"]


def _capture_spawns(monkeypatch, seams, *, fail_replica=None):
    """Stub only the host and provisioner. Exercise both real bootstrap call sites."""
    calls = []

    class Provisioner:
        def __init__(self, ids):
            self.ids = ids

        def allocate(self, count):
            assert count == len(self.ids)
            return {"CUDA_VISIBLE_DEVICES": ",".join(self.ids)}

    def spawn(*, per_host, bootstrap, bootstrap_command):
        calls.append((per_host["gpus"], bootstrap_command))
        if bootstrap == "trainer":
            return seams.trainer_mesh
        assert bootstrap == "generator"
        replica = len(calls) - 2
        if replica == fail_replica:
            raise RuntimeError("spawn failed")
        return seams.generator_meshes[replica]

    actor = SimpleNamespace(
        this_host=lambda: SimpleNamespace(spawn_procs=spawn),
        default_bootstrap_cmd=lambda: SimpleNamespace(with_env=dict),
    )
    provisioner = SimpleNamespace(
        PerHostProvisioner=Provisioner, _preimport_torch="trainer", _bootstrap_generator="generator"
    )
    monkeypatch.setitem(sys.modules, "monarch.actor", actor)
    monkeypatch.setitem(sys.modules, "torchtitan.rl.actors.monarch.provisioning", provisioner)
    monkeypatch.delenv("TITANINFRA_INKLING2_ACTION_TRAINER_READBACK", raising=False)
    for key in (*_CACHE_KEYS, *_CACHE_CONTROLS):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", _MASK)
    monkeypatch.setattr(monarch, "_cuda_device_count", lambda: 8)
    seams.kwargs.pop("spawn_gpu_meshes")
    return calls


@pytest.mark.parametrize(
    "resources,trainers,generators,budgets",
    [
        (ColocatedGPUConfig(gpus=8), 8, _PHYSICAL, [0.4] * 8),
        (
            ColocatedGPUConfig(
                gpus=8, trainer_gpus=4, shared_gpu_memory_utilization=0.32, dedicated_gpu_memory_utilization=0.81
            ),
            4,
            _PHYSICAL,
            [0.32] * 4 + [0.81] * 4,
        ),
        (DisjointGPUConfig(trainer_gpus=4, generator_gpus=4), 4, _PHYSICAL[4:], [0.85] * 4),
        (
            DisjointGPUConfig(trainer_gpus=2, generator_gpus=6, dedicated_gpu_memory_utilization=0.87),
            2,
            _PHYSICAL[2:],
            [0.87] * 6,
        ),
    ],
)
def test_effective_role_masks_and_server_settings(monkeypatch, resources, trainers, generators, budgets):
    from titaninfra.rl.services import trainer

    config = _make_config(resources=resources.model_copy(update={"device_ids": _LOGICAL}))
    seams = _make_seams(config, device_ids=None)
    calls = _capture_spawns(monkeypatch, seams)
    runtime = _make_runtime(config, seams)
    try:
        trainer_ids = _PHYSICAL[:trainers]
        receipt = runtime.gpu_topology
        shared = resources.is_colocated
        assert receipt["trainer_device_ids"] == trainer_ids
        assert receipt["generator_device_ids"] == generators
        assert receipt["allocated_gpu_count"] == 8
        assert receipt["dp_shard"] == receipt["dp"] == receipt["edp_shard"] == trainers
        assert (receipt["dp_replicate"], receipt["cp"], receipt["tp"], receipt["pp"], receipt["ep"]) == (1,) * 5
        assert receipt["gpu_memory_utilization"] == budgets
        assert receipt["enable_sleep_mode"] == [shared] * len(generators)
        assert receipt["sleep_level"] == (1 if shared else None)
        assert receipt["max_policy_age"] == 0
        masks = [",".join(trainer_ids), *generators]
        nccl = {"NCCL_MULTI_RANK_GPU_ENABLE": "1"} if shared else {}
        assert calls == [
            (trainers if i == 0 else 1, {"CUDA_VISIBLE_DEVICES": mask, **nccl}) for i, mask in enumerate(masks)
        ]
        factory = seams.trainer_mesh.spawns[0][2][0]
        monkeypatch.setattr(trainer, "RLTrainerService", lambda *args, **kwargs: kwargs)
        kwargs = factory.build()
        assert kwargs["trainer_device_ids"] == tuple(trainer_ids)
        for i, mesh in enumerate(seams.generator_meshes):
            server = mesh.spawns[0][2][0]
            client = kwargs["generator_configs"][i]
            assert (server.replica_index, server.device_id) == (i, generators[i])
            assert isinstance(client, VLLMConfig) and client == server.vllm_config
            assert client.base_url == f"http://127.0.0.1:{18090 + i}"
            assert client.gpu_memory_utilization == budgets[i]
            assert client.enable_sleep_mode is shared
            command = server.server_command
            assert command[command.index("--gpu-memory-utilization") + 1] == str(budgets[i])
            assert command[command.index("--max-num-seqs") + 1] == str(client.max_num_seqs)
            assert ("--enable-sleep-mode" in command) is shared
    finally:
        runtime.close()


@pytest.mark.parametrize("valid_id", [True, False])
def test_gpu_meshes_forward_only_selected_cache_settings_before_torch_import(monkeypatch, tmp_path, valid_id):
    config = _make_config(generator_gpus=2)
    seams = _make_seams(config, device_ids=None)
    calls = _capture_spawns(monkeypatch, seams)
    # The host may have started before the driver chose this cache namespace.
    paths = {key: str(tmp_path / "warm build" / key) for key in _CACHE_KEYS}
    paths.update(_CACHE_CONTROLS)
    for key, value in paths.items():
        monkeypatch.setenv(key, value)
    if not valid_id:
        paths.pop("TITANINFRA_COMPILE_CACHE_LAUNCH_ID")
        monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_LAUNCH_ID", "private-invalid-id")
    monkeypatch.setenv("TITANINFRA_COMPILE_CACHE", "private-launch-policy")
    monkeypatch.setenv("VLLM_API_KEY", "must-not-be-added-to-bootstrap")
    monkeypatch.setenv("TORCH_COMPILE_DEBUG_DIR", str(tmp_path / "trace"))
    runtime = _make_runtime(config, seams)
    try:
        assert calls == [
            (2, {"CUDA_VISIBLE_DEVICES": "6,1", **paths}),
            (1, {"CUDA_VISIBLE_DEVICES": "0", **paths}),
            (1, {"CUDA_VISIBLE_DEVICES": "3", **paths}),
        ]
        assert not (tmp_path / "warm build").exists()
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "mode,nvcc,cxx,forward",
    [
        ("auto", "ccache", None, True),
        ("auto", None, "/tools/compiler wrapper", True),
        ("auto", "ccache", "ccache", True),
        ("auto", None, None, False),
        ("auto", "", " ", False),
        ("warm", "ccache", "ccache", False),
        ("cold", "ccache", None, False),
        ("off", None, "ccache", False),
        (None, "ccache", "ccache", False),
    ],
)
def test_flashinfer_bootstrap_requires_auto_and_explicit_launcher(monkeypatch, mode, nvcc, cxx, forward):
    from titaninfra.compile_cache.observations import observed_environment

    config = _make_config(generator_gpus=2)
    seams = _make_seams(config, device_ids=None)
    calls = _capture_spawns(monkeypatch, seams)
    expected = {}
    if mode:
        expected["TITANINFRA_COMPILE_CACHE_MODE"] = mode
        monkeypatch.setenv("TITANINFRA_COMPILE_CACHE_MODE", mode)
    settings = {
        "FLASHINFER_NVCC_LAUNCHER": nvcc,
        "FLASHINFER_CXX_LAUNCHER": cxx,
        "CCACHE_DIR": "/private/compiler cache",
        "CCACHE_NAMESPACE": "test",
        "CCACHE_READONLY": "1",
        "CCACHE_DISABLE": "1",
    }
    for key, value in settings.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
            if forward:
                expected[key] = value
    for key in ("CCACHE_BASEDIR", "CCACHE_REMOTE_STORAGE", "FLASHINFER_EXTRA_CUDAFLAGS", "CCACHE_PREFIX"):
        monkeypatch.setenv(key, "must-not-leak")
    assert observed_environment().keys().isdisjoint(settings)
    runtime = _make_runtime(config, seams)
    try:
        assert calls == [
            (2, {"CUDA_VISIBLE_DEVICES": "6,1", **expected}),
            (1, {"CUDA_VISIBLE_DEVICES": "0", **expected}),
            (1, {"CUDA_VISIBLE_DEVICES": "3", **expected}),
        ]
    finally:
        runtime.close()


def test_partial_generator_spawn_failure_reclaims_earlier_meshes(monkeypatch):
    config = _make_config(generator_gpus=2)
    seams = _make_seams(config, device_ids=None)
    _capture_spawns(monkeypatch, seams, fail_replica=1)
    with pytest.raises(RuntimeError, match="spawn failed"):
        _make_runtime(config, seams)
    assert seams.trainer_mesh.stop_calls == seams.rollout_mesh.stop_calls == 1
    assert [mesh.stop_calls for mesh in seams.generator_meshes] == [1, 0]
    assert not seams.elastic_calls


@pytest.mark.parametrize("mask", ["", "-1", "0,1", "0,1,0", "0,01,2", "0,,2", "0,1,GPU-fake"])
def test_invalid_or_insufficient_mask_precedes_every_spawn(monkeypatch, mask):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    config = _make_config()
    seams = _make_seams(config, device_ids=None)
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        _make_runtime(config, seams)
    assert not seams.events


def test_masked_gpu_uuids_keep_order_without_querying_cuda(monkeypatch):
    a, b = (f"GPU-abcdef00-1111-2222-3333-{i:012d}" for i in range(2))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", f"{a},{b}")
    monkeypatch.setattr(monarch, "_cuda_device_count", lambda: pytest.fail("CPU inspection queried CUDA"))
    resources = ColocatedGPUConfig(gpus=2, device_ids=("1", "0"))
    assert monarch.resolve_device_ids(resources) == [b, a]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", f"{a},{a.upper()}")
    with pytest.raises(ValueError, match="duplicate"):
        monarch.resolve_device_ids(resources)


@pytest.mark.parametrize("mask", [None, "6,2,4"])
def test_cuda_count_checked_on_real_launch(monkeypatch, mask):
    if mask is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    monkeypatch.setattr(monarch, "_cuda_device_count", lambda: 2)
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        monarch.resolve_device_ids(_make_config().resources, check_available=True)


@pytest.mark.parametrize("worker,server,count", [("6,3", None, 2), ("4", None, 1), ("6", "3", 1), ("6", None, 0)])
def test_generator_worker_refuses_wrong_card_or_server_override(monkeypatch, worker, server, count):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", worker)
    monkeypatch.setattr(monarch, "_cuda_device_count", lambda: count)
    factory = monarch.GeneratorServiceFactory(
        vllm_config=_make_config().generator_for_replica(),
        hf_ckpt_path="/snapshot",
        model_family="kimi_k2_7",
        renderer_family="kimi_vl",
        server_command=("vllm", "serve"),
        server_port=18090,
        replica_index=0,
        device_id="6",
    )
    if server is not None:
        factory = dataclasses.replace(factory, server_env=(("CUDA_VISIBLE_DEVICES", server),))
    with pytest.raises(ValueError, match="generator replica 0"):
        factory.build()


def test_changed_schedule_cannot_start_shared_lookahead(monkeypatch):
    config = _make_config(resources=ColocatedGPUConfig(gpus=3))
    invalid = BaseModel.model_copy(
        config,
        update={
            "schedule": PipelinedConfig(max_policy_age=1, overlap="train"),
            "algorithm": config.algorithm.model_copy(update={"off_policy_correction": "ppo_clip"}),
        },
    )
    monkeypatch.setattr(monarch, "_LoopThread", lambda: pytest.fail("worker startup"))
    with pytest.raises(ValueError, match=r"max_policy_age|[Dd]isjoint"):
        monarch.MonarchRuntime(invalid)
