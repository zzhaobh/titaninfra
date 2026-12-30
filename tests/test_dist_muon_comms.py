"""DistMuon communication caps affect only optimizer redistribution."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from pydantic import ValidationError
from torchtitan.components.optim import DistMuon
from torchtitan.components.optim import optimizer as native
from torchtitan.distributed.flex_shard import DistMuon as FlexShardDistMuon

from tests import test_inkling2_dist_muon_container as container_cases
from tests import test_inkling2_grain_profile as grain_cases
from tests.conftest import make_test_train_config
from tests.test_dist_muon_config import _k3_config_and_spec
from titaninfra.config import TrainConfig
from titaninfra.config._dist_muon import resolve_dist_muon_ctas
from titaninfra.engine._pretrain_helpers import _build_optimizer_config
from titaninfra.optimizers import dist_muon_comms as comms
from titaninfra.optimizers import inkling2_dist_muon_container as container
from titaninfra.optimizers.dist_muon_comms import mini_transport_meshes

mini = container_cases.mini
eight_rank_profile = grain_cases.eight_rank_profile


def _k3_train(*, optimizer=None, **kwargs):
    return make_test_train_config(
        optimizer={"name": "DistMuon", **(optimizer or {})}, data_loading="full_preload", **kwargs
    )


@pytest.mark.parametrize("value", [True, -1, 2**31, 1.5, "4"])
def test_cap_is_strict_and_atomic(value):
    with pytest.raises(ValidationError, match="max_nccl_ctas_for_comms"):
        _k3_train(optimizer={"max_nccl_ctas_for_comms": value})
    train = _k3_train(optimizer={"max_nccl_ctas_for_comms": 4})
    with pytest.raises(ValidationError, match="max_nccl_ctas_for_comms"):
        train.optimizer.max_nccl_ctas_for_comms = value
    with pytest.raises(ValidationError, match="max_nccl_ctas_for_comms"):
        train.model_copy(update={"optimizer": {"max_nccl_ctas_for_comms": value}})
    assert train.optimizer.max_nccl_ctas_for_comms == 4


@pytest.mark.parametrize("name", ["AdamW", "MuonAdamW"])
def test_unrelated_optimizers_cannot_set_a_cap(name):
    train = make_test_train_config(optimizer={"name": name})
    assert "max_nccl_ctas_for_comms" not in train.model_dump()["optimizer"]
    for cap in (0, 1):
        with pytest.raises(ValidationError, match="max_nccl_ctas_for_comms"):
            train.model_copy(update={"optimizer": {"max_nccl_ctas_for_comms": cap}})


def test_gpu_storage_is_required_only_for_positive_caps():
    with pytest.raises(ValidationError, match="use_torchtitan_npu"):
        _k3_train(use_torchtitan_npu=True, optimizer={"max_nccl_ctas_for_comms": 4})
    offload = SimpleNamespace(name="kimi_k3/debugmodel", family="kimi_k3", cpu_offload=True, tp=1)
    with pytest.raises(ValueError, match="cpu_offload"):
        resolve_dist_muon_ctas(_k3_train(), offload)
    assert resolve_dist_muon_ctas(_k3_train(optimizer={"max_nccl_ctas_for_comms": 0}), offload) == 0


@pytest.fixture
def nccl(monkeypatch):
    """Exercise the pinned wrapper and intercept only CUDA and process-group creation."""
    runtime = SimpleNamespace(
        version=SimpleNamespace(hip=None), cuda=SimpleNamespace(is_available=lambda: True), equal=torch.equal
    )
    backend = SimpleNamespace(
        is_initialized=lambda: True,
        get_backend=lambda: "nccl",
        is_nccl_available=lambda: True,
        Backend=dist.Backend,
        ProcessGroupNCCL=SimpleNamespace(Options=lambda: SimpleNamespace(config=SimpleNamespace())),
    )
    monkeypatch.setattr(comms, "torch", runtime)
    monkeypatch.setattr(comms, "dist", backend)
    monkeypatch.setattr(native, "dist", backend)

    def context(ep):
        mesh = SimpleNamespace(mesh=torch.arange(ep))
        return SimpleNamespace(
            ep=ep,
            tp=1,
            pp=1,
            cp=1,
            dp_shard=ep,
            dp_replicate=8 // ep,
            build_optimizer_meshes=Mock(return_value=(mesh,)),
            get_mesh=Mock(return_value=mesh),
        )

    return context


def _assert_options(context, axes, cap):
    context.build_optimizer_meshes.assert_called_once()
    args, kwargs = context.build_optimizer_meshes.call_args
    assert args == (axes,)
    assert kwargs["backend"] == dist.Backend.NCCL
    assert kwargs["pg_options"].config.max_ctas == cap
    assert kwargs["pg_options"].config.split_share == 0


@pytest.mark.parametrize(("cap", "expected"), [(None, 8), (0, 0), (4, 4)])
@pytest.mark.parametrize("backend", ["torchtitan", "titaninfra"])
def test_native_wrapper_consumes_the_reloaded_cap(cap, expected, backend, monkeypatch, nccl):
    train = _k3_train(optimizer={"dist_muon_ns_backend": backend, "dist_muon_compile_ns": False})
    if cap is not None:
        train.optimizer.max_nccl_ctas_for_comms = cap
    train = TrainConfig.model_validate_json(train.model_dump_json(exclude_unset=True))
    model, spec = _k3_config_and_spec()
    config = _build_optimizer_config(train, [], model, spec).optimizers[0]
    assert isinstance(config, DistMuon.Config)
    assert config.max_nccl_ctas_for_comms == expected
    received = []

    def capture(self, params, *, transport_meshes, **kwargs):
        received.append(transport_meshes)

    monkeypatch.setattr(FlexShardDistMuon, "__init__", capture)
    context = nccl(4)
    if not expected:
        context.build_optimizer_meshes.return_value = ()
    from titaninfra.optimizers.dist_muon_core import DistMuon as SharedDistMuon

    built = config.build(params=[], parallelism_context=context)
    assert type(built) is SharedDistMuon
    assert built.ns_backend == backend and built.compile_ns is False
    assert received == [context.build_optimizer_meshes.return_value]
    if expected:
        _assert_options(context, [("dp_shard",), ("edp_shard",)], expected)
    else:
        context.build_optimizer_meshes.assert_called_once_with([], backend=None, pg_options=None)


@pytest.mark.parametrize("problem", ["uninitialized", "gloo", "fake", "cuda", "rocm", "no_nccl", "context"])
def test_positive_cap_cannot_be_ignored_on_an_incompatible_worker(problem, monkeypatch, nccl):
    context = nccl(4)
    if problem in ("gloo", "fake"):
        monkeypatch.setattr(comms.dist, "get_backend", lambda: problem)
    elif problem == "uninitialized":
        monkeypatch.setattr(comms.dist, "is_initialized", lambda: False)
    elif problem == "cuda":
        monkeypatch.setattr(comms.torch.cuda, "is_available", lambda: False)
    elif problem == "rocm":
        monkeypatch.setattr(comms.torch.version, "hip", "test")
    elif problem == "no_nccl":
        monkeypatch.setattr(comms.dist, "is_nccl_available", lambda: False)
    else:
        context = None
    with pytest.raises(ValueError, match="max_nccl_ctas_for_comms"):
        mini_transport_meshes(4, context, 4)
    assert mini_transport_meshes(0, context, 4) == ()
    if context:
        context.build_optimizer_meshes.assert_not_called()


def test_mini_engine_projection_preserves_its_uncapped_default(eight_rank_profile):
    streams, train, model, spec, _ = eight_rank_profile
    train = train.model_copy(update=grain_cases._mini_dist_settings(train))
    for cap in (None, 0, 4):
        changed = train.model_copy(update={"optimizer": {"max_nccl_ctas_for_comms": cap}})
        config = _build_optimizer_config(changed, [], model, spec, streams=streams)
        assert config.full_matrix_optimizer.max_nccl_ctas_for_comms == (cap or 0)


@pytest.mark.parametrize("ep", [4, 8])
def test_mini_reuses_one_dense_mesh_and_loads_the_old_checkpoint(ep, mini, nccl, monkeypatch):
    seen = []

    class RecordingMuon(container_cases._CPUStubMuon):
        def __init__(self, entries, *, transport_meshes, **kwargs):
            seen.append(transport_meshes)
            super().__init__(entries, **kwargs)

    monkeypatch.setattr(container, "Inkling2DistMuon", RecordingMuon)
    config = container_cases._config(ep)
    old = config.build(model_parts=[mini()]).state_dict()
    assert seen == [(), ()]
    seen.clear()
    context = nccl(ep)
    capped = replace(config, max_nccl_ctas_for_comms=4).build(model_parts=[mini()], parallelism_context=context)
    _assert_options(context, [("dp_shard",)], 4)
    assert len(seen) == 2 and seen[0] is seen[1] is context.build_optimizer_meshes.return_value
    capped.load_state_dict(old)
    assert capped.state_dict()[container._CHECKPOINT_KEY] == old[container._CHECKPOINT_KEY]


def test_mini_cannot_fall_back_to_a_different_storage_group(nccl):
    context = nccl(4)
    context.build_optimizer_meshes.return_value = (SimpleNamespace(mesh=torch.arange(4, 8)),)
    with pytest.raises(ValueError, match="storage ranks"):
        mini_transport_meshes(4, context, 4)
