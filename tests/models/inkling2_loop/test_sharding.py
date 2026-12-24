"""Mini expert placement and full-matrix optimizer contracts on the pinned TorchTitan API."""

import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.distributed.tensor import Replicate, Shard
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import TokenDispatcherTransform
from torchtitan.models.base.module import Module
from torchtitan.models.base.sharding import resolve_placements
from torchtitan.models.common.moe import token_dispatcher

from titaninfra.models._deepep_group_uniform import GroupUniformDeepEPTokenDispatcher
from titaninfra.models._tt_compat import make_token_dispatcher_config
from titaninfra.models.inkling2_loop.expert_weight_placement import pre_w2_experts_config
from titaninfra.models.inkling2_loop.flavors import MODEL_FLAVORS, _moe, model_registry
from titaninfra.models.inkling2_loop.sharding import validate_dist_muon_mesh


def _experts(backend):
    native = _moe(MODEL_FLAVORS["Mini"], enable_ep=True).routed_experts
    dispatcher = make_token_dispatcher_config(
        num_experts=native.w13.group_size,
        top_k=native.token_dispatcher.top_k,
        comm_backend=backend,
        hidden_dim=native.w13.in_features,
        num_max_tokens_per_rank=4096,
    )
    return replace(native, token_dispatcher=dispatcher)


@pytest.mark.parametrize("backend", ["standard", "deepep"])
@pytest.mark.parametrize(("replicas", "ep"), [(2, 4), (1, 8)])
def test_mini_expert_sharding_preserves_dispatcher_and_complete_matrices(backend, replicas, ep, monkeypatch):
    from torchtitan.distributed import deepep

    from titaninfra.optimizers.inkling2_dist_muon import _make_contract
    from titaninfra.optimizers.inkling2_dist_muon_preflight import _NATIVE_EXPERT

    monkeypatch.setenv("WORLD_SIZE", "8")
    model = SimpleNamespace(ep_backend=backend, dp_replicate=replicas, dp_shard=-1, ep=ep, tp=1, cp=1, pp=1)
    train = SimpleNamespace(
        optimizer=SimpleNamespace(
            name="DistMuon", dist_muon_compile_ns=False, muon_ns_dtype="bf16", muon_ns_inductor_deterministic=None
        )
    )
    assert validate_dist_muon_mesh(model, train) == ep

    # Execute the 0.5 sharding traversal on meta tensors. Record the placements at
    # the device transfer boundary and replace only the DeepEP device buffer.
    mesh = SimpleNamespace(mesh_dim_names=("dp_replicate", "edp_shard", "ep"), size=(replicas, 1, ep).__getitem__)
    placements = {}

    def record(module, context, name, tensor, layout, *, is_param):
        assert name == "weight" and is_param and context.ep == ep
        placements[module] = resolve_placements(layout, mesh)

    group = Mock()
    group.size.return_value = ep
    reserve = Mock()
    monkeypatch.setattr(Module, "_spmd_distribute_state", record)
    monkeypatch.setattr(token_dispatcher, "_ep_process_group", lambda: group)
    ops = SimpleNamespace(get_buffer=reserve)
    monkeypatch.setattr(deepep, "deepep", ops, raising=False)
    monkeypatch.setitem(sys.modules, "torchtitan.distributed.deepep.deepep", ops)
    config = _experts(backend)
    with torch.device("meta"):
        experts = config.build()
    dispatcher = experts.token_dispatcher
    experts._parallelize(SimpleNamespace(ep=ep, tp=1, ep_enabled=True, tp_enabled=False))
    experts._init_self_buffers()
    assert experts.token_dispatcher is dispatcher
    assert experts._sharding_config.local_spmd
    assert (dispatcher.num_experts, dispatcher.top_k) == (128, 8)
    if backend == "deepep":
        assert type(dispatcher) is GroupUniformDeepEPTokenDispatcher
        assert dispatcher.num_max_tokens_per_rank == 4096
        reserve.assert_called_once()
        assert reserve.call_args.args == (group,)
        assert reserve.call_args.kwargs["hidden"] == 2304
        assert reserve.call_args.kwargs["num_topk"] == 8
        assert reserve.call_args.kwargs["num_max_tokens_per_rank"] == 4096
    else:
        assert type(dispatcher) is token_dispatcher.AllToAllTokenDispatcher
        reserve.assert_not_called()

    for name, shape in (("w13", (128, 2, 1152, 2304)), ("w2", (128, 2304, 1152))):
        linear = getattr(experts, name)
        assert linear.weight.shape == shape
        assert placements[linear] == (Replicate(), Replicate(), Shard(0))
        fqn = f"layers.6.feed_forward.routed_experts.{name}.weight"
        contract = _make_contract(fqn, shape, _NATIVE_EXPERT, ep=ep)
        assert contract.storage_shape == (128 // ep, *shape[1:])
        assert contract.kernel_layout.shardings_by_mesh_axis["ep"] == Shard(0)


def test_deepep_does_not_relax_full_matrix_or_eager_ep8_requirements(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    model = SimpleNamespace(ep_backend="deepep", dp_replicate=1, dp_shard=8, ep=4, tp=1, cp=1, pp=1)
    train = SimpleNamespace(
        optimizer=SimpleNamespace(
            name="DistMuon", dist_muon_compile_ns=False, muon_ns_dtype="bf16", muon_ns_inductor_deterministic=None
        )
    )
    with pytest.raises(ValueError, match="EP4 on 2x4 or EP8 on 1x8"):
        validate_dist_muon_mesh(model, train)
    model.ep = 8
    train.optimizer.dist_muon_compile_ns = True
    with pytest.raises(ValueError, match="EP8 requires eager BF16"):
        validate_dist_muon_mesh(model, train)


def test_pre_w2_requires_all_to_all_metadata_before_or_after_dispatcher_transform():
    message = "pre-W2 score exchange.*ep_backend='standard'"
    with pytest.raises(ValueError, match=message):
        pre_w2_experts_config(_experts("deepep"))
    selected = pre_w2_experts_config(_experts("standard"))
    with torch.device("meta"):
        assert type(selected.build().token_dispatcher) is token_dispatcher.AllToAllTokenDispatcher
    # TorchTitan's transform updates the config in place. Config.build() revalidates it.
    TokenDispatcherTransform(dispatcher=GroupUniformDeepEPTokenDispatcher, num_max_tokens_per_rank=4096).transform(
        selected
    )
    with torch.device("meta"), pytest.raises(ValueError, match=message):
        selected.build()


def test_ordered_replay_preserves_the_deepep_dispatcher_on_each_physical_layer():
    from titaninfra.config import ExpertReplayConfig
    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    mesh = ParallelismConfig(data_parallel_shard_degree=8, expert_parallel_degree=8)
    model = model_registry("Mini", parallelism=mesh)
    TokenDispatcherTransform(dispatcher=GroupUniformDeepEPTokenDispatcher, num_max_tokens_per_rank=4096).transform(
        model
    )
    dispatchers = [layer.feed_forward.routed_experts.token_dispatcher for layer in model.layers]
    slots = apply_expert_replay_transform(model, ExpertReplayConfig.from_model_config(model))

    assert slots == tuple(range(48))
    visits = [*range(6), *range(6, 18), *range(6, 18), *range(6, 18), *range(18, 24)]
    for index, layer in enumerate(model.layers):
        moe = layer.feed_forward
        assert moe.router.replay_visit_slots == tuple(slot for slot, physical in enumerate(visits) if physical == index)
        assert moe.routed_experts.token_dispatcher is dispatchers[index]
        assert type(dispatchers[index]) is GroupUniformDeepEPTokenDispatcher.Config
        assert dispatchers[index].num_max_tokens_per_rank == 4096
