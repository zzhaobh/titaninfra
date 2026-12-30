"""Packed R3 through both router adapters and real two-rank standard EP collectives."""

import hashlib
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from tests.rl.test_expert_replay_router import _expected_selected_scores
from tests.rl.test_replay_padding_counts import _batch
from titaninfra.config import ExpertReplayConfig
from titaninfra.rl.expert_replay.engine import _ReplayStepAccumulator
from titaninfra.rl.expert_replay.state import current_replay_state


class _TagExperts(torch.nn.Module):
    """Mark received rows with the global expert that actually owns their offsets."""

    def forward(self, x, offsets):
        assert set(x[:, 1].tolist()) == {1.0, 2.0}
        counts = torch.diff(offsets, prepend=offsets.new_zeros(1)).long()
        labels = torch.arange(len(counts)) + dist.get_rank() * len(counts) + 1
        return x.float() * labels.repeat_interleave(counts)[:, None]


class _Identity(torch.nn.Module):
    def forward(self, x, offsets):
        return x


def _adapters(family, flavor):
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.common.moe import TokenChoiceTopKRouter
    from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher

    from titaninfra.engine.pretrain import _load_model_spec
    from titaninfra.models.deepseek_v3.moe import DeepSeekV3Router
    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    parallel = ParallelismConfig(data_parallel_shard_degree=2, expert_parallel_degree=2)
    config = _load_model_spec(family, flavor, parallelism=parallel)
    spec = ExpertReplayConfig.from_model_config(config)
    if family == "deepseek_v3":
        visits = tuple(range(1, 6))
        kind = DeepSeekV3Router.Config
        assert (spec.num_route_layers, spec.top_k, spec.num_experts) == (6, 3, 8)
    else:
        visits = tuple(range(6)) + tuple(range(6, 18)) * 3 + tuple(range(18, 24))
        kind = TokenChoiceTopKRouter.Config
        assert (spec.num_route_layers, spec.top_k, spec.num_experts) == (48, 8, 128)
    blocks = {i: config.layers[i].feed_forward for i in dict.fromkeys(visits)}
    assert all(type(block.router) is kind for block in blocks.values())
    native = blocks[visits[0]].router.build()
    slots = apply_expert_replay_transform(config, spec)
    assert slots == tuple(range(visits[0], spec.num_route_layers))
    # Opposite inputs in pairs keep both peer chunks equal, including on padding.
    # Gloo list all_to_all requires equal shapes. No transport is substituted.
    native.gate.weight.zero_()
    native.gate.weight[:, 0] = torch.linspace(-1, 1, spec.num_experts)
    modules = {}
    for i, block in blocks.items():
        # Keep the native MoE and RoutedExperts forwards, without allocating expert matrices.
        with torch.device("meta"):
            module = block.build()
        module.shared_experts = None
        if module.expert_bias_E is not None:
            module.expert_bias_E = torch.zeros(spec.num_experts)
        module.router = block.router.build()
        module.router.gate.weight.copy_(native.gate.weight)
        routed = module.routed_experts
        assert type(routed.token_dispatcher) is AllToAllTokenDispatcher
        routed.w13, routed.activation_fn, routed.w2 = _TagExperts(), _Identity(), _Identity()
        modules[i] = module
    x = torch.zeros(4, native.gate.weight.shape[1])
    x[:, 0] = torch.tensor([1, -1, 1, -1])
    x[:, 1] = dist.get_rank() + 1
    x[:, 2] = torch.arange(1.0, 5.0)
    _, native_ids, _ = native(x)
    return slots, visits, modules, spec, x, native_ids


def _routes(slots, native, experts, active):
    k = native.shape[1]
    recorded = torch.full((4, slots[-1] + 1, k), -1, dtype=torch.int16)
    for slot in slots:
        for row in range(active):
            # The first row reverses a set without changing native mismatch counts.
            # Other rows distinguish visits, including the three passes of one core layer.
            offset = 0 if row % 2 else experts // 2
            ids = (torch.arange(k) + slot + row) % (experts // 2) + offset
            recorded[row, slot] = native[row].flip(0) if row == 0 else ids
    return recorded


def _ordered(ids, expected):
    if not torch.equal(ids, expected):
        raise AssertionError("ordered replay mismatch")


def _exchanges(shapes, experts, k, width):
    if shapes != [(experts // 2,), (2 * k, width), (2 * k, width)]:
        raise AssertionError(f"expected count, dispatch and combine exchanges, got {shapes}")


def _wave(adapters, active, audit):
    from torchtitan.models.common.moe import token_dispatcher

    slots, visits, modules, spec, x, native = adapters
    experts, k = spec.num_experts, spec.top_k
    routes = _routes(slots, native, experts, active)
    padding = torch.arange(4) >= active
    acc = _ReplayStepAccumulator(compare_native_routes=audit)
    mismatches = 0
    shapes = []
    exchange = dist.all_to_all
    functional = token_dispatcher.all_to_all_single

    def observe(outputs, inputs, *, group):
        result = exchange(outputs, inputs, group=group)
        assert group.size() == len(inputs) == len(outputs) == 2
        assert all(t.shape == inputs[0].shape for t in inputs + outputs)
        if inputs[0].ndim == 1:
            assert all(t.dtype == torch.int64 for t in inputs + outputs)
        shapes.append(tuple(inputs[0].shape))
        return result

    def observe_counts(counts, output_splits, input_splits, *, group):
        assert output_splits is None and input_splits is None
        assert group.size() == 2 and counts.shape == (2, experts // 2) and counts.dtype == torch.int64
        pending = functional(counts, output_splits, input_splits, group=group)
        # Observe the per-peer input shape without consuming the asynchronous result.
        shapes.append(tuple(counts.shape[1:]))
        return pending

    with (
        _batch(routes, slots, acc),
        patch.object(dist, "all_to_all", observe),
        patch.object(token_dispatcher, "all_to_all_single", observe_counts),
    ):
        state = current_replay_state()
        assert state is not None
        if audit:
            assert state._native_stats().padding_only is (active == 0)
        for slot, layer in zip(slots, visits, strict=True):
            module = modules[layer]
            router = module.router
            before = router.tokens_per_expert_E.clone()
            shapes.clear()
            trace = []
            with router.register_forward_hook(lambda _m, _args, out, capture=trace: capture.append(out)):
                result = module(x, padding_mask_T=padding)
            ((scores, ids, routing),) = trace
            _exchanges(shapes, experts, k, x.shape[1])
            expected = torch.where(padding[:, None], native, routes[:, slot].long())
            _ordered(ids, expected)
            assert torch.isfinite(scores).all()
            torch.testing.assert_close(scores, _expected_selected_scores(router, x, expected))
            assert torch.equal(router.tokens_per_expert_E - before, routing[:active].sum(0))
            mismatches += sum(set(expected[i].tolist()) != set(native[i].tolist()) for i in range(active))
            assert torch.isfinite(result).all()
            torch.testing.assert_close(result, x * (scores * (expected + 1)).sum(-1, keepdim=True))
        if audit:
            assert state._native_stats().noted_layers == set(slots)
            assert (state._native_stats().pending is None) is (active == 0)
    assert current_replay_state() is None
    expected_metrics = {
        "expert_replay/num_consumed_layers": len(visits),
        "expert_replay/num_route_rows": 4,
        "expert_replay/num_padding_rows": 4 - active,
        "expert_replay/routes_sha256": hashlib.sha256(routes.numpy().tobytes()).hexdigest(),
    }
    if audit:
        rows = active * len(visits)
        expected_metrics.update(
            {
                "expert_replay/num_native_route_rows": rows,
                "expert_replay/num_route_mismatch_rows": mismatches,
                "expert_replay/route_mismatch_rate": mismatches / rows if rows else None,
            }
        )
    assert acc.snapshot() == expected_metrics
    if active:
        with pytest.raises(AssertionError, match="ordered replay mismatch"):
            _ordered(ids[:1].flip(-1), expected[:1])
    # Alter the observation only. Dropping a live collective could hang the peer.
    with pytest.raises(AssertionError, match="combine exchanges"):
        _exchanges(shapes[:-1], experts, k, x.shape[1])
    with pytest.raises(AssertionError, match="combine exchanges"):
        _exchanges([shapes[0], *shapes], experts, k, x.shape[1])


@torch.no_grad()
def _worker(rank, store):
    from torch.distributed.device_mesh import init_device_mesh
    from torchtitan.distributed.spmd_types import set_current_spmd_mesh

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("ep",))
        for family, flavor in (("deepseek_v3", "debugmodel"), ("inkling2_loop", "Mini")):
            adapters = _adapters(family, flavor)
            with set_current_spmd_mesh(mesh):
                for active in (0, 2, 4, 4 * rank):
                    _wave(adapters, active, audit=True)
                _wave(adapters, 4 * (1 - rank), audit=False)
            slots, visits, modules, spec, x, native = adapters
            empty = _routes(slots, native, spec.num_experts, 0)
            with pytest.raises(RuntimeError, match="did not consume"), _batch(empty, slots, _ReplayStepAccumulator()):
                for layer in visits[:-1]:
                    modules[layer].router(x)
            assert current_replay_state() is None
    finally:
        dist.destroy_process_group()


def test_packed_replay_dispatch_on_empty_mixed_and_dense_ranks(tmp_path):
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)
