"""MoE health counts only the live training dispatch, independently of router state."""

import pytest
import torch
from torch import nn

from titaninfra.monitoring.moe_health import MoEHealthPlugin


def _part(*, replay=False):
    from torchtitan.models.common import HiMidLoLinear, Sigmoid

    from titaninfra.models.deepseek_v3.moe import DeepSeekV3Router

    args = dict(
        gate=HiMidLoLinear.Config(in_features=16, out_features=8, bias=False),
        num_experts=8,
        top_k=2,
        score_func=Sigmoid.Config(),
    )
    if replay:
        from titaninfra.models.expert_replay.router import ExpertReplayRouter

        config = ExpertReplayRouter.Config(**args, replay_layer_index=0, replay_visit_slots=(0, 1))
    else:
        config = DeepSeekV3Router.Config(**args)
    router = config.build()
    router.init_states(buffer_device=torch.device("cpu"))
    block = nn.Module()
    block.feed_forward = nn.Module()
    block.feed_forward.router = router
    part = nn.Module()
    part.layers = nn.ModuleDict({"0": block})
    return part, router


def test_standalone_uses_existing_boolean_map_without_mutating_dispatch(monkeypatch):
    part, router = _part()
    pad = torch.tensor([True, False, False])
    output = router(torch.randn(3, 16), padding_mask_T=pad)
    mapping = output[2].clone()
    monitor = MoEHealthPlugin([part])
    try:
        # Reuse one native output, so a second dense map could only come from the hook.
        monkeypatch.setattr(router, "forward", lambda *args, **kwargs: output)
        monkeypatch.setattr(torch, "zeros_like", lambda *a, **kw: pytest.fail("duplicated the dispatch map"))
        router(torch.empty(3, 16), padding_mask_T=pad)
        assert torch.equal(output[2], mapping)
        assert torch.equal(monitor._counters[0], mapping[~pad].sum(0))
    finally:
        monitor.remove_hooks()


@pytest.mark.parametrize("mode", [None, "sample", "window"])
def test_empty_rank_preserves_load_history_and_contributes_zero_to_reduction(mode, monkeypatch):
    from titaninfra.monitoring import moe_health

    part, router = _part()
    monitor = MoEHealthPlugin([part], mode=mode, dead_window_size=1, ep_reduce_interval=1)
    x = torch.randn(4, 16, generator=torch.Generator().manual_seed(42))
    monkeypatch.setattr(moe_health, "_try_wandb_histogram", lambda _: None)

    def collect(step, *, empty):
        if mode is not None:
            monitor.begin_update(step, moe_health=True, ep_reduce=empty)
        router(x, padding_mask_T=torch.full((len(x),), empty))
        return monitor.collect(step, None) if mode is None else monitor.finish_update(True)

    def reduce_with_active_peer(counts):
        assert not counts.any()
        counts.add_(1)  # The peer assigned four valid tokens to two distinct slots each.
        return True

    try:
        assert "moe/expert_load_cv" in collect(1, empty=False)
        history = monitor._load_history[0][0].clone()
        monitor._loss_pg = object()
        monkeypatch.setattr(monitor, "_reduce_to_loss_owner", reduce_with_active_peer)
        metrics = collect(2, empty=True)
        assert metrics["moe_global/dead_expert_ratio"] == 0
        assert "moe/dead_expert_ratio" not in metrics and "moe/expert_load_cv" not in metrics
        assert torch.equal(monitor._load_history[0][0], history)
        if mode is not None:
            assert metrics["moe/valid_assignments"] == 0
            assert metrics["moe_global/valid_assignments"] == 8
    finally:
        monitor.remove_hooks()


@pytest.mark.parametrize("mode", [None, "window"])
def test_nonuniform_remat_preserves_live_counts_and_aux_gradients(mode, monkeypatch):
    import torch_remat as remat

    from titaninfra.monitoring.moe_aux_loss import MoEAuxLossPlugin

    part, router = _part()
    aux = MoEAuxLossPlugin([part], coeff=0.13, aux_scope="sequence")
    inputs = torch.randn(2, 8, 16, generator=torch.Generator().manual_seed(71))
    positions = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    pad = torch.arange(8) >= 6
    calls = []

    def block(x):
        calls.append(remat.is_recomputing())
        scores, _, _ = router(x, padding_mask_T=pad)
        return scores[:, 0].sin().square()

    def run():
        aux.set_step_scale(gvt=1, gas=2)
        results = []
        for index, values in enumerate(inputs):
            x = values.detach().requires_grad_()
            forward = remat.checkpoint(region_name="router_health")(block) if index == 0 else block
            aux.set_positions(positions, pad)
            loss = forward(x).sum() + aux.compute_microbatch_aux_loss()
            results.append((loss.detach(), *torch.autograd.grad(loss, (x, router.gate.weight))))
        return results

    expected = run()
    expected_counts = router.tokens_per_expert_E.clone()
    assert expected_counts.sum() == 24
    calls.clear()
    monitor = MoEHealthPlugin([part], has_ac=True, mode=mode)
    try:
        if mode is not None:
            monitor.begin_update(4, moe_health=True, ep_reduce=False)
        # A warmup in train mode mutates the native count buffer. It must
        # contribute no actions to health, even inside an active window.
        with torch.no_grad():
            router(inputs[0], padding_mask_T=pad)
        results = run()
        assert calls == [False, True, False]
        torch.testing.assert_close(results, expected, rtol=0, atol=0)
        assert all(grad.abs().sum() > 0 for _, _, grad in results)
        assert torch.equal(monitor._counters[0], expected_counts)
        assert not torch.equal(router.tokens_per_expert_E, expected_counts)
        router.tokens_per_expert_E.zero_()  # optimizer-owned pre-step reset
        if mode is None:
            reduced = []
            monitor._loss_pg = object()
            monitor._ep_reduce_interval = 1
            monkeypatch.setattr(monitor, "_reduce_to_loss_owner", lambda counts: reduced.append(counts) or True)
            monitor.collect(4, None)
            assert len(reduced) == 1 and torch.equal(reduced[0][0], expected_counts)
        else:
            assert monitor.finish_update(True)["moe/valid_assignments"] == 24
        assert not router.tokens_per_expert_E.any()
    finally:
        monitor.remove_hooks()
        aux.remove_hooks()


def test_scheduled_counts_follow_ordered_replay_and_survive_buffer_reuse():
    from titaninfra.rl.expert_replay.state import ReplayState, activate_replay

    part, router = _part(replay=True)
    monitor = MoEHealthPlugin([part], mode="window")
    x = torch.randn(3, 16, generator=torch.Generator().manual_seed(73))
    pad = torch.tensor([False, False, True])
    # Repeated IDs occupy two recorded slots but only one boolean dispatch.
    routes = torch.tensor([[[0, 0], [3, 2]], [[1, 2], [4, 3]], [[-1, -1], [-1, -1]]], dtype=torch.int16)
    expected = torch.zeros(8, dtype=torch.int64)
    try:
        for version, committed, due in ((3, True, False), (4, False, True), (4, True, True)):
            monitor.begin_update(version, moe_health=due, ep_reduce=False)
            native_before = router.tokens_per_expert_E.clone()
            state = ReplayState(routes=routes, expected_layer_indices=(0, 1))
            with activate_replay(state):
                for slot in (0, 1):
                    _, ids, _ = router(x, padding_mask_T=pad)
                    assert torch.equal(ids[~pad], routes[~pad, slot])
            assert state.all_layers_consumed()
            current = torch.bincount(routes[~pad].long().flatten(), minlength=8)
            assert int((router.tokens_per_expert_E - native_before).sum()) == 7
            assert int(current.sum()) == 8
            assert torch.equal(monitor._counters[0], current)
            if committed:
                expected.add_(current)
            routes[~pad] = (routes[~pad] + 1) % 8
            result = monitor.finish_update(committed)
            if not (due and committed):
                assert result == {}
        assert result["moe/sampled_updates"] == 2
        assert result["moe/valid_assignments"] == 16
        counts = expected.double()
        assert result["moe/expert_load_cv"] == pytest.approx(float(counts.std() / counts.mean()))
    finally:
        monitor.remove_hooks()
