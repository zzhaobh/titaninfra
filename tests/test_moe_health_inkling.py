"""Per-pass training counters use the native padding mask and complete visits."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from titaninfra.models.inkling2_loop import route_health
from titaninfra.monitoring.moe_health import route_assignment_metrics


class _Router(nn.Module):
    num_experts = 4
    top_k = 2

    def forward(self, ids, *, padding_mask_T):
        shape = (padding_mask_T.numel(), self.num_experts)
        routing = torch.zeros(shape, dtype=torch.bool)
        routing.scatter_(1, ids, True)
        return None, ids, routing


class _Loop(nn.Module):
    def __init__(self):
        super().__init__()
        self.loop = SimpleNamespace(start=1, end=2, passes=3)
        self.layers = nn.ModuleDict({str(i): nn.Module() for i in range(3)})
        for block in self.layers.values():
            block.feed_forward = nn.Module()
            block.feed_forward.router = _Router()
        self.change_mask = False
        self.omit_visit = False

    def build_local_route_health(self, *, parallel_dims, loop_drift):
        return route_health.InklingRouteHealth(self, loop_drift=loop_drift)

    def forward(self, *, padding_mask, routes=None):
        for layer, visit in ((0, 0), (1, 0), (1, 1), (1, 2), (2, 0)):
            if self.omit_visit and (layer, visit) == (1, 1):
                continue
            router = self.layers[str(layer)].feed_forward.router
            if routes is None:
                ids = torch.tensor([[0, 1], [2, 3], [0, 1]] if visit == 0 else [[1, 2], [0, 3], [1, 2]])
            else:
                ids = routes[visit]
            mask = padding_mask.roll(1) if self.change_mask and layer == 1 else padding_mask
            router(ids, padding_mask_T=mask)
        return torch.ones(())


def test_per_pass_counts_padding_and_forward_only():
    model = _Loop()
    monitor = route_health.InklingRouteHealth(model)
    mask = torch.tensor([False, True, False])
    model(padding_mask=mask)
    # Simulate a router rematerialization during backward outside the actual forward.
    model.layers["1"].feed_forward.router(torch.tensor([[2, 3]] * 3), padding_mask_T=mask)
    with torch.no_grad():
        model(padding_mask=mask)
    model.eval()
    model(padding_mask=mask)
    result = monitor.collect()
    for visit in range(3):
        prefix = f"moe_local/layer_1/pass_{visit}"
        assert result[f"{prefix}/valid_tokens"] == 2
        assert result[f"{prefix}/expert_assignments"] == 4
        assert result[f"{prefix}/zero_assignment_experts"] == 2
        assert result[f"{prefix}/dead_expert_ratio"] == 0.5
        assert result[f"{prefix}/routing_entropy_nats"] == pytest.approx(0.6931471805599453)
    assert "moe_local/layer_0/pass_1/valid_tokens" not in result
    assert result["moe_local/loop_sampled_tokens"] == 2
    assert result["moe_local/loop_set_drift_0_1"] == 0.5
    assert result["moe_local/loop_set_drift_1_2"] == 0
    assert monitor.collect() == {}
    monitor.remove_hooks()


def test_loop_drift_ignores_order_and_weights_valid_tokens_across_forwards():
    model = _Loop()
    monitor = route_health.InklingRouteHealth(model)
    routes = torch.tensor(
        [
            [[0, 1], [0, 1], [0, 1]],
            [[1, 0], [1, 0], [2, 3]],
            [[2, 3], [0, 2], [2, 3]],
        ]
    )
    model(padding_mask=torch.tensor([False, False, True]), routes=routes)
    assert monitor._samples is None
    model(padding_mask=torch.tensor([True, True, False]), routes=routes)
    result = monitor.collect()
    assert result["moe_local/loop_sampled_tokens"] == 3
    assert result["moe_local/loop_set_drift_0_1"] == pytest.approx(2 / 6)
    assert result["moe_local/loop_set_drift_1_2"] == pytest.approx(3 / 6)
    monitor.remove_hooks()


def test_loop_drift_pairs_interleaved_visits_by_physical_layer():
    class TwoLayerLoop(_Loop):
        def forward(self, *, padding_mask):
            def route(layer, pair):
                self.layers[str(layer)].feed_forward.router(torch.tensor([pair]), padding_mask_T=padding_mask)

            route(0, [0, 1])
            for visit in range(3):
                route(1, [0, 1] if visit == 0 else [2, 3])
                route(2, [0, 1] if visit < 2 else [1, 2])
            return torch.ones(())

    model = TwoLayerLoop()
    model.loop.end = 3
    monitor = route_health.InklingRouteHealth(model)
    model(padding_mask=torch.tensor([False]))
    result = monitor.collect()
    assert result["moe_local/loop_sampled_tokens"] == 1
    assert result["moe_local/loop_set_drift_0_1"] == 0.5
    assert result["moe_local/loop_set_drift_1_2"] == 0.25
    monitor.remove_hooks()


def test_loop_sampling_is_bounded_without_subsampling_load_or_inventing_zero_drift():
    model = _Loop()
    monitor = route_health.InklingRouteHealth(model)
    mask = torch.zeros(128, dtype=torch.bool)
    routes = torch.tensor([[0, 1], [2, 3], [3, 2]])[:, None, :].expand(-1, 128, -1)
    model(padding_mask=mask, routes=routes)
    result = monitor.collect()
    assert result["moe_local/layer_1/pass_0/valid_tokens"] == 128
    assert result["moe_local/loop_sampled_tokens"] == 64
    assert result["moe_local/loop_set_drift_0_1"] == 1
    assert result["moe_local/loop_set_drift_1_2"] == 0
    mask[::2] = True
    model(padding_mask=mask, routes=routes)
    result = monitor.collect()
    assert result["moe_local/layer_1/pass_0/valid_tokens"] == 64
    assert not any(key.startswith("moe_local/loop_") for key in result)
    monitor.remove_hooks()


def test_disabled_loop_drift_skips_sampling_but_counts_all_positions(monkeypatch):
    mask = torch.arange(129) % 4 == 0
    routes = torch.tensor([[0, 1], [2, 3], [3, 2]])[:, None, :].expand(-1, len(mask), -1)
    model = _Loop()
    baseline = route_health.InklingRouteHealth(model)
    try:
        model(padding_mask=mask, routes=routes)
        full = baseline.collect()
        assert full["moe_local/loop_sampled_tokens"] < int((~mask).sum())
    finally:
        baseline.remove_hooks()

    # Fail on even computing a sampling stride, before any allocation or comparison.
    monkeypatch.setattr(route_health, "_MAX_LOOP_POSITIONS", 0)
    monitor = route_health.InklingRouteHealth(model, loop_drift=False)
    try:
        model(padding_mask=mask, routes=routes)
        counts = monitor.take_counts()
        assert counts.shape == (5, 4 + 2)
        assert monitor.valid_assignments(counts) == 5 * 2 * int((~mask).sum())
        assert monitor.summarize(counts) == {k: v for k, v in full.items() if not k.startswith("moe_local/loop_")}
    finally:
        monitor.remove_hooks()


def test_window_aggregates_counts_and_ignores_all_padding():
    model = _Loop()
    monitor = route_health.InklingRouteHealth(model)
    model(padding_mask=torch.ones(3, dtype=torch.bool))
    assert monitor.collect() == {}
    model(padding_mask=torch.tensor([False, True, False]))
    model(padding_mask=torch.tensor([True, False, True]))
    result = monitor.collect()
    summary = route_assignment_metrics(torch.tensor([2, 2, 1, 1]), valid_tokens=3, top_k=2)
    alias = "moe_local/layer_1/pass_0"
    assert result[f"{alias}/valid_tokens"] == 3
    assert result[f"{alias}/expert_assignments"] == 6
    for key, value in summary.items():
        assert result[f"{alias}/{key}"] == value


@pytest.mark.parametrize("loop_drift", [True, False])
def test_mask_agreement_checks_positions_and_incomplete_visits(loop_drift):
    model = _Loop()
    monitor = route_health.InklingRouteHealth(model, loop_drift=loop_drift)
    mask = torch.tensor([False, False, True])
    model.change_mask = True
    model(padding_mask=mask)
    with pytest.raises(ValueError, match="same native padding mask"):
        monitor.collect()
    model.change_mask = False
    model.omit_visit = True
    with pytest.raises(ValueError, match="incomplete Inkling native router"):
        model(padding_mask=mask)
    assert monitor._samples is None
    assert monitor.take_counts() is None


def test_assignment_summary_denominator_is_exact():
    with pytest.raises(ValueError, match="valid_tokens"):
        route_assignment_metrics(torch.tensor([1, 1, 1, 0]), valid_tokens=2, top_k=2)


@pytest.mark.parametrize("enabled,probe", [(False, True), (True, False)])
def test_disabled_monitoring_skips_model_binding(monkeypatch, enabled, probe):
    from tests.conftest import make_test_train_config
    from titaninfra.engine._pretrain_helpers import build_and_inject_data_metrics

    model = _Loop()
    monkeypatch.setattr(model, "build_local_route_health", lambda **kw: pytest.fail("disabled probe was bound"))
    train = make_test_train_config(
        logging={
            "enabled": enabled,
            "metrics": {"enabled": False},
            "diagnostics": {"moe_health": {"enabled": probe}},
        },
    )
    trainer = SimpleNamespace(engine=SimpleNamespace(model_parts=[model]))
    build_and_inject_data_metrics(trainer, train, model_config=SimpleNamespace(ac_mode="none"))
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


def test_native_inkling_model_selects_the_public_plugin_path():
    pytest.importorskip("torchtitan")
    from titaninfra.models.inkling2_loop.flavors import model_registry
    from titaninfra.monitoring.moe_health import MoEHealthPlugin

    with torch.device("meta"):
        model = model_registry("debugmodel").build()
    for axis in ("tp", "cp", "pp"):
        dims = SimpleNamespace(**{f"{axis}_enabled": True})
        with pytest.raises(ValueError, match="TP1, CP1 and PP1"):
            MoEHealthPlugin([model], parallel_dims=dims)
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())

    monitor = MoEHealthPlugin([model], has_ac=True)
    try:
        assert monitor.has_moe
        assert isinstance(monitor._local_routes, route_health.InklingRouteHealth)
        assert monitor.collect(step=1, trainer=None) == {}
    finally:
        monitor.remove_hooks()
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


def _ordinary_moe(mode, dims=None):
    from titaninfra.monitoring.moe_health import MoEHealthPlugin

    model = nn.Module()
    model.layers = nn.ModuleDict({"0": nn.Module()})
    layer = model.layers["0"]
    layer.moe_enabled = True
    layer.moe = nn.Module()
    layer.moe.router = _Router()
    layer.moe.register_buffer("tokens_per_expert_E", torch.ones(4))
    plugin = MoEHealthPlugin([model], has_ac=True, ep_reduce_interval=3, parallel_dims=dims, mode=mode)
    return plugin, layer.moe


@pytest.mark.parametrize("local_due", [False, True])
def test_failed_global_reduction_preserves_both_partial_windows(monkeypatch, local_due):
    plugin, moe = _ordinary_moe("window")
    plugin._loss_pg = object()
    mask = torch.tensor([False, True, False])
    ids = torch.tensor([[0, 1], [1, 2], [2, 3]])

    def failed_reduce(counts, **kwargs):
        assert counts.tolist() == [[2, 2, 2, 2]]
        counts.fill_(42)  # A failed in-place collective can leave its argument unusable.
        raise RuntimeError("reduction failed")

    try:
        plugin.begin_update(1, moe_health=False, ep_reduce=False)
        moe.router(ids, padding_mask_T=mask)
        assert plugin.finish_update(True) == {}
        plugin.begin_update(2, moe_health=local_due, ep_reduce=True)
        moe.router(ids, padding_mask_T=mask)
        monkeypatch.setattr(torch.distributed, "reduce", failed_reduce)
        with pytest.raises(RuntimeError, match="reduction failed"):
            plugin.finish_update(True)
        assert not plugin._load_history[0]
        for prefix in ("moe", "moe_global"):
            window = plugin._windows[prefix]
            assert window.first == window.updates == 1
            assert window.counts.tolist() == [[1, 1, 1, 1]]
    finally:
        plugin.remove_hooks()


def test_failed_loop_summary_preserves_earlier_visits():
    from titaninfra.monitoring.moe_health import MoEHealthPlugin

    model = _Loop()
    monitor = MoEHealthPlugin([model], mode="window")
    mask = torch.tensor([False, False, True])
    try:
        monitor.begin_update(3, moe_health=False, ep_reduce=False)
        model(padding_mask=mask)
        assert monitor.finish_update(True) == {}
        previous = monitor._windows["moe_local"].counts.clone()
        monitor.begin_update(4, moe_health=True, ep_reduce=False)
        model.change_mask = True
        model(padding_mask=mask)
        with pytest.raises(ValueError, match="same native padding mask"):
            monitor.finish_update(True)
        window = monitor._windows["moe_local"]
        assert (window.first, window.updates) == (3, 1)
        assert torch.equal(window.counts, previous)
    finally:
        monitor.remove_hooks()


@pytest.mark.parametrize("mode", ["sample", "window"])
def test_independent_router_intervals(mode, monkeypatch):
    from unittest.mock import Mock

    import torch_remat
    from torch import distributed as dist

    plugin, moe = _ordinary_moe(mode)
    plugin._loss_pg = object()
    observe = Mock(wraps=plugin._count_routes)
    reduce = Mock(side_effect=lambda tensor, **kwargs: tensor.mul_(2))
    monkeypatch.setattr(plugin, "_count_routes", observe)
    monkeypatch.setattr(dist, "reduce", reduce)
    ids = torch.tensor([[0, 1], [1, 2], [2, 3]])
    mask = torch.tensor([False, True, False])
    try:
        # Resume after update 13. An aborted candidate must not enter either window.
        reports = {}
        for step, commit in [(14, True), (15, False), *[(s, True) for s in range(15, 19)]]:
            plugin.begin_update(step, moe_health=step % 2 == 0, ep_reduce=step % 3 == 0)
            before = observe.call_count
            for _ in range(2):
                moe.router(ids, padding_mask_T=mask)
            with monkeypatch.context() as m:
                m.setattr(torch_remat, "is_recomputing", lambda: True)
                moe.router(ids, padding_mask_T=mask)
            active = mode == "window" or step % 2 == 0 or step % 3 == 0
            assert observe.call_count - before == (2 if active else 0)
            result = plugin.finish_update(commit)
            if not commit:
                assert result == {} and not reduce.called
            elif result:
                reports[step] = result
        assert list(reports) == [14, 15, 16, 18]
        assert reduce.call_count == 2
        for prefix, boundaries, multiplier in (("moe", [14, 16, 18], 1), ("moe_global", [15, 18], 2)):
            start = 14
            assert [s for s, v in reports.items() if f"{prefix}/sampled_updates" in v] == boundaries
            for step in boundaries:
                row = reports[step]
                first = step if mode == "sample" else start
                updates = step - first + 1
                assert row[f"{prefix}/first_update"] == first
                assert row[f"{prefix}/last_update"] == step
                assert row[f"{prefix}/sampled_updates"] == updates
                assert row[f"{prefix}/valid_assignments"] == 8 * updates * multiplier
                assert row[f"{prefix}/expert_load_cv"] == 0
                start = step + 1
        assert torch.equal(moe.tokens_per_expert_E, torch.ones(4))
    finally:
        plugin.remove_hooks()


@pytest.mark.parametrize("mode", ["sample", "window"])
@pytest.mark.parametrize("loop_drift", [True, False])
def test_inkling_candidate_failure_preserves_previous_visits(monkeypatch, mode, loop_drift):
    from unittest.mock import Mock

    from titaninfra.monitoring.moe_health import MoEHealthPlugin

    model = _Loop()
    monitor = MoEHealthPlugin([model], mode=mode, ep_reduce_interval=3, loop_drift=loop_drift)
    mask = torch.tensor([False, True, False])
    summarize = Mock(wraps=monitor._local_routes.summarize)
    monkeypatch.setattr(monitor._local_routes, "summarize", summarize)
    try:
        monitor.begin_update(3, moe_health=False, ep_reduce=True)
        model(padding_mask=mask)
        assert (monitor._local_routes._committed is None) == (mode == "sample")
        assert monitor.finish_update(True) == {}
        monitor.begin_update(4, moe_health=True, ep_reduce=False)
        model(padding_mask=mask)
        assert monitor.finish_update(False) == {}
        assert not summarize.called
        monitor.begin_update(4, moe_health=True, ep_reduce=False)
        model(padding_mask=mask)
        model(padding_mask=mask)
        metrics = monitor.finish_update(True)
        assert summarize.call_count == 1
        assert not any(key.startswith("moe_global/") for key in metrics)
        n = 2 if mode == "sample" else 3
        assert metrics["moe_local/sampled_updates"] == n - 1
        assert metrics["moe_local/valid_assignments"] == 5 * n * 4
        if loop_drift:
            assert metrics["moe_local/loop_sampled_tokens"] == n * 2
            assert metrics["moe_local/loop_set_drift_0_1"] == 0.5
            assert metrics["moe_local/loop_set_drift_1_2"] == 0
        else:
            assert not any(key.startswith("moe_local/loop_") for key in metrics)
            assert metrics["moe_local/layer_2/pass_0/expert_assignments"] == n * 4
        for visit in range(3):
            assert metrics[f"moe_local/layer_1/pass_{visit}/expert_assignments"] == n * 4
    finally:
        monitor.remove_hooks()


def _gloo_moe(rank, rendezvous):
    from datetime import timedelta

    from torch import distributed as dist

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        dims = SimpleNamespace(get_optional_mesh=lambda name: SimpleNamespace(get_group=lambda: dist.group.WORLD))
        plugin, moe = _ordinary_moe("window", dims)
        ids = torch.tensor([[0, 1], [2, 3]])
        for step in range(1, 7):
            plugin.begin_update(step, moe_health=step % 2 == 0, ep_reduce=step % 3 == 0)
            moe.router(ids, padding_mask_T=torch.tensor([False, rank == 0]))
            result = plugin.finish_update(True)
            if step % 2 == 0:
                assert result["moe/valid_assignments"] == (4 if rank == 0 else 8)
            if step % 3 == 0 and rank == 0:
                assert result["moe_global/sampled_updates"] == 3
                assert result["moe_global/valid_assignments"] == 18
                assert result["moe_global/expert_util_min"] == pytest.approx(2 / 3)
            else:
                assert not any(key.startswith("moe_global/") for key in result)
        plugin.remove_hooks()
    finally:
        dist.destroy_process_group()


def test_non_aligned_moe_windows_with_unequal_rank_padding(tmp_path):
    torch.multiprocessing.spawn(_gloo_moe, args=((tmp_path / "moe").as_uri(),), nprocs=2)


def _gloo_loss_subgroups(rank, rendezvous):
    from datetime import timedelta
    from unittest.mock import patch

    from torch import distributed as dist

    from titaninfra.monitoring import moe_health

    timeout = timedelta(seconds=30)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timeout)
    try:
        groups = [dist.new_group(ranks, timeout=timeout) for ranks in ([0, 2], [1, 3])]
        owner = rank % 2
        group = groups[owner]
        dims = SimpleNamespace(get_optional_mesh=lambda name: SimpleNamespace(get_group=lambda: group))
        # Even ranks jointly cover four experts. Odd ranks leave two experts idle.
        ids = torch.tensor([[2, 3]] if rank == 2 else [[0, 1]] * (2 if rank == 3 else 1))
        mask = torch.zeros(len(ids), dtype=torch.bool)
        for mode in (None, "sample", "window"):
            plugin, moe = _ordinary_moe(mode, dims)
            try:
                with patch.object(dist, "reduce", wraps=dist.reduce) as reduce:
                    if mode is not None:
                        plugin.begin_update(3, moe_health=False, ep_reduce=True)
                    moe.router(ids, padding_mask_T=mask)
                    if mode is None:
                        with patch.object(moe_health, "_try_wandb_histogram", return_value=None):
                            result = plugin.collect(3, None)
                    else:
                        result = plugin.finish_update(True)
                    assert reduce.call_count == 1
                    assert reduce.call_args.kwargs["group"] is group
                if rank == owner:
                    assert result["moe_global/dead_expert_ratio"] == (0.5 if owner else 0)
                    if mode is not None:
                        assert result["moe_global/valid_assignments"] == (6 if owner else 4)
                else:
                    assert not any(key.startswith("moe_global/") for key in result)
            finally:
                plugin.remove_hooks()
    finally:
        dist.destroy_process_group()


def test_moe_loss_subgroups_publish_only_on_each_group_owner(tmp_path):
    torch.multiprocessing.spawn(_gloo_loss_subgroups, args=((tmp_path / "loss").as_uri(),), nprocs=4)


@pytest.mark.parametrize("window", [False, True])
def test_scheduled_routes_reach_dispatch_on_non_reporting_steps(monkeypatch, window):
    from unittest.mock import Mock

    from titaninfra.config import Schedule
    from titaninfra.monitoring.update_dispatch import UpdateDispatch

    schedule = Schedule(
        metrics={"interval": 3},
        diagnostics={"moe_health": {
            "enabled": True, "interval": 7, "ep_reduce_interval": 11, **({"mode": "window"} if window else {}),
        }},
        checkpoint={"interval": 13, "save_last": False},
    )
    plugin, moe = _ordinary_moe(schedule.diagnostics.moe_health.mode)
    plugin._loss_pg = object()
    count = Mock(wraps=plugin._count_routes)
    reduce = Mock()
    monkeypatch.setattr(plugin, "_count_routes", count)
    monkeypatch.setattr(torch.distributed, "reduce", reduce)
    events = []
    dispatch = UpdateDispatch(schedule, attempt=2, horizon=26, emit=events.append, moe=plugin)
    try:
        for step in range(1, 27):
            due = dispatch.begin_update(step)
            assert due.metrics == (step % 3 == 0)
            moe.router(torch.tensor([[0, 1], [2, 3]]), padding_mask_T=torch.tensor([True, False]))
            if window and step == 26:
                dispatch.finish_update(False)
                assert len(events) == 5 and reduce.call_count == 2
                dispatch.begin_update(step)
                moe.router(torch.tensor([[0, 1], [2, 3]]), padding_mask_T=torch.tensor([True, False]))
            dispatch.finish_update(True)
        dispatch.close(26)
        assert count.call_count == (27 if window else 5)
        assert reduce.call_count == (3 if window else 2)
        if window:
            partial = events.pop()
            assert partial.step == 26
            counts = dict(partial.values)
            assert counts["moe/sampled_updates"] == 5
            assert counts["moe/valid_assignments"] == 10
            assert counts["moe_global/sampled_updates"] == 4
            assert counts["moe_global/valid_assignments"] == 8
        assert [event.step for event in events] == [7, 11, 14, 21, 22]
        for event in events:
            prefix = "moe" if event.step % 7 == 0 else "moe_global"
            assert event.attempt == 2
            period = 7 if prefix == "moe" else 11
            assert dict(event.values)[f"{prefix}/valid_assignments"] == 2 * (period if window else 1)
    finally:
        plugin.remove_hooks()
