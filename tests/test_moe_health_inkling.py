"""Per-pass training counters use the native padding mask and complete visits."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from titaninfra.monitoring import inkling_route_health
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

    def forward(self, *, padding_mask):
        for layer, visit in ((0, 0), (1, 0), (1, 1), (1, 2), (2, 0)):
            if self.omit_visit and (layer, visit) == (1, 1):
                continue
            router = self.layers[str(layer)].feed_forward.router
            ids = torch.tensor([[0, 1], [2, 3], [0, 1]] if visit == 0 else [[1, 2], [0, 3], [1, 2]])
            mask = padding_mask.roll(1) if self.change_mask and layer == 1 else padding_mask
            router(ids, padding_mask_T=mask)
        return torch.ones(())


def test_per_pass_counts_padding_and_forward_only():
    model = _Loop()
    monitor = inkling_route_health.InklingRouteHealth(model)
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
    assert monitor.collect() == {}
    monitor.remove_hooks()


def test_window_aggregates_counts_and_ignores_all_padding():
    model = _Loop()
    monitor = inkling_route_health.InklingRouteHealth(model)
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


def test_mask_agreement_checks_positions_and_incomplete_visits():
    model = _Loop()
    monitor = inkling_route_health.InklingRouteHealth(model)
    mask = torch.tensor([False, False, True])
    model.change_mask = True
    model(padding_mask=mask)
    with pytest.raises(ValueError, match="same native padding mask"):
        monitor.collect()
    model.change_mask = False
    model.omit_visit = True
    with pytest.raises(ValueError, match="incomplete Inkling native router"):
        model(padding_mask=mask)
    assert monitor.collect() == {}


def test_assignment_summary_denominator_is_exact():
    with pytest.raises(ValueError, match="valid_tokens"):
        route_assignment_metrics(torch.tensor([1, 1, 1, 0]), valid_tokens=2, top_k=2)


def test_native_inkling_model_selects_the_public_plugin_path():
    pytest.importorskip("torchtitan")
    from titaninfra.models.inkling2_loop.flavors import model_registry
    from titaninfra.monitoring.moe_health import MoEHealthPlugin

    with torch.device("meta"):
        model = model_registry("debugmodel").build()
    monitor = MoEHealthPlugin([model], has_ac=True)
    try:
        assert monitor.has_moe
        assert isinstance(monitor._inkling, inkling_route_health.InklingRouteHealth)
        assert monitor.collect(step=1, trainer=None) == {}
    finally:
        monitor.remove_hooks()
