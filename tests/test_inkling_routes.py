"""Probe-count, mask and aggregation contracts for fixed-input Inkling routing."""

import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from titaninfra.models.inkling2_loop import routes as inkling_routes
from titaninfra.models.inkling2_loop.routes import capture_inkling_routes, summarize_inkling_routes


class _Router(nn.Module):
    num_experts = 4
    top_k = 2

    def forward(self, selected, *, padding_mask_T):
        assert not torch.is_grad_enabled()
        assert padding_mask_T.dtype == torch.bool
        return None, selected, None


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.feed_forward = nn.Module()
        self.feed_forward.router = _Router()


class _Mini(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleDict({str(i): _Layer() for i in range(3)})
        self.loop = SimpleNamespace(start=1, end=2, passes=3)

    def forward(self, selections, *, padding_mask, wrong_mask=False):
        for key, routes in selections.items():
            self.layers[str(key[0])].feed_forward.router(
                routes, padding_mask_T=~padding_mask if wrong_mask else padding_mask
            )


_VISITS = ((0, 0), (1, 0), (1, 1), (1, 2), (2, 0))


def _observe(model, *, replacement=False, mask=None, input_id="rank0:source"):
    if mask is None:
        mask = torch.tensor([False, True, False])
    original = {key: torch.tensor([[0, 1], [999, 999], [2, 3]]) for key in _VISITS}
    if replacement:
        original[1, 1] = torch.tensor([[1, 0], [999, 999], [0, 2]])
    with capture_inkling_routes(model, input_id=input_id) as captured:
        model(original, padding_mask=mask)
    return captured


def test_inkling_route_counts_and_set_drift_by_physical_layer_and_pass():
    model = _Mini().eval()
    baseline = _observe(model)
    candidate = _observe(model, replacement=True)

    result = summarize_inkling_routes(candidate, baseline)
    assert [(row["physical_layer"], row["pass"]) for row in result["visits"]] == list(_VISITS)
    first, changed = result["visits"][0], result["visits"][2]
    assert first["expert_assignments"] == [1, 1, 1, 1]
    assert first["expert_load_cv"] == 0
    assert first["routing_entropy_nats"] == pytest.approx(math.log(4))
    assert first["topk_set_drift"] == 0
    assert changed["expert_assignments"] == [2, 1, 1, 0]
    assert changed["valid_tokens"] == 2
    assert changed["topk_set_changed_fraction"] == 0.5
    assert changed["topk_set_drift"] == 0.25
    assert changed["dead_expert_ratio"] == 0.25
    assert changed["routing_entropy_nats"] == pytest.approx(1.5 * math.log(2))


def test_inkling_route_capture_rejects_non_eval_and_does_not_leave_hooks():
    model = _Mini()
    with pytest.raises(ValueError, match="model.eval"):
        _observe(model)
    model.eval()
    routes = {key: torch.tensor([[0, 1]]) for key in _VISITS}
    mask = torch.tensor([False])
    with pytest.raises(ValueError, match="padding mask differs"):
        with capture_inkling_routes(model, input_id="rank0"):
            model(routes, padding_mask=mask, wrong_mask=True)
    with pytest.raises(ValueError, match="one policy forward"):
        with capture_inkling_routes(model, input_id="rank0"):
            model(routes, padding_mask=mask)
            model(routes, padding_mask=mask)
    with pytest.raises(ValueError, match="Incomplete"):
        with capture_inkling_routes(model, input_id="rank0"):
            model({key: value for key, value in routes.items() if key != (1, 1)}, padding_mask=mask)
    assert _observe(model).complete


def test_baseline_must_match_exact_mask_and_empty_rank_is_unavailable():
    model = _Mini().eval()
    baseline = _observe(model)
    with pytest.raises(ValueError, match="baseline input identity"):
        summarize_inkling_routes(_observe(model, input_id="changed"), baseline)
    empty = _observe(model, mask=torch.ones(3, dtype=torch.bool))
    with pytest.raises(ValueError, match="mask"):
        summarize_inkling_routes(empty, baseline)
    for row in summarize_inkling_routes(empty, empty)["visits"]:
        assert row["valid_tokens"] == 0
        assert row["routing_entropy_nats"] is row["topk_set_drift"] is row["dead_expert_ratio"] is None


def test_rank_aggregation_reduces_counts_before_metrics_and_rejects_duplicate_input(monkeypatch):
    model = _Mini().eval()
    baseline = _observe(model)
    candidate = _observe(model, replacement=True)
    remote = torch.tensor([[8, 8, 0, 0, 8, 0, 0]] * len(_VISITS))
    remote_id = "rank1:source"
    monkeypatch.setattr(inkling_routes.dist, "get_world_size", lambda _: 2)
    monkeypatch.setattr(inkling_routes.dist, "get_backend", lambda _: "gloo")

    def gather(result, local, *, group):
        result[:] = [local, (local[0], remote_id, None)]

    def reduce(tensor, *, group):
        tensor.add_(remote)

    monkeypatch.setattr(inkling_routes.dist, "all_gather_object", gather)
    monkeypatch.setattr(inkling_routes.dist, "all_reduce", reduce)
    result = summarize_inkling_routes(candidate, baseline, group=object())
    row = result["visits"][2]
    assert result["rank_count"] == 2
    assert row["valid_tokens"] == 10
    assert row["expert_assignments"] == [10, 9, 1, 0]
    assert row["topk_set_drift"] == 1 / 20
    monkeypatch.setattr(inkling_routes.dist, "all_reduce", lambda *a, **kw: pytest.fail("reduced invalid evidence"))
    remote_id = baseline.input_id
    with pytest.raises(ValueError, match="duplicate nonempty"):
        summarize_inkling_routes(candidate, baseline, group=object())

    baseline.complete = False
    with pytest.raises(ValueError, match="invalid local evidence.*completed captures"):
        summarize_inkling_routes(candidate, baseline, group=object())
