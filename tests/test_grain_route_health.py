"""Exercise the emitted route metrics through both existing validation imports."""

import json
from importlib import import_module

import pytest
import torch


def test_router_buffer_and_mask_match_real_moonlight_routes(monkeypatch):
    import torch_remat
    from torch import nn

    from titaninfra.diagnostics.training_checks import check_moe_health_metrics
    from titaninfra.models.deepseek_v3 import model_registry
    from titaninfra.monitoring.moe_health import MoEHealthPlugin, _find_moe_layers

    spec = model_registry("moonlight_16b_a3b", attn_backend="flex")
    with torch.device("meta"):
        decoder = spec.build()
    routed = _find_moe_layers([decoder])
    assert len(routed) == 26 and routed[0] is decoder.layers["1"].feed_forward
    router = spec.layers[1].feed_forward.router.build()
    with torch.no_grad():
        router.gate.weight.normal_(std=0.02)
    block = nn.Module()
    block.feed_forward = nn.Module()
    block.feed_forward.router = router
    part = nn.Module()
    part.layers = nn.ModuleList([block])
    part.mtp_layers = nn.ModuleDict({"shared": block})
    monitor = MoEHealthPlugin([part], has_ac=True, mode="window")
    try:
        assert len(monitor._hooks) == 1
        x = torch.randn(5, router.gate.weight.size(1))
        pad = torch.tensor([False, True, False, False, True])
        monitor.begin_update(1, moe_health=True, ep_reduce=False)
        _, ids, _ = router(x, padding_mask_T=pad)
        expected = torch.bincount(ids[~pad].flatten(), minlength=64)
        with monkeypatch.context() as context:
            context.setattr(torch_remat, "is_recomputing", lambda: True)
            router(x, padding_mask_T=pad)
        assert torch.equal(monitor._counters[0], expected)
        assert torch.equal(router.tokens_per_expert_E, expected)
        metrics = monitor.finish_update(True)
        assert metrics["moe/valid_assignments"] == 3 * 6
        check_moe_health_metrics("", metrics=metrics)
        monitor.begin_update(2, moe_health=True, ep_reduce=False)
        router(x, padding_mask_T=pad)
        assert monitor.finish_update(False) == {}
    finally:
        monitor.remove_hooks()


@pytest.mark.parametrize("name", ["eval.pretrain_checks", "tools.training_checks"])
def test_actual_load_keys_and_invalid_evidence(tmp_path, monkeypatch, name):
    check = import_module("titaninfra." + name).check_moe_health_metrics
    local = {"moe/dead_expert_ratio": 0.25, "moe/layer_1/expert_load_cv": 0.5}
    combined = {**local, "moe_global/dead_expert_ratio": 0.125, "moe_global/expert_load_cv": 0.3}
    check(str(tmp_path), metrics=local)
    check(str(tmp_path), metrics=combined)
    for row in (
        {}, {"moe_health/z_loss": 1.2}, {"moe/dead_expert_ratio": 0.0},
        {**local, "moe/layer_1/expert_load_cv": float("nan")},
        {**combined, "moe_global/dead_expert_ratio": 1.01},
        {**combined, "moe_global/expert_load_cv": -0.01},
    ):
        with pytest.raises(AssertionError):
            check(str(tmp_path), metrics=row)
    monkeypatch.setenv("RANK", "0")
    folder = tmp_path / "wandb/offline-run-001/files"
    folder.mkdir(parents=True)
    (folder / "wandb-summary.json").write_text(json.dumps({"moe_health/z_loss": 1.2}))
    check(str(tmp_path))
