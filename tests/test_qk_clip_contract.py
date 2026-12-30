"""An explicit Muon QK-Clip threshold must install a usable hook or fail early."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from pydantic import ValidationError
from torch import nn

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.optimizers.qk_clip import register_qk_clip_hook

_KEY = "muon_qk_clip_tau"


@pytest.mark.parametrize("invalid", [True, "30", 0.0, -1, float("nan"), float("inf")])
def test_only_finite_positive_thresholds(invalid):
    train = make_test_train_config(optimizer={"name": "MuonAdamW"})
    with pytest.raises(ValidationError, match=_KEY):
        train.model_copy(update={"optimizer": {_KEY: invalid}})


def test_native_hook_and_optional_weight_clipping_cannot_both_run():
    model = make_test_model_config(name="kimi_k2_7/Kimi-VL-A3B")
    train = make_test_train_config(optimizer={"name": "MuonAdamW"})
    train.validate_qk_clip(model)
    with pytest.raises(ValueError, match=r"muon_qk_clip_tau.*native.*None"):
        train.model_copy(update={"optimizer": {_KEY: 30}}).validate_qk_clip(model)


@pytest.mark.parametrize("loading", ["full_preload", "streaming"])
def test_v4_rejected_before_opening_run_output(monkeypatch, loading):
    from titaninfra.engine import pretrain
    from titaninfra.monitoring import ordinary

    model = make_test_model_config(name="deepseek_v4/debugmodel")
    original = make_test_train_config(data_loading=loading, optimizer={"name": "MuonAdamW"})
    original.validate_qk_clip(model)
    enabled = original.model_copy(update={"optimizer": {_KEY: 50.0}})
    enabled.validate_qk_clip(make_test_model_config(name="qwen3/8B"))
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(ordinary, "OrdinaryRunOutput", lambda *a, **kw: pytest.fail("run output opened"))
    with pytest.raises(ValueError, match=_KEY):
        pretrain.run_train(model, enabled, [])
    assert original.optimizer.muon_qk_clip_tau is None and _KEY not in original.optimizer.model_fields_set
    assert enabled.optimizer.muon_qk_clip_tau == 50.0


def test_rl_nested_copy_rechecks_v4_without_changing_recipe(tmp_path):
    from examples.rl.kimi_math import make_kimi_math_config

    recipe = make_kimi_math_config(dump_folder=str(tmp_path), ckpt_subdir="checkpoints", expert_replay=False)
    train = make_test_train_config(
        optimizer={"name": "MuonAdamW"},
        seq_len=recipe.train.seq_len,
        global_batch_size=recipe.train.global_batch_size,
        steps=recipe.train.steps,
        scheduler={"warmup_steps": 0},
    )
    model = make_test_model_config(name="deepseek_v4/debugmodel", attn_mask_type="block_causal")
    config = recipe.model_copy(update={"model": model, "train": train})
    before = config.model_dump_json()
    with pytest.raises(ValidationError, match=_KEY):
        config.model_copy(update={"train": {"optimizer": {_KEY: 50.0}}})
    assert config.model_dump_json() == before
    assert _KEY not in config.train.optimizer.model_fields_set


def _block(**widths):
    projections = nn.ModuleDict({name: nn.Linear(4, width, bias=False) for name, width in widths.items()})
    return nn.ModuleDict({"attention": projections})


def _assert_rejected_before_registration(*blocks: nn.Module, match: str = _KEY):
    model = nn.ModuleDict({"layers": nn.ModuleList(blocks)})
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    with patch.object(optimizer, "register_step_post_hook") as register, pytest.raises(ValueError, match=match):
        register_qk_clip_hook(optimizer, [model], tau=50.0, head_dim=128)
    register.assert_not_called()
    assert not hasattr(optimizer, "_qk_clip_state")


def test_v4_shared_kv_projection_does_not_match_an_mla_pair():
    from titaninfra.models.deepseek_v4.config_registry import _debugmodel_block_config

    block = _debugmodel_block_config(layer_id=0).build()
    names = dict(block.named_parameters())
    assert {"attention.wq_b.weight", "attention.wkv.weight"} <= names.keys()
    _assert_rejected_before_registration(block, match=f"{_KEY}: no supported trainable Q/K pairs")
    _assert_rejected_before_registration(_block(wq=128, wk=128), block, match="shared KV projection")


@pytest.mark.parametrize(
    "invalid",
    [
        {"wq": 129, "wk": 128},
        {"wq": 384, "wk": 256},
        {"wq_b": 127, "wkv_b": 256},
        {"wqkv": 385},
    ],
)
def test_invalid_second_layer_rejects_the_whole_hook(invalid):
    _assert_rejected_before_registration(_block(wq=128, wk=128), _block(**invalid))


def test_supported_pair_is_clipped_by_the_optimizer_step():
    block = _block(wq=128, wk=128)
    model = nn.ModuleDict({"layers": nn.ModuleList([block])})
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    for weight in model.parameters():
        nn.init.ones_(weight)
    register_qk_clip_hook(optimizer, [model], tau=1.0, head_dim=128)
    with pytest.raises(ValueError, match="already registered"):
        register_qk_clip_hook(optimizer, [model], tau=1.0, head_dim=128)
    optimizer.step()
    assert optimizer._qk_clip_state == {"step": 1, "n_clipped": 1}
    for weight in model.parameters():
        assert torch.all((weight > 0) & (weight < 1))


def _proxy_container(*, mixed):
    from torchtitan.components.optim import AdamW, OptimizersContainer

    from titaninfra.optimizers.mixed_optimizer import MixedOptimizersContainer

    attention = nn.ModuleDict({name: nn.Linear(1, 4, bias=False) for name in ("wq", "wk")})
    attention.head_dim = 4
    model = nn.ModuleDict({"layers": nn.ModuleList([nn.ModuleDict({"attention": attention})])})
    for p in model.parameters():
        nn.init.constant_(p, 2.0)
    # Tiny projections go to the Adam leaf even in the mixed container.
    adam = AdamW.Config(pattern=".*", lr=1.0, weight_decay=0.0, fused=False, foreach=False)
    container = MixedOptimizersContainer if mixed else OptimizersContainer
    return model, container.Config(optimizers=[adam]).build(model_parts=[model])


@pytest.mark.parametrize("mixed", [True, False])
def test_outer_hook_only_runs_for_completed_updates(mixed):
    from titaninfra.utils.optim_load_compat import install_preserve_state_dtype_on_load_compat

    model, optimizer = _proxy_container(mixed=mixed)
    q, k = model.parameters()
    register_qk_clip_hook(optimizer, [model], 1.0, 128)
    if not mixed:
        # TorchTitan initializes optimizer state with a zero-LR leaf step.
        install_preserve_state_dtype_on_load_compat()
        optimizer.load_state_dict(optimizer.state_dict())
    assert optimizer._qk_clip_state == {"step": 0, "n_clipped": 0}
    assert torch.all(q == 2) and torch.all(k == 2)

    scaler = torch.amp.GradScaler("cpu")
    for skip in (True, False):
        optimizer.zero_grad()
        scaler.scale(-q.sum()).backward()
        if skip:
            q.grad.fill_(float("inf"))
        scaler.step(optimizer)
        scaler.update()
        if skip:
            assert optimizer._qk_clip_state == {"step": 0, "n_clipped": 0}
            assert torch.all(q == 2) and torch.all(k == 2)
    # The real update raises Q to 3. The post-update proxy is (6 * 4) / sqrt(4).
    assert optimizer._qk_clip_state == {"step": 1, "n_clipped": 1}
    torch.testing.assert_close(q, torch.full_like(q, 3 / 12**0.5))
    torch.testing.assert_close(k, torch.full_like(k, 2 / 12**0.5))


@pytest.mark.parametrize("leaf_first", [True, False])
def test_outer_and_leaf_cannot_both_register_the_proxy(leaf_first):
    model, optimizer = _proxy_container(mixed=True)
    (leaf,) = optimizer.optimizers
    first, second = (leaf, optimizer) if leaf_first else (optimizer, leaf)
    register_qk_clip_hook(first, [model], 1.0, 128, collect_metrics=False)
    with pytest.raises(ValueError, match="already registered"):
        register_qk_clip_hook(second, [model], 1.0, 128)


def _training_hook(logging):
    from titaninfra.engine._pretrain_helpers import setup_training_hooks

    model = nn.ModuleDict({"layers": nn.ModuleList([_block(wq=128, wk=128), _block(wq=256, wk=256)])})
    for weight in model.parameters():
        nn.init.ones_(weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    engine = SimpleNamespace(model_parts=[model], optim=SimpleNamespace(optimizers=optimizer))
    config = make_test_train_config(optimizer={"name": "MuonAdamW", "muon_qk_clip_tau": 1.0}, logging=logging)
    setup_training_hooks(SimpleNamespace(engine=engine), config)
    return model, optimizer


@pytest.mark.parametrize(
    "logging",
    [
        {"enabled": False, "metrics": {"enabled": True}},
        {"metrics": {"enabled": False}, "diagnostics": {"resources": {"enabled": True}}},
    ],
)
def test_disabled_scalars_clip_without_head_counts_or_host_reads(logging, monkeypatch):
    from titaninfra.utils.metrics_plugin import QKClipMetricsPlugin

    reference, counted = _training_hook({})
    model, quiet = _training_hook(logging)
    with pytest.raises(ValueError, match="already registered"):
        register_qk_clip_hook(quiet, [model], tau=1.0, head_dim=128)

    def unexpected(*args, **kwargs):
        pytest.fail("QK clipping requested optional counters or a host read")

    for step, expected in ((1, 3), (2, 0)):
        if step == 2:
            for weight in (*model.parameters(), *reference.parameters()):
                nn.init.constant_(weight, 0.01)
        counted.step()
        assert counted._qk_clip_state == {"step": step, "n_clipped": expected}
        with monkeypatch.context() as guard:
            for method in ("__gt__", "sum", "item"):
                guard.setattr(torch.Tensor, method, unexpected)
            guard.setattr(torch, "stack", unexpected)
            quiet.step()
        assert quiet._qk_clip_state is None
        assert QKClipMetricsPlugin(quiet).collect(step, None) == {}
        for actual, target in zip(model.parameters(), reference.parameters(), strict=True):
            assert torch.equal(actual, target)


def test_enabled_scalars_read_one_count_across_all_layers(monkeypatch):
    from titaninfra.utils.metrics_plugin import QKClipMetricsPlugin

    _, optimizer = _training_hook({"metrics": {"enabled": True}})
    original = torch.Tensor.item
    reads = []

    def record(tensor):
        result = original(tensor)
        reads.append(result)
        return result

    with monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, "item", record)
        optimizer.step()
    assert reads == [3]
    assert QKClipMetricsPlugin(optimizer).collect(1, None) == {"optimizer/qk_clip_heads_clipped": 3}


def test_optimizer_must_own_both_projections():
    block = _block(wq=128, wk=128)
    model = nn.ModuleDict({"layers": nn.ModuleList([block])})
    optimizer = torch.optim.SGD(block.attention.wq.parameters(), lr=0.0)
    with pytest.raises(ValueError, match="muon_qk_clip_tau.*own"):
        register_qk_clip_hook(optimizer, [model], tau=1.0, head_dim=128)
    assert not hasattr(optimizer, "_qk_clip_state")


def test_wrapped_projections_are_bound_once():
    from titaninfra.optimizers.qk_clip import _find_qk_params

    projection = _block(wq=128, wk=128).attention
    wrapper = nn.ModuleDict({"wq": projection.wq, "wk": projection.wk, "_orig_mod": projection})
    model = nn.ModuleDict({"layers": nn.ModuleList([nn.ModuleDict({"attention": wrapper})])})
    pairs = _find_qk_params([model])
    assert len(pairs) == 1
    assert pairs[0].q is projection.wq.weight and pairs[0].k is projection.wk.weight


@pytest.mark.parametrize("enabled,info", [(False, True), (True, False), (True, True)])
def test_qk_clip_without_plugin_reads_only_for_periodic_log(enabled, info, monkeypatch):
    import logging

    from titaninfra.optimizers import qk_clip
    from titaninfra.utils.metrics_plugin import QKClipMetricsPlugin

    model = nn.ModuleDict({"layers": nn.ModuleList([_block(wq=128, wk=128)])})
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    register_qk_clip_hook(optimizer, [model], 1.0, 128, collect_metrics=enabled, report_to_plugin=False)
    with pytest.raises(ValueError, match="already registered"):
        register_qk_clip_hook(optimizer, [model], 1.0, 128)

    monkeypatch.setattr(qk_clip.logger, "isEnabledFor", lambda level: info and level == logging.INFO)
    with patch.object(qk_clip.logger, "info") as report:
        for step in range(1, 102):
            for weight in model.parameters():
                nn.init.ones_(weight)
            due = enabled and info and step == 100
            with monkeypatch.context() as guard:
                if not due:
                    for method in ("__gt__", "sum", "item"):
                        guard.setattr(torch.Tensor, method, lambda *a, **kw: pytest.fail("unused QK count"))
                optimizer.step()
            assert all(weight.max() < 1 for weight in model.parameters())
            assert QKClipMetricsPlugin(optimizer).collect(step, None) == (
                {"optimizer/qk_clip_heads_clipped": 1} if due else {}
            )
    if info and enabled:
        report.assert_called_once_with("QK-Clip step %d: clipped %d heads (tau=%s)", 100, 1, 1.0)
    else:
        report.assert_not_called()


@pytest.mark.parametrize("explicit", [True, False])
def test_qk_clip_uses_the_trainer_decision_after_resume(explicit, monkeypatch):
    from titaninfra.engine._pretrain_helpers import build_and_inject_data_metrics, setup_training_hooks
    from titaninfra.utils.metrics_plugin import QKClipMetricsPlugin

    model = nn.ModuleDict({"layers": nn.ModuleList([_block(wq=128, wk=128)])})
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    config = make_test_train_config(
        optimizer={"name": "MuonAdamW", "muon_qk_clip_tau": 1.0},
        logging={"metrics": {"interval": 3}} if explicit else {},
    )
    native_calls = []
    rows = []

    def native_should_log(step):
        native_calls.append(step)
        return step == 1 or step % 10 == 0

    processor = SimpleNamespace(
        should_log=native_should_log,
        log_async=lambda step, loss, peak, norm, extra: rows.append((step, extra["optimizer/qk_clip_heads_clipped"])),
        loggers=[],
        step_last_log=None,
        close=lambda: None,
    )
    trainer = SimpleNamespace(
        engine=SimpleNamespace(model_parts=[model], optim=SimpleNamespace(optimizers=optimizer)),
        metrics_processor=processor,
        config=SimpleNamespace(training=SimpleNamespace(steps=12)),
        train_step=lambda: None,
    )
    setup_training_hooks(trainer, config)
    build_and_inject_data_metrics(trainer, config)
    # Check the native first-step rule, then use absolute update numbers after a simulated reload.
    for step in (1, 8, 9, 10):
        for weight in model.parameters():
            nn.init.ones_(weight)
        due = processor.should_log(step)
        with monkeypatch.context() as guard:
            if not due:
                for method in ("__gt__", "sum", "item"):
                    guard.setattr(torch.Tensor, method, lambda *a, **kw: pytest.fail("unexpected QK count"))
            optimizer.step()
        assert all(weight.max() < 1 for weight in model.parameters())
        if due:
            processor.log_async(step, 0.0, 0.0, 1.0)
        else:
            assert QKClipMetricsPlugin(optimizer).collect(step, trainer) == {}
    assert rows == ([(9, 1)] if explicit else [(1, 1), (10, 1)])
    assert native_calls == ([] if explicit else [1, 8, 9, 10])
