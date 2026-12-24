"""Unit tests for moe bias schedule."""

from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn
import torch.optim as optim

from tests.conftest import make_test_train_config
from titaninfra.config import MoEBiasSchedule
from titaninfra.engine._pretrain_helpers import _setup_moe_bias_schedule, apply_calibration_schedule


class TestMoEBiasScheduleConfig:
    def test_defaults(self):
        cfg = MoEBiasSchedule()
        assert cfg.calibration_steps == 0
        assert cfg.calibration_multiplier == 50.0
        assert cfg.freeze_after is None

    def test_custom(self):
        cfg = MoEBiasSchedule(calibration_steps=200, calibration_multiplier=10.0, freeze_after=5000)
        assert cfg.calibration_steps == 200
        assert cfg.calibration_multiplier == 10.0
        assert cfg.freeze_after == 5000

    def test_train_config_none_by_default(self):
        t = make_test_train_config(optimizer={"lr": 1e-4}, seq_len=4096, global_batch_size=8)
        assert t.moe_bias_schedule is None

    def test_train_config_with_schedule(self):
        t = make_test_train_config(optimizer={"lr": 1e-4}, seq_len=4096, global_batch_size=8,
                        moe_bias_schedule=MoEBiasSchedule(calibration_steps=100, freeze_after=9000))
        assert t.moe_bias_schedule.calibration_steps == 100
        assert t.moe_bias_schedule.freeze_after == 9000

    def test_old_name_gone(self):
        with pytest.raises(ImportError):
            from titaninfra.config.train import MoECalibrationConfig  # noqa: F401

    def test_calibration_steps_ge_zero(self):
        with pytest.raises(ValueError):
            MoEBiasSchedule(calibration_steps=-1)

    def test_freeze_after_must_be_positive(self):
        with pytest.raises(ValueError):
            MoEBiasSchedule(freeze_after=0)
        with pytest.raises(ValueError):
            MoEBiasSchedule(freeze_after=-5)
        # None and positive remain valid
        assert MoEBiasSchedule(freeze_after=None).freeze_after is None
        assert MoEBiasSchedule(freeze_after=1).freeze_after == 1


class _MockMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.load_balance_coeff = 1e-3


class _MockModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(4, 4))
        self.moe = _MockMoE()


def _make_trainer(model):
    optimizer = optim.SGD(model.parameters(), lr=0.1)

    class MockOptimizers:
        def register_step_pre_hook(self, fn):
            optimizer.register_step_pre_hook(fn)

    trainer = MagicMock()
    # upstream Trainer/TrainingEngine split: built runtime objects
    # (model_parts/.../lr_schedulers) now live on trainer.engine, and the
    # optimizer container itself moved one level deeper to
    # trainer.engine.optim.optimizers (Optim wraps OptimizersContainer) —
    # see _pretrain_helpers.py's matching trainer.engine.optim.optimizers
    # reads and engine/train_step.py's TitanInfraTrainingEngine for the
    # real optim_step()/num_completed_steps semantics this mock mirrors.
    trainer.engine._apply_bias_schedule = None
    trainer.engine.model_parts = [model]
    trainer.engine.optim.optimizers = MockOptimizers()
    trainer.engine.num_completed_steps = 0
    return trainer, optimizer


def _tc(calibration_steps=0, calibration_multiplier=50.0, freeze_after=None):
    return make_test_train_config(optimizer={"lr": 0.1}, seq_len=4096, global_batch_size=8,
                       moe_bias_schedule=MoEBiasSchedule(
                           calibration_steps=calibration_steps,
                           calibration_multiplier=calibration_multiplier,
                           freeze_after=freeze_after))


def _mc(coeff=1e-3):
    import titaninfra.models.inkling2_loop  # noqa: F401

    cfg = MagicMock()
    cfg.family = "inkling2_loop" if coeff is not None else "unsupported"
    cfg.freeze_expert_bias = False
    cfg.moe_aux_loss_coeff = None
    cfg.moe_load_balance_coeff = coeff
    return cfg


def _step(trainer, optimizer, model):
    model.weight.grad = torch.randn_like(model.weight)
    if trainer.engine._apply_bias_schedule is not None:
        trainer.engine._apply_bias_schedule(trainer.engine.num_completed_steps + 1)
    optimizer.step()
    optimizer.zero_grad()
    trainer.engine.num_completed_steps += 1  # mirrors TrainingEngine.optim_step() post-assign


class TestSetupMoeBiasSchedule:
    def test_noop_when_schedule_none(self):
        model = _MockModel()
        trainer, optimizer = _make_trainer(model)
        tc = make_test_train_config(optimizer={"lr": 0.1}, seq_len=4096, global_batch_size=8)
        _setup_moe_bias_schedule(trainer, tc, _mc())
        _step(trainer, optimizer, model)
        assert model.moe.load_balance_coeff == 1e-3

    def test_calibration_boost_then_base(self):
        model = _MockModel()
        trainer, optimizer = _make_trainer(model)
        _setup_moe_bias_schedule(trainer, _tc(calibration_steps=2, calibration_multiplier=10.0), _mc(1e-3))
        _step(trainer, optimizer, model)  # step 1
        assert abs(model.moe.load_balance_coeff - 1e-2) < 1e-9
        _step(trainer, optimizer, model)  # step 2
        assert abs(model.moe.load_balance_coeff - 1e-2) < 1e-9
        _step(trainer, optimizer, model)  # step 3 → base
        assert abs(model.moe.load_balance_coeff - 1e-3) < 1e-9

    def test_freeze_sets_gamma_zero(self):
        model = _MockModel()
        trainer, optimizer = _make_trainer(model)
        _setup_moe_bias_schedule(trainer, _tc(freeze_after=2), _mc(1e-3))
        _step(trainer, optimizer, model)  # step 1 → base
        assert abs(model.moe.load_balance_coeff - 1e-3) < 1e-9
        _step(trainer, optimizer, model)
        assert abs(model.moe.load_balance_coeff - 1e-3) < 1e-9
        _step(trainer, optimizer, model)  # step 3 > freeze_after → 0
        assert model.moe.load_balance_coeff == 0.0

    def test_no_crash_when_coeff_none(self):
        model = _MockModel()
        model.moe.load_balance_coeff = None
        trainer, optimizer = _make_trainer(model)
        _setup_moe_bias_schedule(trainer, _tc(calibration_steps=2), _mc(None))
        _step(trainer, optimizer, model)
        assert model.moe.load_balance_coeff is None

    def test_calibration_then_base_then_freeze_full_curve(self):
        """Verify calibration then base then freeze full curve."""
        model = _MockModel()
        trainer, optimizer = _make_trainer(model)
        _setup_moe_bias_schedule(
            trainer, _tc(calibration_steps=2, calibration_multiplier=10.0, freeze_after=4), _mc(1e-3)
        )
        _step(trainer, optimizer, model)  # step 1 ≤ calib → boost
        assert abs(model.moe.load_balance_coeff - 1e-2) < 1e-9
        _step(trainer, optimizer, model)  # step 2 == calib → boost
        assert abs(model.moe.load_balance_coeff - 1e-2) < 1e-9
        _step(trainer, optimizer, model)  # step 3 → base
        assert abs(model.moe.load_balance_coeff - 1e-3) < 1e-9
        _step(trainer, optimizer, model)
        assert abs(model.moe.load_balance_coeff - 1e-3) < 1e-9
        _step(trainer, optimizer, model)  # step 5 > freeze_after → 0
        assert model.moe.load_balance_coeff == 0.0


class TestApplyCalibrationSchedule:
    """Tests for test apply calibration schedule."""

    def _make_trainer_with_scheduler(self, calibration_steps, total_steps=100, warmup_steps=10):
        model = _MockModel()
        optimizer = optim.SGD(model.parameters(), lr=0.1)

        def warmup_lambda(step):
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            return 1.0

        scheduler = optim.lr_scheduler.LambdaLR(optimizer, warmup_lambda)

        class MockSchedulers:
            def __init__(self):
                self.schedulers = [scheduler]

        class MockConfig:
            class training:
                steps = total_steps

        trainer = MagicMock()
        trainer.engine.model_parts = [model]
        trainer.engine.optim.lr_schedulers = MockSchedulers()
        trainer.config = MockConfig()
        return trainer, optimizer, scheduler, _tc(calibration_steps=calibration_steps), model

    def test_total_steps_extended(self):
        trainer, _, _, train_config, _ = self._make_trainer_with_scheduler(
            calibration_steps=20, total_steps=100)
        apply_calibration_schedule(trainer, train_config)
        assert trainer.config.training.steps == 120

    def test_lr_zero_during_calibration(self):
        trainer, optimizer, scheduler, train_config, _ = self._make_trainer_with_scheduler(
            calibration_steps=5, total_steps=100, warmup_steps=10)
        apply_calibration_schedule(trainer, train_config)
        assert optimizer.param_groups[0]["lr"] == 0.0
        for step in range(4):
            scheduler.step()
            assert optimizer.param_groups[0]["lr"] == 0.0

    def test_warmup_starts_after_calibration(self):
        trainer, optimizer, scheduler, train_config, _ = self._make_trainer_with_scheduler(
            calibration_steps=5, total_steps=100, warmup_steps=10)
        apply_calibration_schedule(trainer, train_config)
        for _ in range(5):
            scheduler.step()
        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        assert 0 < lr < 0.1

    def test_warmup_completes_fully(self):
        trainer, optimizer, scheduler, train_config, _ = self._make_trainer_with_scheduler(
            calibration_steps=5, total_steps=100, warmup_steps=10)
        apply_calibration_schedule(trainer, train_config)
        for _ in range(15):
            scheduler.step()
        assert abs(optimizer.param_groups[0]["lr"] - 0.1) < 1e-6

    def test_noop_when_no_schedule(self):
        train_config = make_test_train_config(optimizer={"lr": 0.1}, seq_len=4096, global_batch_size=8)
        trainer = MagicMock()
        trainer.config.training.steps = 100
        apply_calibration_schedule(trainer, train_config)
        assert trainer.config.training.steps == 100


@pytest.mark.parametrize("coeff,completed,frozen", [(None, 0, False), (0.002, 0, False), (None, 3, False), (0.002, 1, True)])
def test_native_bias_schedule(coeff, completed, frozen):
    from dataclasses import replace
    from types import SimpleNamespace as NS

    from titaninfra.models.inkling2_loop.flavors import MODEL_FLAVORS, _moe
    from titaninfra.models.inkling2_loop.model import Inkling2Mini

    base = coeff or 0.001
    spec = _moe(replace(MODEL_FLAVORS["debugmodel"], num_experts=4, top_k=1), enable_ep=False)
    moe = replace(spec, load_balance_coeff=base, freeze_expert_bias=frozen).build()
    model = nn.Module()
    model.layers = nn.ModuleList([nn.Module()])
    model.layers[0].feed_forward = moe
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    context = NS(ep_enabled=False, get_optional_mesh=lambda name: None)
    Inkling2Mini._register_optimizer_hooks(optimizer, [model], context)
    from unittest.mock import patch

    from torchtitan.training_engine import TrainingEngine

    from titaninfra.engine.train_step import TitanInfraTrainingEngine

    engine = object.__new__(TitanInfraTrainingEngine)
    engine.model_parts = [model]
    engine.optim = NS(optimizers=optimizer)
    engine.num_completed_steps = 0
    cfg = NS(family="inkling2_loop", moe_load_balance_coeff=coeff, freeze_expert_bias=frozen)
    _setup_moe_bias_schedule(NS(engine=engine), _tc(2, 10, 3), cfg)
    engine.num_completed_steps = completed
    for scale in [10, 10, 1, 0, 0][completed:]:
        before = moe.expert_bias_E.clone()
        moe.router.tokens_per_expert_E.copy_(torch.tensor([5, 1, 0, 0]))
        with patch.object(TrainingEngine, "forward_backward"):
            TitanInfraTrainingEngine.forward_backward(
                engine, microbatch_groups=[[], []], global_loss_token_counts=3,
                global_routing_token_counts=torch.tensor([6]),
            )
        optimizer.step()
        delta = torch.tensor([-1.5, 0.5, 0.5, 0.5]) * base * (0 if frozen else scale)
        torch.testing.assert_close(moe.expert_bias_E - before, delta)
        engine.num_completed_steps += 1


def test_torchtitan_backend_applies_the_calibration_schedule():
    """The non-Grain pretrain backend must honor ``calibration_steps`` too.

    ``apply_calibration_schedule`` extends the training step count by the
    calibration prefix and keeps the LR at zero during it. It used to run
    only on the Grain backend, so a ``data_loading="full_preload"`` run
    silently trained ``steps`` instead of ``steps + calibration_steps``.
    """
    import ast
    from pathlib import Path

    import titaninfra.engine.pretrain as pretrain_module

    source = Path(pretrain_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)

    def calls_in(func_name: str) -> list[str]:
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                return [
                    call.func.id
                    for call in ast.walk(node)
                    if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                ]
        raise AssertionError(f"{func_name} not found")

    assert "apply_calibration_schedule" in calls_in("_run_torchtitan_token_backend")
    # The Grain backend applies it while building its trainer; the shared
    # pretrain path must not apply it twice for that branch.
    assert "apply_calibration_schedule" not in calls_in("_run_train")
