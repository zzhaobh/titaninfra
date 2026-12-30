"""Exercise the native optimizer and Grain's independent update boundary on CPU."""

from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from tests.conftest import make_test_train_config
from titaninfra.config.schedule import resolve_schedule
from titaninfra.monitoring import evidence, memory


def test_draft_only_memory_uses_committed_versions_after_an_empty_batch(monkeypatch):
    monkeypatch.setattr(memory, "allocator_snapshot", lambda _: {"available": False})
    events = []
    engine = NS(
        draft_only=True, num_completed_steps=2, mini_draft=NS(draft=NS(version=1)),
        model_parts=[], forward_backward=lambda: None,
    )
    with ExitStack() as stack:
        stack.callback(memory.install_training_memory_observer(engine, NS(safe_emit=events.append), grain=True))
        engine.forward_backward()
    assert [event["boundary"] for event in events] == ["started", "returned"]
    assert all((e["policy_version"], e["draft_version"], e["consumed_steps"]) == (0, 1, 2) for e in events)


@pytest.fixture
def training(tmp_path, monkeypatch):
    from torchtitan.components.optim.optim import Optim

    from titaninfra.engine.train_step import OfflineTrainer, TrainingEngine

    monkeypatch.setattr(memory, "allocator_snapshot", lambda role: {"available": False})
    model = torch.nn.Linear(1, 1, bias=False)
    adam = torch.optim.AdamW(model.parameters())

    class Container(list):
        @property
        def optimizers(self):
            return self

        def step(self):
            adam.step()

    # Use TorchTitan's real Trainer.train_step, TrainingEngine.optim_step and Optim.step
    # without initializing a process group or building the full model.
    engine = object.__new__(TrainingEngine)
    engine.model_parts = [model]
    engine.num_completed_steps = 0
    engine.device = torch.device("cpu")
    engine.checkpointer = NS(load_only=True, maybe_wait_for_staging=Mock())
    engine.parallelism_context = NS(dp_enabled=False, pp_enabled=False, get_optional_mesh=lambda name: None)
    optim = engine.optim = object.__new__(Optim)
    optim._is_first_step_call = False
    optim.parallelism_context = engine.parallelism_context
    optim._run_update = optim._update
    optim.parameters = list(model.parameters())
    optim.config = NS(max_norm=1.0)
    optim.gradient_clipper = NS(
        clip_grad_norm_=lambda params, limit, **kw: torch.nn.utils.clip_grad_norm_(params, limit)
    )
    optim.optimizers = Container([adam])
    optim.lr_schedulers = Mock()
    optim.ema = Mock()

    def forward_backward(**kwargs):
        loss = model(torch.ones(1, 1)).sum()
        loss.backward()
        engine.loss = loss.detach()
        return NS(loss=engine.loss, num_flops=1)

    engine.forward_backward = forward_backward
    trainer = object.__new__(OfflineTrainer)
    trainer.engine = engine
    trainer.config = NS(training=NS(steps=1))
    trainer.gradient_accumulation_steps = trainer.num_pp_microbatches = 1
    trainer._local_num_flops_since_last_log = 0
    trainer.metrics_processor = NS(
        scalars_enabled=False, step_last_log=None, should_log=lambda step: False, flush=Mock(), close=Mock(), loggers=[]
    )
    batch = NS(loss_token_counts=torch.tensor(1), routing_token_counts=torch.tensor([1]))
    trainer.dataloader = [batch]
    trainer.train = lambda: trainer.train_step(iter(trainer.dataloader))
    rows = []
    output = NS(
        stack=ExitStack(),
        monitor=NS(safe_emit=rows.append, path=tmp_path / "memory.jsonl"),
        identity=NS(task="pretrain", attempt=1, run_id="test", config_digest="abc"),
        state={},
        directory=tmp_path,
        paths=NS(),
        observe_checkpoint=Mock(),
        persist=Mock(),
    )
    with output.stack:
        yield trainer, batch, output, rows
    assert engine.forward_backward is forward_backward and "optim_step" not in vars(engine)
    assert not hasattr(engine, "_observe_grain_optimizer")
    assert not hasattr(engine, "_training_memory_observer_installed")
    assert not model._forward_pre_hooks and not model._forward_hooks


def _events(rows, name):
    return [(r["boundary"], r["policy_version"]) for r in rows if r["phase"] == f"trainer.{name}"]


@pytest.mark.parametrize("enabled, memory_enabled", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("use_grain", [False, True], ids=["native_optimizer", "grain"])
def test_memory_observes_only_opted_in_updates(tmp_path, training, monkeypatch, enabled, memory_enabled, use_grain):
    from titaninfra.data.grain_workers import Group
    from titaninfra.engine import grain

    trainer, batch, output, rows = training
    train = make_test_train_config(
        steps=1,
        scheduler={"warmup_steps": 0},
        dump_folder=str(tmp_path),
        logging={
            "enabled": enabled,
            "metrics": {"enabled": False},
            "diagnostics": {"resources": {"enabled": True, "training_memory": memory_enabled}},
        },
    )
    output.schedule = resolve_schedule(train)
    output.monitor_config = output.schedule.diagnostics.resources
    if not (enabled and memory_enabled):
        monkeypatch.setattr(memory, "install_training_memory_observer", lambda *a, **kw: pytest.fail("observer"))
    evidence.bind_engine_evidence(output, trainer.engine, grain=use_grain)
    if use_grain:
        update = NS(
            step=0, gas=1, global_loss_tokens=1, global_input_tokens=1, rank_inputs=(1,), rank_losses=(1,), physical_slots=1
        )
        trainer.dataloader = NS(group=Group(), prepare_step=lambda: update)
        commit = Mock()
        monkeypatch.setattr(grain, "_commit_update", commit)
        grain.update(trainer, grain.dense_step, iter([batch]))
        commit.assert_called_once()
    else:
        trainer.train()
    assert trainer.engine.num_completed_steps == 1
    assert trainer.engine.checkpointer.event_observer is output.observe_checkpoint
    if enabled and memory_enabled:
        assert _events(rows, "forward_backward") == [("started", 0), ("returned", 0)]
        assert _events(rows, "model_forward") == [("started", 0), ("returned", 0)]
        assert _events(rows, "model_backward") == [("output_gradient", 0)]
        assert _events(rows, "optimizer") == [("started", 0), ("returned", 1)]
        assert rows[-1]["optimizer_memory"]["state_storage_bytes"] > 0
    else:
        assert not rows


@pytest.mark.parametrize("failure", [None, "scheduler", "ema", "finite"])
def test_grain_boundary_includes_scheduler_ema_and_version(training, failure):
    from titaninfra.data.grain_workers import Group
    from titaninfra.engine import grain

    trainer, batch, output, rows = training
    engine = trainer.engine
    output.monitor_config = NS(training_memory=True)
    evidence.bind_engine_evidence(output, engine, grain=True)
    assert "optim_step" not in vars(engine)
    model = engine.model_parts[0]
    with torch.no_grad():
        model(torch.ones(1, 1))  # Validation must not increment the training counter.
    assert not rows
    update = NS(
        step=0, gas=1, global_loss_tokens=1, global_input_tokens=1, rank_inputs=(1,), rank_losses=(1,), physical_slots=1
    )
    trainer.dataloader = NS(group=Group(), prepare_step=lambda: update, commit=Mock())
    if failure:
        if failure == "finite":
            engine.optim.gradient_clipper.clip_grad_norm_ = Mock(return_value=torch.tensor(float("nan")))
        else:
            target = engine.optim.lr_schedulers if failure == "scheduler" else engine.optim.ema
            target.step.side_effect = RuntimeError(failure)
        with pytest.raises(RuntimeError, match="Nonfinite" if failure == "finite" else failure):
            grain.update(trainer, grain.dense_step, iter([batch]))
        with pytest.raises(RuntimeError, match="failed attempt"):
            grain.update(trainer, grain.dense_step, iter([batch]))
        trainer.dataloader.commit.assert_not_called()
        assert engine.num_completed_steps == 0
        assert _events(rows, "optimizer") == [("started", 0), ("failed", 0)]
    else:
        grain.dense_step(trainer, iter([batch]), update, {})
        assert _events(rows, "optimizer") == [("started", 0), ("returned", 1)]
        assert rows[-1]["optimizer_memory"]["state_storage_bytes"] > 0
        engine.optim.ema.step.assert_called_once_with(1)
    assert [r["forward_index"] for r in rows if r["phase"] == "trainer.model_forward"] == [0, 0]
