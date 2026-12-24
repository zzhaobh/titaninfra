"""Exercise ordinary and Grain training with scalar observation switched off."""

import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from tests.conftest import make_test_train_config
from titaninfra.config import LoggingConfig, MetricsConfig, PeriodicDiagnosticsConfig


def _settings(*, enabled=True, scalars=False, blocks=False, norm=False):
    from titaninfra.config import BlockMetricsConfig, CheckpointSchedule, TensorBoardConfig

    return make_test_train_config(
        data_loading="streaming",
        scheduler={"warmup_steps": 0},
        steps=2,
        logging=LoggingConfig(
            enabled=enabled,
            metrics=MetricsConfig(enabled=scalars, interval=2),
            tensorboard=TensorBoardConfig(enabled=False),
            diagnostics=PeriodicDiagnosticsConfig(
                block_metrics=BlockMetricsConfig(enabled=blocks),
                weight_norm={"enabled": norm, "interval": 2},
            ),
            checkpoint=CheckpointSchedule(enabled=True, interval=2, save_last=False),
        ),
    )


def _processor(train, monkeypatch):
    from torchtitan.observability import metrics

    from titaninfra.utils.wandb import build_metrics_config

    monkeypatch.setattr(metrics, "_record_time", lambda: pytest.fail("scalar timer initialized"))
    memory = Mock()
    cfg = build_metrics_config(train)
    assert cfg.loggers == []
    result = cfg.build(parallelism_context=NS(), device_memory_monitor=memory)
    assert result.scalars_enabled is False and result.loggers == []
    assert not result.should_log(1)
    assert not hasattr(result, "data_loading_times") and not hasattr(result, "_pending")
    memory.reset_peak_stats.assert_not_called()
    return result


def test_unmetered_microbatches_keep_validation_and_exhaustion(monkeypatch):
    from torchtitan.components.data.loader import DataloaderExhaustedError

    from titaninfra.engine.train_step import TitanInfraTrainer

    train = _settings(enabled=False, scalars=True, blocks=True, norm=True)
    assert not train.block_metrics.enabled
    trainer = object.__new__(TitanInfraTrainer)
    trainer.config = NS(training=NS(num_tokens_per_microbatch_per_dp_rank=2), model=NS(max_context_length=2))
    trainer.metrics_processor = _processor(train, monkeypatch)
    trainer._batch_validator = Mock()
    trainer.engine = NS(num_completed_steps=9)
    batch = NS(input=torch.tensor([3, 4]), positions=torch.arange(2), labels=torch.tensor([4, 5]), model_kwargs={})
    batches = trainer.microbatch_generator([batch])
    assert next(batches) is batch
    trainer._batch_validator.assert_called_once()
    step, inputs, labels = trainer._batch_validator.call_args.args
    assert step == 10 and inputs["input"].tolist() == [[3, 4]] and labels.tolist() == [[4, 5]]
    with pytest.raises(DataloaderExhaustedError):
        next(batches)
    assert trainer.metrics_processor.ntokens_since_last_log == 0


def _run(tmp_path, monkeypatch, train, *, fail=None):
    """Two committed updates with real loss, parameter clipping, journal and cursor."""
    from titaninfra.data.grain_loader import Update
    from titaninfra.data.grain_packing import digest
    from titaninfra.data.grain_workers import Group
    from titaninfra.data.loss import WeightedCELoss
    from titaninfra.engine import grain
    from titaninfra.engine._pretrain_helpers import build_and_inject_data_metrics

    scalar = train.logging.enabled and train.logging.metrics.enabled
    rows = []
    reads = []
    cursors = []
    snapshots = []
    owner = NS(log=lambda metrics, step: rows.append((step, dict(metrics))), close=Mock())
    if scalar:
        processor = NS(loggers=[owner], step_last_log=None, reset=Mock(), flush=Mock(), close=Mock(), _pending=None)

        def log_async(step, avg, maximum, norm, extra_metrics, **kwargs):
            processor.step_last_log = step
            owner.log({"loss": float(avg), **extra_metrics}, step)

        processor.log_async = log_async
    else:
        processor = _processor(train, monkeypatch)
        processor.loggers.append(owner)
        processor.flush = Mock(side_effect=AssertionError("disabled scalar flush"))

    class StepLoss:
        def __init__(self, loss):
            self.loss = loss

        def __float__(self):
            reads.append(engine.num_completed_steps)
            return float(self.loss)

    class HostGroup(Group):
        def collect(self, fn):
            if getattr(fn, "__name__", None) == "read_loss":
                assert scalar and engine.num_completed_steps == 2
            return super().collect(fn)

    params = torch.nn.Parameter(torch.tensor([[0.25, -0.75]]))
    sgd = torch.optim.SGD([params], lr=0.1)
    scheduler = Mock()
    scheduler.get_metrics.return_value = {"lr/main": 0.1}

    def clip(parameters, limit, **kw):
        return torch.nn.utils.clip_grad_norm_(parameters, limit)

    optim = NS(
        _is_first_step_call=False,
        parameters=[params],
        config=NS(max_norm=0.25),
        optimizers=sgd,
        lr_schedulers=scheduler,
        ema=None,
        parallelism_context=NS(get_optional_mesh=lambda name: None),
        gradient_clipper=NS(clip_grad_norm_=clip),
    )
    loss_fn = WeightedCELoss(None)

    def forward(**kw):
        sgd.zero_grad()
        loss, _ = loss_fn(
            params,
            torch.tensor([1]),
            kw["global_loss_token_counts"],
            torch.ones(1),
            block_type_ids=torch.ones(1, dtype=torch.uint8) if train.block_metrics.enabled else None,
        )
        loss.backward()
        snapshots.append((float(loss.detach()), float(params.grad[0, 0])))
        engine.loss = loss.detach() if fail != "finite" else torch.tensor(float("nan"))
        return NS(loss=StepLoss(engine.loss), num_flops=10)

    engine = NS(
        num_completed_steps=0,
        optim=optim,
        device=torch.device("cpu"),
        checkpointer=Mock(load_only=True),
        forward_backward=forward,
        save_checkpoint=Mock(),
        model_parts=[torch.nn.ParameterList([params])],
    )
    group = HostGroup()

    def prepare():
        i = len(cursors)
        h = (str(i) * 64,)
        return Update(
            step=i,
            gas=1,
            global_input_tokens=2,
            global_loss_tokens=1,
            global_trajectories=0,
            per_stream={"s": (2, 1, 0)},
            rank_inputs=(2,),
            rank_losses=(1,),
            physical_slots=2,
            in_row_padding=0,
            dummy_slots=0,
            plan_digest="d" * 64,
            realized_digest=digest(h),
            row_hashes=h,
        )

    def state():
        n = len(cursors)
        return {
            "data_plan": json.dumps(
                {
                    "planner": {"key": "k", "trained": {"s": [2 * n, n, 0]}, "state": {"audit": []}},
                    "occurrences": {},
                    "exclusions": [],
                    "terminal": n == 2,
                }
            )
        }

    ref = NS(row=NS(row_id=0, stream_id="s", trajectories=()), spans=())
    dl = NS(
        group=group,
        weighted=False,
        cfg=NS(block_metrics=train.block_metrics),
        pending=NS(rows=[ref.row]),
        planner=NS(refs=[ref]),
        prepare_step=prepare,
        commit=cursors.append,
        state_dict=state,
    )
    trainer = NS(
        engine=engine,
        dataloader=dl,
        metrics_processor=processor,
        config=NS(training=NS(steps=2)),
        output=NS(identity=NS(attempt=1)),
        transaction=NS(run="fixed", selection=NS(info=None), seen={}),
    )

    def step():
        batch = NS(routing_token_counts=torch.tensor([2]), loss_token_counts=1)
        grain.update(trainer, grain.dense_step, iter([batch]))

    trainer.train_step = step
    manager = engine.save_checkpoint
    build_and_inject_data_metrics(trainer, train)
    engine.save_checkpoint(last_step=True)
    # The explicit no-final-override policy survives master-off and still invokes the manager.
    manager.assert_called_once_with(last_step=False)
    if not train.logging.enabled:
        assert trainer.train_step is step and not hasattr(trainer, "update_dispatch")

    path = tmp_path / f"journal-{train.logging.enabled}-{scalar}-{fail}.jsonl"
    with path.open("x+") as trainer.events:
        if fail == "finite":
            with pytest.raises(RuntimeError, match="Nonfinite"):
                trainer.train_step()
            assert not cursors and engine.num_completed_steps == 0 and trainer.events.tell() == 0
            scheduler.step.assert_not_called()
            with pytest.raises(RuntimeError, match="failed attempt"):
                trainer.train_step()
        else:
            trainer.train_step()
            assert not rows and cursors == [0]
            if fail == "record":
                monkeypatch.setattr(grain, "record", Mock(side_effect=OSError("disk full")))
                with pytest.raises(OSError, match="disk full"):
                    trainer.train_step()
                assert not rows
            else:
                trainer.train_step()
                assert cursors == [0, 1] and scheduler.step.call_count == 2
                assert len(trainer.transaction.seen) == 2
    processor.close()
    processor.flush.assert_not_called()
    if not scalar:
        assert not hasattr(trainer, "_grain_window")
    assert reads == ([2] if scalar else [])
    return rows, (path.read_bytes(), snapshots, params.detach().tolist(), cursors)


def test_disabled_preserves_updates_and_journal(tmp_path, monkeypatch):
    expected, state = _run(tmp_path, monkeypatch, _settings(scalars=True, blocks=True))
    assert len(expected) == 1 and expected[0][0] == 2
    assert expected[0][1]["tokens_block/text"] == 2
    rows, off = _run(tmp_path, monkeypatch, _settings(enabled=False, scalars=True, blocks=True, norm=True))
    assert rows == [] and off == state
    rows, only = _run(tmp_path, monkeypatch, _settings(blocks=True, norm=True))
    assert only == state and len(rows) == 1
    step, values = rows[0]
    assert step == 2 and values["tokens_block/text"] == 2 and values["diagnostics/weight_norm"] > 0
    assert "loss" not in values and "grain/window_inputs" not in values


@pytest.mark.parametrize("failure", ["finite", "record"])
def test_failure_never_publishes_blocks(tmp_path, monkeypatch, failure):
    rows, _ = _run(tmp_path, monkeypatch, _settings(blocks=True), fail=failure)
    assert not rows


@pytest.mark.parametrize("scope", ["sequence", "global"])
def test_auxiliary_loss_keeps_router_gradients_without_detached_metrics(scope):
    from tests.test_moe_aux_loss import TestPlugin
    from titaninfra.monitoring.moe_aux_loss import MoEAuxLossPlugin

    def observe(enabled):
        model = TestPlugin()._make_fake_model(n_layers=1, n_experts=2, dim=2, top_k=1)
        gate = model.layers["0"].feed_forward.router.gate
        with torch.no_grad():
            gate.weight.copy_(torch.eye(2))
        plugin = MoEAuxLossPlugin([model], coeff=0.125, aux_scope=scope, collect_metrics=enabled)
        try:
            plugin.set_step_scale(gvt=2.0, gas=1)
            plugin.set_positions(torch.tensor([0, 1]))
            plugin._f_global[0].copy_(torch.tensor([0.875, 0.125]))
            model(torch.tensor([[1.0, 0.0], [2.0, 0.0]]))
            loss = plugin.compute_microbatch_aux_loss()
            loss.backward()
            plugin.reduce_and_cache_counts()
            assert (plugin._step_aux is not None) is enabled
            assert ("moe/aux_loss" in plugin.collect(1, None)) is enabled
            assert torch.isfinite(loss) and gate.weight.grad.abs().sum() > 0
            return loss.detach(), gate.weight.grad, plugin._f_global[0]
        finally:
            plugin.remove_hooks()

    torch.testing.assert_close(observe(False), observe(True), rtol=0, atol=0)


@pytest.mark.parametrize("rank", [0, 2])
def test_diagnostic_destination_follows_pipeline_owner_without_scalar_timer(rank, monkeypatch):
    from torchtitan.observability import metrics

    from titaninfra.engine._monitoring import DiagnosticMetrics

    monkeypatch.setattr(metrics, "_record_time", lambda: pytest.fail("unexpected scalar timer"))
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    logger = Mock()
    sink = NS(build=Mock(return_value=logger))
    processor = DiagnosticMetrics.Config(loggers=[sink]).build(
        parallelism_context=NS(pp_enabled=True, world_size=4, pp=2),
        device_memory_monitor=Mock(),
    )
    processor.log_blocks({"eval_tokens_block/text": 4}, 3)
    processor.close()
    if rank == 2:
        sink.build.assert_called_once()
        logger.log.assert_called_once_with({"eval_tokens_block/text": 4}, 3)
        logger.close.assert_called_once()
    else:
        sink.build.assert_not_called()
        logger.log.assert_not_called()


def test_resource_only_drains_after_commit_and_defers_sink_errors(monkeypatch):
    from titaninfra.engine._pretrain_helpers import build_and_inject_data_metrics

    train = make_test_train_config(
        logging={
            "metrics": {"enabled": False},
            "tensorboard": {"enabled": False},
            "diagnostics": {"resources": {"enabled": True}},
        }
    )
    processor = _processor(train, monkeypatch)
    engine = NS(num_completed_steps=0)

    def update(commit):
        if commit:
            engine.num_completed_steps += 1

    trainer = NS(engine=engine, metrics_processor=processor, config=NS(training=NS(steps=3)), train_step=update)
    build_and_inject_data_metrics(trainer, train)
    # In-memory attaches its reader only after dispatch.
    processor.drain_resources = Mock(side_effect=OSError("reader failure"))
    trainer.train_step(False)
    processor.drain_resources.assert_not_called()
    trainer.train_step(True)
    processor.drain_resources.assert_called_once_with(force=False)
    trainer.train_step(True)
    assert engine.num_completed_steps == 2
    processor.drain_resources.assert_called_once()
    with pytest.raises(RuntimeError, match="update 1") as exc:
        processor.close()
    assert isinstance(exc.value.__cause__, OSError)
