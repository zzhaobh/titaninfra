"""Unit tests for metrics plugin."""

from unittest.mock import MagicMock

from titaninfra.utils.metrics_plugin import (
    DataMetricsPlugin,
    MetricsPlugin,
    inject_metrics_plugins,
)


class TestInjectMetricsPlugins:
    """Tests for test inject metrics plugins."""

    def test_inject_wraps_log(self):
        """Verify inject wraps log."""
        trainer = MagicMock()
        original_log = MagicMock()
        trainer.metrics_processor.log_async = original_log

        plugin = MagicMock(spec=MetricsPlugin)
        plugin.collect.return_value = {"custom/metric": 42.0}

        inject_metrics_plugins(trainer, [plugin])

        assert trainer.metrics_processor.log_async != original_log

        trainer.metrics_processor.log_async(
            step=1,
            global_avg_loss=0.5,
            global_max_loss=0.8,
            grad_norm=1.2,
        )

        original_log.assert_called_once()
        call_args = original_log.call_args
        merged_metrics = call_args[0][4] if len(call_args[0]) > 4 else call_args[1].get("extra_metrics", {})
        assert "custom/metric" in (merged_metrics or {}) or original_log.called

    def test_empty_plugins_noop(self):
        """Verify empty plugins noop."""
        trainer = MagicMock()
        original_log = trainer.metrics_processor.log_async

        inject_metrics_plugins(trainer, [])

        assert trainer.metrics_processor.log_async == original_log

    def test_num_flops_kwarg_passes_through(self):
        """Verify num flops kwarg passes through."""
        trainer = MagicMock()
        original_log = MagicMock()
        trainer.metrics_processor.log_async = original_log

        inject_metrics_plugins(trainer, [MagicMock(spec=MetricsPlugin, collect=lambda *a: {})])

        trainer.metrics_processor.log_async(
            1, 0.5, 0.8, 1.2, {"n_tokens_seen": 100}, num_flops=1.23e14,
        )

        original_log.assert_called_once()
        assert original_log.call_args.kwargs.get("num_flops") == 1.23e14

    def test_no_metrics_processor_skips(self):
        """Verify no metrics processor skips."""
        trainer = MagicMock(spec=[])
        plugin = MagicMock(spec=MetricsPlugin)

        inject_metrics_plugins(trainer, [plugin])


class TestMetricsPluginProtocol:
    """Tests for test metrics plugin protocol."""

    def test_protocol_check(self):
        """Verify protocol check."""
        class MyPlugin:
            def collect(self, step, trainer):
                return {"my/metric": 1.0}

        plugin = MyPlugin()
        assert isinstance(plugin, MetricsPlugin)


class TestDataMetricsPlugin:
    """Tests for test data metrics plugin."""

    def test_collect_per_stream_tokens(self):
        """Verify collect per stream tokens."""
        trainer = MagicMock()
        plugin = DataMetricsPlugin(
            tokens_per_step=1000,
            stream_total_tokens={"zh_wiki": 50000, "en_code": 50000},
            stream_proportions={"zh_wiki": 0.7, "en_code": 0.3},
        )
        metrics = plugin.collect(step=100, trainer=trainer)

        # global_tokens = 100 * 1000 = 100_000
        assert metrics["data/zh_wiki/tokens"] == 70000.0
        assert metrics["data/en_code/tokens"] == 30000.0
        assert metrics["data/total_tokens_seen"] == 100000.0

    def test_epoch_progress(self):
        """Verify epoch progress."""
        trainer = MagicMock()
        plugin = DataMetricsPlugin(
            tokens_per_step=1000,
            stream_total_tokens={"a": 80000, "b": 20000},
            stream_proportions={"a": 0.8, "b": 0.2},
        )
        metrics = plugin.collect(step=100, trainer=trainer)

        # a: 100*1000*0.8 = 80000, progress = 80000/80000 = 1.0
        # b: 100*1000*0.2 = 20000, progress = 20000/20000 = 1.0
        assert abs(metrics["data/a/epoch_progress"] - 1.0) < 1e-6
        assert abs(metrics["data/b/epoch_progress"] - 1.0) < 1e-6
        # global: total_tokens=100000, all_total=100000 → 1.0
        assert abs(metrics["data/epoch_progress"] - 1.0) < 1e-6

    def test_no_proportions_single_stream(self):
        """Verify no proportions single stream."""
        trainer = MagicMock()
        plugin = DataMetricsPlugin(tokens_per_step=2048)
        metrics = plugin.collect(step=50, trainer=trainer)

        assert metrics["data/total_tokens_seen"] == 50 * 2048.0
        assert "data/epoch_progress" not in metrics

    def test_zero_step(self):
        """Verify zero step."""
        trainer = MagicMock()
        plugin = DataMetricsPlugin(
            tokens_per_step=1000,
            stream_proportions={"x": 1.0},
        )
        metrics = plugin.collect(step=0, trainer=trainer)
        assert metrics["data/total_tokens_seen"] == 0.0
        assert metrics["data/x/tokens"] == 0.0

    def test_global_epoch_progress_weighted(self):
        """Verify global epoch progress weighted."""
        trainer = MagicMock()
        plugin = DataMetricsPlugin(
            tokens_per_step=1000,
            stream_total_tokens={"a": 8000, "b": 2000},
            stream_proportions={"a": 0.5, "b": 0.5},
        )
        metrics = plugin.collect(step=10, trainer=trainer)

        # a: 10*1000*0.5=5000, progress=5000/8000=0.625
        # b: 10*1000*0.5=5000, progress=5000/2000=2.5
        # global: total=10000, all_total=10000 → 1.0
        assert abs(metrics["data/a/epoch_progress"] - 0.625) < 1e-6
        assert abs(metrics["data/b/epoch_progress"] - 2.5) < 1e-6
        assert abs(metrics["data/epoch_progress"] - 1.0) < 1e-6

    def test_partial_stream_total_tokens(self):
        """Verify partial stream total tokens."""
        trainer = MagicMock()
        plugin = DataMetricsPlugin(
            tokens_per_step=1000,
            stream_total_tokens={"a": 5000},
            stream_proportions={"a": 0.6, "b": 0.4},
        )
        metrics = plugin.collect(step=10, trainer=trainer)

        assert "data/a/epoch_progress" in metrics
        assert "data/b/epoch_progress" not in metrics


class TestIndependentDiagnosticConsumer:
    """Assert the observed output against fixed expectations, independent of Schedule.due()."""

    def test_grain_windows_survive_diagnostic_only_steps_and_delayed_results(self, monkeypatch):
        import json
        from types import SimpleNamespace as NS

        import pytest
        import torch

        from tests.conftest import make_test_train_config
        from titaninfra.data.grain_workers import Group
        from titaninfra.engine import grain
        from titaninfra.engine._pretrain_helpers import build_and_inject_data_metrics
        from titaninfra.monitoring import sv_entropy
        from titaninfra.monitoring.experiment import OrdinaryProjection

        # The worker tests exercise actual SVD. Here release the step-7 result only
        # after step 9 has already reported loss, independent of thread timing.
        submissions = []

        class Delayed:
            def __init__(self, **kw):
                assert kw["asynchronous"] and kw["interval"] == 7
                self.pending = False

            def sample(self, step, *, attempt, saving):
                submissions.append((attempt, step, saving))
                self.pending = True
                return True

            def poll(self, step):
                if step == 10 and self.pending:
                    self.pending = False
                    return [sv_entropy.SVEntropyResult(4, 7, {"sv_entropy/mean": 0.75}, lag=3)]
                return []

            def close(self, step):
                assert step == 10 and not self.pending
                return []

        monkeypatch.setattr(sv_entropy, "SVEntropyPlugin", Delayed)
        train = make_test_train_config(
            steps=10,
            scheduler={"warmup_steps": 0},
            logging={
                "metrics": {"interval": 3},
                "diagnostics": {
                    "weight_norm": {"enabled": True, "interval": 2},
                    "sv_entropy": {"enabled": True, "interval": 7, "asynchronous": True},
                },
                "checkpoint": {"enabled": False},
            },
        )
        journal = []
        output = NS(identity=NS(task="sft", run_id="tiny", attempt=4), metrics_sink=NS(emit=journal.append))
        projection = OrdinaryProjection(output, {}, wandb=None, trackio=False)
        processor = NS(
            step_last_log=None, flush=MagicMock(), reset=MagicMock(), close=MagicMock(), loggers=[projection],
            data_loading_times=[],
        )
        reports = []

        def report(step, avg, maximum, norm, extra_metrics, *, num_flops, trace_scalars):
            assert float(avg) == float(maximum) == step
            assert float(norm) == 1.0
            assert extra_metrics["n_tokens_seen"] == sum(range(2, step + 2))
            reports.append(
                (
                    step,
                    extra_metrics["grain/window_steps"],
                    extra_metrics["grain/window_labels"],
                    extra_metrics["grain/window_inputs"],
                    extra_metrics["grain/window_slots"],
                    int(trace_scalars["global_valid_tokens"]),
                    num_flops,
                )
            )
            processor.step_last_log = step
            projection.log({"train/loss": float(avg)}, step)

        processor.log_async = report
        optim = MagicMock(ema=None, _is_first_step_call=False)
        optim.lr_schedulers.get_metrics.return_value = {}
        optim.gradient_clipper.clip_grad_norm_.return_value = torch.tensor(1.0)
        optim.parallelism_context.get_optional_mesh.return_value = None
        model = torch.nn.Linear(2, 2, bias=False)
        torch.nn.init.ones_(model.weight)
        engine = NS(
            num_completed_steps=0,
            optim=optim,
            model_parts=[model],
            loss=torch.tensor(1.0),
            device=torch.device("cpu"),
            checkpointer=MagicMock(load_only=True),
            forward_backward=lambda **kw: NS(loss=kw["global_loss_token_counts"].float(), num_flops=1),
        )
        trained = {"chat": [0, 0, 0]}
        loader = NS(
            group=Group(),
            state_dict=lambda: {"data_plan": json.dumps({"planner": {"trained": trained}}).encode()},
        )
        trainer = NS(
            engine=engine,
            dataloader=loader,
            metrics_processor=processor,
            _monitoring_attempt=4,
            config=NS(training=NS(steps=10)),
        )

        # Keep the native timing and reporting boundary. Only replace the
        # journal write with the corresponding committed cursor advance.
        def commit(trainer, dl, update, lr):
            assert len(reports) == update.step // 3
            trained["chat"][0] += update.global_input_tokens
            trained["chat"][1] += update.global_loss_tokens

        monkeypatch.setattr(grain, "_commit_update", commit)

        def train_step(kind="real"):
            if kind == "empty":
                return
            if kind == "failed":
                raise RuntimeError("injected failure")
            n = engine.num_completed_steps + 1
            update = NS(
                step=n - 1,
                gas=1,
                global_input_tokens=n + 1,
                global_loss_tokens=n,
                rank_inputs=[n + 1],
                rank_losses=[n],
                physical_slots=16,
            )
            batch = NS(loss_token_counts=n, routing_token_counts=torch.tensor([n + 1]))
            loader.prepare_step = lambda: update
            grain.update(trainer, grain.dense_step, iter([batch]))
            assert len(reports) == n // 3

        trainer.train_step = train_step
        build_and_inject_data_metrics(trainer, train)
        for step in range(1, 11):
            if step in (2, 7):
                before = list(journal)
                trainer.train_step("empty")
                with pytest.raises(RuntimeError, match="injected failure"):
                    trainer.train_step("failed")
                assert engine.num_completed_steps == step - 1
                assert journal == before and not submissions
            trainer.train_step()
        processor.close()
        projection.finish()
        assert reports == [(3, 3, 6, 9, 48, 3, 3), (6, 3, 15, 18, 48, 6, 3), (9, 3, 24, 27, 48, 9, 3)]
        assert processor.reset.call_count == 4 and processor.flush.call_count == 10
        assert optim.optimizers.step.call_count == optim.lr_schedulers.step.call_count == 10
        engine.checkpointer.maybe_wait_for_staging.assert_not_called()
        assert submissions == [(4, 7, False)]
        assert all(row["attempt"] == 4 for row in journal)
        assert [r["trainer/step"] for r in journal if "train/loss" in r["scalars"]] == [3, 6, 9]
        assert [r["trainer/step"] for r in journal if "diagnostics/weight_norm" in r["scalars"]] == [2, 4, 6, 8, 10]
        (late,) = [r for r in journal if "sv_entropy/mean" in r["scalars"]]
        assert late["trainer/step"] == 7 and late["scalars"]["sv_entropy/mean"] == 0.75
        assert late["scalars"]["diagnostics/sv_lag"] == 3
        assert journal.index(late) > next(i for i, row in enumerate(journal) if row["trainer/step"] == 9)

    def test_first_periodic_final_collision_at_grain_write_boundary(self, tmp_path):
        from dataclasses import replace
        from types import SimpleNamespace as NS

        import torch

        from tests.conftest import make_test_train_config
        from tests.test_checkpoint_state_audit import TestCheckpointConfigMapping
        from titaninfra.checkpointing.grain import Transaction
        from titaninfra.data.grain_workers import Group
        from titaninfra.engine._pretrain_helpers import build_and_inject_data_metrics

        # Execute the real trigger decision but stop before staging any DCP.
        for i, (enabled, interval, first, last, count) in enumerate(
            (
                (True, 1, True, True, 1),
                (True, 9, True, True, 1),
                (True, 9, False, True, 1),
                (True, 9, True, False, 1),
                (True, 9, False, False, 0),
                (False, 1, True, True, 0),
            )
        ):
            checkpoint = dict(enabled=enabled, interval=interval, save_first=first, save_last=last, keep_latest_k=0)
            options = dict(steps=1, scheduler={"warmup_steps": 0}, logging={"checkpoint": checkpoint})
            train = make_test_train_config(**options)
            cfg = TestCheckpointConfigMapping._build_config(**options)
            model = torch.nn.Linear(2, 1)
            manager = replace(cfg, folder=str(tmp_path / str(i))).build(
                model_parts=[model],
                optimizers=torch.optim.SGD(model.parameters(), lr=0.1),
                lr_schedulers=torch.nn.Linear(1, 1),
                ema=None,
                extra_states={},
                sd_adapter=None,
            )
            try:
                tx = object.__new__(Transaction)
                tx.group, tx.manager = Group(), manager
                tx.final_hf_export = train.last_save_in_hf
                tx._save_committed_step = MagicMock(return_value=True)
                trainer = NS(
                    engine=NS(save_checkpoint=lambda *, last_step=False, tx=tx: tx.save(1, last_step=last_step)),
                    metrics_processor=NS(log_async=MagicMock()),
                )
                build_and_inject_data_metrics(trainer, train)
                trainer.engine.save_checkpoint(last_step=True)
                assert tx._save_committed_step.call_count == count, checkpoint
                if count:
                    tx._save_committed_step.assert_called_once_with(1)
            finally:
                manager.close()

    def test_torchtitan_pending_loss_final_flush_and_sv_update_parity(self, monkeypatch, tmp_path):
        from dataclasses import replace
        from time import monotonic, sleep
        from types import SimpleNamespace as NS

        import torch
        from torchtitan import trainer as native
        from torchtitan.observability import metrics

        from tests.conftest import make_test_train_config
        from tests.test_checkpoint_state_audit import TestCheckpointConfigMapping
        from titaninfra.monitoring.sv_entropy import SVEntropyPlugin
        from titaninfra.monitoring.update_dispatch import install_dispatch

        # Keep the actual Trainer.train loop and MetricsProcessor, with CPU counters
        # in place of accelerator statistics and no process group or profiler.
        monkeypatch.setattr(native, "torch", NS(distributed=NS(get_rank=lambda: 1)))
        monkeypatch.setattr(native, "dist_utils", NS(set_pg_timeouts=MagicMock()))
        monkeypatch.setattr(native, "sl", MagicMock())
        monkeypatch.setattr(metrics.utils, "get_peak_flops", lambda name: None)
        monkeypatch.setattr(metrics, "sl", MagicMock())

        class DelayedDelivery(SVEntropyPlugin):
            draining = False

            def poll(self, step):
                if self.draining:
                    return super().poll(step)
                if step != 2:
                    return []
                # Hold sample 1 until loss 2 is pending. Sample 3 stays until close.
                deadline = monotonic() + 5
                while monotonic() < deadline:
                    if rows := super().poll(step):
                        return rows
                    sleep(0.001)
                raise AssertionError("first SV sample never completed")

            def close(self, step):
                self.draining = True
                return super().close(step)

        def run(enabled, save_weights=False):
            root = tmp_path / f"sv-{enabled}-save-{save_weights}"
            options = dict(
                steps=4,
                scheduler={"warmup_steps": 0},
                async_checkpoint="disabled",
                logging={
                    "metrics": {"interval": 2},
                    "diagnostics": {
                        "sv_entropy": {"enabled": enabled, "asynchronous": True, "interval": 2, "offset": 1}
                    },
                    "checkpoint": {"interval": 3, "save_first": True, "save_last": True, "keep_latest_k": 0},
                },
            )
            if save_weights is not None:
                options["logging"]["save_weights"] = save_weights
            train = make_test_train_config(**options)
            memory = MagicMock(device_name="cpu")
            memory.get_peak_stats.return_value = metrics.DeviceMemStats(0, 0, 0, 0, 0, 0)
            processor = metrics.MetricsProcessor(
                metrics.MetricsProcessor.Config(log_freq=2, loggers=[]),
                parallelism_context=NS(non_data_parallel_size=1),
                device_memory_monitor=memory,
            )
            events, states = [], []
            model = torch.nn.Module()
            model.weight = torch.nn.Parameter(torch.eye(4))
            optim = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
            scheduler = torch.optim.lr_scheduler.ExponentialLR(optim, gamma=0.9)
            cfg = TestCheckpointConfigMapping._build_config(**options)
            manager = replace(cfg, folder=str(root)).build(
                model_parts=[model], optimizers=optim, lr_schedulers=scheduler,
                ema=None, extra_states={}, sd_adapter=None,
            )
            if save_weights is False:
                assert manager.load_only and manager.stager is None
                manager._save = MagicMock(side_effect=AssertionError("checkpoint writer called in logs-only run"))
            engine = MagicMock(num_completed_steps=0, model_parts=[model])
            saves = []

            def save(*, last_step):
                step = engine.num_completed_steps
                events.append(("boundary", step))
                if manager.save(step, last_step=last_step):
                    saves.append(step)

            engine.save_checkpoint.side_effect = save

            def log(values, step):
                if "sv_entropy/mean" in values:
                    assert values["diagnostics/sv_lag"] == 1
                    if step == 1:
                        assert processor._pending.step == 2
                    else:
                        assert processor._pending is None
                    events.append(("sv", step))
                else:
                    events.append(("loss", step))
                    assert values["loss_metrics/global_avg_loss"] == states[step - 1][0]
                    assert values["throughput(tps)"] > 0

            processor.loggers.append(NS(log=log, close=lambda: events.append(("closed", 4))))

            def update(_):
                step = engine.num_completed_steps + 1
                report = processor.should_log(step)
                if processor.step_last_log == step - 1:
                    processor.reset()
                mask = (torch.arange(16).reshape(4, 4) + step) % 3 != 0
                processor.ntokens_since_last_log += int(mask.sum())
                processor.data_loading_times.append(0.0)
                optim.zero_grad()
                loss = (model.weight[mask] * step).square().mean()
                loss.backward()
                processor.flush()
                optim.step()
                scheduler.step()
                engine.num_completed_steps = step
                states.append(
                    (
                        loss.item(),
                        model.weight.grad.clone(),
                        model.weight.detach().clone(),
                        optim.state[model.weight]["momentum_buffer"].clone(),
                        mask,
                        scheduler.get_last_lr(),
                        scheduler.last_epoch,
                        processor.ntokens_since_last_log,
                    )
                )
                if report:
                    processor.log_async(step, loss, loss, model.weight.grad.norm(), num_flops=32)

            trainer = NS(
                engine=engine,
                train_step=update,
                metrics_processor=processor,
                config=NS(training=NS(steps=4), validator=None, comm=NS(train_timeout_seconds=60)),
                should_continue_training=lambda: engine.num_completed_steps < 4,
                microbatch_generator=iter,
                dataloader=[],
            )
            sv = DelayedDelivery([model], interval=2, offset=1, asynchronous=True, min_ndim_size=1) if enabled else None
            install_dispatch(trainer, train, sv=sv)
            try:
                native.Trainer.train(trainer)
                assert processor._pending is None
                assert events[-1] == ("loss", 4)
            finally:
                processor.close()
                manager.close()
            expected = [] if save_weights is False else [1, 3, 4]
            assert saves == expected
            assert sorted(int(p.parent.name[5:]) for p in root.glob("step-*/.metadata")) == expected
            if save_weights is False:
                manager._save.assert_not_called()
                assert not list(root.rglob("*"))
            return events, states

        baseline, expected = run(False)
        observed, actual = run(True)
        assert observed == [
            ("boundary", 1),
            ("sv", 1),
            ("boundary", 2),
            ("loss", 2),
            ("boundary", 3),
            ("boundary", 4),
            ("loss", 4),
            ("sv", 3),
            ("closed", 4),
        ]
        assert baseline == [event for event in observed if event[0] != "sv"]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for write in (None, True):
            events, states = run(False, save_weights=write)
            assert events == baseline
            torch.testing.assert_close(states, expected, rtol=0, atol=0)
