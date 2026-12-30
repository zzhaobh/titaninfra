import dataclasses
import logging
import math
from pathlib import Path
from typing import Literal

from titaninfra.config.schedule import resolve_schedule
from titaninfra.monitoring.output import RunOutput


def grain_data_wait(samples: list[float]) -> dict[str, float]:
    """Nearest-rank percentiles of this rank's committed per-update data waits in seconds.

    Each sample includes preparation once and all microbatch fetches for the
    update. It measures exposed host wait, not the maximum across DP ranks.
    """
    if not samples:
        return {}
    ordered = sorted(samples)
    return {
        f"grain/local_data_wait_p{p}_ms": 1000 * ordered[math.ceil(len(ordered) * p / 100) - 1]
        for p in (50, 95)
    }


class GrainThroughput:
    """Publish job-wide rates from the same device window as TorchTitan TPS."""

    def __init__(self, identity, sink):
        self.identity = identity
        self.sink = sink

    def log(self, metrics, step):
        if "grain/window_steps" not in metrics:
            return
        seconds = metrics["time_metrics/end_to_end(s)"] * metrics["grain/window_steps"]
        metrics["grain/window_seconds"] = seconds
        for name in ("inputs", "labels", "slots"):
            metrics[f"grain/{name}_per_second"] = metrics[f"grain/window_{name}"] / seconds
        self.sink.emit({
            "event": "grain_throughput",
            "task": self.identity.task,
            "run_id": self.identity.run_id,
            "attempt": self.identity.attempt,
            "step": step,
            "scalars": {key: value for key, value in metrics.items() if key.startswith("grain/")},
        })

    def close(self):
        # The enclosing RunOutput owns the shared local sink.
        pass


def _metrics_rank(model, train):
    if getattr(model, "pp", 1) == 1 or (train.logging.archive_project is None and not train.logging.scheduled):
        return 0
    from types import SimpleNamespace

    from torchtitan.observability.metrics import _get_metrics_rank

    from titaninfra.utils.distributed import worker_world_size

    # The launcher has already resolved world size, but the trainer has
    # not constructed its process groups when the journal is claimed.
    world = worker_world_size()
    if world is None or world < model.pp or world % model.pp:
        raise ValueError("world size must be divisible by pipeline stages")
    return _get_metrics_rank(
        parallelism_context=SimpleNamespace(pp_enabled=True, world_size=world, pp=model.pp),
        pp_schedule=model.pipeline_parallel_schedule,
    )


def _train_manifest(model, train):
    """Archive paired defaults so V4 can resume without inferring an optimizer from data settings."""
    fields = train.model_dump(mode="json")
    optimizer = train.optimizer
    if optimizer.name == "DistMuon" and not optimizer.has_matrix_threshold:
        from titaninfra.config._decoder import dist_muon_layout

        if layout := dist_muon_layout(model):
            fields["optimizer"] = optimizer._for_layout(layout).model_dump(mode="json")
    return fields


class OrdinaryRunOutput(RunOutput):
    def __init__(self, model, train, streams, *, stage, hf_ckpt_path, task_name, plan_sha256=None):
        self._deepep_worker = None
        if getattr(model, "ep_backend", None) in ("deepep", "hybridep"):
            from titaninfra.engine._deepep import check_ep_worker

            self._deepep_worker = check_ep_worker(model.ep_backend)
        self._train = train
        self._model = model
        self._logs_only = not train.logging.save_weights
        self._pending_save = None
        self._loading = False
        self._hparams = None
        self.system_exporter = None
        self._metrics_connected = False
        super().__init__(train, lambda: {
            "model": model.model_dump(mode="json"), "train": _train_manifest(model, train),
            "streams": [stream.model_dump(mode="json") for stream in streams],
            "hf_ckpt_path": hf_ckpt_path, "task_name": task_name,
        }, inferred_task=stage, role="trainer", hf_ckpt_path=hf_ckpt_path,
           metrics_rank=_metrics_rank(model, train), plan_sha256=plan_sha256)
        self.state.update(save_weights=train.logging.save_weights, latest_effective_update=None,
                          last_durable_checkpoint=None)

    @property
    def trainer(self):
        return self.resource

    @trainer.setter
    def trainer(self, value):
        self.resource = value

    def checkpoint(self, setup):
        self.state["checkpoint"] = dataclasses.asdict(setup)
        if self.monitor is not None:
            self.monitor.checkpoint_path = (Path(setup.dump_folder) / setup.ckpt_subdir).absolute()
        self.persist()

    def record_wandb(self):
        from torchtitan.observability.metrics import WandBLogger

        from titaninfra.utils.wandb import WANDB_STATE_FILE, _write_wandb_run_id

        processor = self.trainer.metrics_processor
        exporters = [exporter for exporter in processor.loggers if isinstance(exporter, WandBLogger)]
        if getattr(self, "_archive_wandb", None) is not None:
            exporters.append(self._archive_wandb)
        if not exporters:
            return
        if len(exporters) != 1:
            raise ValueError("ordinary lifecycle requires exactly one active W&B exporter per process")
        run = exporters[0].wandb.run
        if run is None or not run.id:
            raise RuntimeError("active W&B exporter has no initialized SDK run identity")
        all_ranks = processor.config.save_for_all_ranks
        directory = self.worker_state.parent if all_ranks else self.paths.attempt_root
        _write_wandb_run_id(str(directory), run.id)
        self.state["wandb"].update(effective_run_id=run.id, owner_rank=self.rank,
                                   state_file=str(directory / WANDB_STATE_FILE),
                                   state_scope="worker" if all_ranks else "attempt")
        self.persist()

    def _record_progress(self) -> int | None:
        """Track committed updates and return the corresponding checkpoint cursor."""
        engine = getattr(self.trainer, "engine", None)
        step = getattr(engine, "num_completed_steps", None)
        if self._loading or type(step) is not int or step < 0:
            return None
        update = step
        if getattr(engine, "draft_only", False) is True:
            # Teardown can run mid-update. Inspect only committed host counters.
            draft = engine.mini_draft.draft
            if draft.failed or draft.pending is not None or draft.policy_version != 0:
                return None
            update = draft.version
            if type(update) is not int or not 0 <= update <= step:
                return None
            self.state["consumed_steps"] = step
        self.state["latest_effective_update"] = update
        return step

    def _poll_upload(self):
        if self._pending_save is not None:
            saved_step, upload = self._pending_save
            if upload.done():
                self._pending_save = None
                if not upload.cancelled() and upload.exception() is None:
                    self.state["last_durable_checkpoint"] = saved_step

    def persist(self):
        # Teardown can fail before the checkpointer emits its close event.
        self._poll_upload()
        super().persist()

    def record_mix_unit(self, unit: str) -> None:
        """Record the effective unit after cursor negotiation, including inherited defaults."""
        self.state["mix_unit"] = unit
        if self.rank == 0:
            logging.getLogger(__name__).info("Training stream mix_unit=%s", unit)
        self.persist()

    def record_stream_exposure(self, phase: Literal["start", "finish"]) -> None:
        """Save the main training ledger before the next run manifest write."""
        if self.rank != 0:
            return
        from titaninfra.data.stream_exposure import exposure_report, format_exposure_report

        loader = self.trainer.dataloader
        if self._train.uses_grain:
            from titaninfra.checkpointing.grain import GrainPhases
            from titaninfra.data.grain_exposure import grain_exposure

            if isinstance(loader, GrainPhases):
                loader = loader.main
            # Resume checks may have prepared a pending update. Reading the
            # public cursor also avoids a rank-zero-only distributed probe.
            steps, completed = loader.main_steps, loader.index
            streams = grain_exposure(loader.planner, snapshot=loader.state_dict()["data_plan"])
        else:
            steps = self.trainer.config.training.steps
            completed = self.trainer.engine.num_completed_steps
            streams = loader.stream_exposure(completed_steps=completed, steps=steps)
        report = exposure_report(streams, steps=steps, completed_steps=completed)
        self.state.setdefault("stream_exposure", {})[phase] = report
        logging.getLogger(__name__).info("Training stream exposure (%s)\n%s", phase, format_exposure_report(report))

    def checkpoint_loaded(self):
        self._loading = False
        step = self._record_progress()
        if step is not None:
            self.state["last_durable_checkpoint"] = step or None
        if self._train.uses_grain:
            # The manager already logged its return before Grain read and validated the shards.
            try:
                self.persist()
            except Exception:
                self.checkpoint_evidence.record_failure("recorder")

    def _save_returned(self, event):
        # A new DCP write waits for the previous upload before replacing its future.
        self._poll_upload()
        manager = self.trainer.engine.checkpointer
        if event.last_step and manager.last_save_model_only:
            return
        if manager.save_future is not None:
            # DCP clears save_future before waiting, including on errors.
            self._pending_save = event.step, manager.save_future
        elif event.last_step or manager.async_mode == "disabled":
            # Full terminal saves are synchronous even in async mode.
            self.state["last_durable_checkpoint"] = event.step

    def observe_checkpoint(self, event):
        from titaninfra.monitoring.evidence import CheckpointEvidence

        confirmed = event.stage == "returned" and getattr(event, "result", None) is True
        if event.operation == "load":
            # Grain defers the tensor read until after the manager returns.
            self._loading = event.stage != "returned" or confirmed
            if confirmed and not self._train.uses_grain:
                self.checkpoint_loaded()
        else:
            self._record_progress()
            if confirmed and event.operation == "save" and not self._logs_only:
                self._save_returned(event)
        if not hasattr(self, 'checkpoint_evidence'):
            self.checkpoint_evidence = CheckpointEvidence(self)
            self.stack.callback(self.checkpoint_evidence.deactivate)
        if not self.checkpoint_evidence.active:
            return
        self.checkpoint_evidence(event)
        try:
            from torchtitan.observability.structured_logger.structured_logging import event_extra

            logging.getLogger("torchtitan.structured_logger").info(
                "", extra=event_extra(f"checkpoint_{event.operation}_{event.stage}",
                                         event_name=event.path, value=event.elapsed_seconds, step=event.step),
            )
        except BaseException:
            self.checkpoint_evidence.record_failure('structured_observer')
            raise

    def initialize_experiment(self, train, *, resolved_global_batch_size=None):
        """Record the bound plan on each rank and start only its own SDKs."""
        from titaninfra.monitoring.adapters import PendingWandB
        from titaninfra.monitoring.experiment import performance_hparams, record_model_execution

        if getattr(self._model, "ep_backend", None) == "deepep":
            from titaninfra.engine._deepep import verify_deepep_engine

            # Rank-specific process-group identities stay out of shared SDK hyperparameters.
            self.state["deepep_execution"] = verify_deepep_engine(
                self._model, train, self.trainer.engine, self._deepep_worker
            )
        config = getattr(self.trainer, "config", None)
        # A positive auxiliary weight needs the installed loss, which is
        # bound later in the ordinary trainer's startup sequence.
        if not getattr(self._model, "moe_aux_loss_coeff", None):
            record_model_execution(self.state, self._model, getattr(config, "model", None))
        policy = getattr(self, "schedule", None) or resolve_schedule(train)
        loggers = self.trainer.metrics_processor.loggers if policy.wandb else ()
        pending = [index for index, item in enumerate(loggers) if isinstance(item, PendingWandB)]
        if pending or (self.rank == self.metrics_rank and policy.trackio):
            self._hparams = self._experiment_hparams(train, config, resolved_global_batch_size)
            if "preflight" in self.state:
                self._hparams["preflight"] = self.state["preflight"]
            performance = self._hparams.get("performance")
        else:
            performance = performance_hparams(self._model, train, trainer_config=config)
        if performance is not None:
            self.state["performance"] = performance
            self.persist()
        for index in pending:
            loggers[index] = loggers[index].start(self._hparams)

    def record_loss_execution(self):
        from titaninfra.monitoring.experiment import record_model_execution

        record_model_execution(self.state, self._model, None, engine=self.trainer.engine)
        self.persist()

    def _bound_draft_optimizer(self):
        engine = getattr(self.trainer, "engine", None)
        if getattr(engine, "draft_only", False) is True:
            return engine.mini_draft.draft.optimizer_config
        return None

    def _experiment_hparams(self, train, config, resolved_global_batch_size):
        from titaninfra.monitoring.experiment import selected_hparams

        main_steps = train.steps
        if train.uses_grain:
            main_steps = self.trainer.dataloader.main_steps
            # An elastic restart can retain a target from a different DP world.
            if train.global_batch_size == -1:
                resolved_global_batch_size, remainder = divmod(self.trainer.grain_target, train.seq_len)
                if remainder:
                    raise ValueError("Grain target must contain a whole number of sequence rows")
        draft_optimizer = self._bound_draft_optimizer()
        return selected_hparams(
            self._model, train, main_steps=main_steps, resolved_global_batch_size=resolved_global_batch_size,
            scheduler=config.optim.lr_scheduler if config is not None and draft_optimizer is None else None,
            draft_optimizer=draft_optimizer,
            requested_steps=self._train.steps if "steps" in self._train.model_fields_set else None,
            trainer_config=config,
        )

    def connect_metrics(self, effective_train=None):
        if (
            self.rank != getattr(self, "metrics_rank", 0)
            or getattr(self, "_metrics_connected", False)
            or not self.schedule.has_metrics
        ):
            return
        from titaninfra.monitoring.mtp_builtin import BuiltinMTPMetrics

        processor = self.trainer.metrics_processor
        owners = [item for item in processor.loggers if hasattr(item, 'log_system')]
        if len(owners) > 1:
            raise ValueError('ordinary system metrics require one W&B owner')

        train = effective_train if effective_train is not None else getattr(self, "_train", None)
        archived = getattr(self.paths, "project", None) is not None
        config = getattr(train, "logging", None)
        metrics = self.schedule.metrics
        if archived or getattr(config, "scheduled", False):
            from torchtitan.observability.metrics import TensorBoardLogger

            from titaninfra.config import MetricQueueConfig
            from titaninfra.monitoring.experiment import (
                OrdinaryProjection,
                finite_scalars,
                selected_hparams,
            )
            from titaninfra.rl.diagnostics.metric_queue import QueuedLogger

            class ScalarTensorBoard(QueuedLogger):
                def log(self, metrics, step):
                    if values := finite_scalars(metrics):
                        super().log(values, step)

            for i, item in enumerate(processor.loggers):
                if isinstance(item, TensorBoardLogger):
                    processor.loggers[i] = ScalarTensorBoard(
                        item, MetricQueueConfig(),
                        flush_interval_seconds=metrics.flush_interval_seconds,
                    )

            if self.schedule.wandb and not owners:
                raise RuntimeError("archive metrics owner is missing its W&B logger")
            use_trackio = self.schedule.trackio
            hparams = self._hparams
            if use_trackio and hparams is None:
                hparams = selected_hparams(
                    self._model, train, trainer_config=getattr(self.trainer, "config", None),
                    draft_optimizer=self._bound_draft_optimizer(),
                )
            self._archive_wandb = owners[0] if owners else None
            if owners:
                processor.loggers.remove(owners[0])
            projection = OrdinaryProjection(self, hparams, self._archive_wandb, use_trackio)
            self.stack.callback(projection.finish)
            # The built-in MTP adapter must finish its projection before any archive copy.
            position = next((i for i, item in enumerate(processor.loggers)
                             if not isinstance(item, BuiltinMTPMetrics)), len(processor.loggers))
            processor.loggers.insert(position, projection)
            owners = [projection]
            self.persist()

        self._metrics_connected = True
        identity = self.identity
        if metrics.enabled:
            from titaninfra.monitoring.mtp_loss import MTPJournal

            # Enrich the same completed window before the external destinations.
            if train.uses_grain:
                processor.loggers.insert(0, GrainThroughput(identity, self.metrics_sink))
            for item in processor.loggers:
                if isinstance(item, BuiltinMTPMetrics):
                    item.journal = MTPJournal(identity, self.metrics_sink)

        if not self.schedule.diagnostics.resources.enabled:
            return
        from titaninfra.monitoring.resources import ResourceEventReader
        from titaninfra.rl.metrics_export import RLMetricsExporter

        class BorrowedSystemLogger:
            def log(self, metrics, step):
                owners[0].log_system(metrics, step)

        self.system_exporter = RLMetricsExporter(sink=self.metrics_sink,
                                                loggers=[BorrowedSystemLogger()] if owners else [],
                                                task=identity.task, run_id=identity.run_id, attempt=identity.attempt)
        self.system_exporter.resource_reader = ResourceEventReader(self.paths.resources)
        self.stack.callback(self.system_exporter.resource_reader.close)
        if metrics.enabled:
            original = processor.log_async

            def log_async_with_resources(*args, **kwargs):
                self.system_exporter.drain_resources(force=False)
                return original(*args, **kwargs)

            processor.log_async = log_async_with_resources
        else:
            # Without scalar windows, the committed update is our only regular
            # drain point. The reader throttles polls by wall clock.
            processor.drain_resources = self.system_exporter.drain_resources
        self.system_exporter.drain_resources()

    def __exit__(self, exc_type, exc, tb):
        primary = exc
        try:
            self._record_progress()
            if self.system_exporter is not None:
                if self.monitor is not None:
                    self.monitor.close()
                self.system_exporter.drain_resources()
        except BaseException as error:
            if primary is None:
                primary = error
            else:
                try:
                    logging.getLogger(__name__).warning('ordinary resource export failed during cleanup', exc_info=True)
                except BaseException:
                    pass
        result = super().__exit__(type(primary) if primary else exc_type, primary, tb)
        if exc is None and primary is not None:
            raise primary
        return result
