import dataclasses
import logging
from pathlib import Path

from titaninfra.monitoring.output import RunOutput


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
    import os
    from types import SimpleNamespace

    from torchtitan.observability.metrics import _get_metrics_rank

    # The launcher has already resolved world size, but the trainer has
    # not constructed its process groups when the journal is claimed.
    world = int(os.environ["WORLD_SIZE"])
    if world < model.pp or world % model.pp:
        raise ValueError("world size must be divisible by pipeline stages")
    return _get_metrics_rank(
        parallelism_context=SimpleNamespace(pp_enabled=True, world_size=world, pp=model.pp),
        pp_schedule=model.pipeline_parallel_schedule,
    )


class OrdinaryRunOutput(RunOutput):
    def __init__(self, model, train, streams, *, stage, hf_ckpt_path, task_name):
        self._train = train
        self._model = model
        self._logs_only = not train.logging.save_weights
        self.system_exporter = None
        super().__init__(train, lambda: {
            "model": model.model_dump(mode="json"), "train": train.model_dump(mode="json"),
            "streams": [stream.model_dump(mode="json") for stream in streams],
            "hf_ckpt_path": hf_ckpt_path, "task_name": task_name,
        }, inferred_task=stage, role="trainer", hf_ckpt_path=hf_ckpt_path, metrics_rank=_metrics_rank(model, train))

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

    def observe_checkpoint(self, event):
        from titaninfra.monitoring.evidence import CheckpointEvidence

        if self._logs_only and event.operation == "load" and event.stage == "returned":
            step = self.trainer.engine.num_completed_steps
            self.state["last_durable_checkpoint"] = step if event.result and step > 0 else None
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

    def connect_metrics(self, effective_train=None):
        if self.rank != getattr(self, "metrics_rank", 0) or self.system_exporter is not None:
            return
        from titaninfra.monitoring.mtp_builtin import BuiltinMTPMetrics
        from titaninfra.monitoring.mtp_loss import MTPJournal
        from titaninfra.monitoring.resources import ResourceEventReader
        from titaninfra.rl.metrics_export import RLMetricsExporter

        processor = self.trainer.metrics_processor
        owners = [item for item in processor.loggers if hasattr(item, 'log_system')]
        if len(owners) > 1:
            raise ValueError('ordinary system metrics require one W&B owner')

        train = effective_train if effective_train is not None else getattr(self, "_train", None)
        archived = getattr(self.paths, "project", None) is not None
        config = getattr(train, "logging", None)
        metrics = getattr(config, "metrics", None)
        if archived or getattr(config, "scheduled", False):
            from torchtitan.observability.metrics import TensorBoardLogger

            from titaninfra.config.diagnostics import MetricQueueConfig
            from titaninfra.monitoring.experiment import (
                OrdinaryProjection,
                finite_scalars,
                selected_hparams,
                trackio_enabled,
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
                        flush_interval_seconds=metrics.flush_interval_seconds if metrics else 5.0,
                    )

            if train.enable_wandb and not owners:
                raise RuntimeError("archive metrics owner is missing its W&B logger")
            hparams = selected_hparams(self._model, train) if trackio_enabled(train) else {}
            self._archive_wandb = owners[0] if owners else None
            if owners:
                processor.loggers.remove(owners[0])
            projection = OrdinaryProjection(self, hparams, self._archive_wandb, trackio_enabled(train))
            self.stack.callback(projection.finish)
            # The built-in MTP adapter must finish its projection before any archive copy.
            position = next((i for i, item in enumerate(processor.loggers)
                             if not isinstance(item, BuiltinMTPMetrics)), len(processor.loggers))
            processor.loggers.insert(position, projection)
            owners = [projection]
            self.persist()

        class BorrowedSystemLogger:
            def log(self, metrics, step):
                owners[0].log_system(metrics, step)

        identity = self.identity
        # The processor hands the same completed window to each logger in order.
        # Enrich it before TensorBoard/W&B without waiting on another GPU event.
        processor.loggers.insert(0, GrainThroughput(identity, self.metrics_sink))
        for item in processor.loggers:
            if isinstance(item, BuiltinMTPMetrics):
                item.journal = MTPJournal(identity, self.metrics_sink)
        self.system_exporter = RLMetricsExporter(sink=self.metrics_sink,
                                                loggers=[BorrowedSystemLogger()] if owners else [],
                                                task=identity.task, run_id=identity.run_id, attempt=identity.attempt)
        self.system_exporter.resource_reader = ResourceEventReader(self.paths.resources)
        self.stack.callback(self.system_exporter.resource_reader.close)
        original = processor.log_async

        def log_async_with_resources(*args, **kwargs):
            self.system_exporter.drain_resources(force=False)
            return original(*args, **kwargs)

        processor.log_async = log_async_with_resources
        self.system_exporter.drain_resources()

    def __exit__(self, exc_type, exc, tb):
        primary = exc
        if self._logs_only and self.trainer is not None:
            self.state["save_weights"] = False
            self.state["latest_effective_update"] = self.trainer.engine.num_completed_steps
            self.state.setdefault("last_durable_checkpoint", None)
        try:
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
