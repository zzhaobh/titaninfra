"""Driver-owned export of durable RL evidence to the unified metric sinks.

One exporter per RL run, built through the existing upstream
``BaseLogger.Config`` adapters (``RunTensorBoardConfig`` for TensorBoard,
``RLRunWandBConfig`` for W&B) — no new metrics processor or control plane.
The canonical event journal is the attempt's ``metrics.jsonl`` through the
``RunOutput``-owned ``LocalLoggingSink`` (exposed as ``output.metrics_sink``),
so there is exactly one writer; TensorBoard and offline W&B scalar
projections derive from the same event.

Axes (panel contract): durable optimizer commits log ``train/*`` /
``critic/*`` / ``mtp/loss`` on ``trainer/step`` (the committed policy version, never the
W&B SDK call index); every executed step logs ``reward/*`` / ``admission/*``
/ ``rollout/*`` on ``rl/step_serial``; fixed evaluations log ``eval/*`` on
``eval/policy_version``. Empty and failed steps emit serial-axis evidence
only — never a fabricated training commit; a failed-but-trained manifest
stays available in the JSONL event (which then carries no ``trainer/step``
axis) and is not projected as a durable scalar. Missing values are omitted,
never zero-filled, and rank arrays are never blindly summed.

W&B runs in worker actors are never initialized here: the exporter lives in
the driver process only. Sink setup/write failures are explicit (they raise
before runtime provisioning or fail the run loud); a secondary close/export
error never replaces an in-flight primary exception.
"""

from __future__ import annotations

import logging
import math
import os
import time
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import Any

from titaninfra.monitoring.adapters import RunTensorBoardConfig, RunWandBConfig, RunWandBLogger
from titaninfra.rl.diagnostics import metrics_projection as projection
from titaninfra.rl.scheduling.controller import RunState

logger = logging.getLogger(__name__)

__all__ = [
    "RLMetricsExporter",
    "RLRunWandBConfig",
    "RLWandBLogger",
    "build_rl_metrics_exporter",
]


class RLWandBLogger(RunWandBLogger):
    """W&B logger with RL's multi-axis step metrics.

    Reuses ``RunWandBLogger`` initialization (same upstream env-var contract)
    and defines the RL namespace/axis table instead of a single-axis
    ``define_metric("*", step_metric="trainer/step")`` wildcard: that wildcard makes the W&B
    service carry the last ``trainer/step`` forward onto every row, which
    would fabricate a training commit on serial-axis (empty/failed) and
    evaluation rows. ``log`` validates that all metrics share exactly one
    axis and stamps that axis key explicitly, so every persisted history row
    carries its true axis and no fabricated one.
    """

    def __init__(self, config, *, log_dir, config_dict=None, tag=None):
        if not os.path.isabs(log_dir):
            raise ValueError(f"exporter output_dir must be absolute, got {log_dir!r}")
        super().__init__(config, log_dir=log_dir, config_dict=config_dict, tag=tag)
        for axis in (projection.TRAINER_AXIS, projection.STEP_AXIS, projection.EVAL_AXIS, projection.SYSTEM_AXIS):
            self.wandb.define_metric(axis)
        self._mtp_loss_registered = False
        for prefix, axis in projection.NAMESPACE_AXIS.items():
            if prefix != "mtp/":
                self.wandb.define_metric(f"{prefix}*", step_metric=axis)
        logger.info("WandB logging enabled (RL multi-axis). Logs will be saved at %s", log_dir)

    def log(self, metrics, step):
        axis = projection.axis_for_metrics(metrics)
        row = dict(metrics)
        row[axis] = step
        if self.tag is not None:
            row = {(key if key == axis else f"{self.tag}/{key}"): value for key, value in row.items()}
        if "mtp/loss" in metrics and not self._mtp_loss_registered:
            name = "mtp/loss" if self.tag is None else f"{self.tag}/mtp/loss"
            self.wandb.define_metric(name, step_metric=axis)
            self._mtp_loss_registered = True
        self.wandb.log(row)


@dataclass(kw_only=True, slots=True)
class RLRunWandBConfig(RunWandBConfig):
    """``RunWandBConfig`` building the multi-axis :class:`RLWandBLogger`."""

    def build(self, *, log_dir: str, **kwargs):
        return RLWandBLogger(config=replace(self), log_dir=self.output_dir, **kwargs)


class RLMetricsExporter:
    """Projects durable RL evidence events to JSONL + TensorBoard + W&B.

    The driver calls :meth:`export_step` once per executed step (after the
    step is recorded, so pipeline exports land only after the durable
    checkpoint wait) and :meth:`export_evaluation` once per evaluation
    record. The JSONL journal is emitted first; the TB/W&B scalar
    projections derive from the same event.
    """

    def __init__(self, *, sink, loggers, task, run_id, attempt):
        self._sink = sink
        self._loggers = list(loggers)
        self._task = task
        self._run_id = run_id
        self._attempt = attempt
        self._closed = False
        self._report_interval = 1
        self.resource_reader = None
        self.next_resource_drain = 0.0

    def export_system(self, event):
        self.export_system_many((event,))

    def export_system_many(self, events):
        batch = []
        for event in events:
            if len(batch) >= 2048:
                raise ValueError("system export batch event limit exceeded")
            timestamp = event[projection.SYSTEM_AXIS]
            if not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
                raise ValueError("system timestamp must be finite")
            scalars = event.get("scalars", {})
            if scalars:
                if projection.axis_for_metrics(scalars) != projection.SYSTEM_AXIS:
                    raise ValueError("resource collectors must use system/sample_time")
                if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in scalars.values()):
                    raise ValueError("system projections must be finite scalars")
            batch.append({"task": self._task, "run_id": self._run_id, "attempt": self._attempt, **event})
        if self._sink is not None:
            emit_many = getattr(self._sink, "emit_many", None)
            if emit_many is not None:
                emit_many(batch)
            else:
                for event in batch:
                    self._emit(event)
        for event in batch:
            if event.get("scalars"):
                self._log(event["scalars"], event[projection.SYSTEM_AXIS])

    def drain_resources(self, *, force=True):
        now = time.monotonic()
        if not force and now < self.next_resource_drain:
            return
        self.next_resource_drain = now + 1.0
        if self.resource_reader is not None:
            for index in range(64):
                events = self.resource_reader.read(force=force and index == 0)
                if not events:
                    return
                self.export_system_many(events)
            raise RuntimeError("resource export backlog exceeds bounded drain; raw journals are retained")

    def _emit(self, event):
        if self._sink is not None:
            self._sink.emit(event)

    def _log(self, scalars, step):
        for metric_logger in self._loggers:
            metric_logger.log(scalars, step)

    def export_step(self, *, serial: int, result) -> None:
        """Export one executed step (committed, empty or failed)."""
        self.drain_resources(force=False)
        state = result.state
        state_value = state.value if isinstance(state, RunState) else str(state)
        committed_version = result.committed_version
        optimizer_updated = bool(result.optimizer_updated)
        updated = state is RunState.COMMITTED and optimizer_updated
        rollout_metrics = getattr(result, "rollout_metrics", None)
        training_metrics = getattr(result, "training_metrics", None)
        groups = getattr(result, "rollout_groups", None)
        event: dict[str, Any] = {
            "event": "rl_step",
            "task": self._task,
            "run_id": self._run_id,
            "attempt": self._attempt,
            "rl/step_serial": serial,
            "state": state_value,
            "optimizer_updated": optimizer_updated,
            "committed_version": committed_version,
            "error": result.error,
            "admission": {
                "accepted": result.accepted,
                "excluded": result.excluded,
                "pending": result.pending,
            },
            "rewards": {group_id: list(values) for group_id, values in result.rewards.items()},
            "rollout_metrics": rollout_metrics,
            "training_metrics": training_metrics,
        }
        if getattr(result, "checkpoint_saved", None) is not None:
            event["checkpoint_saved"] = result.checkpoint_saved
        if updated:
            # The training commit axis is present only when the
            # optimizer update really committed; empty/failed steps never
            # fabricate it.
            event["trainer/step"] = committed_version
        policy_age = getattr(result, "policy_age", None)
        if policy_age is not None:
            event["policy_age"] = policy_age
        phase_seconds = getattr(result, "phase_seconds", None)
        if phase_seconds is not None:
            event["phase_seconds"] = dict(phase_seconds)
        counts = projection.status_counts(groups) if groups is not None else None
        if counts is not None:
            event["status_counts"] = counts
        train_scalars = {}
        try:
            if updated and training_metrics is not None:
                train_scalars = projection.train_scalars(training_metrics)
                if "mtp/loss" in train_scalars:
                    event["mtp/loss"] = train_scalars["mtp/loss"]
        finally:
            # Preserve the raw training manifest even when its scalar
            # projection rejects inconsistent evidence.
            self._emit(event)
        serial_scalars = projection.admission_scalars(
            accepted=result.accepted, excluded=result.excluded, pending=result.pending
        )
        if rollout_metrics is not None:
            serial_scalars.update(projection.reward_scalars(rollout_metrics))
            serial_scalars.update(
                projection.rollout_scalars(
                    rollout_metrics,
                    status_counts=counts,
                    optimizer_updated=optimizer_updated,
                    phase_seconds=phase_seconds,
                    policy_age=policy_age,
                )
            )
        if serial_scalars:
            self._log(serial_scalars, serial)
        if train_scalars and committed_version % self._report_interval == 0:
            self._log(train_scalars, committed_version)

    def export_evaluation(self, record) -> None:
        """Export one fixed-evaluation record (ok or failed)."""
        self.drain_resources()
        version = record["policy_version"]
        status = record.get("status")
        event: dict[str, Any] = {
            "event": "rl_evaluation",
            "task": self._task,
            "run_id": self._run_id,
            "attempt": self._attempt,
            "eval/policy_version": version,
            "status": status,
        }
        for key in (
            "sample_ids",
            "seed",
            "num_prompts",
            "siblings_per_prompt",
            "total_rollouts",
            "mean_reward",
            "scored_rewards",
            "expected_rewards",
            "rewards",
            "summary",
            "comparison",
            "error",
        ):
            if key in record:
                event[key] = record[key]
        self._emit(event)
        if status == "ok":
            scalars = projection.eval_scalars(record)
            if scalars:
                self._log(scalars, version)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        first_error = None
        try:
            self.drain_resources()
        except BaseException as error:
            first_error = error
        if self.resource_reader is not None:
            try:
                self.resource_reader.close()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        for metric_logger in self._loggers:
            try:
                metric_logger.close()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error


def build_rl_metrics_exporter(config, output) -> RLMetricsExporter:
    """Build the driver's single exporter collection before provisioning.

    TensorBoard always; W&B only when ``train.enable_wandb`` (env via
    ``setup_wandb_env``, run id persisted for resume continuity). Updates
    ``output.state["wandb"]`` with the real exporter status and persists it.
    A setup failure closes any partially built logger and raises before the
    runtime is provisioned.
    """
    from titaninfra.monitoring.experiment import TrackioProjection, selected_hparams, trackio_enabled
    from titaninfra.utils.wandb import save_wandb_run_id, setup_wandb_env

    train = config.train
    paths = output.paths
    archived = getattr(paths, "project", None) is not None
    hparams = selected_hparams(config.model, train, rl=config) if archived else None
    queue_config = getattr(getattr(config, "diagnostics", None), "metric_queue", None)
    loggers = []
    stack = ExitStack()
    try:
        tensorboard = RunTensorBoardConfig(output_dir=str(paths.tensorboard)).build(
            log_dir=str(paths.tensorboard), config_dict=None, tag=None
        )
        stack.callback(tensorboard.close)
        loggers.append(tensorboard)
        wandb_state = {"exporter": "rl_metrics_export", "enabled": bool(train.enable_wandb)}
        if train.enable_wandb:
            setup_wandb_env(
                train,
                dump_folder=train.dump_folder,
                is_resume=bool(train.resume_from),
                resume_folders=output.resume_folders,
            )
            wandb_logger = RLRunWandBConfig(
                output_dir=str(paths.attempt_root),
                display_name=(train.wandb_run_name or output.identity.run_id) if archived else None,
            ).build(
                log_dir=str(paths.attempt_root),
                config_dict=hparams if archived else config.model_dump(mode="json"),
                tag=None,
            )
            stack.callback(wandb_logger.close)
            loggers.append(wandb_logger)
            save_wandb_run_id(train.dump_folder, run_paths=paths)
            run = wandb_logger.wandb.run
            wandb_state.update(
                mode=train.wandb_mode,
                effective_run_id=run.id if run is not None else None,
            )
        trackio = None
        if trackio_enabled(train):
            trackio = TrackioProjection(output, hparams, queue_config, rl=True)
            stack.callback(trackio.close)
        output.state["wandb"].update(wandb_state)
        train.logging.run_id = output.identity.run_id
        train.logging.attempt = output.identity.attempt
        if train.wandb_run_id is None:
            train.wandb_run_id = wandb_state.get("effective_run_id")
        output.persist()
    except BaseException:
        # The setup error stays primary: a failure while closing the
        # partially built loggers is demoted to a guarded warning, never
        # allowed to replace the original setup exception.
        try:
            stack.close()
        except BaseException:
            try:
                logger.warning("rl metrics exporter setup cleanup failed", exc_info=True)
            except BaseException:
                pass
        raise
    identity = output.identity
    metrics = getattr(train.logging, "metrics", None)
    if (archived or metrics is not None) and queue_config is None:
        from titaninfra.config.diagnostics import MetricQueueConfig

        queue_config = MetricQueueConfig()
    if queue_config is not None:
        from titaninfra.rl.diagnostics.metric_queue import QueuedLogger

        flush = metrics.flush_interval_seconds if metrics is not None else (5.0 if archived else None)
        loggers = [
            QueuedLogger(metric_logger, queue_config, flush_interval_seconds=flush) for metric_logger in loggers
        ]
    if trackio is not None:
        loggers.append(trackio)
    exporter = RLMetricsExporter(
        sink=output.metrics_sink,
        loggers=loggers,
        task=identity.task,
        run_id=identity.run_id,
        attempt=identity.attempt,
    )
    from titaninfra.monitoring.resources import ResourceEventReader

    if getattr(train.logging, "metrics", None) is not None:
        exporter._report_interval = train.log_interval
    exporter.resource_reader = ResourceEventReader(paths.resources)

    def finish_resources():
        if output.monitor is not None:
            output.monitor.close()
        exporter.drain_resources()

    output.stack.callback(finish_resources)
    return exporter
