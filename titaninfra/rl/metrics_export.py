"""Driver-owned export of durable RL evidence to the unified metric sinks.

One exporter per RL run, built through the existing upstream
``BaseLogger.Config`` adapters (``RunTensorBoardConfig`` for TensorBoard,
``RLRunWandBConfig`` for W&B) — no new metrics processor or control plane.
The canonical event journal is the attempt's ``metrics.jsonl`` through the
``RunOutput``-owned ``LocalLoggingSink`` (exposed as ``output.metrics_sink``),
so there is exactly one writer. Optional TensorBoard, W&B and Trackio
projections derive from the same event.

Axes (panel contract): durable optimizer commits log ``train/*`` /
``critic/*`` / ``mtp/loss`` on ``trainer/step`` (the committed policy version, never the
W&B SDK call index). Reported batches log ``reward/*`` / ``admission/*``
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

    def bind_trainer_performance(self, receipt, *, preflight=None):
        # The run is created before workers can resolve automatic execution modes.
        # A resumed run can use a different mesh. Each attempt retains its own manifest.
        update = {"trainer_performance": receipt}
        if preflight is not None:
            update["preflight"] = preflight
        self.wandb.run.config.update(update, allow_val_change=True)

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
        self._observe(metrics, axis, step)


@dataclass(kw_only=True, slots=True)
class RLRunWandBConfig(RunWandBConfig):
    """``RunWandBConfig`` building the multi-axis :class:`RLWandBLogger`."""

    def build(self, *, log_dir: str, **kwargs):
        return RLWandBLogger(config=replace(self), log_dir=self.output_dir, **kwargs)


class RLMetricsExporter:
    """Journal RL transactions and report selected scalars to enabled SDKs.

    The driver calls :meth:`export_step` once per executed step (after the
    step is recorded, so pipeline exports include the storage decision)
    and :meth:`export_evaluation` once per evaluation
    record. The JSONL journal is emitted first; the TB/W&B scalar
    projections derive from the same event.
    """

    def __init__(self, *, sink, loggers, task, run_id, attempt, schedule=None):
        self._sink = sink
        self._loggers = list(loggers)
        self._task = task
        self._run_id = run_id
        self._attempt = attempt
        self._closed = False
        self._report_interval = schedule.metrics.interval if schedule is not None else 1
        self._metrics_enabled = schedule is None or schedule.metrics.enabled
        self._blocks = schedule is None or schedule.rl.block_metrics
        self._ulp = schedule is None or schedule.rl.logprob_ulp or schedule.rl.parity.mode != "off"
        self._groups = schedule is None or schedule.rl.needs_rollout_groups
        self._resources_enabled = schedule is None or schedule.diagnostics.resources.enabled
        self._monitor = None
        self.resource_reader = None
        self.next_resource_drain = 0.0

    def bind_trainer_performance(self, config, output, receipt):
        """Record a verified startup decision without advancing any metric axis."""
        from titaninfra.monitoring.experiment import bind_model_execution, validate_trainer_performance

        if self._closed or "trainer_performance" in output.state:
            raise RuntimeError("trainer configuration can be bound only once during startup")
        verified = validate_trainer_performance(config, receipt)
        # Keep model identities local. Every rank has already agreed on this receipt.
        bind_model_execution(output.state, verified.pop("model_execution", None))
        for target in self._loggers:
            bind = getattr(target, "bind_trainer_performance", None)
            if bind is not None:
                if "preflight" in output.state:
                    bind(verified, preflight=output.state["preflight"])
                else:
                    bind(verified)
        output.state["trainer_performance"] = verified

    def export_system(self, event):
        self.export_system_many((event,))

    def export_system_many(self, events):
        if not self._resources_enabled:
            return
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
        if not self._resources_enabled or self.resource_reader is None:
            return
        now = time.monotonic()
        if not force and now < self.next_resource_drain:
            return
        self.next_resource_drain = now + 1.0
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
        report_train = updated and self._metrics_enabled and committed_version % self._report_interval == 0
        # rl/step_serial is zero-based and continues across restarts.
        report_serial = self._metrics_enabled and (serial + 1) % self._report_interval == 0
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
        # Preserve partial progress on failure without emitting a training scalar.
        event.update(projection.step_receipts(result))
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
        counts = None
        train_scalars = {}
        try:
            if report_serial and self._loggers and self._groups:
                groups = getattr(result, "rollout_groups", None)
                if groups is not None:
                    counts = projection.status_counts(groups)
                    event["status_counts"] = counts
            if updated and training_metrics is not None:
                if self._loggers and (report_train or self._blocks or self._ulp):
                    train_scalars = projection.train_scalars(
                        training_metrics, metrics=report_train, block_metrics=self._blocks, logprob_ulp=self._ulp
                    )
                    if "mtp/loss" in train_scalars:
                        event["mtp/loss"] = train_scalars["mtp/loss"]
                elif report_train and self._sink is not None and "mtp/loss" in training_metrics:
                    # A journal-only run needs just this one supervised scalar.
                    from titaninfra.monitoring.mtp_loss import draft_loss_scalar

                    draft_loss = draft_loss_scalar(training_metrics)
                    if draft_loss is not None:
                        event["mtp/loss"] = draft_loss
        finally:
            # Preserve the raw manifest even when a scalar projection rejects it.
            self._emit(event)
        if not self._loggers:
            return
        serial_scalars = {}
        if report_serial:
            serial_scalars = projection.admission_scalars(
                accepted=result.accepted, excluded=result.excluded, pending=result.pending
            )
            if rollout_metrics is not None:
                serial_scalars.update(projection.reward_scalars(rollout_metrics))
                serial_scalars.update(
                    projection.rollout_scalars(
                        rollout_metrics,
                        status_counts=counts,
                        block_metrics=self._blocks,
                        optimizer_updated=optimizer_updated,
                        phase_seconds=phase_seconds,
                        policy_age=policy_age,
                    )
                )
        elif self._blocks and rollout_metrics is not None:
            serial_scalars = projection.rollout_block_scalars(rollout_metrics)
        if serial_scalars:
            self._log(serial_scalars, serial)
        if train_scalars:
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
        if self._metrics_enabled and self._loggers and status == "ok":
            scalars = projection.eval_scalars(record)
            if scalars:
                self._log(scalars, version)

    def finish_resources(self) -> None:
        """Flush the monitor while the driver journal and SDK writers are still open."""
        if self.resource_reader is None:
            return
        first_error = None
        actions = [self.drain_resources, self.resource_reader.close]
        if self._monitor is not None:
            actions.insert(0, self._monitor.close)
        for action in actions:
            try:
                action()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        # RunOutput closes the journal after its callbacks. Never reopen the
        # reader on the subsequent exporter.close(), including on failure.
        self.resource_reader = None
        if first_error is not None:
            raise first_error

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        first_error = None
        try:
            self.finish_resources()
        except BaseException as error:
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

    The run journal and startup receipts remain independent of every SDK.
    Close partially built loggers if setup fails before provisioning.
    """
    from titaninfra.config.schedule import resolve_schedule
    from titaninfra.monitoring.experiment import performance_hparams, selected_hparams

    train = config.train
    plan = getattr(output, "schedule", None) or resolve_schedule(train, rl=True)
    paths = output.paths
    archived = getattr(paths, "project", None) is not None
    hparams = selected_hparams(config.model, train, rl=config) if plan.wandb or plan.trackio else {}
    performance = hparams.get("performance") if hparams else performance_hparams(config.model, train, rl=config)
    if performance is not None:
        output.state["performance"] = performance
    queue_config = plan.rl.metric_queue
    loggers = []
    stack = ExitStack()
    try:
        if plan.tensorboard:
            tensorboard = RunTensorBoardConfig(output_dir=str(paths.tensorboard)).build(
                log_dir=str(paths.tensorboard), config_dict=None, tag=None
            )
            stack.callback(tensorboard.close)
            loggers.append(tensorboard)
        wandb_state = {"exporter": "rl_metrics_export", "enabled": plan.wandb}
        if plan.wandb:
            from titaninfra.utils.wandb import save_wandb_run_id, setup_wandb_env

            setup_wandb_env(
                train,
                dump_folder=train.dump_folder,
                is_resume=bool(train.resume_from),
                resume_folders=output.resume_folders,
                rl=True,
            )
            wandb_logger = RLRunWandBConfig(
                output_dir=str(paths.attempt_root),
                display_name=(train.wandb_run_name or output.identity.run_id) if archived else None,
            ).build(
                log_dir=str(paths.attempt_root),
                config_dict=hparams,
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
        metrics = train.logging.metrics
        if loggers and (archived or metrics is not None or queue_config is not None):
            from titaninfra.config import MetricQueueConfig
            from titaninfra.rl.diagnostics.metric_queue import QueuedLogger

            queue_config = queue_config or MetricQueueConfig()
            flush = plan.metrics.flush_interval_seconds if metrics is not None or archived else None
            loggers = [QueuedLogger(target, queue_config, flush_interval_seconds=flush) for target in loggers]
        if plan.trackio:
            from titaninfra.monitoring.experiment import TrackioProjection

            trackio = TrackioProjection(output, hparams, queue_config, rl=True)
            stack.callback(trackio.close)
            loggers.append(trackio)
        identity = output.identity
        exporter = RLMetricsExporter(
            sink=output.metrics_sink,
            loggers=loggers,
            task=identity.task,
            run_id=identity.run_id,
            attempt=identity.attempt,
            schedule=plan,
        )
        if plan.diagnostics.resources.enabled:
            from titaninfra.monitoring.resources import ResourceEventReader

            exporter.resource_reader = ResourceEventReader(paths.resources)
            stack.callback(exporter.resource_reader.close)
            exporter._monitor = output.monitor
        output.state["wandb"].update(wandb_state)
        train.logging.run_id = output.identity.run_id
        train.logging.attempt = output.identity.attempt
        if train.wandb_run_id is None:
            train.wandb_run_id = wandb_state.get("effective_run_id")
        output.persist()
        if exporter.resource_reader is not None:
            output.stack.callback(exporter.finish_resources)
        stack.pop_all()
        return exporter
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
