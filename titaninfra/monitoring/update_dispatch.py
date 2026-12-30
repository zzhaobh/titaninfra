"""Schedule optional observations around a real optimizer update."""

from dataclasses import dataclass
from functools import wraps


@dataclass(frozen=True)
class DiagnosticEvent:
    attempt: int
    step: int
    values: tuple[tuple[str, float | int], ...]

    @classmethod
    def capture(cls, attempt, step, scalars):
        if any(type(v) not in (int, float) for v in scalars.values()):
            raise TypeError("diagnostics require detached CPU scalars")
        return cls(attempt, step, tuple(scalars.items()))


def weight_norm(model_parts):
    """Compute the trainable L2 norm once per shared parameter on its native mesh."""
    import torch
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor

    # Sum only tensors with identical sharding. Redistribute each scalar
    # partial sum once, avoiding a full weight gather or replica overcount.
    totals, seen = {}, set()
    with torch.no_grad():
        for part in model_parts:
            for p in part.parameters():
                if not p.requires_grad or id(p) in seen:
                    continue
                seen.add(id(p))
                local = p.detach()
                key = (None, ())
                if isinstance(local, DTensor):
                    if any(placement.is_partial() for placement in local.placements):
                        raise ValueError("weight norm requires materialized weights")
                    axes = tuple(i for i, placement in enumerate(local.placements) if placement.is_shard())
                    key = local.device_mesh, axes
                    local = local.to_local()
                square = torch.linalg.vector_norm(local, dtype=torch.float32).square()
                totals[key] = totals[key] + square if key in totals else square
        if not totals:
            return {}
        for (mesh, axes), value in totals.items():
            for axis in axes:
                dist.all_reduce(value, group=mesh.get_group(axis))
        total = sum(totals.values())
        return {"diagnostics/weight_norm": total.sqrt().item()}


class UpdateDispatch:
    """Plan hooks before forward. A failed or empty candidate never publishes."""

    def __init__(self, schedule, *, attempt, horizon, emit, moe=None, sv=None, norm=None):
        self.schedule = schedule
        self.attempt = attempt
        self.horizon = horizon
        self.emit = emit
        self.moe, self.sv, self.norm = moe, sv, norm
        self.closed = False
        self.pending = None
        self._blocks = None

    def stage_blocks(self, step, values):
        """Hold standalone block results until the Grain journal is durable."""
        if self.pending is None or self.pending[0] != step or self._blocks is not None:
            raise RuntimeError("block metrics require one active diagnostic update")
        self._blocks = values

    def begin_update(self, step):
        if self.pending is not None or self.closed:
            raise RuntimeError("invalid diagnostic update lifecycle")
        due = self.schedule.due(step, final=step == self.horizon)
        if self.moe is not None:
            self.moe.begin_update(step, moe_health=due.moe_health, ep_reduce=due.ep_reduce)
        self.pending = step, due
        return due

    def _publish(self, step, values):
        if values:
            self.emit(DiagnosticEvent.capture(self.attempt, step, values))

    def _results(self, results):
        for result in results:
            if result.attempt != self.attempt:
                raise RuntimeError("SV entropy result belongs to a different attempt")
            values = dict(result.scalars)
            values["diagnostics/sv_lag"] = result.lag
            values["diagnostics/sv_failed"] = int(bool(result.error))
            self._publish(result.step, values)

    def finish_update(self, committed):
        step, due = self.pending
        self.pending = None
        blocks, self._blocks = self._blocks, None
        values = self.moe.finish_update(committed) if self.moe is not None else {}
        if not committed:
            return
        values = dict(values or {})
        if blocks:
            values.update(blocks)
        if self.sv is not None:
            self._results(self.sv.poll(step))
            if due.sv_entropy:
                accepted = self.sv.sample(step, attempt=self.attempt, saving=due.checkpoint)
                if accepted:
                    self._results(self.sv.poll(step))
                else:
                    values["diagnostics/sv_skipped"] = 1
        if self.norm is not None and due.weight_norm:
            values.update(self.norm())
        self._publish(step, values)

    def close(self, step):
        if self.closed:
            return
        if self.pending is not None:
            self.finish_update(False)
        self.closed = True
        if self.sv is not None:
            self._results(self.sv.close(step))


def install_dispatch(trainer, train, *, moe=None, sv=None, schedule=None):
    from titaninfra.config.schedule import resolve_schedule
    from titaninfra.monitoring.mtp_builtin import BuiltinMTPMetrics

    schedule = schedule or resolve_schedule(train)
    if not schedule.has_metrics:
        return
    processor = trainer.metrics_processor
    if callable(getattr(sv, "bind_consumer", None)):
        sv.bind_consumer(any(not isinstance(logger, BuiltinMTPMetrics) for logger in processor.loggers))
    engine = trainer.engine
    horizon = trainer.config.training.steps

    failed_sinks = set()
    first_failure = None
    resource_only = schedule.diagnostics.resources.enabled and not schedule.metrics.enabled

    def emit(event):
        nonlocal first_failure
        # MTP adapters enrich only completed loss windows.
        for logger in processor.loggers:
            if isinstance(logger, BuiltinMTPMetrics):
                continue
            if id(logger) in failed_sinks:
                continue
            try:
                logger.log(dict(event.values), event.step)
            except Exception as error:
                # One rank owns the sink. Never strand its peers at the next
                # collective or interrupt the save that follows train_step.
                failed_sinks.add(id(logger))
                if first_failure is None:
                    first_failure = (event.attempt, event.step, error.with_traceback(None))

    dispatcher = UpdateDispatch(
        schedule,
        attempt=getattr(trainer, "_monitoring_attempt", train.logging.attempt or 1),
        horizon=horizon,
        emit=emit,
        moe=moe,
        sv=sv,
        norm=lambda: weight_norm(engine.model_parts),
    )
    trainer.update_dispatch = dispatcher
    original_step = trainer.train_step
    original_close = processor.close
    committed_before_failure = None

    def should_log(step):
        if not schedule.metrics.enabled:
            return False
        if processor.step_last_log is None:
            processor.step_last_log = step - 1
        return schedule.due(step, final=step == horizon).metrics

    @wraps(original_step)
    def train_step(*args, **kwargs):
        nonlocal first_failure, committed_before_failure
        candidate = engine.num_completed_steps + 1
        dispatcher.begin_update(candidate)
        try:
            result = original_step(*args, **kwargs)
        except BaseException:
            # Grain advances the optimizer counter before the journal write.
            # A rejected retry sees that advanced counter. Keep the original
            # commit boundary for the final scalar drain and SV sample lag.
            if committed_before_failure is None:
                committed_before_failure = candidate - 1
            dispatcher.finish_update(False)
            raise
        committed_before_failure = None
        committed = engine.num_completed_steps == candidate
        dispatcher.finish_update(committed)
        if committed and resource_only and first_failure is None:
            # Grain connects the owner before dispatch, in-memory afterwards.
            drain = getattr(processor, "drain_resources", None)
            if drain is not None:
                try:
                    drain(force=False)
                except Exception as error:
                    first_failure = (dispatcher.attempt, candidate, error.with_traceback(None))
        return result

    def close():
        completed = engine.num_completed_steps if committed_before_failure is None else committed_before_failure
        try:
            try:
                # TorchTitan normally drains this after the next forward or
                # at successful exhaustion. A failed forward/save bypasses both.
                pending = getattr(processor, "_pending", None)
                if pending is not None and pending.step <= completed:
                    processor.flush()
            finally:
                dispatcher.close(completed)
        finally:
            original_close()
        if first_failure is not None:
            attempt, source, error = first_failure
            raise RuntimeError(f"diagnostic export failed at attempt {attempt}, update {source}") from error

    if not schedule.metrics.enabled or train.logging.metrics is not None or not hasattr(processor, "should_log"):
        processor.should_log = should_log
    trainer.train_step = train_step
    processor.close = close
