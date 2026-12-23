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
                square = torch.linalg.vector_norm(p.detach(), dtype=torch.float32).square()
                key = (square.device_mesh, square.placements) if isinstance(square, DTensor) else square.device
                totals[key] = totals[key] + square if key in totals else square
        if not totals:
            return {}
        total = sum(v.full_tensor() if isinstance(v, DTensor) else v for v in totals.values())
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
        values = self.moe.finish_update(committed) if self.moe is not None else {}
        if not committed:
            return
        values = dict(values or {})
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


def install_dispatch(trainer, train, *, moe=None, sv=None):
    from titaninfra.monitoring.schedule import resolve_schedule

    schedule = resolve_schedule(train)
    processor = trainer.metrics_processor
    engine = trainer.engine
    horizon = trainer.config.training.steps

    def emit(event):
        # MTP adapters enrich only completed loss windows.
        from titaninfra.monitoring.mtp_builtin import BuiltinMTPMetrics

        for logger in processor.loggers:
            if isinstance(logger, BuiltinMTPMetrics):
                continue
            logger.log(dict(event.values), event.step)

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

    def should_log(step):
        if processor.step_last_log is None:
            processor.step_last_log = step - 1
        return schedule.due(step, final=step == horizon).metrics

    @wraps(original_step)
    def train_step(*args, **kwargs):
        candidate = engine.num_completed_steps + 1
        dispatcher.begin_update(candidate)
        try:
            result = original_step(*args, **kwargs)
        except BaseException:
            dispatcher.finish_update(False)
            raise
        dispatcher.finish_update(engine.num_completed_steps == candidate)
        return result

    def close():
        try:
            dispatcher.close(engine.num_completed_steps)
        finally:
            original_close()

    processor.should_log = should_log
    trainer.train_step = train_step
    processor.close = close
