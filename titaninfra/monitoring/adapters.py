import contextvars
import importlib
import logging
import os
import socket
import threading
from dataclasses import dataclass
from pathlib import Path

from torchtitan.observability import structured_logger as sl
from torchtitan.observability.metrics import TensorBoardLogger, WandBLogger
from torchtitan.observability.structured_logger.jsonl_handler import TraceJsonlFormatter, register_jsonl_handler

from titaninfra.config.monitoring import validate_run_id
from titaninfra.monitoring.experiment import ordinary_metric_names
from titaninfra.monitoring.lifecycle import RunIdentity
from titaninfra.monitoring.wandb_summary import WandBSummary


class RunTraceJsonlFormatter(TraceJsonlFormatter):
    def __init__(self, *, identity: RunIdentity, role: str, rank: int, source: str):
        super().__init__(rank=rank, source=source)
        self.identity = identity
        self.role = role

    def _log_dict(self, record):
        return {
            **super()._log_dict(record),
            "task": self.identity.task,
            "run_id": self.identity.run_id,
            "attempt": self.identity.attempt,
            "config_digest": self.identity.config_digest,
            "role": self.role,
        }


_REGISTRATION = contextvars.ContextVar("run_logging_registration", default=None)
_INSTALL_LOCK = threading.RLock()
_ACTIVE: "StructuredLoggingHandle | None" = None


class StructuredLoggingHandle:
    def __init__(self, target: logging.Logger):
        self.target = target
        self.handlers: list[logging.Handler] = []
        self._closed = False
        self.unclosed_handlers: list[logging.Handler] = []
        self._registration_called = False
        self.factory_paths: list[str] = []

    def close(self):
        global _ACTIVE
        with _INSTALL_LOCK:
            if self._closed:
                return
            for handler in self.handlers:
                self.target.removeHandler(handler)
            pending = self.unclosed_handlers or self.handlers
            failed = []
            first_error = None
            for handler in pending:
                try:
                    handler.close()
                except BaseException as error:
                    failed.append(handler)
                    if first_error is None:
                        first_error = error
            self.unclosed_handlers = failed
            self._closed = not failed
            if self._closed and _ACTIVE is self:
                _ACTIVE = None
            if first_error is not None:
                raise first_error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is None:
            self.close()
        else:
            try:
                self.close()
            except BaseException:
                try:
                    logging.getLogger(__name__).warning("structured logging close failed", exc_info=True)
                except BaseException:
                    pass
        return False


def register_run_jsonl_handler(*, structured_logger, rank, source, output_dir, **kwargs):
    registration = _REGISTRATION.get()
    if registration is None:
        raise RuntimeError("run JSONL factory requires open_structured_logging identity context")
    identity, role, handle = registration
    before = set(structured_logger.handlers)
    register_jsonl_handler(structured_logger=structured_logger, rank=rank, source=source,
                          output_dir=output_dir, **kwargs)
    added = [handler for handler in structured_logger.handlers if handler not in before]
    handle.handlers.extend(added)
    for handler in added:
        handler.setFormatter(RunTraceJsonlFormatter(identity=identity, role=role, rank=rank, source=source))


def register_attempt_handlers(*, structured_logger, rank, source, output_dir, **kwargs):
    registration = _REGISTRATION.get()
    if registration is None:
        raise RuntimeError("attempt factory requires open_structured_logging context")
    _, _, handle = registration
    handle._registration_called = True
    before = set(structured_logger.handlers)
    try:
        for path in handle.factory_paths:
            module, name = path.rsplit(".", 1)
            factory = getattr(importlib.import_module(module), name)
            factory(structured_logger=structured_logger, rank=rank, source=source,
                    output_dir=output_dir, **kwargs)
    finally:
        for handler in structured_logger.handlers:
            if handler not in before and handler not in handle.handlers:
                handle.handlers.append(handler)


def open_structured_logging(identity: RunIdentity, *, role: str, rank: int) -> StructuredLoggingHandle:
    global _ACTIVE
    validate_run_id(role)
    if type(rank) is not int or rank < 0:
        raise ValueError("rank must be a nonnegative integer")
    directory = identity.paths.workers / socket.gethostname() / role / f"{rank}-{os.getpid()}"
    target = logging.getLogger("torchtitan.structured_logger")
    with _INSTALL_LOCK:
        if _ACTIVE is not None:
            raise RuntimeError("a structured run logging handle is already active in this process")
        handle = StructuredLoggingHandle(target)
        _ACTIVE = handle
        token = _REGISTRATION.set((identity, role, handle))
        previous = os.environ.get("TITAN_STRUCT_LOGGER_HANDLERS")
        handle.factory_paths = (
            [path.strip() for path in previous.split(",") if path.strip()]
            if previous and previous.strip() else [f"{__name__}.register_run_jsonl_handler"]
        )
        try:
            os.environ["TITAN_STRUCT_LOGGER_HANDLERS"] = f"{__name__}.register_attempt_handlers"
            sl.init_structured_logger(source=role, output_dir=str(directory), rank=rank)
            if not handle._registration_called:
                register_attempt_handlers(structured_logger=target, rank=rank, source=role, output_dir=str(directory))
            return handle
        except BaseException:
            try:
                handle.close()
            except BaseException:
                try:
                    logging.getLogger(__name__).warning("structured logging open cleanup failed", exc_info=True)
                except BaseException:
                    pass
            raise
        finally:
            _REGISTRATION.reset(token)
            if previous is None:
                os.environ.pop("TITAN_STRUCT_LOGGER_HANDLERS", None)
            else:
                os.environ["TITAN_STRUCT_LOGGER_HANDLERS"] = previous


def _output_directory(value: str) -> str:
    if not Path(value).is_absolute():
        raise ValueError("exporter output_dir must be absolute")
    return value


@dataclass(kw_only=True, slots=True)
class RunTensorBoardConfig(TensorBoardLogger.Config):
    output_dir: str

    def build(self, *, log_dir: str, **kwargs):
        return super(RunTensorBoardConfig, self).build(log_dir=_output_directory(self.output_dir), **kwargs)


class RunWandBLogger(WandBLogger):
    _summary: WandBSummary | None = None

    def __init__(self, config, *, log_dir, config_dict=None, tag=None):
        import wandb

        self.wandb = wandb
        self.tag = tag
        self._defined_train_metrics = set()
        os.makedirs(log_dir, exist_ok=True)
        tags = [item.strip() for item in os.getenv('WANDB_RUN_TAGS', '').split(',') if item.strip()] or None
        wandb.init(entity=os.getenv('WANDB_TEAM'), project=os.getenv('WANDB_PROJECT', 'torchtitan'),
                   name=getattr(config, "display_name", None) or os.getenv('WANDB_RUN_NAME'),
                   id=os.getenv('WANDB_RUN_ID'), notes=os.getenv('WANDB_RUN_NOTES'),
                   tags=tags, group=os.getenv('WANDB_RUN_GROUP'), job_type=os.getenv('WANDB_RUN_JOB_TYPE'),
                   resume_from=os.getenv('WANDB_RESUME_FROM'), fork_from=os.getenv('WANDB_FORK_FROM'),
                   dir=log_dir, config=config_dict)
        self._summary = WandBSummary(wandb.run, tag)
        self.wandb.define_metric('trainer/step')
        self.wandb.define_metric('system/sample_time')
        for prefix in ('resources/', 'timing/', 'env/', 'tool/', 'serving/'):
            self.wandb.define_metric(f'{prefix}*', step_metric='system/sample_time', step_sync=False)

    def log(self, metrics, step):
        # Direct W&B logging also runs without an OrdinaryProjection.
        metrics = ordinary_metric_names(metrics)
        for key in metrics:
            name = key if self.tag is None else f'{self.tag}/{key}'
            if name in self._defined_train_metrics:
                continue
            self.wandb.define_metric(name, step_metric='trainer/step', step_sync=False)
            self._defined_train_metrics.add(name)
        super().log(metrics, step)
        self._observe(metrics, 'trainer/step', step)

    def log_system(self, metrics, timestamp):
        row = {(key if self.tag is None else f'{self.tag}/{key}'): value for key, value in metrics.items()}
        self.wandb.log({**row, 'system/sample_time': timestamp})
        self._observe(metrics, 'system/sample_time', timestamp)

    def _observe(self, metrics, axis, step):
        if self._summary is not None:
            self._summary.observe(metrics, axis, step)

    def close(self):
        summary, self._summary = self._summary, None
        # A late close must never write to or finish a subsequent attempt.
        if summary is None or self.wandb.run is not summary.run:
            return
        try:
            summary.finish()
        finally:
            super().close()


@dataclass(kw_only=True, slots=True)
class RunWandBConfig(WandBLogger.Config):
    output_dir: str | None
    selected_config: dict | None = None
    display_name: str | None = None
    defer_init: bool = False

    def build(self, *, log_dir: str, **kwargs):
        directory = log_dir if self.output_dir is None else _output_directory(self.output_dir)
        if self.defer_init:
            # TorchTitan selects the metrics rank before the loader binds the
            # training horizon. Do not retain its full config_dict in the interim.
            return PendingWandB(self, directory, kwargs.get("tag"))
        if self.selected_config is not None:
            kwargs["config_dict"] = self.selected_config
        return RunWandBLogger(self, log_dir=directory, **kwargs)


@dataclass(slots=True)
class PendingWandB:
    """Hold the selected rank's slot until the loader resolves batch size and steps."""

    config: RunWandBConfig
    log_dir: str
    tag: str | None

    def start(self, hparams):
        return RunWandBLogger(self.config, log_dir=self.log_dir, config_dict=hparams, tag=self.tag)

    def log(self, metrics, step):
        raise RuntimeError("W&B must be initialized after binding the training schedule")

    def close(self):
        # No SDK resources were acquired if the trainer failed during initialization.
        pass
