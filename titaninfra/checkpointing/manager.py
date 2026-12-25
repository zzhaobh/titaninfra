import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from threading import Event, Thread
from time import monotonic
from typing import Any, Literal

from torchtitan.components.checkpointer import CheckpointManager

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CheckpointEvent:
    """Host-call observation, not a durability receipt; path is the manager folder.

    Step is the requested step (-1 means upstream-selected latest on load).
    Observers must be bounded, noncollective and must not call CUDA or reenter
    the manager. Returned async saves may still be staging or writing.
    """

    operation: Literal["save", "load", "close"]
    stage: Literal["started", "returned", "failed"]
    elapsed_seconds: float
    path: str | None
    step: int | None
    result: Any = None
    error: BaseException | None = None
    last_step: bool = False


def _observed(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        parent = getattr(super(TitanInfraCheckpointManager, self), method.__name__)
        observer = self.event_observer
        if observer is None:
            return parent(*args, **kwargs)
        operation = method.__name__
        step = None if operation == "close" else (
            args[0] if args else kwargs.get("curr_step" if operation == "save" else "step", -1)
        )
        last_step = operation == "save" and (args[1] if len(args) > 1 else kwargs.get("last_step", False))
        path = getattr(self, "folder", None)
        started = monotonic()

        def emit(stage, *, result=None, error=None):
            try:
                observer(CheckpointEvent(operation, stage, monotonic() - started, path, step, result, error,
                                         last_step=last_step))
            except BaseException:
                try:
                    logger.warning("checkpoint observer failed: %s %s", operation, stage, exc_info=True)
                except BaseException:
                    pass

        emit("started")
        try:
            result = parent(*args, **kwargs)
        except BaseException as error:
            emit("failed", error=error)
            raise
        finally:
            if operation == "close":
                self.event_observer = None
        emit("returned", result=result)
        return result

    return call


def _heartbeat_failure():
    try:
        logger.debug("checkpoint save heartbeat failed", exc_info=True)
    except BaseException:
        pass


def _with_save_heartbeat(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        if getattr(self, "load_only", False):
            return False
        if not self.heartbeat_enabled:
            return method(self, *args, **kwargs)
        stopped = None
        thread = None
        try:
            stopped = Event()
            started = monotonic()
            interval = self.heartbeat_interval_seconds
            step = args[0] if args else kwargs.get("curr_step", -1)
            path = getattr(self, "folder", None)

            def heartbeat():
                try:
                    while not stopped.wait(interval):
                        logger.info(
                            "checkpoint save in progress: step=%s path=%s elapsed_seconds=%.1f",
                            step, path, monotonic() - started,
                        )
                except BaseException:
                    _heartbeat_failure()

            thread = Thread(target=heartbeat, name="checkpoint-save-heartbeat", daemon=True)
            thread.start()
        except BaseException:
            _heartbeat_failure()
        try:
            return method(self, *args, **kwargs)
        finally:
            try:
                if stopped is not None:
                    stopped.set()
                if thread is not None and thread.ident is not None:
                    thread.join(timeout=self.heartbeat_join_timeout_seconds)
                    if thread.is_alive():
                        def warn_timeout():
                            try:
                                logger.warning(
                                    "checkpoint heartbeat join timed out: thread=%s alive=%s",
                                    thread.name, True,
                                )
                            except BaseException:
                                _heartbeat_failure()

                        Thread(target=warn_timeout, name="checkpoint-heartbeat-warning", daemon=True).start()
            except BaseException:
                _heartbeat_failure()

    return call


class _TrainingRestore(dict):
    """Preserve a full load request even when exclusions reduce it to just model keys."""


class TitanInfraCheckpointManager(CheckpointManager):
    _execution_tag: str | None = None

    @dataclass(kw_only=True, slots=True)
    class Config(CheckpointManager.Config):
        heartbeat_enabled: bool = True
        heartbeat_interval_seconds: float = 30.0
        heartbeat_join_timeout_seconds: float = 5.0

        def __post_init__(self):
            if self.load_only:
                self.async_mode = "disabled"
                self.keep_latest_k = 0
                self.enable_first_step_checkpoint = False
            CheckpointManager.Config.__post_init__(self)
            if not isinstance(self.heartbeat_enabled, bool):
                raise ValueError("heartbeat_enabled must be a boolean")
            for name in ("heartbeat_interval_seconds", "heartbeat_join_timeout_seconds"):
                value = getattr(self, name)
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value) or value <= 0):
                    raise ValueError(f"{name} must be finite and positive")

    event_observer: Callable[[CheckpointEvent], None] | None = None
    heartbeat_enabled: bool = True
    heartbeat_interval_seconds: float = 30.0
    heartbeat_join_timeout_seconds: float = 5.0

    def __init__(self, config: Config, **kwargs):
        # Resolve this before the upstream constructor can create an async subgroup.
        import torch.distributed as dist

        if dist.is_initialized() and dist.get_world_size() > 1:
            modes = [None] * dist.get_world_size()
            dist.all_gather_object(modes, config.load_only)
            if len(set(modes)) != 1:
                raise ValueError("logging.save_weights differs across ranks")
        self.heartbeat_enabled = config.heartbeat_enabled
        self.heartbeat_interval_seconds = config.heartbeat_interval_seconds
        self.heartbeat_join_timeout_seconds = config.heartbeat_join_timeout_seconds
        super().__init__(config=config, **kwargs)

    def _flattened_model_states_sd(self, state_dict=None):
        states = super()._flattened_model_states_sd(state_dict)
        # The pinned manager calls without arguments for full saves only.
        # Last-step weight exports bypass this path.
        if state_dict is None and self._execution_tag:
            from .execution import _KEY

            states["train_state"] = {**states["train_state"].state_dict(), _KEY + self._execution_tag: True}
        return states

    def _states_to_load(self, model_only):
        states = super()._states_to_load(model_only)
        return states if model_only or self._execution_tag is None else _TrainingRestore(states)

    def _load_checkpoint(self, states, checkpoint_id, *, from_hf, from_quantized):
        if from_hf or not isinstance(states, _TrainingRestore):
            super()._load_checkpoint(
                states, checkpoint_id, from_hf=from_hf, from_quantized=from_quantized
            )
        else:
            import torch.distributed.checkpoint as dcp

            from .execution import execution_reader

            # Mirror TorchTitan 0.5's native DCP branch with a checked storage reader.
            # DCP propagates metadata errors through its existing plan collective.
            data = self._flattened_model_states_sd(states)
            dcp.load(data, storage_reader=execution_reader(checkpoint_id, self._execution_tag))
            states["model"].load_state_dict(data)

        # DCP restores Stateful leaves in key order. Only now are the loader
        # and optional train_state both authoritative, on either reader.
        if not from_hf and "dataloader" in states:
            from titaninfra.data.token_dataloader import TokenTextDataLoader

            loader = states["dataloader"]
            if isinstance(loader, TokenTextDataLoader):
                loader.reconcile_train_state(states.get("train_state"))

    def maybe_wait_for_staging(self):
        if not getattr(self, "load_only", False):
            super().maybe_wait_for_staging()

    def maybe_wait_for_saving(self):
        if not getattr(self, "load_only", False):
            super().maybe_wait_for_saving()

    save = _with_save_heartbeat(_observed(CheckpointManager.save))
    load = _observed(CheckpointManager.load)
    close = _observed(CheckpointManager.close)
