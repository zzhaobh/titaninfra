"""Optional NVTX markers and one CUDA profiler window per Grain worker."""

import logging
import os
import re
from contextlib import contextmanager, nullcontext
from functools import cache

CAPTURE_RANGE_ENV = "TITANINFRA_GRAIN_NSYS_RANGE"
MOE_ENV = "TITANINFRA_GRAIN_NSYS_MOE"

_LOGGER = logging.getLogger(__name__)
_NOOP = nullcontext()
_active = None
_last_step = None


def parse_step_range(value: str) -> tuple[int, int]:
    """Parse an inclusive range of absolute, one-based update steps."""
    match = re.fullmatch(r"([1-9][0-9]*):([1-9][0-9]*)", value)
    if match is None:
        raise ValueError("expected an absolute step range FIRST:LAST with positive integers")
    first, last = map(int, match.groups())
    if last < first:
        raise ValueError("the last capture step must be at least the first")
    return first, last


@cache
def _window():
    value = os.environ.get(CAPTURE_RANGE_ENV)
    if value is None:
        return None
    return (*parse_step_range(value), int(os.environ["RANK"]))


def check_kineto(enabled: bool) -> None:
    """Reject a resolved Kineto trace configuration before starting CUPTI."""
    if enabled and _window() is not None:
        raise ValueError("Grain Nsight Systems capture requires enable_profiling=False")


@contextmanager
def _range(cuda, label):
    cuda.nvtx.range_push(label)
    try:
        yield
    finally:
        cuda.nvtx.range_pop()


@contextmanager
def _capture(step, first, last, rank):
    global _active, _last_step

    from torch import autograd, cuda

    if _active is not None:
        raise ValueError("Grain capture_step must surround one whole update")
    if step == first:
        if _last_step is not None:
            raise ValueError("the first Grain capture step was entered twice")
        # PyTorch exposes a runtime state check through this autograd binding.
        check_kineto(autograd._profiler_enabled())
        cuda.synchronize()
        cuda.profiler.start()
    elif _last_step != step - 1:
        raise ValueError("Grain capture steps must be entered in order from the first configured step")
    _active = (cuda, f"grain/rank={rank}/step={step}")
    try:
        with _range(cuda, f"{_active[1]}/update"):
            yield
            if step == last:
                # Keep work enqueued on non-default streams inside the captured window.
                cuda.synchronize()
                # The exported trace can now attest the drain without trusting a CLI assertion.
                with phase("synchronized_tail"):
                    pass
    except BaseException:
        _last_step = last
        try:
            cuda.profiler.stop()
        except Exception:
            _LOGGER.exception("Failed to stop Grain Nsight Systems capture after an update error")
        raise
    else:
        _last_step = step
        if step == last:
            cuda.profiler.stop()
    finally:
        _active = None


def capturing(step: int) -> bool:
    """Return whether this worker is configured to capture the absolute step."""
    window = _window()
    return window is not None and window[0] <= step <= window[1]


def capture_step(step: int):
    """Mark an update and control the single inclusive CUDA capture window."""
    if not capturing(step):
        return _NOOP
    return _capture(step, *_window())


def phase(name: str, *, wave: int | None = None):
    """Mark a phase in the current update. Accumulation waves are zero-based."""
    if _active is None:
        return _NOOP
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError("Grain phase names must use lowercase letters, digits and underscores")
    if wave is not None and (type(wave) is not int or wave < 0):
        raise ValueError("Grain phase wave must be a non-negative integer")
    cuda, prefix = _active
    suffix = "" if wave is None else f"/wave={wave}"
    return _range(cuda, f"{prefix}/{name}{suffix}")
