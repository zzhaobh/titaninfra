"""Optional NVTX markers and one CUDA profiler window per Grain worker."""

from __future__ import annotations

import logging
import os
import re
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

from titaninfra.config.diagnostics import parse_step_range

if TYPE_CHECKING:
    from titaninfra.config import Schedule

CAPTURE_RANGE_ENV = "TITANINFRA_GRAIN_NSYS_RANGE"
MOE_ENV = "TITANINFRA_GRAIN_NSYS_MOE"

_LOGGER = logging.getLogger(__name__)
_NOOP = nullcontext()
_active = None
_session = None


@dataclass(slots=True)
class _CapturePlan:
    """State of one engine's inclusive CUDA profiler window."""

    window: tuple[int, int, int] | None = None
    moe: bool = False
    last_step: int | None = None


def resolve_capture(policy: Schedule) -> _CapturePlan:
    """Bind launcher settings once per worker, after the master monitoring switch."""
    if not policy.enabled:
        return _CapturePlan()
    tools = policy.profiling
    if tools.kineto and _session is not None:
        raise ValueError("Kineto cannot overlap an active Grain Nsight Systems window")
    requested = tools.nsys_range
    launched = os.environ.get(CAPTURE_RANGE_ENV)
    if launched is not None and requested is not None and launched != requested:
        raise ValueError(f"{CAPTURE_RANGE_ENV} conflicts with logging.profiling.nsys_range")
    marker = os.environ.get(MOE_ENV)
    if marker not in (None, "0", "1"):
        raise ValueError(f"{MOE_ENV} must be 0 or 1")
    moe = tools.nsys_moe or marker == "1"
    value = launched if launched is not None else requested
    if value is None:
        if moe:
            raise ValueError(f"nsys_moe requires logging.profiling.nsys_range or {CAPTURE_RANGE_ENV}")
        return _CapturePlan()
    if tools.kineto:
        raise ValueError("Grain Nsight Systems capture requires logging.profiling.kineto=False")
    first, last = parse_step_range(value)
    return _CapturePlan((first, last, int(os.environ.get("RANK", "0"))), moe)


@contextmanager
def _range(cuda, label):
    cuda.nvtx.range_push(label)
    try:
        yield
    finally:
        cuda.nvtx.range_pop()


@contextmanager
def _capture(step, plan):
    global _active, _session

    from torch import autograd, cuda

    first, last, rank = plan.window

    if _active is not None:
        raise ValueError("Grain capture_step must surround one whole update")
    if _session is not None and _session is not plan:
        raise ValueError("A different Grain Nsight Systems window is already active")
    if step == first:
        if plan.last_step is not None:
            raise ValueError("the first Grain capture step was entered twice")
        # PyTorch exposes a runtime state check through this autograd binding.
        if autograd._profiler_enabled():
            raise ValueError("Grain Nsight Systems capture cannot overlap an active Kineto profiler")
        cuda.synchronize()
        cuda.profiler.start()
        _session = plan
    elif plan.last_step != step - 1 or _session is not plan:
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
        plan.last_step = last
        _session = None
        try:
            cuda.profiler.stop()
        except Exception:
            _LOGGER.exception("Failed to stop Grain Nsight Systems capture after an update error")
        raise
    else:
        plan.last_step = step
        if step == last:
            _session = None
            cuda.profiler.stop()
    finally:
        _active = None


def capturing(step: int, plan: _CapturePlan | None) -> bool:
    """Return whether this worker is configured to capture the absolute step."""
    window = plan.window if plan is not None else None
    return window is not None and window[0] <= step <= window[1]


def moe_enabled(plan: _CapturePlan | None) -> bool:
    """Return the effective MoE marker switch for a captured update."""
    return plan is not None and plan.moe


def capture_step(step: int, plan: _CapturePlan | None):
    """Mark an update and control the single inclusive CUDA capture window."""
    if not capturing(step, plan):
        return _NOOP
    return _capture(step, plan)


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
