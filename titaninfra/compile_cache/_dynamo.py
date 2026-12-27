"""Observe successful Dynamo frame compilations in Torch's existing metrics ring."""

from __future__ import annotations

import os
import sys
import weakref
from collections import deque

_UTILS = "torch._dynamo.utils"
_UNKNOWN = (None, None)


def _metrics() -> deque | None:
    module = sys.modules.get(_UTILS)
    events = getattr(module, "__dict__", {}).get("_compilation_metrics")
    return events if isinstance(events, deque) and events.maxlen else None


class DynamoWindow:
    """Count records since construction, without importing Torch or changing the ring.

    The last preexisting object anchors a nonempty window even after older
    records expire. From an empty start, saturation makes overflow ambiguous.
    A clear and refill from an empty start is invisible to two observations.
    """

    def __init__(self) -> None:
        self._pid = os.getpid()
        self._loaded = _UTILS in sys.modules
        events = _metrics()
        self._ring = weakref.ref(events) if events is not None else None
        self._anchor = events[-1] if events else None

    def counts(self) -> tuple[int | None, int | None]:
        """Return successful guarded forward records and their recompilation subset."""
        events = _metrics()
        if os.getpid() != self._pid or not events:
            return _UNKNOWN
        if self._loaded and (self._ring is None or self._ring() is not events):
            return _UNKNOWN
        records = tuple(events)
        if self._anchor is None:
            if len(records) == events.maxlen:
                return _UNKNOWN
        else:
            for i, record in enumerate(records):
                if record is self._anchor:
                    records = records[i + 1 :]
                    break
            else:
                return _UNKNOWN
        if not records:
            return _UNKNOWN

        compiled = recompiled = 0
        for record in records:
            try:
                forward = record.is_forward
                runtime = record.is_runtime
                failure = record.fail_type
                guarded = record.has_guarded_code
                reason = record.recompile_reason
            except AttributeError:
                return _UNKNOWN
            if any(flag is not None and type(flag) is not bool for flag in (forward, runtime, guarded)):
                return _UNKNOWN
            if any(value is not None and not isinstance(value, str) for value in (failure, reason)):
                return _UNKNOWN
            if forward is True and runtime is not True and failure is None and guarded is True:
                compiled += 1
                # One Dynamo recompile can have several failed guards.
                recompiled += int(reason is not None)
        return compiled, recompiled
