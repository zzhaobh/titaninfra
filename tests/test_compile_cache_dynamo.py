"""A Dynamo metrics window counts successful guarded records without enabling tracing."""

import os
import sys
from collections import deque
from types import ModuleType, SimpleNamespace

import pytest

from titaninfra.compile_cache._dynamo import DynamoWindow

_UTILS = "torch._dynamo.utils"
_UNKNOWN = (None, None)


@pytest.fixture
def utils(monkeypatch):
    module = ModuleType(_UTILS)
    module._compilation_metrics = deque(maxlen=8)
    monkeypatch.setitem(sys.modules, _UTILS, module)
    return module


def event(**changes):
    fields = dict(is_forward=True, is_runtime=False, has_guarded_code=True, fail_type=None, recompile_reason=None)
    return SimpleNamespace(**(fields | changes))


def test_only_successful_guarded_forward_records(utils):
    events = utils._compilation_metrics
    utils.guard_failures = {"graph": ["failure 1", "failure 2", "failure 3"]}
    window = DynamoWindow()
    assert window.counts() == _UNKNOWN
    events.extend(
        [
            event(is_forward=False),
            event(is_runtime=True),
            event(fail_type="Unsupported", recompile_reason="limit"),
            event(has_guarded_code=False),
        ]
    )
    assert window.counts() == (0, 0)
    events.append(event())
    assert window.counts() == (1, 0)
    events.append(event(recompile_reason="private reason"))
    before = tuple(events)
    assert window.counts() == window.counts() == (2, 1)
    assert tuple(events) == before


def test_late_load_starts_empty_and_does_not_import(utils, monkeypatch):
    monkeypatch.delitem(sys.modules, _UTILS)
    window = DynamoWindow()
    assert window.counts() == _UNKNOWN
    assert _UTILS not in sys.modules
    monkeypatch.setitem(sys.modules, _UTILS, utils)
    assert window.counts() == _UNKNOWN
    utils._compilation_metrics.append(event())
    assert window.counts() == (1, 0)
    utils._compilation_metrics.extend(event() for _ in range(7))
    assert window.counts() == _UNKNOWN


def test_anchor_by_identity_in_saturated_ring(utils):
    events = utils._compilation_metrics
    events.extend(event() for _ in range(8))
    window = DynamoWindow()
    assert window.counts() == _UNKNOWN
    events.extend(event() for _ in range(7))
    assert window.counts() == (7, 0)
    events.append(event())
    assert window.counts() == _UNKNOWN


@pytest.mark.parametrize("reset", ["clear", "replace", "unavailable", "pid", "module"])
def test_lost_continuity(utils, monkeypatch, reset):
    events = utils._compilation_metrics
    events.append(event())
    if reset == "unavailable":
        del utils._compilation_metrics
    window = DynamoWindow()
    events.append(event())
    if reset == "clear":
        events.clear()
        events.extend([event(), event()])
    elif reset == "replace":
        utils._compilation_metrics = events.copy()
    elif reset == "unavailable":
        utils._compilation_metrics = events
    elif reset == "pid":
        pid = os.getpid()
        monkeypatch.setattr(os, "getpid", lambda: pid + 1)
    else:
        monkeypatch.delitem(sys.modules, _UTILS)
    assert window.counts() == _UNKNOWN


@pytest.mark.parametrize("key", list(vars(event())))
def test_missing_or_invalid_field_invalidates_window(utils, key):
    window = DynamoWindow()
    record = event()
    utils._compilation_metrics.extend([event(), record])
    delattr(record, key)
    assert window.counts() == _UNKNOWN
    setattr(record, key, 1)
    assert window.counts() == _UNKNOWN
