"""CPU checks for per-worker Grain capture policy and launcher precedence."""

import pytest

from tests.conftest import make_test_train_config
from titaninfra.config import LoggingConfig, ProfilingConfig
from titaninfra.config.schedule import resolve_schedule
from titaninfra.profiling import grain_nsys


@pytest.fixture(autouse=True)
def worker(monkeypatch):
    monkeypatch.setenv("RANK", "5")
    monkeypatch.delenv(grain_nsys.CAPTURE_RANGE_ENV, raising=False)
    monkeypatch.delenv(grain_nsys.MOE_ENV, raising=False)


def _plan(*, enabled=True, **tools):
    logging = LoggingConfig(enabled=enabled, profiling=ProfilingConfig(**tools))
    return grain_nsys.resolve_capture(resolve_schedule(make_test_train_config(logging=logging)))


@pytest.mark.parametrize("configured,launched", [(True, False), (False, True), (True, True)])
def test_range_is_inclusive_and_bound_once(monkeypatch, configured, launched):
    if launched:
        monkeypatch.setenv(grain_nsys.CAPTURE_RANGE_ENV, "2:4")
        monkeypatch.setenv(grain_nsys.MOE_ENV, "1")
    plan = _plan(nsys_range="2:4" if configured else None, nsys_moe=not launched, memory_snapshot=True)
    monkeypatch.setenv("RANK", "6")
    monkeypatch.setenv(grain_nsys.CAPTURE_RANGE_ENV, "9:9")
    monkeypatch.delenv(grain_nsys.MOE_ENV, raising=False)
    assert plan.window == (2, 4, 5)
    assert [s for s in range(1, 6) if grain_nsys.capturing(s, plan)] == [2, 3, 4]
    assert grain_nsys.moe_enabled(plan)
    next_plan = _plan()
    assert next_plan.window == (9, 9, 6)
    assert not grain_nsys.moe_enabled(next_plan)


def test_moe_markers_can_use_launcher_range(monkeypatch):
    with pytest.raises(ValueError, match="nsys_moe"):
        _plan(nsys_moe=True)
    monkeypatch.setenv(grain_nsys.CAPTURE_RANGE_ENV, "1:1")
    assert grain_nsys.moe_enabled(_plan(nsys_moe=True))


def test_conflicting_launcher_range_and_malformed_settings_fail(monkeypatch):
    monkeypatch.setenv(grain_nsys.CAPTURE_RANGE_ENV, "3:5")
    with pytest.raises(ValueError, match="conflicts"):
        _plan(nsys_range="2:4")
    with pytest.raises(ValueError, match="kineto"):
        _plan(kineto=True)
    monkeypatch.setenv(grain_nsys.CAPTURE_RANGE_ENV, "3:0")
    with pytest.raises(ValueError, match="positive integers"):
        _plan()
    monkeypatch.setenv(grain_nsys.MOE_ENV, "yes")
    with pytest.raises(ValueError, match=grain_nsys.MOE_ENV):
        _plan()


def test_disabled_policy_ignores_launcher_before_parsing(monkeypatch):
    monkeypatch.setenv(grain_nsys.CAPTURE_RANGE_ENV, "bad")
    monkeypatch.setenv(grain_nsys.MOE_ENV, "bad")
    monkeypatch.setenv("RANK", "bad")
    plan = _plan(enabled=False, nsys_range="2:3", nsys_moe=True)
    assert plan.window is None
    assert not grain_nsys.moe_enabled(plan)
    assert not grain_nsys.capturing(2, plan)
    with grain_nsys.capture_step(2, plan):
        pass


@pytest.mark.parametrize("value", ["0:1", "1", "2:1", "-1:2", "1:2:3", "01:2", "1: 2"])
def test_typed_range_uses_launcher_grammar(value):
    with pytest.raises(ValueError):
        ProfilingConfig(nsys_range=value)


def test_typed_kineto_conflicts_with_nsys():
    with pytest.raises(ValueError, match="kineto"):
        ProfilingConfig(kineto=True, nsys_range="2:3")
