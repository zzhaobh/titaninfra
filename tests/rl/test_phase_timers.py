import asyncio

import pytest

from tests.rl.test_sync_controller import _SAMPLES, _controller, _services
from titaninfra.rl.trainer import _step_record


@pytest.mark.parametrize("rewards", [(1., 0.), (0., 0.)])
def test_step_phase_seconds(rewards):
    services = _services({s.sample_id: rewards for s in _SAMPLES})
    result = asyncio.run(_controller(services).run_step(_SAMPLES))
    phases = _step_record(1, _SAMPLES, result)["phase_seconds"]
    assert phases["total_step"] >= phases["rollout"] > 0
    assert phases["checkpoint"] > 0 and phases["environment"] == 0
    if result.optimizer_updated:
        assert phases["train"] > 0 and phases["weight_sync"] >= phases["publish"] > 0
    else:
        assert phases["train"] == phases["weight_sync"] == 0


def test_environment_wall_time_merges_concurrent_waits():
    from titaninfra.rl.scheduling.controller import _environment_seconds

    assert _environment_seconds([(2., 3.), (1., 2.5), (5., 7.)]) == 4.


def test_rollout_wait_excludes_generation(monkeypatch):
    from types import SimpleNamespace

    from tests.rl.test_rollout_service import (
        _POLICY_VERSION,
        _FakeGenerator,
        _RecordingRubric,
        _renderer,
        _sample,
        _single_turn_rollout,
    )
    from titaninfra.rl.services import rollout

    ticks = iter([1., 2., 7., 9.])
    monkeypatch.setattr(rollout, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    service = rollout.RolloutService(_renderer(), _FakeGenerator(), _single_turn_rollout, _RecordingRubric())
    group = asyncio.run(service.run_group(_sample(), "g1", 1, _POLICY_VERSION))
    assert group.environment_intervals == ((1., 2.), (7., 9.))
