"""One bounded candidate refill shares the original draw's policy and commit."""

import asyncio
from dataclasses import replace
from unittest.mock import Mock

import pytest

from tests.rl.test_sync_controller import (
    _SAMPLES4,
    _controller,
    _gated_services,
    _length_group,
    _run,
    _services,
    _wait_until,
)
from titaninfra.config import GRPOConfig
from titaninfra.rl.scheduling.controller import ControllerStateError, RunState
from titaninfra.rl.types import RolloutStatus

_STREAM = _SAMPLES4 + tuple(replace(_SAMPLES4[0], sample_id=f"s{i}") for i in range(5, 16))


def _algorithm(group_size=2):
    return GRPOConfig(
        group_size=group_size,
        num_prompts_per_step=4,
        max_candidate_groups=6,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        loss_reduction="token_mean",
    )


def _rewards(informative):
    return {s.sample_id: (1.0, 0.0) if i in informative else (0.1, 0.1) for i, s in enumerate(_STREAM)}


@pytest.mark.parametrize(
    ("admitted", "requested", "consumed"),
    [
        ((0, 1, 2, 3), 0, 4),
        ((0, 2, 3, 4), 1, 5),
        ((0, 2, 4, 5), 2, 6),
        ((0, 2, 5), 2, 6),  # One replacement also fails admission.
        ((5,), 2, 6),  # Four rejections still buy only two attempts.
        ((), 2, 6),
        ((0, 4), 2, 5),  # Short stream tail.
        ((1,), 2, 4),  # Stream already exhausted.
    ],
)
def test_one_refill_counts_every_attempt_but_only_trains_admitted_groups(admitted, requested, consumed):
    rewards = _rewards(admitted)
    services = _services(rewards)
    controller = _controller(services, algorithm=_algorithm())
    refill = Mock(return_value=_STREAM[4:consumed])
    result = _run(controller.run_step(_SAMPLES4, refill=refill, include_groups=True))

    if requested:
        refill.assert_called_once_with(requested)
    else:
        refill.assert_not_called()
    assert result.state is RunState.COMMITTED
    assert result.optimizer_updated is bool(admitted)
    assert result.committed_version == int(bool(admitted))
    assert result.policy_age == (0 if admitted else None)
    accepted, excluded = 2 * len(admitted), 2 * (consumed - len(admitted))
    assert (result.accepted, result.excluded, result.pending) == (accepted, excluded, 0)
    ids = [f"g1-{i}" for i in range(consumed)]
    assert services.events[:consumed] == [
        ("rollout", s.sample_id, ids[i], 2, 0) for i, s in enumerate(_STREAM[:consumed])
    ]
    assert [g.group_id for g in result.rollout_groups] == ids
    assert all(g.advantages is None and len(g.rollouts) == 2 for g in result.rollout_groups)
    assert result.rewards == {ids[i]: rewards[s.sample_id] for i, s in enumerate(_STREAM[:consumed])}
    assert result.rollout_metrics["num_groups"] == consumed
    assert result.rollout_metrics["excluded_by_reason"]["zero_variance"] == excluded
    if admitted:
        (batch,) = services.trainer.received_groups
        assert [g.group_id for g in batch] == [ids[i] for i in admitted]
        assert all(g.advantages == (1.0, -1.0) for g in batch)
        assert [e for e in services.events if e[0] == "publish"] == [("publish", 1)]
    else:
        assert not services.trainer.received_groups
        assert [e[0] for e in services.events[consumed:]] == ["save_checkpoint"]
    (state,) = services.trainer.saved_states
    assert (state["step_serial"], state["data_cursor"]) == (1, consumed)
    assert state["totals"] == {"accepted": accepted, "excluded": excluded, "pending": 0}


def test_refill_gap_uses_admitted_groups_after_length_and_missing_reward_checks():
    services = _services({s.sample_id: (1.0, 0.0, 1.0) for s in _STREAM})
    run_group = services.rollout.run_group

    async def resolved(sample, group_id, group_size, policy_version):
        group = await run_group(sample, group_id, group_size, policy_version)
        if sample.sample_id == "s4":
            first, *rest = group.rollouts
            return replace(group, rollouts=(replace(first, reward=None), *rest))
        return replace(_length_group(sample.sample_id, (1.0, 0.0, 0.0), (1,)), group_id=group_id)

    services.rollout.run_group = resolved
    controller = _controller(services, algorithm=_algorithm(3))
    refill = Mock(return_value=_STREAM[4:5])
    result = _run(controller.run_step(_SAMPLES4, refill=refill, include_groups=True))

    refill.assert_called_once_with(1)
    assert result.state is RunState.COMMITTED
    assert (result.accepted, result.excluded, result.pending) == (8, 7, 0)
    reasons = result.rollout_metrics["excluded_by_reason"]
    assert (reasons["length"], reasons["group_missing_reward"]) == (4, 3)
    (batch,) = services.trainer.received_groups
    assert [g.group_id for g in batch] == ["g1-0", "g1-1", "g1-2", "g1-4"]
    assert all(g.advantages == (1.0, None, -1.0) for g in batch)


@pytest.mark.parametrize("broken", [1, 4])
def test_infra_error_aborts_the_draw_without_buying_replacements(broken):
    services = _services(_rewards((1, 2, 3, 4)))
    run_group = services.rollout.run_group

    async def interrupted(sample, group_id, group_size, policy_version):
        group = await run_group(sample, group_id, group_size, policy_version)
        if sample != _STREAM[broken]:
            return group
        good, bad = group.rollouts
        bad = replace(bad, status=RolloutStatus.ERROR_INFRA, reward=None, infra_error="worker offline")
        return replace(group, rollouts=(good, bad))

    services.rollout.run_group = interrupted
    controller = _controller(services, algorithm=_algorithm())
    refill = Mock(return_value=_STREAM[4:5])
    result = _run(controller.run_step(_SAMPLES4, refill=refill, include_groups=True))

    assert result.state is RunState.FAILED
    assert result.committed_version == 0 and not result.optimizer_updated
    count = 4 if broken < 4 else 5
    assert (result.accepted, result.excluded, result.pending) == (0, count * 2, 0)
    assert "worker offline" in result.error
    assert [g.group_id for g in result.rollout_groups] == [f"g1-{i}" for i in range(count)]
    assert result.rollout_groups[broken].rollouts[1].status is RolloutStatus.ERROR_INFRA
    assert result.rewards[f"g1-{broken}"] == (1.0,)
    assert result.rollout_metrics["excluded_by_reason"] == {"infra_abort": count * 2}
    if broken < 4:
        refill.assert_not_called()
    else:
        refill.assert_called_once_with(1)
    assert all(e[0] == "rollout" for e in services.events)
    assert controller._data_cursor == 0
    with pytest.raises(ControllerStateError):
        _run(controller.run_step(_SAMPLES4, refill=refill))


@pytest.mark.parametrize("enabled", [True, False])
def test_candidate_budget_and_callback_are_required_together(enabled):
    services = _services(_rewards(()))
    controller = _controller(services, num_prompts_per_step=4, algorithm=_algorithm() if enabled else None)
    refill = None if enabled else Mock()
    with pytest.raises(ValueError, match="refill"):
        _run(controller.run_step(_SAMPLES4, refill=refill))
    assert not services.events
    assert controller._data_cursor == 0


@pytest.mark.parametrize("extra, error", [(_STREAM[4:6], ValueError), (("s5",), TypeError)])
def test_invalid_refill_is_rejected_before_dispatch_even_when_the_cap_has_room(extra, error):
    services = _services(_rewards((1, 2, 3, 4, 5)))
    controller = _controller(services, algorithm=_algorithm())
    refill = Mock(return_value=extra)
    with pytest.raises(error, match="refill"):
        _run(controller.run_step(_SAMPLES4, refill=refill))
    refill.assert_called_once_with(1)
    assert [e[0] for e in services.events] == ["rollout"] * 4
    assert controller._data_cursor == 0
    with pytest.raises(ControllerStateError):
        _run(controller.run_step(_SAMPLES4, refill=refill))


def test_default_fixed_draw_keeps_legacy_group_ids_and_no_refill():
    services = _services(_rewards((1, 6)))
    controller = _controller(services, num_prompts_per_step=4)
    for serial in (1, 2):
        start = (serial - 1) * 4
        result = _run(controller.run_step(_STREAM[start : start + 4]))
        assert result.state is RunState.COMMITTED
        assert (result.accepted, result.excluded) == (2, 6)
        assert list(result.rewards) == [f"g{serial}-{i}" for i in range(4)]
        assert result.rollout_groups is None
        assert services.trainer.saved_states[-1]["data_cursor"] == 4 * serial


def test_cancellation_while_reading_the_refill_requires_a_barrier_restore():
    services = _services(_rewards((1, 2)))
    controller = _controller(services, algorithm=_algorithm())
    refill = Mock(side_effect=asyncio.CancelledError)
    with pytest.raises(asyncio.CancelledError):
        _run(controller.run_step(_SAMPLES4, refill=refill))
    with pytest.raises(ControllerStateError):
        _run(controller.run_step(_SAMPLES4, refill=refill))
    refill.assert_called_once_with(2)
    assert controller._data_cursor == 0
    assert [e[0] for e in services.events] == ["rollout"] * 4


def test_cancelled_refill_resumes_the_empty_draw_from_the_last_complete_barrier():
    rewards = _rewards((0, 1, 3, 4, 11, 12, 13, 14))

    def draw(controller, cursor):
        def refill(n):
            return _STREAM[cursor + 4 : cursor + 4 + n]

        return controller.run_step(_STREAM[cursor : cursor + 4], refill=refill, include_groups=True)

    reference = _services(rewards)
    uninterrupted = _controller(reference, algorithm=_algorithm())
    _run(draw(uninterrupted, 0))
    empty = _run(draw(uninterrupted, 5))
    final = _run(draw(uninterrupted, 11))
    barrier, skipped, updated = reference.trainer.saved_states
    assert (barrier["policy_version"], barrier["step_serial"], barrier["data_cursor"]) == (1, 1, 5)
    assert (skipped["policy_version"], skipped["step_serial"], skipped["data_cursor"]) == (1, 2, 11)
    assert (updated["policy_version"], updated["step_serial"], updated["data_cursor"]) == (2, 3, 15)
    assert updated["totals"] == {"accepted": 16, "excluded": 14, "pending": 0}

    async def interrupt():
        services = _gated_services(rewards)
        controller = _controller(
            services, initial_state=barrier, algorithm=_algorithm(), max_concurrent_rollout_groups=4
        )
        refill = Mock(return_value=_STREAM[9:11])
        task = asyncio.create_task(controller.run_step(_STREAM[5:9], refill=refill, include_groups=True))
        entries = services.rollout.entries
        await _wait_until(lambda: len(entries) == 4)
        for _, gate in reversed(entries[1:]):
            gate.set()
        await _wait_until(lambda: services.rollout._inflight == 1)
        assert len(entries) == 4
        refill.assert_not_called()
        entries[0][1].set()
        await _wait_until(lambda: len(entries) == 6)
        refill.assert_called_once_with(2)
        entries[-1][1].set()
        await _wait_until(lambda: services.rollout._inflight == 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert services.rollout.cancels == ["s10"]
        assert services.events == [("rollout", _STREAM[i].sample_id, f"g2-{i}", 2, 1) for i in range(5, 11)]
        assert controller._data_cursor == 5
        with pytest.raises(ControllerStateError):
            await draw(controller, 5)
        assert len(services.events) == 6

    _run(interrupt())
    resumed = _services(rewards)
    restored = _controller(resumed, initial_state=barrier, algorithm=_algorithm())
    replay = _run(draw(restored, 5))
    assert replay.rollout_groups == empty.rollout_groups
    assert not replay.optimizer_updated
    assert list(replay.rewards) == [f"g2-{i}" for i in range(5, 11)]
    assert _run(draw(restored, 11)).rollout_groups == final.rollout_groups
    assert resumed.trainer.saved_states == [skipped, updated]
    assert resumed.trainer.received_groups == reference.trainer.received_groups[1:]
