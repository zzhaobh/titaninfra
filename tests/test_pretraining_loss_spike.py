"""The monitor accepts normalized global CE and records committed steps only."""

from dataclasses import replace

import pytest

from titaninfra.monitoring.loss_spike import PretrainingLoss


def test_spike_after_restart_does_not_poison_the_committed_history():
    state = PretrainingLoss()
    for step in range(1, 17):
        state, signal = state.observe(step=step, global_ce=2.0, loss_tokens=1000 * step)
        assert signal is None
    state = PretrainingLoss.restore(state.state_dict(), committed_step=16)
    candidate, signal = state.observe(step=17, global_ce=5.0, loss_tokens=17)
    assert signal is not None and signal.baseline == 2.0
    assert signal.threshold == 2.5 and signal.step == 17 and signal.loss_tokens == 17
    assert candidate.recent[-1] == 5.0
    assert state.recent == (2.0,) * 16 and state.step == 16
    retried, signal = state.observe(step=17, global_ce=2.5, loss_tokens=17)
    assert signal is None and retried.recent == (2.0,) * 15 + (2.5,)


def test_noise_near_zero_and_partial_history_do_not_trigger():
    state = PretrainingLoss()
    for step in range(1, 17):
        state, signal = state.observe(step=step, global_ce=1.0 if step % 2 else 3.0, loss_tokens=10)
        assert signal is None
    _, signal = state.observe(step=17, global_ce=3.0, loss_tokens=10)
    assert signal is None
    _, signal = replace(state, recent=(0.0,) * 16).observe(step=17, global_ce=1.0e-5, loss_tokens=1)
    assert signal is None


@pytest.mark.parametrize("loss", [float("nan"), float("inf"), -1, True])
def test_invalid_loss_is_a_hard_error(loss):
    with pytest.raises(ValueError, match="global CE"):
        PretrainingLoss().observe(step=1, global_ce=loss, loss_tokens=8)


def test_missing_denominators_and_misaligned_recovery_fail_closed():
    state, _ = PretrainingLoss().observe(step=1, global_ce=1.0, loss_tokens=8)
    with pytest.raises(ValueError, match="token count"):
        state.observe(step=2, global_ce=1.0, loss_tokens=0)
    with pytest.raises(ValueError, match="consecutive"):
        state.observe(step=1, global_ce=1.0, loss_tokens=8)
    with pytest.raises(ValueError, match="committed step"):
        PretrainingLoss.restore(state.state_dict(), committed_step=2)
    for patch in ({"format": "future"}, {"recent": []}, {"recent": [float("nan")]}, {"unbound": 0}):
        with pytest.raises(ValueError):
            PretrainingLoss.restore(state.state_dict() | patch, committed_step=1)
