"""Contract tests for the explicit stability diagnostic modes (P2 Task 3).

Expected production interface (``titaninfra.rl.diagnostics.stability``):

* ``StabilityError`` — raised for rejected drift measurements and for
  mode misuse;
* ``check_drift(config, *, max_abs_logprob_diff, k3_kl) -> None`` — the pure
  drift gate behind the thresholds in ``StabilityConfig``; non-finite
  measurements and finite values above either threshold raise
  ``StabilityError``, values within thresholds pass;
* ``StabilityManager(config, controller)`` — explicit diagnostic wrapper
  around the :class:`~titaninfra.rl.scheduling.controller.SyncController` services:

  * ``mode="strict_native"``: ``run_step(samples)`` delegates to the
    controller's normal synchronous transaction;
  * ``mode="freeze_policy"``: ``run_step(samples)`` runs fresh diagnostic
    rollouts and scoring plus a born-fresh probe of the unchanged version,
    but never calls ``train``/``publish_weights`` and never pauses/verifies
    (no weight swap) — ``StepResult.optimizer_updated`` stays False and
    ``committed_version`` is unchanged;
  * ``mode="replay_rollout"``: ``run_replay(saved_groups)`` retrains from the
    saved rollout records verbatim — the rollout service is never consulted
    (no resampling; original saved ``token_ids`` and behavior logprobs feed
    training unchanged). Calling ``run_step(samples)`` in replay mode is a
    programming error and raises ``StabilityError``.

The fake services below implement the same seams documented in
``test_sync_controller.py``.
"""

import asyncio
import math
from types import SimpleNamespace

import pytest

from titaninfra.rl.algorithms.grpo import GRPOConfig
from titaninfra.rl.config import StabilityConfig
from titaninfra.rl.diagnostics.stability import StabilityError, StabilityManager, check_drift
from titaninfra.rl.scheduling.controller import RunState, SyncController
from titaninfra.rl.types import (
    Completion,
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RubricOutput,
    Sample,
    Turn,
    WeightVerification,
)

_GROUP_SIZE = 2
_NUM_PROMPTS = 2
_SAMPLES = (
    Sample(sample_id="s1", messages=({"role": "user", "content": "1+1?"},), metadata={"answer": "2"}),
    Sample(sample_id="s2", messages=({"role": "user", "content": "2+2?"},), metadata={"answer": "4"}),
)
_STABILITY = {"max_abs_logprob_diff": 0.1, "max_k3_kl": 0.05}


def _completion(token_ids, request_id, policy_version) -> Completion:
    return Completion(
        token_ids=token_ids,
        behavior_logprobs=tuple(-0.1 for _ in token_ids),
        finish_reason="stop",
        policy_version=policy_version,
        request_id=request_id,
        message={"role": "assistant", "content": "ok"},
    )


def _group(sample_id, group_id, rewards, policy_version, token_ids) -> RolloutGroup:
    return RolloutGroup(
        group_id=group_id,
        sample_id=sample_id,
        rollouts=tuple(
            Rollout(
                sample_id=sample_id,
                policy_version=policy_version,
                status=RolloutStatus.COMPLETED,
                turns=(Turn(completion=_completion(tokens, f"{group_id}-{index}", policy_version)),),
                reward=RubricOutput(reward=reward),
            )
            for index, (reward, tokens) in enumerate(zip(rewards, token_ids, strict=True))
        ),
    )


class _FakeRolloutService:
    def __init__(self, events, rewards_by_sample):
        self._events = events
        self._rewards = rewards_by_sample

    async def run_group(self, sample, group_id, group_size, policy_version):
        self._events.append(("rollout", sample.sample_id, group_id, group_size, policy_version))
        rewards = self._rewards[sample.sample_id]
        token_ids = tuple((91 + index, 17 + index) for index in range(len(rewards)))
        return _group(sample.sample_id, group_id, rewards, policy_version, token_ids)


class _FakeTrainerService:
    def __init__(self, events):
        self._events = events
        self.received_groups = []

    async def train(self, groups, expected_version):
        groups = list(groups)
        self.received_groups.append(groups)
        self._events.append(("train", tuple(group.group_id for group in groups), expected_version))
        return expected_version + 1

    async def publish_weights(self, version):
        self._events.append(("publish", version))
        return f"receipt-v{version}"

    async def save_checkpoint(self, state, *, optimizer_updated=True):
        self._events.append(("save_checkpoint", state, optimizer_updated))


class _FakeGeneratorService:
    def __init__(self, events):
        self._events = events

    async def pause(self, mode="wait", clear_cache=True):
        self._events.append(("pause", mode, clear_cache))

    async def verify_and_resume(self, version, receipt):
        self._events.append(("verify", version, receipt))
        return WeightVerification(
            policy_version=version,
            previous_policy_version=version - 1,
            weight_version=str(version),
            checksum_count=1,
            changed=1,
            unchanged=0,
            changed_keys=("weight",),
            added=(),
            removed=(),
        )

    async def probe(self, version):
        self._events.append(("probe", version))
        return _completion((12,), f"probe-v{version}", version)


def _services(rewards_by_sample):
    events = []
    return SimpleNamespace(
        events=events,
        rollout=_FakeRolloutService(events, rewards_by_sample),
        trainer=_FakeTrainerService(events),
        generator=_FakeGeneratorService(events),
    )


def _controller(services):
    algorithm = GRPOConfig(
        group_size=_GROUP_SIZE,
        num_prompts_per_step=_NUM_PROMPTS,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
    )
    return SyncController(
        rollout_service=services.rollout,
        trainer_service=services.trainer,
        generator_service=services.generator,
        algorithm=algorithm,
    )


def _run(coro):
    async def guarded():
        return await asyncio.wait_for(coro, timeout=10)

    return asyncio.run(guarded())


def test_strict_native_run_step_delegates_to_controller_transaction():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    config = StabilityConfig(mode="strict_native", **_STABILITY)
    manager = StabilityManager(config=config, controller=_controller(services))

    result = _run(manager.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 1
    assert result.optimizer_updated is True
    critical = [e for e in services.events if e[0] != "rollout"]
    assert [e[0] for e in critical] == ["train", "pause", "publish", "verify", "probe", "save_checkpoint"]


def test_freeze_policy_scores_rollouts_without_touching_optimizer():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    config = StabilityConfig(mode="freeze_policy", **_STABILITY)
    manager = StabilityManager(config=config, controller=_controller(services))

    result = _run(manager.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 0  # policy stays frozen at v0
    assert result.optimizer_updated is False
    assert result.error is None
    assert (result.accepted, result.excluded, result.pending) == (4, 0, 0)
    assert result.accepted + result.excluded + result.pending == _GROUP_SIZE * _NUM_PROMPTS

    # Fresh diagnostic rollouts still ran at the frozen version ...
    rollout_events = [e for e in services.events if e[0] == "rollout"]
    assert len(rollout_events) == _NUM_PROMPTS
    assert all(e[3] == _GROUP_SIZE and e[4] == 0 for e in rollout_events)
    assert ("probe", 0) in services.events  # ... and the frozen version probed
    # ... their raw rewards stay observable per group_id, in rollout order,
    # even though the frozen policy never trains ...
    group_id_by_sample = {e[1]: e[2] for e in rollout_events}
    assert result.rewards == {
        group_id_by_sample["s1"]: (1.0, 0.0),
        group_id_by_sample["s2"]: (1.0, 0.0),
    }
    # ... but the optimizer and the whole weight-swap path stay untouched.
    for forbidden in ("pause", "train", "publish", "verify"):
        assert [e for e in services.events if e[0] == forbidden] == []
    assert services.trainer.received_groups == []


def test_replay_rollout_retrains_saved_tokens_without_resampling():
    services = _services({})  # rollout service must not be consulted at all
    saved_group = _group(
        "s1",
        "saved-g1",
        rewards=(1.0, 0.0),
        policy_version=0,
        token_ids=((91, 17), (92, 18)),
    )
    config = StabilityConfig(mode="replay_rollout", **_STABILITY)
    manager = StabilityManager(config=config, controller=_controller(services))

    result = _run(manager.run_replay((saved_group,)))

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 1
    assert result.optimizer_updated is True
    assert (result.accepted, result.excluded, result.pending) == (2, 0, 0)
    # Replay records the saved groups' rewards verbatim — keyed by the saved
    # group_id, in saved rollout order — just like a rolled-out step.
    assert result.rewards == {"saved-g1": (1.0, 0.0)}

    # Replay never resamples: no rollout call, saved records reused verbatim.
    # Admission attaches the controller-computed advantages to a copy of the
    # saved group (exactly like a rolled-out step); the saved rollout records
    # themselves — token ids and behavior logprobs — are reused verbatim.
    assert [e for e in services.events if e[0] == "rollout"] == []
    assert len(services.trainer.received_groups) == 1
    trained = services.trainer.received_groups[0]
    assert trained[0] is not saved_group
    assert trained[0].group_id == saved_group.group_id
    assert trained[0].rollouts is saved_group.rollouts
    assert trained[0].advantages == (1.0, -1.0)  # mean 0.5, std 0.5, GRPO
    trained_tokens = [
        turn.completion.token_ids
        for group in trained
        for rollout in group.rollouts
        for turn in rollout.turns
    ]
    assert trained_tokens == [(91, 17), (92, 18)]  # saved ids, not re-rendered
    assert ("verify", 1, "receipt-v1") in services.events
    assert services.events[-1][0] == "save_checkpoint"
    assert services.events[-1][1]["policy_version"] == 1
    assert services.events[-1][2] is True


def test_replay_mode_rejects_sample_based_run_step():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    config = StabilityConfig(mode="replay_rollout", **_STABILITY)
    manager = StabilityManager(config=config, controller=_controller(services))

    with pytest.raises(StabilityError):
        _run(manager.run_step(_SAMPLES))

    assert [e for e in services.events if e[0] == "rollout"] == []


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_check_drift_rejects_nonfinite_measurements(bad):
    with pytest.raises(StabilityError):
        check_drift(
            StabilityConfig(mode="strict_native", **_STABILITY),
            max_abs_logprob_diff=bad,
            k3_kl=0.0,
        )
    with pytest.raises(StabilityError):
        check_drift(
            StabilityConfig(mode="strict_native", **_STABILITY),
            max_abs_logprob_diff=0.0,
            k3_kl=bad,
        )


def test_check_drift_rejects_finite_values_above_thresholds():
    config = StabilityConfig(mode="strict_native", **_STABILITY)
    with pytest.raises(StabilityError):
        check_drift(config, max_abs_logprob_diff=0.100001, k3_kl=0.0)
    with pytest.raises(StabilityError):
        check_drift(config, max_abs_logprob_diff=0.0, k3_kl=0.050001)


def test_check_drift_accepts_measurements_within_thresholds():
    config = StabilityConfig(mode="strict_native", **_STABILITY)
    assert check_drift(config, max_abs_logprob_diff=0.0, k3_kl=0.0) is None
    # Threshold boundary is inclusive.
    assert check_drift(config, max_abs_logprob_diff=0.1, k3_kl=0.05) is None


def test_run_replay_rejects_non_rollout_group_records_loudly():
    # Manager-level validation fires before the controller is touched:
    # StabilityError (not TypeError), no latch, zero service calls.
    services = _services({})
    config = StabilityConfig(mode="replay_rollout", **_STABILITY)
    manager = StabilityManager(config=config, controller=_controller(services))

    with pytest.raises(StabilityError, match="RolloutGroup"):
        _run(manager.run_replay([object()]))

    assert services.events == []
    # The controller itself was never involved, so the run is not latched:
    # a valid replay still commits afterwards.
    saved_group = _group(
        "s1",
        "saved-g1",
        rewards=(1.0, 0.0),
        policy_version=0,
        token_ids=((91, 17), (92, 18)),
    )
    result = _run(manager.run_replay((saved_group,)))
    assert result.state is RunState.COMMITTED
    assert result.committed_version == 1
