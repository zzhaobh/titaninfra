"""CPU-only checks for the rollout side of a vector environment lease."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from titaninfra.config import GRPOConfig, VectorEnvironmentConfig
from titaninfra.rl.environments.actor import EnvRemoteError, VectorActorMessageEnv
from titaninfra.rl.environments.message import EnvInit, EnvStep
from titaninfra.rl.scheduling.controller import SyncController
from titaninfra.rl.services.rollout import RolloutService
from titaninfra.rl.types import BridgeAction, Completion, RolloutStatus, Sample, SessionScore

INITIAL = "a" * 64
FINAL = "b" * 64
SAMPLE = Sample("scene", ({"role": "user", "content": "task"},))
ACTION = {"role": "assistant", "content": "[1]"}


class _Sessions:
    def __init__(self):
        self.events = []
        self.digest = INITIAL
        self.observation = "o"
        self.bad_score = {}
        self.failure = None

    async def start_session(self, sid, sample, version, lease):
        self.events.append(("start", sid, version, lease))
        return EnvInit(
            (*sample.messages, {"role": "user", "content": self.observation}),
            initial_state_digest=self.digest,
        )

    async def step_session(self, sid, message, lease, turn):
        self.events.append(("step", sid, lease, turn))
        if self.failure is not None:
            if isinstance(self.failure, Exception):
                raise self.failure
            return self.failure
        return EnvStep(done=True)

    async def score_session(self, sid, version, lease, turn):
        self.events.append(("score", sid, version, lease, turn))
        receipt = SessionScore(
            sid,
            SAMPLE.sample_id,
            version,
            turn,
            0.5,
            FINAL,
            physical_steps=turn,
            initial_state_digest=self.digest,
        )
        return replace(receipt, **self.bad_score)

    async def close_session(self, sid, lease):
        self.events.append(("close", sid, lease))


class _Renderer:
    def render_prompt(self, messages):
        return tuple(ord(c) for item in messages for c in item["content"])

    def render(self, messages):
        return SimpleNamespace(token_ids=self.render_prompt(messages))

    def parse_completion(self, token_ids, finish_reason):
        return SimpleNamespace(content=ACTION["content"])

    def bridge(self, prompt_ids, token_ids, messages, *, allow_full_render):
        prefix = (*prompt_ids, *token_ids)
        return SimpleNamespace(
            action=BridgeAction.EXTEND, prefix_len=len(prefix), prompt=SimpleNamespace(token_ids=(*prefix, 11))
        )


class _Generator:
    def __init__(self):
        self.prompts = []

    async def generate(self, request_id, token_ids):
        self.prompts.append(token_ids)
        return Completion((71,), (-0.3,), "stop", 1, ACTION, request_id)


def _controller(service):
    algorithm = GRPOConfig(
        group_size=2, num_prompts_per_step=1, clip_epsilon=0.2, kl_coef=0.0,
        normalize_advantage=True, advantage_epsilon=1e-6,
    )
    return SyncController(service, None, None, algorithm)


def _service(client, *, limit=10, timeout=None, context=128):
    config = VectorEnvironmentConfig(
        dataset="titaninfra.config:ArithmeticDatasetConfig",
        factory="tests.rl.test_vector_actor:_unexpected_factory",
        num_envs_per_worker=1,
        max_context_tokens=context,
        timeout_seconds=timeout,
    )
    return RolloutService(
        _Renderer(),
        _Generator(),
        config=config,
        environment_factory=lambda: VectorActorMessageEnv(client),
        max_prompt_tokens=limit,
        max_concurrent_rollouts=1,
    )


def _unexpected_factory(device, capacity):
    raise AssertionError("the rollout worker must never initialize a simulator")


def test_vector_rollout_renders_reset_binds_real_version_and_scores_before_close():
    async def exercise():
        client = _Sessions()
        service = _service(client)
        result = await service.run_group(SAMPLE, "g1", 2, policy_version=1)
        assert service._generator.prompts == [tuple(map(ord, "tasko"))] * 2
        assert len(client.events) == 8
        for i, rollout in enumerate(result.rollouts):
            sid = f"g1-{i}-{i + 1}"
            lease = client.events[i * 4][-1]
            assert client.events[i * 4 : (i + 1) * 4] == [
                ("start", sid, 1, lease),
                ("step", sid, lease, 1),
                ("score", sid, 1, lease, 1),
                ("close", sid, lease),
            ]
            assert rollout.status is RolloutStatus.COMPLETED and rollout.reward.reward == 0.5
            assert rollout.environment_score == SessionScore(
                sid, "scene", 1, 1, 0.5, FINAL, physical_steps=1, initial_state_digest=INITIAL
            )
            assert rollout.turns[0].prompt_token_ids == service._generator.prompts[i]
        assert client.events[0][-1] != client.events[4][-1]

    asyncio.run(asyncio.wait_for(exercise(), timeout=5))


def test_first_observation_over_prompt_budget_closes_without_generation_or_score():
    async def exercise():
        client = _Sessions()
        service = _service(client, limit=4)
        result = await service.run_group(SAMPLE, "g1", 1, policy_version=1)
        assert result.rollouts[0].status is RolloutStatus.FIRST_PROMPT_TOO_LONG
        assert [event[0] for event in client.events] == ["start", "close"]
        assert not service._generator.prompts and result.rollouts[0].reward is None

    asyncio.run(asyncio.wait_for(exercise(), timeout=5))


@pytest.mark.parametrize("field", ["digest", "observation"])
def test_group_with_inconsistent_reset_is_ineligible_even_with_one_slot(field):
    async def exercise():
        class Changed(_Sessions):
            async def start_session(self, *args):
                if self.events:
                    setattr(self, field, "c" * 64 if field == "digest" else "other")
                return await super().start_session(*args)

        group = await _service(Changed()).run_group(SAMPLE, "g", 2, 1)
        assert all(
            r.reward is None and r.environment_score is None and r.status is RolloutStatus.ERROR_INFRA
            for r in group.rollouts
        )

    asyncio.run(asyncio.wait_for(exercise(), timeout=5))


@pytest.mark.parametrize(
    "bad",
    [
        {"sample_id": "other"},
        {"session_id": "other"},
        {"policy_version": True},
        {"turn_count": True},
        {"policy_version": 2},
        {"turn_count": 2},
        {"state_digest": " "},
        {"state_digest": "g" * 64},
        {"state_digest": "F" * 64},
        {"state_digest": FINAL[:-1]},
        {"state_digest": FINAL + "0"},
        {"state_digest": 1},
        {"score": float("nan")},
        {"score": True},
        {"physical_steps": True},
        {"physical_steps": 2},
        {"physical_steps": None},
        {"initial_state_digest": "different"},
        {"initial_state_digest": "c" * 64},
        {"initial_state_digest": None},
    ],
)
def test_malformed_score_receipts_never_become_training_rewards(bad):
    async def exercise():
        client = _Sessions()
        client.bad_score = bad
        result = await _service(client).run_group(SAMPLE, "g", 1, 1)
        (rollout,) = result.rollouts
        assert rollout.status is RolloutStatus.ERROR_INFRA and rollout.reward is None
        assert rollout.environment_score is None
        assert [event[0] for event in client.events] == ["start", "step", "score", "close"]

    asyncio.run(asyncio.wait_for(exercise(), timeout=5))


@pytest.mark.parametrize("failure", [OSError("worker lost"), EnvRemoteError("value_error", "ValueError", "private")])
def test_worker_failure_closes_without_reward_or_private_text(failure):
    async def exercise():
        client = _Sessions()
        client.failure = failure
        (r,) = (await _service(client).run_group(SAMPLE, "g", 1, 1)).rollouts
        assert r.status is RolloutStatus.ERROR_INFRA and r.reward is None and "private" not in r.infra_error
        assert [event[0] for event in client.events] == ["start", "step", "close"]

    asyncio.run(asyncio.wait_for(exercise(), timeout=5))


def test_vector_timeout_during_reset_does_not_publish_or_score():
    async def exercise():
        class Parked(_Sessions):
            async def start_session(self, *args):
                await super().start_session(*args)
                await asyncio.Event().wait()

        client = Parked()
        (r,) = (await _service(client, timeout=0.05).run_group(SAMPLE, "g", 1, 1)).rollouts
        assert r.status is RolloutStatus.ERROR_INFRA and r.reward is None
        assert [event[0] for event in client.events] == ["start", "close"]

    asyncio.run(asyncio.wait_for(exercise(), timeout=5))


def test_close_invalidates_late_reply_and_concurrent_step_cannot_advance_turn():
    async def exercise():
        entered, release = asyncio.Event(), asyncio.Event()

        class Delayed(_Sessions):
            async def step_session(self, *args):
                entered.set()
                await release.wait()
                return await super().step_session(*args)

        client = Delayed()
        env = VectorActorMessageEnv(client)
        with pytest.raises(ValueError, match="policy_version"):
            env.bind_session("s", True)
        env.bind_session("s", 3)
        await env.init(SAMPLE)
        task = asyncio.create_task(env.step(ACTION))
        await entered.wait()
        with pytest.raises(RuntimeError, match="idle"):
            await env.step(ACTION)
        await env.close()
        await env.close()
        release.set()
        with pytest.raises(RuntimeError, match="late"):
            await task
        assert [event[0] for event in client.events].count("close") == 1
        with pytest.raises(RuntimeError):
            await env.score_session("s", 3)

    asyncio.run(asyncio.wait_for(exercise(), timeout=5))


def test_turns_increment_only_after_success_and_score_cannot_be_replayed():
    async def exercise():
        class Continuing(_Sessions):
            async def step_session(self, *args):
                result = await super().step_session(*args)
                return replace(result, done=args[-1] == 2)

        client = Continuing()
        env = VectorActorMessageEnv(client)
        env.bind_session("s", 5)
        await env.init(SAMPLE)
        await env.step(ACTION)
        await env.step(ACTION)
        with pytest.raises(RuntimeError, match="identity"):
            await env.score_session("s", 6)
        assert (await env.score_session("s", 5)).turn_count == 2
        with pytest.raises(RuntimeError):
            await env.score_session("s", 5)
        await env.close()
        assert [event[-1] for event in client.events if event[0] == "step"] == [1, 2]

    asyncio.run(asyncio.wait_for(exercise(), timeout=5))


def test_cancellation_during_close_waits_for_release_without_rescoring():
    async def exercise():
        closing, release = asyncio.Event(), asyncio.Event()

        class Draining(_Sessions):
            async def close_session(self, *args):
                closing.set()
                await release.wait()
                await super().close_session(*args)

        client = Draining()
        task = asyncio.create_task(_service(client).run_group(SAMPLE, "g", 1, 1))
        await closing.wait()
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert [entry[0] for entry in client.events] == ["start", "step", "score", "close"]

    asyncio.run(asyncio.wait_for(exercise(), timeout=5))


def test_failed_sibling_removes_all_group_rewards():
    async def exercise():
        class Missing(_Sessions):
            async def score_session(self, sid, version, lease, turn):
                receipt = await super().score_session(sid, version, lease, turn)
                return replace(receipt, sample_id="wrong") if sid == "g-1-2" else receipt

        client = Missing()
        service = _service(client)
        group = await service.run_group(SAMPLE, "g", 2, 1)
        assert all(
            r.status is RolloutStatus.ERROR_INFRA and r.reward is None and r.environment_score is None
            for r in group.rollouts
        )
        assert [r.infra_error for r in group.rollouts] == [None, "invalid session score receipt"]
        failure = _controller(service)._infra_failure([group], include_groups=False)
        assert failure and "invalid session score receipt in 'g' sibling 1" in failure.error

    asyncio.run(asyncio.wait_for(exercise(), timeout=5))


def test_cancelled_reset_cannot_resurrect_from_a_transport_that_returns_anyway():
    async def exercise():
        entered = asyncio.Event()

        class Suppressed(_Sessions):
            async def start_session(self, *args):
                entered.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    return await super().start_session(*args)

        client = Suppressed()
        service = _service(client)
        task = asyncio.create_task(service.run_group(SAMPLE, "g", 1, 1))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not service._generator.prompts
        assert [event[0] for event in client.events] == ["start", "close"]

    asyncio.run(asyncio.wait_for(exercise(), timeout=5))


@pytest.mark.parametrize("digest", [None, "", "x" * 64, "A" * 64, INITIAL[:-1], INITIAL + "0"])
def test_bad_reset_digest_prevents_generation(digest):
    async def exercise():
        client = _Sessions()
        client.digest = digest
        service = _service(client)
        (result,) = (await service.run_group(SAMPLE, "g", 1, 1)).rollouts
        assert result.status is RolloutStatus.ERROR_INFRA and not service._generator.prompts
        assert [event[0] for event in client.events] == ["start", "close"]

    asyncio.run(asyncio.wait_for(exercise(), timeout=5))


@pytest.mark.parametrize("turn", [1, 2])
@pytest.mark.parametrize("reason", ["length", "parse_error", "bad_action"])
def test_unexecuted_action_preserves_turns_and_excludes_group_without_infra_failure(reason, turn):
    async def exercise():
        class Invalid(_Sessions):
            async def step_session(self, sid, message, lease, number):
                result = await super().step_session(sid, message, lease, number)
                if sid == "g-1-2":
                    if number < turn:
                        return EnvStep(({"role": "user", "content": "next"},), user_query=False)
                    assert reason == "bad_action"
                    return EnvStep(done=True, status=RolloutStatus.ERROR_PARSE)
                return result

        class Generator(_Generator):
            async def generate(self, request_id, token_ids):
                completion = await super().generate(request_id, token_ids)
                if request_id == f"g-1-2-turn-{turn - 1}" and reason != "bad_action":
                    return replace(completion, finish_reason=reason)
                return completion

        client = Invalid()
        service = _service(client)
        service._generator = Generator()
        group = await service.run_group(SAMPLE, "g", 2, 1)
        accepted, rejected = group.rollouts
        assert accepted.status is RolloutStatus.COMPLETED
        expected = RolloutStatus.TRUNCATED_MAX_LENGTH if reason == "length" else RolloutStatus.ERROR_PARSE
        assert rejected.status is expected and len(rejected.turns) == turn
        assert all(r.reward is None and r.environment_score is None and r.infra_error is None for r in group.rollouts)
        events = [e[0] for e in client.events if e[1] == "g-1-2"]
        assert events == ["start", *(["step"] * (turn - 1 + (reason == "bad_action"))), "close"]
        controller = _controller(service)
        assert controller._infra_failure([group], include_groups=False, abort_on_partial=True) is None
        selection = controller._classify([group])
        assert not selection.admitted and selection.excluded == 2
        assert selection.excluded_by_reason["length"] == int(reason == "length")
        assert selection.excluded_by_reason["group_missing_reward"] == 2 - int(reason == "length")

    asyncio.run(asyncio.wait_for(exercise(), timeout=5))


@pytest.mark.parametrize("context", [4, 5])
def test_context_overflow_before_generation_or_after_one_step_never_requests_score(context):
    async def exercise():
        class Continuing(_Sessions):
            async def step_session(self, *args):
                await super().step_session(*args)
                return EnvStep(({"role": "user", "content": "next"},), user_query=False)

        client = Continuing()
        service = _service(client, context=context)
        group = await service.run_group(SAMPLE, "g", 2, 1)
        expected = RolloutStatus.FIRST_PROMPT_TOO_LONG if context == 4 else RolloutStatus.TRUNCATED_PROMPT_TOO_LONG
        events = ["start", "close"] if context == 4 else ["start", "step", "close"]
        assert [e[0] for e in client.events] == events * 2
        assert all(r.status is expected and r.reward is None and len(r.turns) == context - 4 for r in group.rollouts)
        controller = _controller(service)
        assert controller._infra_failure([group], include_groups=False) is None
        assert controller._classify([group]).excluded == 2

    asyncio.run(asyncio.wait_for(exercise(), timeout=5))


@pytest.mark.parametrize("cancel", [False, True])
def test_vector_close_has_bounded_wait_but_leaves_the_remote_slot_draining(cancel):
    async def exercise():
        entered, release, drained = asyncio.Event(), asyncio.Event(), asyncio.Event()

        class Stalled(_Sessions):
            async def close_session(self, *args):
                entered.set()
                await release.wait()
                await super().close_session(*args)
                drained.set()

        client = Stalled()
        session = VectorActorMessageEnv(client)
        session.bind_session("s", 1, timeout_seconds=0.05)
        await session.init(SAMPLE)
        closing = asyncio.create_task(session.close())
        await entered.wait()
        if cancel:
            closing.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
            await closing
        assert not drained.is_set()
        with pytest.raises(RuntimeError):
            await session.step(ACTION)
        release.set()
        await drained.wait()
        await session.close()
        assert [event[0] for event in client.events] == ["start", "close"]

    asyncio.run(asyncio.wait_for(exercise(), timeout=5))


def test_cancellation_of_reset_survives_a_stalled_cleanup_rpc():
    async def exercise():
        entered, release, drained = asyncio.Event(), asyncio.Event(), asyncio.Event()

        class Stalled(_Sessions):
            async def start_session(self, *args):
                entered.set()
                await asyncio.Event().wait()

            async def close_session(self, *args):
                await release.wait()
                drained.set()

        service = _service(Stalled(), timeout=0.05)
        pending = asyncio.create_task(service.run_group(SAMPLE, "g", 1, 1))
        await entered.wait()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert not service._generator.prompts and not drained.is_set()
        release.set()
        await drained.wait()

    asyncio.run(asyncio.wait_for(exercise(), timeout=5))
