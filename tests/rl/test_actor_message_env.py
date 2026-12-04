"""Contracts for the rollout-side MessageEnv adapter over a session client.

``ActorMessageEnv`` adapts the injected environment-session client back to
the pure ``MessageEnv`` protocol: one ``bind_session`` pins the sibling root
request ID, every call forwards that same ID, remote ``EnvRemoteError``
envelopes are restored locally as ``ValueError``/``RuntimeError`` (never
relying on the remote exception wrapper), and a local close latch keeps the
remote close at-most-once. The adapter contains no Monarch import.

RED until ``titaninfra.rl.environments.actor`` lands: the module import lives
inside ``_adapter``/``_remote_error`` so every test fails as a missing-module
failure instead of a collection error.
"""

from __future__ import annotations

import asyncio
import dataclasses

import pytest

from titaninfra.rl.environments.message import EnvInit, EnvStep
from titaninfra.rl.types import Sample


def _sample():
    return Sample(
        sample_id="sample-1",
        messages=({"role": "user", "content": "hi"},),
    )


def _adapter(client):
    from titaninfra.rl.environments.actor import ActorMessageEnv

    return ActorMessageEnv(client)


def _remote_error(**kwargs):
    from titaninfra.rl.environments.actor import EnvRemoteError

    return EnvRemoteError(**kwargs)


class _FakeClient:
    """In-memory session-client double recording every call."""

    def __init__(self):
        self.start_calls = []
        self.step_calls = []
        self.close_calls = []
        self.start_result = None
        self.step_result = None
        self.close_result = None

    async def start_session(self, session_id, env_input):
        self.start_calls.append((session_id, env_input))
        if self.start_result is not None:
            return self.start_result
        return EnvInit(messages=env_input.messages)

    async def step_session(self, session_id, assistant_message):
        self.step_calls.append((session_id, assistant_message))
        if self.step_result is not None:
            return self.step_result
        return EnvStep(done=False)

    async def close_session(self, session_id):
        self.close_calls.append(session_id)
        return self.close_result


def test_env_remote_error_is_a_frozen_value_dataclass():
    error = _remote_error(kind="value_error", type_name="ValueError", message="bad sample")
    assert error.kind == "value_error"
    assert error.type_name == "ValueError"
    assert error.message == "bad sample"
    assert error == _remote_error(kind="value_error", type_name="ValueError", message="bad sample")
    with pytest.raises(dataclasses.FrozenInstanceError):
        error.message = "mutated"


def test_init_before_bind_session_fails_loudly_and_calls_nothing():
    async def exercise():
        client = _FakeClient()
        adapter = _adapter(client)
        with pytest.raises(RuntimeError, match="bind_session"):
            await adapter.init(_sample())
        assert client.start_calls == []
        assert client.step_calls == []
        assert client.close_calls == []

    asyncio.run(exercise())


def test_bind_session_validates_the_id_and_rejects_rebinding():
    client = _FakeClient()
    adapter = _adapter(client)
    for bad in ("", None, 123, b"req-1"):
        with pytest.raises(ValueError):
            adapter.bind_session(bad)
    adapter.bind_session("req-1")
    with pytest.raises(RuntimeError, match="req-1"):
        adapter.bind_session("req-1")
    with pytest.raises(RuntimeError, match="req-2"):
        adapter.bind_session("req-2")


def test_one_bound_session_is_used_for_every_call():
    async def exercise():
        client = _FakeClient()
        adapter = _adapter(client)
        adapter.bind_session("req-1")

        init = await adapter.init(_sample())
        assert isinstance(init, EnvInit)
        first = await adapter.step({"role": "assistant", "content": "a1"})
        assert isinstance(first, EnvStep)
        second = await adapter.step({"role": "assistant", "content": "a2"})
        assert isinstance(second, EnvStep)
        assert await adapter.close() is None

        assert client.start_calls == [("req-1", _sample())]
        assert client.step_calls == [
            ("req-1", {"role": "assistant", "content": "a1"}),
            ("req-1", {"role": "assistant", "content": "a2"}),
        ]
        assert client.close_calls == ["req-1"]

    asyncio.run(exercise())


def test_value_error_envelopes_restore_value_error_on_init_and_step():
    async def exercise():
        client = _FakeClient()
        adapter = _adapter(client)
        adapter.bind_session("req-1")

        client.start_result = _remote_error(
            kind="value_error", type_name="ValueError", message="bad sample"
        )
        with pytest.raises(ValueError, match="bad sample"):
            await adapter.init(_sample())

        client.start_result = None
        await adapter.init(_sample())
        client.step_result = _remote_error(
            kind="value_error", type_name="ValueError", message="environment is closed"
        )
        with pytest.raises(ValueError, match="environment is closed"):
            await adapter.step({"role": "assistant", "content": "a1"})

    asyncio.run(exercise())


def test_generic_envelopes_restore_runtime_error_with_the_remote_type_name():
    async def exercise():
        client = _FakeClient()
        adapter = _adapter(client)
        adapter.bind_session("req-1")

        client.start_result = _remote_error(
            kind="error", type_name="TypeError", message="init must return EnvInit"
        )
        with pytest.raises(RuntimeError, match="^TypeError: init must return EnvInit$"):
            await adapter.init(_sample())

        client.start_result = None
        await adapter.init(_sample())
        client.step_result = _remote_error(
            kind="error", type_name="RuntimeError", message="tool blew up"
        )
        with pytest.raises(RuntimeError, match="^RuntimeError: tool blew up$"):
            await adapter.step({"role": "assistant", "content": "a1"})

    asyncio.run(exercise())


def test_close_calls_the_remote_close_exactly_once():
    async def exercise():
        client = _FakeClient()
        adapter = _adapter(client)
        adapter.bind_session("req-1")
        await adapter.init(_sample())

        assert await adapter.close() is None
        assert await adapter.close() is None
        assert client.close_calls == ["req-1"]

    asyncio.run(exercise())


def test_close_latch_holds_when_the_remote_close_fails():
    async def exercise():
        client = _FakeClient()
        adapter = _adapter(client)
        adapter.bind_session("req-1")
        await adapter.init(_sample())

        client.close_result = _remote_error(
            kind="error", type_name="RuntimeError", message="stuck close"
        )
        with pytest.raises(RuntimeError, match="^RuntimeError: stuck close$"):
            await adapter.close()
        # The latch is already set: a second close neither re-calls the
        # remote nor re-raises.
        assert await adapter.close() is None
        assert client.close_calls == ["req-1"]

    asyncio.run(exercise())


def test_close_value_error_envelope_restores_value_error():
    async def exercise():
        client = _FakeClient()
        adapter = _adapter(client)
        adapter.bind_session("req-1")
        await adapter.init(_sample())

        client.close_result = _remote_error(
            kind="value_error", type_name="ValueError", message="close blew up"
        )
        with pytest.raises(ValueError, match="close blew up"):
            await adapter.close()
        assert client.close_calls == ["req-1"]

    asyncio.run(exercise())


def test_close_before_bind_is_a_quiet_noop():
    async def exercise():
        client = _FakeClient()
        adapter = _adapter(client)
        assert await adapter.close() is None
        assert client.close_calls == []

    asyncio.run(exercise())


def test_inline_and_actor_if_environments_receive_the_same_task():
    """The IF message env behaves identically inline and behind the actor
    session adapter: same init messages, the same follow-up sequence and the
    same terminal step for the same sample."""
    from titaninfra.rl.gym import IFMessageEnv, if_gym_dataset, make_if_environment

    sample = if_gym_dataset(source="builtin_multi", split="train", size=1, seed=0)[0]

    class _InProcessSessionClient:
        """Session-client double delegating to a real inline IFMessageEnv."""

        def __init__(self):
            self._env = make_if_environment()

        async def start_session(self, session_id, env_input):
            return await self._env.init(env_input)

        async def step_session(self, session_id, assistant_message):
            return await self._env.step(assistant_message)

        async def close_session(self, session_id):
            await self._env.close()

    async def exercise():
        inline = IFMessageEnv()
        actor = _adapter(_InProcessSessionClient())
        actor.bind_session("req-if-1")

        inline_init = await inline.init(sample)
        actor_init = await actor.init(sample)
        assert actor_init == inline_init
        assert actor_init.messages == tuple(sample.messages)

        step = None
        for index in range(3):
            message = {"role": "assistant", "content": f"answer {index}"}
            inline_step = await inline.step(message)
            actor_step = await actor.step(message)
            assert actor_step == inline_step
            step = inline_step
        assert step is not None
        assert step.done is True
        assert step.messages == ()

        await inline.close()
        assert await actor.close() is None

    asyncio.run(exercise())
