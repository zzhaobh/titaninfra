"""Rollout-side ``MessageEnv`` adapter over a remote environment-session client.

``ActorMessageEnv`` satisfies the pure :class:`~titaninfra.rl.environments.message.MessageEnv`
protocol while the actual environment lives behind an injected session client
(the Monarch wrapper provides the production client in a later task). One
adapter serves one sibling rollout: ``bind_session`` pins the sibling root
request ID exactly once and ``init``/``step``/``close`` all forward that same
session ID. Remote failures travel as :class:`EnvRemoteError` values and are
restored locally as ``ValueError`` or ``RuntimeError`` — the remote exception
wrapper's types are never trusted. ``close`` is idempotent through a local
latch, so the remote close runs at most once on every exit path. This module
has no Monarch, vLLM, TorchStore, torch or external-RL-framework imports.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from dataclasses import dataclass
from typing import Any, Literal, Never, Protocol
from uuid import uuid4

from titaninfra.rl.environments.message import EnvInit, EnvStep, Message
from titaninfra.rl.types import RolloutStatus, Sample, SessionScore

__all__ = [
    "ActorMessageEnv",
    "EnvRemoteError",
    "EnvironmentSessionClient",
    "VectorActorMessageEnv",
    "VectorSessionClient",
]


@dataclass(frozen=True, slots=True)
class EnvRemoteError:
    """One remote environment failure as a transport-safe value.

    ``kind`` selects the local restoration type: ``"value_error"`` becomes a
    ``ValueError`` carrying ``message`` (preserving the inline error paths
    that catch it, e.g. the message runner's ``ERROR_INFRA`` transition);
    ``"error"`` becomes a ``RuntimeError`` prefixed with ``type_name``.
    """

    kind: Literal["value_error", "error"]
    type_name: str
    message: str


def _raise_remote(error: EnvRemoteError) -> Never:
    if error.kind == "value_error":
        raise ValueError(error.message)
    raise RuntimeError(f"{error.type_name}: {error.message}")


class EnvironmentSessionClient(Protocol):
    """Session endpoints the adapter delegates to.

    The production implementation slices the environment actor; tests inject
    in-memory doubles. Every method returns its result or an
    :class:`EnvRemoteError` value — failures never cross as raised remote
    exception types.
    """

    async def start_session(
        self, session_id: str, env_input: Sample
    ) -> EnvInit | EnvRemoteError: ...

    async def step_session(
        self, session_id: str, assistant_message: Message
    ) -> EnvStep | EnvRemoteError: ...

    async def close_session(self, session_id: str) -> EnvRemoteError | None: ...


class ActorMessageEnv:
    """Adapt one bound remote environment session to the ``MessageEnv`` protocol.

    ``init`` before ``bind_session`` is a wiring bug and fails loudly with
    ``RuntimeError`` before any client call. ``close`` latches locally before
    delegating, so the remote close runs at most once — including when the
    first remote close itself fails — and a close before any bind is a quiet
    no-op (nothing was ever started remotely).
    """

    def __init__(self, client: EnvironmentSessionClient) -> None:
        self._client = client
        self._session_id: str | None = None
        self._close_started = False

    def bind_session(self, session_id: str) -> None:
        """Pin the sibling root request ID; exactly one bind per adapter."""
        if not isinstance(session_id, str) or not session_id:
            raise ValueError(
                f"session_id must be a nonempty string, got {session_id!r}"
            )
        if self._session_id is not None:
            raise RuntimeError(
                f"session already bound to {self._session_id!r}; "
                f"refusing to rebind {session_id!r}"
            )
        self._session_id = session_id

    async def init(self, env_input: Sample) -> EnvInit:
        session_id = self._require_session("init")
        result = await self._client.start_session(session_id, env_input)
        if isinstance(result, EnvRemoteError):
            _raise_remote(result)
        return result

    async def step(self, assistant_message: Message) -> EnvStep:
        session_id = self._require_session("step")
        result = await self._client.step_session(session_id, assistant_message)
        if isinstance(result, EnvRemoteError):
            _raise_remote(result)
        return result

    async def close(self) -> None:
        if self._close_started:
            return
        self._close_started = True
        session_id = self._session_id
        if session_id is None:
            return
        result = await self._client.close_session(session_id)
        if isinstance(result, EnvRemoteError):
            _raise_remote(result)

    def _require_session(self, operation: str) -> str:
        if self._session_id is None:
            raise RuntimeError(
                f"ActorMessageEnv.{operation} called before bind_session; "
                "the rollout worker must bind the sibling request id first"
            )
        return self._session_id


class VectorSessionClient(Protocol):
    """Dedicated simulator endpoints. A lease distinguishes reuse of a logical request ID."""

    async def start_session(
        self, session_id: str, env_input: Sample, policy_version: int, lease_id: str
    ) -> EnvInit | EnvRemoteError: ...

    async def step_session(
        self, session_id: str, assistant_message: Message, lease_id: str, turn: int
    ) -> EnvStep | EnvRemoteError: ...

    async def score_session(
        self, session_id: str, policy_version: int, lease_id: str, turn: int
    ) -> SessionScore | EnvRemoteError: ...

    async def close_session(self, session_id: str, lease_id: str) -> EnvRemoteError | None: ...


# A cancelled rollout no longer owns its tasks. Retain late start/close RPCs
# until they finish so a close arriving before registration cannot leak a slot.
_vector_cleanup: set[asyncio.Task[Any]] = set()


def _retain_vector_cleanup(task: asyncio.Task[Any]) -> None:
    def finished(done: asyncio.Task[Any]) -> None:
        _vector_cleanup.discard(done)
        if done.cancelled():
            return
        error = done.exception()
        if error is None and isinstance(done.result(), EnvRemoteError):
            error = done.result()
        if error is not None:
            # Never include arbitrary transport messages or simulator state.
            logging.getLogger(__name__).warning("Vector cleanup RPC failed (%s)", type(error).__name__)

    _vector_cleanup.add(task)
    task.add_done_callback(finished)


def _valid_digest(value: object) -> bool:
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


class VectorActorMessageEnv:
    """One sibling's private lease. Failed or cancelled calls can only be closed."""

    def __init__(self, client: VectorSessionClient, *, shutdown_timeout_seconds: float = 120.0) -> None:
        if not 0 < shutdown_timeout_seconds < math.inf:
            raise ValueError("vector shutdown timeout must be finite and positive")
        self._close_timeout = shutdown_timeout_seconds
        self._client = client
        self._session_id = ""
        self._policy_version = 0
        self._lease_id = uuid4().hex
        self._turn = 0
        self._state: Literal["new", "bound", "busy", "ready", "terminal", "rejected", "scored", "closed"] = "new"
        self.initial_state_digest: str | None = None

    def bind_session(self, session_id: str, policy_version: int, *, timeout_seconds: float | None = None) -> None:
        if self._state != "new":
            raise RuntimeError("vector session cannot be rebound")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a nonempty string")
        if type(policy_version) is not int or policy_version < 0:
            raise ValueError("policy_version must be a nonnegative integer")
        if timeout_seconds is not None:
            if not 0 < timeout_seconds < math.inf:
                raise ValueError("vector timeout must be finite and positive")
            self._close_timeout = min(self._close_timeout, timeout_seconds)
        self._session_id = session_id
        self._policy_version = policy_version
        self._state = "bound"

    def _check_reply(self, reply: object) -> None:
        # A close can race a delayed RPC. Never reopen the adapter from its late reply.
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise asyncio.CancelledError
        if self._state != "busy":
            raise RuntimeError("late vector environment reply")
        if isinstance(reply, EnvRemoteError):
            # A simulator error is never a negative model reward. Keep its text private.
            raise RuntimeError(f"vector environment failure ({reply.type_name})")

    async def init(self, env_input: Sample) -> EnvInit:
        if self._state != "bound":
            raise RuntimeError("vector init requires a newly bound session")
        self._state = "busy"
        result = await self._client.start_session(self._session_id, env_input, self._policy_version, self._lease_id)
        self._check_reply(result)
        if not isinstance(result, EnvInit):
            raise RuntimeError("invalid vector initialization")
        digest = result.initial_state_digest
        if not _valid_digest(digest):
            raise RuntimeError("invalid vector initial state digest")
        self.initial_state_digest = digest
        self._state = "ready"
        return result

    async def step(self, assistant_message: Message) -> EnvStep:
        if self._state != "ready":
            raise RuntimeError("vector step requires an idle, initialized session")
        self._state = "busy"
        turn = self._turn + 1
        result = await self._client.step_session(self._session_id, assistant_message, self._lease_id, turn)
        self._check_reply(result)
        if not isinstance(result, EnvStep):
            raise RuntimeError("invalid vector transition")
        if result.status is RolloutStatus.ERROR_PARSE:
            if not result.done:
                raise RuntimeError("invalid vector action rejection")
            self._state = "rejected"
            return result
        self._turn = turn
        self._state = "terminal" if result.done else "ready"
        return result

    async def score_session(self, session_id: str, policy_version: int) -> SessionScore:
        if self._state not in {"ready", "terminal"} or not self._turn:
            raise RuntimeError("vector score requires a completed step")
        if session_id != self._session_id or type(policy_version) is not int or policy_version != self._policy_version:
            raise RuntimeError("vector session identity mismatch")
        self._state = "busy"
        result = await self._client.score_session(session_id, policy_version, self._lease_id, self._turn)
        self._check_reply(result)
        if not isinstance(result, SessionScore):
            raise RuntimeError("missing vector session score")
        # The first vector contract executes exactly one physical step per action.
        if (
            type(result.physical_steps) is not int
            or result.physical_steps != self._turn
            or not _valid_digest(result.state_digest)
            or not _valid_digest(result.initial_state_digest)
            or result.initial_state_digest != self.initial_state_digest
        ):
            raise RuntimeError("invalid vector state digest or physical step count")
        self._state = "scored"
        # The common message runner checks the score against the actual sampled turns.
        return result

    async def close(self) -> None:
        previous, self._state = self._state, "closed"
        if previous in {"new", "bound", "closed"}:
            return
        # Let the service drain its in-flight slot even if the rollout is cancelled during close.
        closing = asyncio.create_task(self._client.close_session(self._session_id, self._lease_id))
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._close_timeout
        try:
            async with asyncio.timeout_at(deadline):
                result = await asyncio.shield(closing)
        except asyncio.CancelledError:
            # Preserve cancellation, but allow one bounded grace period for teardown.
            _retain_vector_cleanup(closing)
            await asyncio.wait({closing}, timeout=max(0.0, deadline - loop.time()))
            raise
        except TimeoutError:
            # The worker still owns its slot until the engine actually returns.
            _retain_vector_cleanup(closing)
            logging.getLogger(__name__).error("Vector session close timed out")
            # A grace timeout in a cancelled rollout's finally block must not
            # turn an external cancellation into a successful rollout result.
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise asyncio.CancelledError from None
            raise
        if isinstance(result, EnvRemoteError):
            raise RuntimeError(f"vector environment close failed ({result.type_name})")
