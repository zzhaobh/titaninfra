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

from dataclasses import dataclass
from typing import Literal, Protocol

from titaninfra.rl.environments.message import EnvInit, EnvStep, Message
from titaninfra.rl.types import Sample

__all__ = [
    "ActorMessageEnv",
    "EnvRemoteError",
    "EnvironmentSessionClient",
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


def _raise_remote(error: EnvRemoteError) -> None:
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
