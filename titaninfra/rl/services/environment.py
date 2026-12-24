"""Pure per-session environment lifecycle behind the CPU environment actor.

:class:`EnvironmentSessionService` owns one independent ``MessageEnv`` per
session ID: a trusted factory builds a fresh environment per
:meth:`EnvironmentSessionService.start_session`, the registry admits a
session only after its ``init`` succeeded, and a per-session lock serializes
step and close so a rollout-side cancellation can never interleave a close
with a running step. Every environment failure travels as an
:class:`~titaninfra.rl.environments.actor.EnvRemoteError` value — callers
never depend on remote exception wrapper types.

Structured lifecycle events (``rl_env ready|started|stepped|closed|closed_all``)
are the evidence source for session/step closure. When session logging is
enabled, construction configures the service logger through the shared
:func:`~titaninfra.rl.services.worker_logging.configure_worker_logging` seam
(once per service, never at import), so the events reach the worker's stderr
exactly once while existing handler setups stay untouched. Cancellation of a
rollout-side await does not prove cancellation of the remote-side work; a
cancelled ``start_session`` still closes its partially created environment
exactly once (best-effort, cleanup errors logged and never masking the
cancellation) before the ``CancelledError`` propagates. In-flight session
state is not checkpointed or resumable. No Monarch, vLLM, TorchStore, torch or
external-RL-framework imports.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field

from titaninfra.monitoring.resources import observe_event, observed
from titaninfra.rl.environments.actor import EnvRemoteError
from titaninfra.rl.environments.message import EnvInit, EnvStep, Message, MessageEnv
from titaninfra.rl.services.worker_logging import configure_worker_logging
from titaninfra.rl.types import Sample

__all__ = ["EnvironmentSessionService"]

logger = logging.getLogger(__name__)


def _error_envelope(exc: Exception) -> EnvRemoteError:
    if isinstance(exc, TimeoutError):
        observe_event(event="environment", timeout_count=1, timeout_scope="environment_operation",
                      status="timeout", error_type=type(exc).__name__)
    kind = "value_error" if isinstance(exc, ValueError) else "error"
    return EnvRemoteError(kind=kind, type_name=type(exc).__name__, message=str(exc))


@dataclass(slots=True)
class _SessionState:
    env: MessageEnv
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    steps: int = 0


class EnvironmentSessionService:
    """Own independent per-session ``MessageEnv`` instances and their lifecycle.

    ``start_session``/``step_session``/``close_session`` return their result
    or an :class:`EnvRemoteError`; duplicate starts, unknown steps and
    step-after-close are ``value_error`` envelopes, unknown closes are a
    no-op, and ``close_all_sessions`` is the teardown sweep that logs close
    failures, continues clearing and returns the number of removed sessions.
    """

    def __init__(self, factory: Callable[[], MessageEnv], *, log_sessions: bool = True) -> None:
        if not callable(factory):
            raise TypeError(f"factory must be callable, got {type(factory).__name__}")
        self._factory = factory
        self._sessions: dict[str, _SessionState] = {}
        self._starting: set[str] = set()
        self._log_sessions = log_sessions
        if self._log_sessions:
            configure_worker_logging(logger)
            logger.info("rl_env ready pid=%d", os.getpid())

    @observed("env.start_session")
    async def start_session(
        self, session_id: str, env_input: Sample
    ) -> EnvInit | EnvRemoteError:
        """Build and initialize one session; register it only on success."""
        # The duplicate check and the starting placeholder run with no await
        # between them, so two concurrent starts of one ID cannot both pass.
        if session_id in self._sessions or session_id in self._starting:
            return EnvRemoteError(
                kind="value_error",
                type_name="ValueError",
                message=f"environment session {session_id!r} is already active",
            )
        self._starting.add(session_id)
        env: MessageEnv | None = None
        try:
            env = self._factory()
            result = await env.init(env_input)
        except asyncio.CancelledError:
            if env is not None:
                # Rollout-side cancellation is not proof the remote init
                # stopped: close the partial env exactly once as best-effort
                # cleanup (a cleanup failure is logged and never masks the
                # cancellation), then let the original CancelledError
                # propagate unchanged.
                await self._close_quietly(env, session_id, context="cancelled init cleanup")
            raise
        except Exception as exc:
            if env is not None:
                # The partially created env is closed exactly once; a cleanup
                # failure is logged and never masks the init error.
                await self._close_quietly(env, session_id, context="partial init cleanup")
            return _error_envelope(exc)
        finally:
            self._starting.discard(session_id)
        self._sessions[session_id] = _SessionState(env=env)
        if self._log_sessions:
            logger.info("rl_env started session=%s pid=%d", session_id, os.getpid())
        return result

    @observed("env.step_session")
    async def step_session(
        self, session_id: str, assistant_message: Message
    ) -> EnvStep | EnvRemoteError:
        """Delegate one transition under the session lock.

        The registry identity is revalidated inside the lock — a close pops
        the session before waiting on the same lock, so a step that raced it
        fails as unknown instead of touching a closed environment. The
        zero-based step event is recorded before the delegation, so the
        final ``closed`` count always equals the number of ``stepped``
        events. A failed step keeps the session registered for the runner's
        cleanup close.
        """
        state = self._sessions.get(session_id)
        if state is None:
            return EnvRemoteError(
                kind="value_error",
                type_name="ValueError",
                message=f"unknown environment session {session_id!r}",
            )
        async with state.lock:
            if self._sessions.get(session_id) is not state:
                return EnvRemoteError(
                    kind="value_error",
                    type_name="ValueError",
                    message=f"unknown environment session {session_id!r}",
                )
            if self._log_sessions:
                step_index = state.steps
                state.steps += 1
                logger.info(
                    "rl_env stepped session=%s step=%d pid=%d",
                    session_id,
                    step_index,
                    os.getpid(),
                )
            try:
                return await state.env.step(assistant_message)
            except Exception as exc:
                return _error_envelope(exc)

    @observed("env.close_session")
    async def close_session(self, session_id: str) -> EnvRemoteError | None:
        """Close one session; unknown IDs are an idempotent no-op.

        The session leaves the registry before the environment close runs,
        so a step racing the close fails as unknown instead of touching a
        half-closed environment. A close failure still returns its envelope
        (the inline error path is preserved) and emits no ``closed`` event.
        """
        state = self._sessions.pop(session_id, None)
        if state is None:
            return None
        async with state.lock:
            try:
                await state.env.close()
            except Exception as exc:
                return _error_envelope(exc)
        if self._log_sessions:
            logger.info(
                "rl_env closed session=%s steps=%d pid=%d",
                session_id,
                state.steps,
                os.getpid(),
            )
        return None

    async def close_all_sessions(self) -> int:
        """Teardown sweep: close and clear every remaining session.

        Individual close failures are logged and never stop the remaining
        cleanup — no trajectory remains to mask at teardown. Returns the
        number of sessions that were still registered (removed), which is
        zero after a clean run where every session closed normally.
        """
        remaining = len(self._sessions)
        states = list(self._sessions.items())
        self._sessions.clear()
        for session_id, state in states:
            try:
                async with state.lock:
                    await state.env.close()
            except Exception:
                logger.exception(
                    "rl_env close_all close failed session=%s", session_id
                )
        if self._log_sessions:
            logger.info("rl_env closed_all remaining=%d pid=%d", remaining, os.getpid())
        return remaining

    @staticmethod
    async def _close_quietly(env: MessageEnv, session_id: str, *, context: str) -> None:
        try:
            await env.close()
        except Exception:
            logger.exception(
                "rl_env %s close failed session=%s", context, session_id
            )
