"""Bounded vector sessions owned by one actor loop and one simulator thread."""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from inspect import iscoroutinefunction
from typing import Self

from titaninfra.rl.environments.actor import EnvRemoteError
from titaninfra.rl.environments.message import EnvInit, EnvStep, Message
from titaninfra.rl.environments.vector import (
    ActionBatch,
    ObservationBatch,
    ResetBatch,
    TransitionBatch,
    VectorEnv,
    validate_reset,
    validate_step,
)
from titaninfra.rl.types import RolloutStatus, Sample, SessionScore

__all__ = ["VectorEnvironmentService"]


def _error(reason: str) -> EnvRemoteError:
    # The client treats a rejected operation as infrastructure failure. Keep simulator exceptions private.
    return EnvRemoteError(kind="value_error", type_name="ValueError", message=reason)


def _identifier(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _action(message: Message) -> tuple[float, ...]:
    raw = message.get("content") if isinstance(message, Mapping) else None
    if not isinstance(raw, str):
        raise ValueError
    values = json.loads(raw)
    if not isinstance(values, list) or not values or any(type(x) not in (int, float) for x in values):
        raise ValueError
    action = tuple(map(float, values))
    if not all(map(math.isfinite, action)):
        raise ValueError
    return action


@dataclass(slots=True, eq=False)
class _Session:
    session_id: str
    lease_id: str
    sample_id: str
    seed: int
    version: int
    closed: asyncio.Future[None]
    pending: asyncio.Future[EnvInit | EnvStep | EnvRemoteError] | None = None
    slot: int = -1
    turn: int = -1
    physical_steps: int = 0
    initial_state_digest: str = ""
    score: float = 0.0
    digest: str = ""
    done: bool = False
    scored: bool = False
    closing: bool = False
    in_flight: bool = False
    messages: tuple[Message, ...] = ()


@dataclass(frozen=True, slots=True)
class _Request:
    session: _Session
    generation: int
    turn: int
    action: tuple[float, ...]
    deadline: float


class VectorEnvironmentService:
    """Keep all slot mutations on the actor loop. Only the engine thread touches the simulator.

    Each live slot permits one operation at a time. Bound pending sessions
    by the rollout fan-out even when a group is larger than the simulator.
    """

    def __init__(self, engine: VectorEnv, *, capacity: int, batch_wait_seconds: float) -> None:
        self._initialize(lambda: engine, capacity, batch_wait_seconds, capacity)

    @classmethod
    def from_factory(
        cls,
        factory: Callable[[str, int], VectorEnv],
        *,
        device: str,
        capacity: int,
        batch_wait_seconds: float,
        max_waiting: int | None = None,
    ) -> Self:
        """Call after binding the actor's device so construction and simulation share a thread."""
        service = cls.__new__(cls)
        service._initialize(
            lambda: factory(device, capacity),
            capacity,
            batch_wait_seconds,
            capacity if max_waiting is None else max_waiting,
        )
        return service

    def _initialize(self, build: Callable[[], VectorEnv], capacity: int, wait: float, max_waiting: int) -> None:
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        if type(max_waiting) is not int or max_waiting <= 0:
            raise ValueError("max_waiting must be a positive integer")
        if type(wait) not in (int, float) or not math.isfinite(wait) or wait < 0:
            raise ValueError("batch_wait_seconds must be finite and nonnegative")

        def create() -> tuple[VectorEnv, int | None]:
            engine = build()
            close = getattr(engine, "close", None)
            if not callable(close) or iscoroutinefunction(close):
                raise ValueError("Vector environment needs a synchronous close")
            try:
                operations = (getattr(engine, "reset", None), getattr(engine, "step", None))
                action_dim = getattr(engine, "action_dim", None)
                if action_dim is not None and (type(action_dim) is not int or action_dim <= 0):
                    raise ValueError("action_dim must be a positive integer")
                if getattr(engine, "supports_partial_steps", None) is not True or any(
                    not callable(op) or iscoroutinefunction(op) for op in operations
                ):
                    raise ValueError("Vector environment must support synchronous partial steps")
            except (Exception, asyncio.CancelledError):
                close()
                raise
            return engine, action_dim

        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vector-env")
        try:
            self._engine, self._action_dim = self._pool.submit(create).result()
        except (Exception, asyncio.CancelledError):
            self._pool.shutdown()
            raise ValueError("Vector environment initialization failed or partial steps unsupported") from None
        self._wait = wait
        self._capacity = capacity
        self._max_waiting = max_waiting
        self._generation = [0] * capacity
        self._free = deque(range(capacity))
        self._sessions: dict[str, _Session] = {}
        self._waiting: deque[_Session] = deque()
        self._ready: dict[int, _Request] = {}
        self._timer: asyncio.TimerHandle | None = None
        self._busy = False
        self._shutdown: asyncio.Task[None] | None = None

    async def start_session(
        self, session_id: str, env_input: Sample, policy_version: int, lease_id: str
    ) -> EnvInit | EnvRemoteError:
        if self._shutdown is not None:
            return _error("Vector service closed")
        if not _identifier(session_id) or not _identifier(lease_id) or session_id in self._sessions:
            return _error("Invalid or duplicate vector session")
        if not isinstance(env_input, Sample) or not isinstance(env_input.metadata, Mapping):
            return _error("Invalid vector sample")
        seed = env_input.metadata.get("scene_seed", 0)
        if (
            not _identifier(env_input.sample_id)
            or type(seed) is not int
            or seed < 0
            or type(policy_version) is not int
            or policy_version < 0
        ):
            return _error("Invalid vector scene or version")
        if len(self._waiting) >= self._max_waiting:
            return _error("Vector session queue full")
        loop = asyncio.get_running_loop()
        session = _Session(
            session_id,
            lease_id,
            env_input.sample_id,
            seed,
            policy_version,
            loop.create_future(),
            messages=env_input.messages,
        )
        self._sessions[session_id] = session
        if self._free:
            self._assign(session)
        else:
            self._waiting.append(session)
        result = await self._receive(session)
        if isinstance(result, EnvStep):
            return _error("Unexpected vector reset result")
        return result

    def _assign(self, session: _Session) -> None:
        slot = self._free.popleft()
        self._generation[slot] += 1
        session.slot = slot
        self._enqueue(session, 0, ())

    def _lookup(self, session_id: str, lease_id: str) -> _Session | None:
        s = self._sessions.get(session_id) if _identifier(session_id) else None
        return s if s is not None and _identifier(lease_id) and s.lease_id == lease_id else None

    async def step_session(
        self, session_id: str, assistant_message: Message, lease_id: str, turn: int
    ) -> EnvStep | EnvRemoteError:
        s = self._lookup(session_id, lease_id)
        if (
            s is None
            or s.closing
            or s.pending is not None
            or s.done
            or s.scored
            or type(turn) is not int
            or turn < 1
            or turn != s.turn + 1
        ):
            return _error("Invalid vector session or turn")
        try:
            action = _action(assistant_message)
            if self._action_dim is not None and len(action) != self._action_dim:
                raise ValueError
        except (ValueError, OverflowError, RecursionError):
            # A malformed policy action never reaches the engine or earns
            # a score, including any accumulated reward from earlier turns.
            self._retire(s)
            return EnvStep(done=True, status=RolloutStatus.ERROR_PARSE)
        self._enqueue(s, turn, action)
        result = await self._receive(s)
        if isinstance(result, EnvInit):
            return _error("Unexpected vector step result")
        return result

    async def score_session(
        self, session_id: str, policy_version: int, lease_id: str, turn: int
    ) -> SessionScore | EnvRemoteError:
        s = self._lookup(session_id, lease_id)
        if (
            s is None
            or s.closing
            or s.pending is not None
            or s.scored
            or type(policy_version) is not int
            or policy_version != s.version
            or type(turn) is not int
            or turn < 1
            or turn != s.turn
        ):
            return _error("Invalid vector score request")
        # The rollout may stop at its own turn budget before the simulator terminates.
        s.scored = True
        return SessionScore(
            session_id,
            s.sample_id,
            s.version,
            s.turn,
            s.score,
            s.digest,
            physical_steps=s.physical_steps,
            initial_state_digest=s.initial_state_digest,
        )

    async def _receive(self, session: _Session) -> EnvInit | EnvStep | EnvRemoteError:
        future = session.pending = asyncio.get_running_loop().create_future()
        try:
            result = await asyncio.shield(future)
        except asyncio.CancelledError:
            self._retire(session)
            raise
        session.pending = None
        if not isinstance(result, EnvRemoteError) and (
            session.closing or self._sessions.get(session.session_id) is not session
        ):
            return _error("Vector session closed before reply")
        return result

    def _enqueue(self, session: _Session, turn: int, action: tuple[float, ...]) -> None:
        deadline = asyncio.get_running_loop().time() + self._wait
        self._ready[session.slot] = _Request(session, self._generation[session.slot], turn, action, deadline)
        self._schedule()

    def _schedule(self) -> None:
        if self._busy or self._shutdown is not None or not self._ready:
            return
        if self._timer is not None:
            if len(self._ready) < self._capacity:
                return
            self._timer.cancel()
        loop = asyncio.get_running_loop()
        deadline = next(iter(self._ready.values())).deadline
        self._timer = loop.call_at(loop.time() if len(self._ready) == self._capacity else deadline, self._dispatch)

    def _dispatch(self) -> None:
        self._timer = None
        if not self._ready or self._shutdown is not None:
            return
        # A reset has width zero. Different action dimensions cannot share a rectangular batch.
        width = len(next(iter(self._ready.values())).action)
        jobs = [job for job in self._ready.values() if len(job.action) == width]
        for job in jobs:
            del self._ready[job.session.slot]
            job.session.in_flight = True
        self._busy = True
        future = asyncio.get_running_loop().run_in_executor(self._pool, self._execute, jobs)
        future.add_done_callback(partial(self._complete, jobs))

    def _execute(self, jobs: list[_Request]) -> ObservationBatch | TransitionBatch | EnvRemoteError:
        slots = tuple(job.session.slot for job in jobs)
        try:
            if jobs[0].turn == 0:
                reset = ResetBatch(slots, tuple(j.session.sample_id for j in jobs), tuple(j.session.seed for j in jobs))
                initial = self._engine.reset(reset)
                validate_reset(reset, initial)
                return initial
            actions = ActionBatch(slots, tuple((j.action,) for j in jobs))
            transitions = self._engine.step(actions)
            validate_step(actions, transitions)
            return transitions
        except ValueError:
            return _error("Invalid vector batch or result")
        except TimeoutError:
            return EnvRemoteError("error", "TimeoutError", "Vector engine timed out")
        except (Exception, asyncio.CancelledError):
            return EnvRemoteError("error", "RuntimeError", "Vector engine call failed")

    def _complete(
        self, jobs: list[_Request], future: asyncio.Future[ObservationBatch | TransitionBatch | EnvRemoteError]
    ) -> None:
        response = None if future.cancelled() else future.result()
        for i, job in enumerate(jobs):
            s = job.session
            if self._sessions.get(s.session_id) is not s or job.generation != self._generation[s.slot]:
                continue
            s.in_flight = False
            if s.closing or response is None or s.turn + 1 != job.turn:
                self._retire(s)
                continue
            # A failed synchronous call may have changed all submitted slots.
            if isinstance(response, EnvRemoteError):
                self._retire(s, response)
                continue
            s.turn = job.turn
            s.digest = response.state_digests[i]
            observation = {"role": "user", "content": response.observations[i]}
            result: EnvInit | EnvStep
            if isinstance(response, ObservationBatch):
                s.initial_state_digest = s.digest
                result = EnvInit((*s.messages, observation), initial_state_digest=s.initial_state_digest)
                s.messages = ()
            else:
                s.physical_steps += response.executed_lengths[i]
                s.score += response.rewards[i]
                if not math.isfinite(s.score):
                    self._retire(s, _error("Non-finite vector score"))
                    continue
                s.done = response.terminated[i] or response.truncated[i]
                status = RolloutStatus.COMPLETED if s.done else None
                if response.truncated[i]:
                    status = RolloutStatus.TRUNCATED_MAX_TURNS
                result = EnvStep(() if s.done else (observation,), done=s.done, status=status, user_query=False)
            assert s.pending is not None
            s.pending.set_result(result)
        self._busy = False
        self._schedule()

    def _retire(self, s: _Session, error: EnvRemoteError | None = None) -> None:
        if self._sessions.get(s.session_id) is not s:
            return
        s.closing = True
        if s.in_flight:
            return
        del self._sessions[s.session_id]
        if s.slot < 0:
            self._waiting.remove(s)
        else:
            self._ready.pop(s.slot, None)
            self._free.append(s.slot)
        if s.pending is not None and not s.pending.done():
            s.pending.set_result(error or _error("Vector session closed"))
        s.closed.set_result(None)
        if self._shutdown is None and self._waiting and self._free:
            self._assign(self._waiting.popleft())

    async def close_session(self, session_id: str, lease_id: str) -> EnvRemoteError | None:
        if not _identifier(session_id) or not _identifier(lease_id):
            return _error("Invalid vector session")
        s = self._sessions.get(session_id)
        if s is None:
            return None
        if s.lease_id != lease_id:
            return _error("Stale vector lease")
        self._retire(s)
        await asyncio.shield(s.closed)
        return None

    async def close_all_sessions(self) -> int:
        if self._shutdown is not None:
            await asyncio.shield(self._shutdown)
            return 0
        outstanding = list(self._sessions.values())
        self._shutdown = asyncio.create_task(self._stop(outstanding))
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        for session in outstanding:
            self._retire(session)
        await asyncio.shield(self._shutdown)
        return len(outstanding)

    async def _stop(self, sessions: list[_Session]) -> None:
        for s in sessions:
            await s.closed
        try:
            await asyncio.get_running_loop().run_in_executor(self._pool, self._engine.close)
        except (Exception, asyncio.CancelledError):
            logging.getLogger(__name__).warning("Vector engine close failed")
        finally:
            self._pool.shutdown()
