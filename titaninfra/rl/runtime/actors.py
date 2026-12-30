"""Thin Monarch actors and vLLM server-subprocess ownership (P2 plan Task 4).

The actors here translate Monarch endpoint calls into method calls on
standalone services injected at construction. Fatal rollout policy failures
use an explicit reply so the caller can recover their exception type. They hold no reward, sampling,
loss, readiness or environment logic (design doc
``2026-11-28-rl-monarch-mvp-design.md`` §6.1/§6.3); every endpoint body is a
single ``await self._service.<method>(...)`` delegation. All async endpoints
are ``@concurrent_endpoint``.

The actor surfaces mirror the landed services exactly:

* ``TrainerActor`` follows ``titaninfra.rl.services.trainer.RLTrainerService``:
  ``initialize`` / ``train(groups, expected_version)`` /
  ``train_with_metrics(groups, expected_version)`` /
  ``publish_weights(version)`` / ``save_checkpoint`` / ``resume_state`` /
  ``release_unused_memory()`` / ``close``. The trainer owns the committed
  policy version; there is no ``get_policy_version`` endpoint.
* ``RolloutWorkerActor.run_group`` follows the controller seam
  ``run_group(sample, group_id, group_size, policy_version)`` used by
  ``titaninfra.rl.scheduling.controller.SyncController`` (the rollout service itself is
  Task 3 domain code, injected here as an object).
* ``GeneratorActor`` follows ``titaninfra.rl.services.generator.GeneratorService``
  (``start`` / ``generate`` / ``probe`` / ``pause`` / ``resume`` /
  ``verify_and_resume`` / ``hibernate`` / ``wake_for_publish`` /
  ``complete_wakeup`` / ``current_version`` / ``checksum`` / ``close``) and
  additionally owns a :class:`VLLMServerProcess`. ``start`` brings the server
  process up and only then commits the service's version-0 born evidence —
  if the born evidence fails, the ready server process is closed before the
  error propagates. ``close`` drains the service first, then terminates the
  subprocess, escalating to ``kill`` when the process does not exit within a
  grace window. Weight labeling is the trainer's single official
  ``publish_weights`` transaction, so the generator actor deliberately has no
  ``finish_update``.
* ``EnvironmentActor`` follows
  ``titaninfra.rl.services.environment.EnvironmentSessionService``
  (``device_binding`` / ``start_session`` / ``step_session`` / ``score_session`` / ``close_session`` /
  ``close_all_sessions`` / ``close``). Environment failures cross the
  boundary as ``EnvRemoteError`` values, never as raised remote exception
  types; ``close`` is idempotent and delegates to the ``close_all_sessions``
  teardown sweep. The rollout-side :class:`_EnvironmentClient` pins each
  session to one environment worker (explicit configured count, no mesh-shape
  guessing) and answers unknown sessions locally.

Every ``close`` is idempotent and its completion latch is set only after the
cleanup actually finished, so a cancelled close can be retried. A
:class:`VLLMServerProcess` manages only the subprocess (command, env, port):
it spawns exactly once per instance, polls readiness against the verified
0.33.1 dev-mode ``GET /weight_info`` endpoint, and fails fast when the owned
process exits before becoming ready (the readiness loop checks the process
after every probe and raises with the pid and exit code instead of polling
out the budget — an EngineCore dying on GPU OOM must not hold the other
training GPUs for minutes). On readiness timeout, early process exit (or
cancellation while waiting) it terminates the half-started server and enters
a fail-closed terminal state — a later ``start()`` raises instead of
returning as if the dead server were ready. It never imports ``vllm``.

Cancellation policy: no path swallows ``asyncio.CancelledError``; external
cancellation propagates out of ``start``/``close`` (after best-effort process
cleanup in ``start``).

Every actor constructor accepts either a built service (single-proc tests and
direct injection, unchanged from Task 4) or a **picklable service factory**
(the multi-rank spawn path used by ``titaninfra.rl.runtime.monarch``): the factory
crosses the process boundary as a spawn argument and each rank builds its own
service from it. A factory is recognized by a callable ``build()`` plus the
absence of the built service's lifecycle method (``initialize`` /
``run_group`` / ``start`` respectively) — the two shapes never collide. The
factory carries only picklable data (configs, paths, launch specs); nothing
that already holds an initialized engine, an ``asyncio.Lock`` or a subprocess
handle crosses the boundary. ``VLLMServerProcess`` therefore moves inside the
generator factory's ``build()`` and is created on the generator rank. The
rollout factory additionally receives the generator actor handle as a keyword
at spawn time (Monarch ships actor references out-of-band); the actor wraps it
in :class:`_GeneratorClient` before building the service.

Real Monarch mesh spawn and a real vLLM server binary are validated only by
the reserved remote cases in ``tests/rl/test_monarch_actors.py``; nothing here
claims distributed correctness from fakes.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import os
import signal
import time
import urllib.error
import urllib.request
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

import psutil
from monarch.actor import Actor, concurrent_endpoint

from titaninfra.rl.environments.actor import EnvRemoteError, _retain_vector_cleanup
from titaninfra.rl.errors import RolloutPolicyError, RolloutPolicyFailure
from titaninfra.rl.types import Completion

__all__ = [
    "EnvironmentActor",
    "GeneratorActor",
    "RolloutWorkerActor",
    "TrainerActor",
    "VLLMServerProcess",
    "VLLMServerProcessError",
]

_READINESS_PROBE_TIMEOUT_SECONDS = 2.0
_SLEEP_PROCESS_POLL_SECONDS = 0.5


def _is_service_factory(spec: Any, *, live_method: str) -> bool:
    """True when ``spec`` is a picklable service factory rather than a built service.

    Factories expose ``build()`` and never the built service's lifecycle
    method; every landed service has that method (``initialize`` on the
    trainer, ``run_group`` on the rollout worker, ``start`` on the
    generator), so the two construction shapes are unambiguous.
    """
    return callable(getattr(spec, "build", None)) and not callable(getattr(spec, live_method, None))


class _GeneratorClient:
    """Rollout-side generation seam over one actor or a replica sequence.

    Generation is sticky per session through the client's local
    :class:`~titaninfra.rl.services.generator_pool.GeneratorPool`:
    ``active_session_leases`` and ``release_session`` are synchronous local
    delegations to that pool's in-process lease registry, not Monarch
    endpoints, so releasing a session never crosses the actor boundary and
    never touches vLLM KV. With logging enabled, construction runs the pool's idempotent
    ``_configure_session_logging`` so this worker's ``rl_session`` INFO lines
    can reach stderr (which Monarch forwards); it adds no endpoint and leaves
    any existing logging setup untouched.
    """

    def __init__(
        self,
        actor: Any,
        *,
        first_replica: int = 0,
        max_inflight: int | None = None,
        trace_credits: bool = False,
        log_sessions: bool = True,
    ) -> None:
        from titaninfra.rl.services.generator_pool import (
            GeneratorPool,
            _configure_session_logging,
        )

        options = {} if max_inflight is None else {"max_inflight": max_inflight, "trace_credits": trace_credits}
        if log_sessions:
            _configure_session_logging()
        else:
            options["log_sessions"] = False
        self._pool = GeneratorPool.from_actors(actor, first_replica=first_replica, **options)

    async def generate(
        self,
        request_id: str,
        token_ids: Sequence[int],
        *,
        max_tokens: int | None = None,
        cache_salt: str | None = None,
        images: tuple = (),
    ) -> Completion:
        return await self._pool.generate(
            request_id,
            token_ids,
            max_tokens=max_tokens,
            **({"cache_salt": cache_salt} if cache_salt is not None else {}),
            **({"images": images} if images else {}),
        )

    @property
    def active_session_leases(self) -> tuple[str, ...]:
        return self._pool.active_session_leases

    def release_session(self, request_id: str) -> None:
        self._pool.release_session(request_id)


class _EnvironmentClient:
    """Rollout-side session seam with one pinned environment worker per session.

    ``workers`` is the configured environment mesh size (the caller passes the
    count explicitly; the mesh shape is never guessed). The handle is sliced
    once per rank at construction (``flatten("rank")`` then ``slice(rank=i)``)
    and every method is a thin ``call_one`` pass-through on the matching
    endpoint, so the one shared client satisfies the
    :class:`~titaninfra.rl.environments.actor.EnvironmentSessionClient`
    protocol with bare domain values (or ``EnvRemoteError`` envelopes) for
    every sibling adapter.

    Session leases are process-local and deterministic: a new session takes the
    next worker in round-robin order, and every later ``start_session``,
    ``step_session`` and ``close_session`` of that session goes to the same
    worker. The check-and-assign section of ``start_session`` runs with no
    intervening ``await``. Duplicate CPU starts reach the same remote service.
    Vector starts reject a second lease locally. Only the current lease
    can step, score or close a session, including after a request ID is reused.
    Unknown steps fail locally with the exact
    ``value_error`` envelope the remote service returns for an unknown session,
    and unknown closes are a local no-op — neither crosses the actor boundary.

    There is no failover: a worker error (raised or returned as an envelope)
    propagates unchanged, the session stays pinned, and no other worker is
    ever assigned in its place. ``close_session`` pops the lease before the
    remote close, so a step racing the close already sees the local unknown
    answer. A cancelled or detached vector start is drained independently:
    its first close might reach the worker before session registration, so
    the original worker also receives a lease-guarded close after the RPC.
    """

    def __init__(self, actor: Any, workers: int) -> None:
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ValueError(f"workers must be a positive integer, got {workers!r}")
        self._ranks = tuple(
            actor.flatten("rank").slice(rank=rank) for rank in range(workers)
        )
        self._session_workers: dict[str, tuple[int, str | None]] = {}
        self._next_index = 0

    @staticmethod
    def _unknown(session_id: str) -> EnvRemoteError:
        return EnvRemoteError("value_error", "ValueError", f"unknown environment session {session_id!r}")

    def _worker(self, session_id: str, lease_id: str | None) -> Any:
        pinned = self._session_workers.get(session_id)
        if pinned is None or pinned[1] != lease_id:
            return None
        return self._ranks[pinned[0]]

    async def start_session(
        self, session_id: str, env_input: Any, policy_version: int | None = None, lease_id: str | None = None
    ) -> Any:
        if (policy_version is None) != (lease_id is None):
            return EnvRemoteError("value_error", "ValueError", "vector start requires a policy and lease")
        pinned = self._session_workers.get(session_id)
        if pinned is None:
            pinned = (self._next_index, lease_id)
            self._next_index = (self._next_index + 1) % len(self._ranks)
            self._session_workers[session_id] = pinned
        elif lease_id is not None or pinned[1] is not None:
            return EnvRemoteError("value_error", "ValueError", "duplicate vector session")
        worker = self._ranks[pinned[0]]
        if lease_id is None:
            return await worker.start_session.call_one(session_id, env_input)

        async def start_and_reconcile() -> Any:
            try:
                return await worker.start_session.call_one(session_id, env_input, policy_version, lease_id)
            finally:
                # Close may have arrived before registration. Never consult the
                # current pin for routing this compensation: it may be a new job.
                if self._worker(session_id, lease_id) is not worker:
                    result = await worker.close_session.call_one(session_id, lease_id)
                    if isinstance(result, EnvRemoteError):
                        logging.getLogger(__name__).warning("Late vector start close rejected")

        starting = asyncio.create_task(start_and_reconcile())
        try:
            reply = await asyncio.shield(starting)
        except asyncio.CancelledError:
            # A queued reset might only unblock on close. Dispatch it now and
            # keep the shielded RPC alive for the second, post-registration close.
            _retain_vector_cleanup(starting)
            if self._worker(session_id, lease_id) is worker:
                _retain_vector_cleanup(asyncio.create_task(self.close_session(session_id, lease_id)))
            raise
        return reply if self._worker(session_id, lease_id) is worker else self._unknown(session_id)

    async def step_session(
        self, session_id: str, assistant_message: Any, lease_id: str | None = None, turn: int | None = None
    ) -> Any:
        worker = self._worker(session_id, lease_id)
        if worker is None or (turn is None) != (lease_id is None):
            return self._unknown(session_id)
        if lease_id is None:
            return await worker.step_session.call_one(session_id, assistant_message)
        reply = await worker.step_session.call_one(session_id, assistant_message, lease_id, turn)
        return reply if self._worker(session_id, lease_id) is worker else self._unknown(session_id)

    async def score_session(self, session_id: str, policy_version: int, lease_id: str, turn: int) -> Any:
        worker = self._worker(session_id, lease_id)
        if worker is None or not lease_id:
            return self._unknown(session_id)
        reply = await worker.score_session.call_one(session_id, policy_version, lease_id, turn)
        return reply if self._worker(session_id, lease_id) is worker else self._unknown(session_id)

    async def close_session(self, session_id: str, lease_id: str | None = None) -> Any:
        worker = self._worker(session_id, lease_id)
        if worker is None:
            return None
        del self._session_workers[session_id]
        if lease_id is None:
            return await worker.close_session.call_one(session_id)
        return await worker.close_session.call_one(session_id, lease_id)


class VLLMServerProcessError(RuntimeError):
    """The vLLM server process failed to start or become ready in time."""


async def _http_readiness_probe(url: str) -> bool:
    """Default readiness probe: the dev-mode server answers GET once booted."""
    return await asyncio.to_thread(_http_readiness_probe_sync, url)


def _http_readiness_probe_sync(url: str) -> bool:
    request = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=_READINESS_PROBE_TIMEOUT_SECONDS) as response:
            return 200 <= response.status < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        # A booting server refuses connections; the caller retries until the
        # readiness deadline. HTTPError is a URLError subclass (non-2xx here).
        return False


def _signal_server_group(pgid: int | None, sig: int) -> None:
    """Signal the server process group; an empty group is the idempotent no-op."""
    if pgid is None:
        return
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


class VLLMServerProcess:
    """Owns the local vLLM server subprocess: spawn, readiness, termination.

    Parameters are the immutable launch contract. ``spawn`` and ``probe`` are
    injectable so tests can substitute a fake process handle and a scripted
    readiness probe; production uses ``asyncio.create_subprocess_exec`` and a
    stdlib HTTP GET against ``/weight_info`` followed by a one-time ``/version``
    readback before the generator service can start.

    The server is spawned with ``start_new_session=True`` so it leads its own
    process group, and ``start()`` proves it (``os.getpgid(pid) == pid``)
    before the instance owns the tree. When the API server dies
    unexpectedly (e.g. SIGKILLed) its EngineCore — an OS grandchild Monarch
    cannot supervise — would otherwise stay orphaned on the GPU; owning the
    group is what makes whole-tree cleanup possible. If group leadership
    cannot be proven, the direct child is terminated and reaped and start
    fails loud: no group is ever signalled, so the caller's group is never
    at risk. A direct-child cleanup timeout or cancellation retains the child
    for direct-only ``close`` retries; it cannot be restarted or mistaken for
    a ready server.

    Lifecycle: ``start()`` spawns exactly once and returns only after the
    readiness probe succeeds; it fails fast when the owned process exits
    before becoming ready, raising :class:`VLLMServerProcessError` with the
    pid and exit code after the very next ``returncode`` check instead of
    polling out the readiness budget. On readiness timeout, early process
    exit (or cancellation while waiting) the half-started server is
    terminated and the instance enters a fail-closed terminal state — any
    later ``start()`` raises :class:`VLLMServerProcessError` instead of
    pretending the dead server is ready. ``close()`` is a no-op before ``start()`` and idempotent
    afterwards: signal the server's whole process group with SIGTERM, wait
    up to ``terminate_grace_seconds`` for the direct child, then signal the
    group with SIGKILL and reap under a second equal budget. A reap timeout
    propagates and leaves close retryable; SIGKILL cannot guarantee userspace
    console buffers are flushed. The group signal is attempted even when the
    direct child is already dead (``ProcessLookupError`` means the group is
    empty — the idempotent no-op). The completion latch is set only after
    the cleanup actually finished, so a cancelled close can be retried and a
    concurrent close waits for the in-flight one instead of returning early.
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        port: int,
        env: Mapping[str, str] | None = None,
        host: str = "127.0.0.1",
        readiness_path: str = "/weight_info",
        readiness_timeout_seconds: float = 600.0,
        readiness_interval_seconds: float = 0.5,
        terminate_grace_seconds: float = 10.0,
        spawn: Callable[..., Awaitable[Any]] | None = None,
        probe: Callable[[str], Awaitable[bool]] | None = None,
    ) -> None:
        commands = tuple(command)
        if not commands or any(not isinstance(part, str) or not part for part in commands):
            raise ValueError(f"command must be a nonempty sequence of nonempty strings, got {command!r}")
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError(f"port must be an integer in [1, 65535], got {port!r}")
        if not readiness_path.startswith("/"):
            raise ValueError(f"readiness_path must start with '/', got {readiness_path!r}")
        for name, value in (
            ("readiness_timeout_seconds", readiness_timeout_seconds),
            ("readiness_interval_seconds", readiness_interval_seconds),
            ("terminate_grace_seconds", terminate_grace_seconds),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < float(value):
                raise ValueError(f"{name} must be a positive number, got {value!r}")
        self._command = commands
        self._env = dict(env) if env is not None else {}
        self._host = host
        self._port = port
        self._base_url = f"http://{host}:{port}"
        self._readiness_url = f"{self._base_url}{readiness_path}"
        self.server_version: str | None = None
        self._readiness_timeout_seconds = float(readiness_timeout_seconds)
        self._readiness_interval_seconds = float(readiness_interval_seconds)
        self._terminate_grace_seconds = float(terminate_grace_seconds)
        self._spawn_factory = spawn
        self._probe = probe if probe is not None else _http_readiness_probe
        self._process: Any | None = None
        self._pgid: int | None = None
        self._engine_processes: tuple[psutil.Process, ...] = ()
        self._direct_only = False
        self._start_lock = asyncio.Lock()
        self._close_lock = asyncio.Lock()
        self._closed = False

    async def start(self) -> None:
        """Spawn the server once and wait until it reports ready.

        On readiness timeout (or any other failure while waiting) the
        half-started server is terminated via ``close`` and the error
        propagates; the instance then stays fail-closed, so a later
        ``start()`` raises :class:`VLLMServerProcessError` instead of
        returning as if the dead server were ready.
        """
        async with self._start_lock:
            if self._closed or self._direct_only:
                raise VLLMServerProcessError(
                    "vLLM server process is in a terminal state (closed or failed) and cannot be restarted"
                )
            if self._process is not None:
                return
            process, pgid = await self._spawn()
            self._process = process
            self._pgid = pgid
            try:
                await self._wait_until_ready()
                self._capture_engine_processes()
            except BaseException:
                try:
                    await self.close()
                except BaseException:
                    pass
                raise

    def _capture_engine_processes(self) -> None:
        """Record vLLM's direct EngineCore children once readiness is proven."""
        process = self._process
        if process is None or self._pgid != process.pid or process.returncode is not None:
            return
        try:
            children = psutil.Process(process.pid).children()
        except (psutil.Error, OSError):
            return
        engines = []
        for child in children:
            try:
                command = child.cmdline()
            except (psutil.Error, OSError):
                continue
            if command and command[0].split("::", 1)[-1].startswith("EngineCore"):
                engines.append(child)
        self._engine_processes = tuple(engines)

    def _ensure_sleep_processes_alive(self) -> None:
        process = self._process
        if process is None or self._pgid != process.pid:
            return
        if process.returncode is not None:
            raise VLLMServerProcessError(
                f"owned vLLM server pid={process.pid} exited with code {process.returncode} during hibernate"
            )
        for engine in self._engine_processes:
            try:
                # is_running() checks process identity as well as existence.
                exited = not engine.is_running() or engine.status() in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD)
            except psutil.ZombieProcess:
                exited = True
            except psutil.NoSuchProcess:
                exited = True
            except (psutil.AccessDenied, OSError):
                continue
            if exited:
                raise VLLMServerProcessError(
                    f"owned vLLM EngineCore pid={engine.pid} exited during hibernate "
                    f"(API server pid={process.pid})"
                )

    async def guard_hibernate(self, hibernate: Callable[[], Awaitable[None]]) -> None:
        """Interrupt hibernate only on local evidence that its server cannot finish."""
        self._ensure_sleep_processes_alive()
        action = asyncio.create_task(hibernate())
        try:
            while True:
                await asyncio.wait((action,), timeout=_SLEEP_PROCESS_POLL_SECONDS)
                self._ensure_sleep_processes_alive()
                if action.done():
                    await action
                    return
        finally:
            if not action.done():
                action.cancel()
            # Retrieve any simultaneous HTTP failure and finish cancellation
            # before the actor reports that hibernation failed.
            await asyncio.gather(action, return_exceptions=True)

    async def close(self) -> None:
        """Terminate the server's whole process group, escalating on timeout.

        A no-op before ``start`` and idempotent afterwards: concurrent closes
        serialize on a lock and the completion latch is set only after the
        signal/wait/escalate sequence actually finished, so a close cancelled
        mid-cleanup leaves the latch unset and a later close retries. The
        group signal fires even when the direct child is already dead —
        ``ProcessLookupError`` means the group is empty. External
        cancellation is never swallowed; a second cancel may interrupt the
        reap wait.
        """
        process = self._process
        if process is None:
            return
        async with self._close_lock:
            if self._closed:
                return
            if self._direct_only:
                await self._terminate_direct_child(process)
                self._process = None
                self._closed = True
                return
            _signal_server_group(self._pgid, signal.SIGTERM)
            try:
                await asyncio.wait_for(process.wait(), timeout=self._terminate_grace_seconds)
            except TimeoutError:
                pass
            # The direct child can exit while a grandchild still owns the GPU.
            # A final signal on the recorded private group closes that gap; an
            # already-empty group makes this an idempotent no-op.
            _signal_server_group(self._pgid, signal.SIGKILL)
            if process.returncode is None:
                await asyncio.wait_for(process.wait(), timeout=self._terminate_grace_seconds)
            self._closed = True

    async def _spawn(self) -> tuple[Any, int]:
        """Spawn the server in its own session and record its process group.

        The pgid check is synchronous with the spawn (no await in between),
        so cancellation cannot leave a half-owned process behind. When group
        leadership cannot be proven, only the direct child is torn down —
        never the group, which may still be shared with the caller.
        """
        # Joint publication reads these worker settings directly, even when
        # the default HTTP path has no checksum middleware or explicit env.
        env = {key: value for key, value in os.environ.items() if not key.startswith("TITANINFRA_FULL_CHECKSUM_")}
        env.update(self._env)
        if self._spawn_factory is not None:
            process = await self._spawn_factory(self._command, env=env, start_new_session=True)
        else:
            process = await asyncio.create_subprocess_exec(*self._command, env=env, start_new_session=True)
        self._process = process
        self._direct_only = True
        try:
            pgid = os.getpgid(process.pid)
        except ProcessLookupError as exc:
            raise VLLMServerProcessError(
                f"vLLM server process {process.pid} exited before its process "
                "group could be recorded; refusing to own an unmanaged tree"
            ) from exc
        if pgid != process.pid:
            await self.close()
            raise VLLMServerProcessError(
                f"vLLM server process {process.pid} is not a process-group "
                f"leader (pgid={pgid} != pid): start_new_session did not take "
                "effect, so whole-tree cleanup cannot be guaranteed. The "
                "direct child was terminated and reaped; no process group "
                "was signalled."
            )
        self._direct_only = False
        return process, pgid

    async def _terminate_direct_child(self, process: Any) -> None:
        """Bounded direct-child teardown for the failed-pgid-validation path.

        Direct child only, never the group: ownership was not proven, so a
        group signal could hit the caller's own processes.
        """
        try:
            process.terminate()
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(process.wait(), timeout=self._terminate_grace_seconds)
            return
        except TimeoutError:
            pass
        try:
            process.kill()
        except ProcessLookupError:
            return
        await asyncio.wait_for(process.wait(), timeout=self._terminate_grace_seconds)

    async def _wait_until_ready(self) -> None:
        """Poll readiness, failing fast once the owned process exits.

        An EngineCore that dies during boot (e.g. GPU OOM on startup) never
        becomes ready; polling out the full readiness budget would hold the
        other training GPUs for minutes. After every poll that does NOT
        report ready, the owned ``returncode`` is checked: once the process
        has been reaped as exited, raise immediately with the pid and exit
        code. A ``None`` returncode means the process is still running — it
        is never treated as death by itself — and a successful readiness
        answer is trusted exactly as before.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._readiness_timeout_seconds
        process = self._process
        while True:
            try:
                if await self._probe(self._readiness_url):
                    break
            except Exception:
                # A booting server refuses connections; retry until the
                # deadline. CancelledError (BaseException) is not caught.
                pass
            self._ensure_process_alive(process)
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise VLLMServerProcessError(
                    f"vLLM server readiness timed out after "
                    f"{self._readiness_timeout_seconds:.1f}s polling {self._readiness_url}"
                )
            await asyncio.sleep(min(self._readiness_interval_seconds, remaining))

        # The injected probe owns its complete readiness contract. The native
        # launcher always verifies the live server before accepting any samples.
        if self._probe is _http_readiness_probe:
            from titaninfra.rl.backends.vllm.errors import VLLMBackendError
            from titaninfra.rl.backends.vllm.identity import verify_server_build

            self._ensure_process_alive(process)
            timeout = min(_READINESS_PROBE_TIMEOUT_SECONDS, deadline - loop.time())
            try:
                self.server_version = await asyncio.wait_for(
                    verify_server_build(self._base_url, timeout_seconds=timeout), timeout=timeout
                )
            except (TimeoutError, VLLMBackendError) as exc:
                raise VLLMServerProcessError(f"vLLM server version check failed at {self._base_url}: {exc}") from exc
            self._ensure_process_alive(process)

    def _ensure_process_alive(self, process: Any) -> None:
        """Raise if the owned server process has already exited.

        Readiness can never succeed once the process is reaped, so there is
        no reason to keep polling; the caller's ``except BaseException``
        performs the usual whole-group cleanup and latches the terminal
        state.
        """
        returncode = process.returncode
        if returncode is not None:
            raise VLLMServerProcessError(
                f"vLLM server process {process.pid} exited with code {returncode} "
                f"before becoming ready (readiness probe: {self._readiness_url})"
            )


def _close_worker_output(output, *, report_timing):
    if not report_timing:
        output.close()
        return
    start = time.monotonic()
    outcome = "error"
    try:
        output.close()
        outcome = "returned"
    finally:
        logging.getLogger(__name__).info(
            "RL trainer monitoring close timing: pid=%d outcome=%s elapsed_s=%.3f observed_at_ns=%d",
            os.getpid(),
            outcome,
            time.monotonic() - start,
            time.time_ns(),
        )


def _worker_call(method=None, *, rollout_policy_reply: bool = False):
    if method is None:
        return lambda body: _worker_call(body, rollout_policy_reply=rollout_policy_reply)

    async def call(self, *args, **kwargs):
        output = self._worker_output
        report_close = (
            self._worker_logging_enabled and self._worker_role == "trainer" and method.__name__ == "close"
            and not self._closed
        )
        try:
            from titaninfra.monitoring.resources import observation_context, phase

            monitor = output.monitor if output is not None else None
            # Mask inherited journals even on an unmonitored worker.
            with observation_context(monitor):
                if monitor is None:
                    result = await method(self, *args, **kwargs)
                else:
                    with phase(f"{self._worker_role}.{method.__name__}"):
                        result = await method(self, *args, **kwargs)
            if output is not None and self._worker_role == "generator" and method.__name__ == "start":
                server = self._server
                process = getattr(server, "_process", None)
                output.server_ownership(pid=getattr(process, "pid", None),
                                        pgid=getattr(server, "_pgid", None), owned=process is not None,
                                        version=getattr(server, "server_version", None))
                output.configure_serving(getattr(server, "_readiness_url", None))
        except BaseException as error:
            if output is not None:
                if self._worker_role == "generator" and hasattr(self, "_server"):
                    server = self._server
                    process = getattr(server, "_process", None)
                    try:
                        output.server_ownership(pid=getattr(process, "pid", None),
                                                pgid=getattr(server, "_pgid", None), owned=process is not None,
                                                version=getattr(server, "server_version", None))
                    except BaseException:
                        pass
                output.failure(error)
                if method.__name__ in {"close", "initialize", "start"}:
                    try:
                        _close_worker_output(output, report_timing=report_close)
                    except BaseException:
                        pass
            if rollout_policy_reply and isinstance(error, RolloutPolicyError):
                return RolloutPolicyFailure(str(error))
            raise
        if output is not None and method.__name__ == "close":
            _close_worker_output(output, report_timing=report_close)
        return result
    call.__signature__ = inspect.signature(method)
    call.__name__ = method.__name__
    call.__qualname__ = method.__qualname__
    return call


def _worker_lifecycle(role):
    def decorate(cls):
        original = cls.__init__

        @functools.wraps(original)
        def initialize(self, service, *args, **kwargs):
            identity = getattr(service, "run_identity", None)
            self._worker_output = None
            self._worker_role = role
            train = getattr(getattr(service, "config", None), "train", None)
            if train is not None:
                from titaninfra.config.schedule import resolve_schedule

                plan = resolve_schedule(train, rl=True)
                self._worker_logging_enabled = plan.enabled
                monitor_config = plan.diagnostics.resources
            else:
                # Generator factories carry only the resolved controls.
                self._worker_logging_enabled = getattr(service, "logging_enabled", True)
                monitor_config = getattr(service, "monitor_config", None)
            if identity is not None:
                from monarch.actor import current_rank

                from titaninfra.monitoring.workers import WorkerLoggingOutput

                rank = current_rank().rank
                self._worker_output = WorkerLoggingOutput(
                    identity, role=role, rank=rank, replica_index=getattr(service, "replica_index", None),
                    monitor_config=monitor_config, enabled=self._worker_logging_enabled,
                )
            try:
                original(self, service, *args, **kwargs)
                binding = getattr(service, "task_binding", None)
                if binding is not None and self._worker_output is not None:
                    self._worker_output.state["task_pair_digest"] = binding.digest
                    self._worker_output.persist()
            except BaseException as error:
                if self._worker_output is not None:
                    self._worker_output.__exit__(type(error), error, error.__traceback__)
                raise

        cls.__init__ = initialize
        return cls
    return decorate


@_worker_lifecycle("trainer")
class TrainerActor(Actor):
    """Expose ``titaninfra.rl.services.trainer.RLTrainerService`` through Monarch endpoints.

    Multi-rank spawn passes a picklable factory (recognized by ``build()``
    without the service's ``initialize``) and each rank constructs its own
    service; direct injection passes the built service unchanged.
    """

    def __init__(self, service: Any) -> None:
        if _is_service_factory(service, live_method="initialize"):
            service = service.build()
        self._service = service
        self._closed = False
        self._owns_process_group = False

    @concurrent_endpoint
    @_worker_call
    async def initialize(self) -> dict[str, Any] | None:
        import torch.distributed as dist

        if self._worker_output is not None:
            self._service.monitoring_output = self._worker_output
        existing = dist.is_initialized()
        try:
            await self._service.initialize()
            if self._worker_output is not None:
                return self._worker_output.state.get("trainer_performance")
            return None
        finally:
            if not existing and dist.is_initialized():
                self._owns_process_group = True

    @concurrent_endpoint
    @_worker_call
    async def train(self, groups: Any, expected_version: int) -> int:
        return await self._service.train(groups, expected_version)

    @concurrent_endpoint
    @_worker_call
    async def train_with_metrics(
        self, groups: Any, expected_version: int
    ) -> Any:
        """The committed step plus its real metric manifest.

        Returns the service's ``TrainStepResult`` verbatim (the actor layer
        adds no transformation); the controller consumes
        ``policy_version``/``metrics`` structurally, so no heavy service
        module crosses the actor boundary.
        """
        return await self._service.train_with_metrics(groups, expected_version)

    @concurrent_endpoint
    @_worker_call
    async def train_stream_with_metrics(self, batches: Any, expected_version: int) -> Any:
        """Run the ordered gradient batches under one version guard on each rank."""
        return await self._service.train_stream_with_metrics(batches, expected_version)

    @concurrent_endpoint
    @_worker_call
    async def begin_stream(self, expected_version: int) -> None:
        await self._service.begin_stream(expected_version)

    @concurrent_endpoint
    @_worker_call
    async def accumulate_stream(self, groups: Any, expected_version: int) -> Any:
        return await self._service.accumulate_stream(groups, expected_version)

    @concurrent_endpoint
    @_worker_call
    async def get_dp_rank(self) -> int:
        return self._service.get_dp_rank()

    @concurrent_endpoint
    @_worker_call
    async def packed_stream_options(self) -> Any:
        return self._service.packed_stream_options()

    @concurrent_endpoint
    @_worker_call
    async def accumulate_packed_stream(self, packed: Any, expected_version: int) -> Any:
        return await self._service.accumulate_packed_stream(packed, expected_version)

    @concurrent_endpoint
    @_worker_call
    async def finalize_stream(self, expected_version: int) -> Any:
        return await self._service.finalize_stream(expected_version)

    @concurrent_endpoint
    @_worker_call
    async def abort_stream(self, expected_version: int) -> None:
        await self._service.abort_stream(expected_version)

    @concurrent_endpoint
    @_worker_call
    async def publish_weights(self, version: int) -> Any:
        return await self._service.publish_weights(version)

    @concurrent_endpoint
    @_worker_call
    async def save_checkpoint(self, state: Any, *, optimizer_updated: bool) -> bool:
        return await self._service.save_checkpoint(state, optimizer_updated=optimizer_updated)

    @concurrent_endpoint
    @_worker_call
    async def resume_state(self) -> Any:
        return await self._service.resume_state()

    @concurrent_endpoint
    @_worker_call
    async def release_unused_memory(self) -> Mapping[str, int | float]:
        """Per-rank CUDA allocator-cache release for the co-located train ->
        vLLM-wake window. Returns the service's mapping verbatim (the actor
        layer adds no transformation), like ``resume_state``."""
        return await self._service.release_unused_memory()

    @concurrent_endpoint
    @_worker_call
    async def close(self) -> None:
        if self._closed:
            return
        start = time.monotonic() if self._worker_logging_enabled else None
        service_finished = None
        pg_started = None
        outcome = "error"
        try:
            await self._service.close()
            service_finished = time.monotonic() if start is not None else None
            if self._owns_process_group:
                import torch.distributed as dist

                # Release NCCL communicators on all ranks before independent proc shutdown.
                if dist.is_initialized():
                    pg_started = time.monotonic() if start is not None else None
                    dist.destroy_process_group()
            self._closed = True
            outcome = "returned"
        finally:
            if start is not None:
                finished = time.monotonic()
                logging.getLogger(__name__).info(
                    "RL trainer close timings: pid=%d outcome=%s pg_owned=%s "
                    "service_s=%.3f pg_destroy_s=%s observed_at_ns=%d",
                    os.getpid(),
                    outcome,
                    self._owns_process_group,
                    (service_finished if service_finished is not None else finished) - start,
                    f"{finished - pg_started:.3f}" if pg_started is not None else "not_attempted",
                    time.time_ns(),
                )


@_worker_lifecycle("rollout")
class RolloutWorkerActor(Actor):
    """Expose a standalone rollout worker service through Monarch endpoints.

    Multi-rank spawn passes a picklable factory (recognized by ``build()``
    without the service's ``run_group``) plus the generator actor handle as
    the ``generator`` keyword; each rank wraps the handle in
    :class:`_GeneratorClient` and builds its own service. In environment
    actor mode the spawn additionally carries the environment actor handle as
    the ``environment`` keyword and its configured mesh size as the
    ``environment_workers`` keyword, wrapped in :class:`_EnvironmentClient`
    before ``build``; the factory itself decides whether a handle is
    required (actor mode) or forbidden (inline mode). The count is explicit
    on purpose: this layer never guesses the environment mesh shape, and a
    handle without a count (or a count without a handle) is a loud wiring
    error. Direct injection passes the built service unchanged and rejects an
    environment handle or count as a wiring error — there is nothing left to
    hand them to.
    """

    def __init__(
        self,
        service: Any,
        *,
        generator: Any | None = None,
        environment: Any | None = None,
        environment_workers: int | None = None,
        trace_credits: bool = False,
        log_sessions: bool = True,
    ) -> None:
        if environment_workers is not None and (
            isinstance(environment_workers, bool)
            or not isinstance(environment_workers, int)
            or environment_workers < 1
        ):
            raise ValueError(
                f"environment_workers must be a positive integer, got {environment_workers!r}"
            )
        if _is_service_factory(service, live_method="run_group"):
            if generator is None:
                raise ValueError(
                    "a rollout service factory requires the generator actor "
                    "handle (pass generator=<actor mesh> at spawn time)"
                )
            # Each worker has an independent session cursor. Offset concurrent
            # groups by one sibling batch without reordering replica identities.
            config = getattr(service, "config", None)
            first_replica = 0
            if (
                config is not None
                and config.resources.rollout_workers > 1
                and config.resources.max_concurrent_rollout_groups > 1
                and config.algorithm.group_size % config.resources.generator_gpus
            ):
                from monarch.actor import current_rank

                first_replica = current_rank().rank * config.algorithm.group_size % config.resources.generator_gpus
            # In global mode this worker owns the only pool. Every concurrent
            # group, including the frozen evaluator, acquires from it.
            pool_options = {"first_replica": first_replica}
            if not log_sessions:
                pool_options["log_sessions"] = False
            if config is not None and getattr(config.resources, "global_rollout_pool", False):
                pool_options["max_inflight"] = config.resources.max_concurrent_rollouts
                pool_options["trace_credits"] = trace_credits
            build_kwargs: dict[str, Any] = {"generator": _GeneratorClient(generator, **pool_options)}
            if environment is not None:
                if environment_workers is None:
                    raise ValueError(
                        "the environment actor handle requires an explicit "
                        "environment_workers count (the configured environment "
                        "mesh size is passed by the runtime, never guessed here)"
                    )
                # Actor mode only: inline spawns never carry the handle, so
                # pre-existing factory signatures keep working unchanged.
                build_kwargs["environment"] = _EnvironmentClient(environment, environment_workers)
            elif environment_workers is not None:
                raise ValueError(
                    "environment_workers was passed without the environment "
                    "actor handle; only actor environment mode accepts the count"
                )
            service = service.build(**build_kwargs)
        elif environment is not None or environment_workers is not None:
            raise ValueError(
                "a directly injected built rollout service cannot accept the "
                "environment actor handle or worker count; pass a service "
                "factory instead"
            )
        self._service = service
        self._closed = False

    @concurrent_endpoint
    @_worker_call(rollout_policy_reply=True)
    async def run_group(
        self,
        sample: Any,
        group_id: str,
        group_size: int,
        policy_version: int,
        *,
        request_seed: int | None = None,
    ) -> Any:
        kwargs = {} if request_seed is None else {"request_seed": request_seed}
        return await self._service.run_group(
            sample, group_id, group_size, policy_version, **kwargs
        )

    @concurrent_endpoint
    @_worker_call
    async def close(self) -> None:
        if self._closed:
            return
        await self._service.close()
        self._closed = True


@_worker_lifecycle("generator")
class GeneratorActor(Actor):
    """Expose ``titaninfra.rl.services.generator.GeneratorService`` and own its
    vLLM server process.

    Multi-rank spawn passes a picklable factory (recognized by ``build()``
    without the service's ``start``) whose ``build()`` returns the
    ``(service, server)`` pair constructed on the generator rank — the
    factory carries only the launch spec, so the ``VLLMServerProcess`` (with
    its locks) never crosses the process boundary. Direct injection passes
    the built service and server unchanged.

    ``start`` brings the server process up and only then commits the service's
    born evidence; if committing the born evidence fails, the server process
    is closed before the error propagates. ``close`` drains in-flight service
    work first and always terminates the owned server process afterwards,
    even when the service close fails; the completion latch is set only after
    both finished, so a cancelled close can be retried. The whole close is
    idempotent. Weight ``finish_update`` lives only inside the trainer's
    official ``publish_weights`` transaction, so it is not exposed here.
    """

    def __init__(self, service: Any, server: VLLMServerProcess | None = None) -> None:
        if _is_service_factory(service, live_method="start"):
            if server is not None:
                raise ValueError("pass a generator service factory or a built service plus server, not both")
            built = service.build()
            if not (isinstance(built, tuple) and len(built) == 2):
                raise TypeError(f"generator service factory build() must return (service, server), got {built!r}")
            service, server = built
        if server is None:
            raise ValueError("GeneratorActor requires a VLLMServerProcess (or a factory whose build() returns one)")
        self._service = service
        self._server = server
        self._closed = False

    @concurrent_endpoint
    @_worker_call
    async def start(
        self, *, bootstrap_draft: dict | None = None, admission_version: int | None = None
    ) -> Any:
        await self._server.start()
        try:
            if admission_version is not None:
                return await self._service.start(bootstrap_draft=bootstrap_draft, admission_version=admission_version)
            if bootstrap_draft is None:
                return await self._service.start()
            return await self._service.start(bootstrap_draft=bootstrap_draft)
        except BaseException:
            # The born evidence failed (or was cancelled): never leak the
            # ready server process. CancelledError is re-raised unchanged.
            try:
                await self._server.close()
            except BaseException:
                pass
            raise

    def _check_generation_server(self, request_id: str, cause: Exception | None = None) -> None:
        # Only a reaped child of this actor proves the serving replica is gone.
        # Send a fatal reply before Monarch can turn it into a per-request ActorError.
        server = self._server
        if not isinstance(server, VLLMServerProcess):
            return
        process = server._process
        if process is None or server._pgid != process.pid or process.returncode is None:
            return
        raise RolloutPolicyError(
            f"owned vLLM server pid={process.pid} exited with code {process.returncode} "
            f"during generation for request {request_id!r}"
        ) from cause

    @concurrent_endpoint
    @_worker_call(rollout_policy_reply=True)
    async def generate(
        self,
        request_id: str,
        token_ids: Sequence[int],
        *,
        max_tokens: int | None = None,
        cache_salt: str | None = None,
        images: tuple = (),
    ) -> Completion | RolloutPolicyFailure:
        self._check_generation_server(request_id)
        try:
            completion = await self._service.generate(
                request_id,
                token_ids,
                max_tokens=max_tokens,
                **({"cache_salt": cache_salt} if cache_salt is not None else {}),
                **({"images": images} if images else {}),
            )
        except RolloutPolicyError:
            raise
        except Exception as exc:
            self._check_generation_server(request_id, exc)
            raise
        self._check_generation_server(request_id)
        return completion

    @concurrent_endpoint
    @_worker_call
    async def probe(self, version: int) -> Completion:
        return await self._service.probe(version)

    @concurrent_endpoint
    @_worker_call
    async def pause(self, mode: str = "abort", *, clear_cache: bool = True) -> None:
        await self._service.pause(mode, clear_cache=clear_cache)

    @concurrent_endpoint
    @_worker_call
    async def resume(self) -> None:
        await self._service.resume()

    @concurrent_endpoint
    @_worker_call
    async def verify_and_resume(
        self, version: int, receipt: Any, *, defer_admission: bool = False
    ) -> Any:
        if defer_admission:
            return await self._service.verify_and_resume(version, receipt, defer_admission=True)
        return await self._service.verify_and_resume(version, receipt)

    @concurrent_endpoint
    @_worker_call
    async def restore(
        self, version: int, receipt: Any, *, defer_admission: bool = False
    ) -> Any:
        if defer_admission:
            return await self._service.restore(version, receipt, defer_admission=True)
        return await self._service.restore(version, receipt)

    @concurrent_endpoint
    @_worker_call
    async def activate_pair(self, version: int, inventory_sha256: str, draft_resident_sha256: str) -> float:
        return await self._service.activate_pair(version, inventory_sha256, draft_resident_sha256)

    @concurrent_endpoint
    @_worker_call
    async def hibernate(self) -> None:
        if isinstance(self._server, VLLMServerProcess):
            await self._server.guard_hibernate(self._service.hibernate)
        else:
            await self._service.hibernate()

    @concurrent_endpoint
    @_worker_call
    async def wake_for_publish(self) -> None:
        await self._service.wake_for_publish()

    @concurrent_endpoint
    @_worker_call
    async def complete_wakeup(self) -> None:
        await self._service.complete_wakeup()

    @concurrent_endpoint
    async def health(self) -> dict[str, int | None]:
        """Answer locally, even when a running generation or the HTTP server is blocked."""
        process = self._server._process
        return {
            "actor_pid": os.getpid(),
            "server_pid": process.pid if process is not None else None,
            "server_exit": process.returncode if process is not None else None,
        }

    @concurrent_endpoint
    @_worker_call
    async def current_version(self) -> str:
        return await self._service.current_version()

    @concurrent_endpoint
    @_worker_call
    async def checksum(self) -> dict[str, str]:
        return await self._service.checksum()

    @concurrent_endpoint
    @_worker_call
    async def close(self) -> None:
        if self._closed:
            return
        try:
            await self._service.close()
        except BaseException:
            try:
                await self._server.close()
            except BaseException:
                pass
            raise
        else:
            await self._server.close()
        self._closed = True


@_worker_lifecycle("environment")
class EnvironmentActor(Actor):
    """Expose ``titaninfra.rl.services.environment.EnvironmentSessionService``
    through Monarch endpoints.

    Multi-rank spawn passes a picklable factory (recognized by ``build()``
    without the service's ``start_session``) and the env rank builds its own
    service — the trusted ``environment.factory`` resolves inside that build
    on the env worker, never in the rollout worker. Direct injection passes
    the built service unchanged.

    Every endpoint returns the service's result verbatim: environment
    failures cross the boundary as
    :class:`~titaninfra.rl.environments.actor.EnvRemoteError` values, never
    as raised remote exception types, so the rollout-side adapter restores
    them locally. ``close`` is idempotent and delegates to
    ``close_all_sessions`` — the teardown sweep — so closing the actor never
    leaves a registered session behind; the completion latch is set only
    after the sweep finished, so a cancelled close can be retried.
    """

    def __init__(self, service: Any) -> None:
        self._device_binding = None
        if _is_service_factory(service, live_method="start_session"):
            factory = service
            service = factory.build()
            self._device_binding = getattr(factory, "device_binding", None)
            if self._device_binding is not None and self._worker_output is not None:
                self._worker_output.state["environment_binding"] = self._device_binding
                self._worker_output.persist()
        self._service = service
        self._closed = False

    @concurrent_endpoint
    @_worker_call
    async def device_binding(self) -> dict[str, Any] | None:
        return self._device_binding

    @concurrent_endpoint
    @_worker_call
    async def start_session(
        self, session_id: str, env_input: Any, policy_version: int | None = None, lease_id: str | None = None
    ) -> Any:
        if policy_version is None and lease_id is None:
            return await self._service.start_session(session_id, env_input)
        return await self._service.start_session(session_id, env_input, policy_version, lease_id)

    @concurrent_endpoint
    @_worker_call
    async def step_session(
        self, session_id: str, assistant_message: Any, lease_id: str | None = None, turn: int | None = None
    ) -> Any:
        if lease_id is None and turn is None:
            return await self._service.step_session(session_id, assistant_message)
        return await self._service.step_session(session_id, assistant_message, lease_id, turn)

    @concurrent_endpoint
    @_worker_call
    async def score_session(self, session_id: str, policy_version: int, lease_id: str, turn: int) -> Any:
        return await self._service.score_session(session_id, policy_version, lease_id, turn)

    @concurrent_endpoint
    @_worker_call
    async def close_session(self, session_id: str, lease_id: str | None = None) -> Any:
        if lease_id is None:
            return await self._service.close_session(session_id)
        return await self._service.close_session(session_id, lease_id)

    @concurrent_endpoint
    @_worker_call
    async def close_all_sessions(self) -> int:
        return await self._service.close_all_sessions()

    @concurrent_endpoint
    @_worker_call
    async def close(self) -> None:
        if self._closed:
            return
        await self._service.close_all_sessions()
        self._closed = True
