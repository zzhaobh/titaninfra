"""Contract tests for ``titaninfra.rl.runtime.actors`` (synchronous Monarch RL MVP, plan Task 4).

Executable specification for the thin Monarch actor layer. The actor surfaces
mirror the landed standalone services and the controller seams exactly:

* ``TrainerActor`` follows ``titaninfra.rl.services.trainer.RLTrainerService``:
  ``initialize`` / ``train(groups, expected_version) -> int`` /
  ``train_with_metrics(groups, expected_version) -> TrainStepResult`` (the
  committed step plus its JSON-safe metrics manifest, returned verbatim — the
  actor layer adds no transformation) /
  ``publish_weights(version) -> receipt`` / ``save_checkpoint`` /
  ``resume_state`` / ``release_unused_memory() -> Mapping[str, int | float]``
  (the per-rank CUDA allocator release manifest, returned verbatim) /
  ``close``. The trainer service owns the committed policy
  version internally (``train`` returns it, ``resume_state`` exposes the
  restored cursor), so there is deliberately no ``get_policy_version``
  endpoint.
* ``GeneratorActor`` follows
  ``titaninfra.rl.services.generator.GeneratorService`` — including ``probe``
  and ``verify_and_resume(version, receipt)`` — and additionally owns a
  ``VLLMServerProcess``. Weight labeling is the trainer's single official
  ``publish_weights`` transaction, so the generator actor has no
  ``finish_update`` (the service documents the same rule: finishing the same
  update round a second time from the generator side would double-commit it).
* ``RolloutWorkerActor.run_group`` follows the controller seam
  ``run_group(sample, group_id, group_size, policy_version)`` used by
  ``titaninfra.rl.scheduling.controller.SyncController``; the rollout service itself is
  Task 3 domain code injected as an object. Its factory spawn additionally
  accepts the environment actor handle as the ``environment`` keyword and the
  configured mesh size as the ``environment_workers`` keyword (wrapped in
  :class:`_EnvironmentClient` before ``build``); a directly injected built
  service rejects that handle or count as a wiring error.
* ``EnvironmentActor`` follows
  ``titaninfra.rl.services.environment.EnvironmentSessionService``:
  ``start_session`` / ``step_session`` / ``close_session`` /
  ``close_all_sessions`` / ``close``. Results — including
  :class:`~titaninfra.rl.environments.actor.EnvRemoteError` envelopes — cross
  the boundary verbatim, and ``close`` is idempotent and delegates to
  ``close_all_sessions`` so actor teardown never leaves a registered session.

Layer rules (design doc ``2026-11-28-rl-monarch-mvp-design.md`` §6.1/§6.3):
every endpoint body is a single delegation to the injected service, errors
propagate unchanged, every async endpoint is ``@concurrent_endpoint``, every
``close`` is idempotent, and no reward/sampling/loss/readiness/environment
logic lives in actor methods. Process ownership is fail-closed: a
``VLLMServerProcess`` whose readiness fails terminates the half-started server
and latches a terminal state (a later ``start()`` raises instead of
pretending success), and every close latch is set only after the cleanup
actually finished — a cancelled close can be retried and a concurrent close
waits for the in-flight one.

Monarch dispatch facts pinned here (verified read-only against the installed
monarch build on the dev node, ``monarch/_src/actor/``):

* ``@concurrent_endpoint`` replaces the method with a
  ``_ConcurrentEndpointProperty`` descriptor whose ``__get__`` returns the
  property itself (``endpoint.py::EndpointProperty.__get__``), so an
  endpoint-marked method is only callable through a spawned mesh. The original
  coroutine survives via ``functools.wraps``: the scheduling wrapper stored on
  ``prop._method`` unwraps (``inspect.unwrap``) to the undecorated endpoint
  body. Binding that body to the actor instance is exactly what the actor loop
  itself does at dispatch (``actor_mesh.py::_lookup`` partials
  ``the_method._method`` onto the instance), so ``_call`` below exercises the
  real delegation path with no mesh and no messaging.
* Endpoint marking is introspected through
  ``monarch._src.actor.concurrent._ConcurrentEndpointProperty``, the same class
  the actor loop uses to classify endpoints at spawn time.

Scope contract:

* Services and subprocesses are fakes that record calls; canned values are
  returned verbatim (identity assertions) and pre-built exception instances
  propagate unchanged. No fake domain computation is tested.
* Nothing here spawns a GPU Monarch mesh and nothing here starts a real vLLM
  server. Those paths are reserved for the two remote cases at the bottom of
  this file and are accepted only on the GPU dev node. The single exception
  is the CPU-only ``EnvironmentActor`` lifecycle test, which spawns one real
  ``spawn_cpu_procs`` proc (no GPU, no model, no server) because the
  environment actor's mesh mechanics are part of its contract.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import os
import pickle
import signal
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from monarch._src.actor.concurrent import _ConcurrentEndpointProperty

from titaninfra.rl.environments.actor import EnvRemoteError
from titaninfra.rl.environments.message import EnvInit, EnvStep
from titaninfra.rl.errors import RolloutPolicyError, RolloutPolicyFailure
from titaninfra.rl.runtime.actors import (
    EnvironmentActor,
    GeneratorActor,
    RolloutWorkerActor,
    TrainerActor,
    VLLMServerProcess,
    VLLMServerProcessError,
    _EnvironmentClient,
)
from titaninfra.rl.types import Completion, Sample

# ---------------------------------------------------------------------------
# Endpoint access helpers
# ---------------------------------------------------------------------------


def _run(coro):
    """Run one coroutine in a fresh loop (repo convention; no pytest-asyncio)."""
    return asyncio.run(coro)


def _endpoint_names(cls) -> set[str]:
    """All Monarch concurrent-endpoint names declared on an actor class."""
    names: set[str] = set()
    for klass in cls.__mro__:
        for attr_name, attr_value in vars(klass).items():
            if isinstance(attr_value, _ConcurrentEndpointProperty):
                names.add(attr_name)
    return names


def _call(actor, endpoint_name, /, *args, **kwargs):
    """Await one concurrent-endpoint body directly on an unspawned actor.

    Mirrors the binding Monarch's actor loop performs (``actor_mesh.py::_lookup``)
    without a mesh: fetch the raw endpoint property, unwrap the scheduling
    wrapper to the original coroutine, and bind the actor instance.
    """

    prop = inspect.getattr_static(type(actor), endpoint_name)
    if not isinstance(prop, _ConcurrentEndpointProperty):
        raise AssertionError(f"{type(actor).__name__}.{endpoint_name} is not a Monarch concurrent endpoint")
    body = inspect.unwrap(prop._method)
    return body(actor, *args, **kwargs)


# ---------------------------------------------------------------------------
# Fakes: record calls, return canned values verbatim, raise canned exceptions
# ---------------------------------------------------------------------------


class _FakeTrainerService:
    """Mirrors ``titaninfra.rl.services.trainer.RLTrainerService``'s surface."""

    def __init__(
        self,
        *,
        receipt: Any = None,
        resume: Any = None,
        fail: tuple[str, ...] = (),
        exception: Exception | None = None,
        train_metrics_result: Any = None,
        release_result: Any = None,
    ):
        self.receipt = receipt
        self.resume = resume
        self.fail = frozenset(fail)
        self.exception = exception
        self.train_metrics_result = train_metrics_result
        self.release_result = release_result
        self.calls: list[tuple] = []
        self.close_calls = 0

    def _maybe_fail(self, name: str) -> None:
        if name in self.fail:
            raise self.exception if self.exception is not None else RuntimeError(f"{name} boom")

    async def initialize(self) -> None:
        self.calls.append(("initialize",))
        self._maybe_fail("initialize")

    async def train(self, groups, expected_version) -> int:
        self.calls.append(("train", groups, expected_version))
        self._maybe_fail("train")
        return expected_version + 1

    async def train_with_metrics(self, groups, expected_version):
        self.calls.append(("train_with_metrics", groups, expected_version))
        self._maybe_fail("train_with_metrics")
        if self.train_metrics_result is not None:
            return self.train_metrics_result
        return SimpleNamespace(
            policy_version=expected_version + 1,
            metrics={"loss": 1.25, "grad_norm": 0.5},
        )

    async def publish_weights(self, version):
        self.calls.append(("publish_weights", version))
        self._maybe_fail("publish_weights")
        return self.receipt

    async def save_checkpoint(self, state=None, *, optimizer_updated=False) -> None:
        self.calls.append(("save_checkpoint", state, optimizer_updated))
        self._maybe_fail("save_checkpoint")

    async def resume_state(self):
        self.calls.append(("resume_state",))
        self._maybe_fail("resume_state")
        return self.resume

    async def release_unused_memory(self):
        self.calls.append(("release_unused_memory",))
        self._maybe_fail("release_unused_memory")
        return self.release_result

    async def close(self) -> None:
        self.close_calls += 1


class _FakeGeneratorService:
    """Mirrors ``titaninfra.rl.services.generator.GeneratorService``'s surface.

    Deliberately has no ``finish_update``: weight labeling is the trainer's
    single official ``publish_weights`` transaction.
    """

    def __init__(
        self,
        *,
        completion: Completion | None = None,
        fail: tuple[str, ...] = (),
        exception: Exception | None = None,
        events: list[str] | None = None,
        restore_result: Any = None,
    ):
        self.completion = completion
        self.fail = frozenset(fail)
        self.exception = exception
        self.events = events
        self.restore_result = restore_result
        self.calls: list[tuple] = []
        self.start_calls = 0
        self.close_calls = 0

    def _maybe_fail(self, name: str) -> None:
        if name in self.fail:
            raise self.exception if self.exception is not None else RuntimeError(f"{name} boom")

    async def start(self) -> None:
        self.start_calls += 1
        self._maybe_fail("start")

    async def generate(self, request_id, token_ids, *, max_tokens=None):
        self.calls.append(("generate", request_id, tuple(token_ids), max_tokens))
        self._maybe_fail("generate")
        return self.completion

    async def probe(self, version: int):
        self.calls.append(("probe", version))
        self._maybe_fail("probe")
        return self.completion

    async def pause(self, mode: str = "abort", *, clear_cache: bool = True) -> None:
        self.calls.append(("pause", mode, clear_cache))
        self._maybe_fail("pause")

    async def resume(self) -> None:
        self.calls.append(("resume",))
        self._maybe_fail("resume")

    async def verify_and_resume(self, version, receipt) -> dict:
        self.calls.append(("verify_and_resume", version, receipt))
        self._maybe_fail("verify_and_resume")
        return {"policy_version": version}

    async def restore(self, version, receipt):
        """Joint-resume replay: install published weights N with their receipt."""
        self.calls.append(("restore", version, receipt))
        self._maybe_fail("restore")
        return self.restore_result

    async def current_version(self) -> str:
        self.calls.append(("current_version",))
        self._maybe_fail("current_version")
        return "default"

    async def checksum(self) -> dict[str, str]:
        self.calls.append(("checksum",))
        self._maybe_fail("checksum")
        return {"model.embed_tokens.weight": "abc123"}

    async def hibernate(self) -> None:
        self.calls.append(("hibernate",))
        self._maybe_fail("hibernate")

    async def wake_for_publish(self) -> None:
        self.calls.append(("wake_for_publish",))
        self._maybe_fail("wake_for_publish")

    async def complete_wakeup(self) -> None:
        self.calls.append(("complete_wakeup",))
        self._maybe_fail("complete_wakeup")

    async def close(self) -> None:
        self.close_calls += 1
        if self.events is not None:
            self.events.append("service.close")


class _FakeRolloutService:
    """Implements the controller seam ``run_group(sample, group_id, group_size, policy_version)``."""

    def __init__(self, *, result=None, fail: tuple[str, ...] = (), exception: Exception | None = None):
        self.result = result
        self.fail = frozenset(fail)
        self.exception = exception
        self.calls: list[tuple] = []
        self.close_calls = 0

    async def run_group(self, sample, group_id, group_size, policy_version):
        self.calls.append(("run_group", sample, group_id, group_size, policy_version))
        if "run_group" in self.fail:
            raise self.exception if self.exception is not None else RuntimeError("run_group boom")
        return self.result

    async def close(self) -> None:
        self.close_calls += 1


class _FakeEnvironmentService:
    """Mirrors ``titaninfra.rl.services.environment.EnvironmentSessionService``.

    Results — including :class:`EnvRemoteError` envelopes — are returned
    verbatim so the tests can assert the actor adds no transformation.
    """

    def __init__(self, *, init_result=None, step_result=None, close_result=None, close_all_result=0):
        self.init_result = init_result
        self.step_result = step_result
        self.close_result = close_result
        self.close_all_result = close_all_result
        self.calls: list[tuple] = []
        self.close_all_calls = 0

    async def start_session(self, session_id, env_input):
        self.calls.append(("start_session", session_id, env_input))
        return self.init_result

    async def step_session(self, session_id, assistant_message):
        self.calls.append(("step_session", session_id, assistant_message))
        return self.step_result

    async def close_session(self, session_id):
        self.calls.append(("close_session", session_id))
        return self.close_result

    async def close_all_sessions(self):
        self.close_all_calls += 1
        return self.close_all_result


class _FakeProcess:
    """Stand-in for ``asyncio.subprocess.Process`` recording lifecycle signals.

    With ``exit_on_terminate=False`` it models a wedged process: ``wait()``
    never resolves until ``kill()`` runs.
    """

    def __init__(self, *, exit_on_terminate: bool = True, events: list[str] | None = None):
        self.pid = 424242
        self.returncode: int | None = None
        self.terminate_calls = 0
        self.kill_calls = 0
        self._exit_on_terminate = exit_on_terminate
        self._events = events
        self._exited: asyncio.Future[int] | None = None

    def _settle(self, returncode: int) -> None:
        self.returncode = returncode
        future = self._exited
        if future is not None and not future.done():
            future.set_result(returncode)

    def terminate(self) -> None:
        self.terminate_calls += 1
        if self._events is not None:
            self._events.append("process.terminate")
        if self._exit_on_terminate:
            self._settle(0)

    def kill(self) -> None:
        self.kill_calls += 1
        if self._events is not None:
            self._events.append("process.kill")
        self._settle(-9)

    def release_exit(self, returncode: int = 0) -> None:
        """Simulate natural process exit (resolve a pending wait) without a signal count."""
        self._settle(returncode)

    async def wait(self) -> int:
        if self.returncode is not None:
            return self.returncode
        # A cancelled close abandons a cancelled future; the next wait() starts
        # fresh so a retried close can observe the exit it is waiting for.
        if self._exited is None or self._exited.done():
            self._exited = asyncio.get_running_loop().create_future()
        return await self._exited


class _FakeProbe:
    """Async readiness probe driven by a script of bools or exceptions."""

    def __init__(self, outcomes):
        self._outcomes = iter(outcomes)
        self.urls: list[str] = []

    async def __call__(self, url: str) -> bool:
        self.urls.append(url)
        outcome = next(self._outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _ProbeThenExit:
    """Readiness probe that reports False while the owned engine dies mid-boot.

    Models the real incident: the spawned EngineCore process exits (e.g. GPU
    OOM on startup) after the readiness poll ran, long before the readiness
    budget expires. ``release_exit`` records the natural exit without signal
    counts, exactly like a reaped subprocess.
    """

    def __init__(self, process, *, exit_after_calls: int = 1):
        self._process = process
        self._exit_after_calls = exit_after_calls
        self.calls = 0

    async def __call__(self, url: str) -> bool:
        self.calls += 1
        if self.calls == self._exit_after_calls:
            self._process.release_exit(1)
        return False


def _fake_spawn(process, groups):
    """Injectable spawn factory returning a recorded canned process handle.

    Records ``start_new_session`` (production must request a new session so
    the server leads its own process group) and registers the fake with the
    process-group state so ``os.getpgid``/``os.killpg`` stay fake.
    """

    calls: list[tuple] = []

    async def spawn(command, *, env=None, start_new_session=False):
        calls.append((tuple(command), env, start_new_session))
        groups.register(process)
        return process

    return spawn, calls


class _ProcessGroupState:
    """Fake OS process-group layer for the fake server process.

    Routes ``os.getpgid``/``os.killpg`` for registered fake pids and records
    every group signal. A signal to anything but a registered fake's own
    group — in particular the test runner's group — is a hard failure, so a
    close bug can never touch real processes from the unit suite.
    """

    def __init__(self, monkeypatch) -> None:
        self._real_getpgid = os.getpgid
        self.caller_pgid = os.getpgrp()
        self.processes: dict[int, _FakeProcess] = {}
        self.mismatched: set[int] = set()
        self.orphans: set[int] = set()
        self.attempts: list[tuple[int, int]] = []
        self.signals: list[tuple[int, int]] = []
        monkeypatch.setattr(os, "getpgid", self._getpgid)
        monkeypatch.setattr(os, "killpg", self._killpg)

    def register(self, process) -> None:
        self.processes[process.pid] = process

    def mismatch(self, pid: int) -> None:
        """Simulate start_new_session not taking effect (pgid != pid)."""
        self.mismatched.add(pid)

    def dissolve(self, pgid: int) -> None:
        """Simulate an already-empty group (every member reaped)."""
        self.processes.pop(pgid, None)
        self.orphans.discard(pgid)

    def keep_orphan(self, pgid: int) -> None:
        """Keep a grandchild alive after the direct child accepts SIGTERM."""
        self.orphans.add(pgid)

    def _getpgid(self, pid: int) -> int:
        if pid in self.processes:
            if pid in self.mismatched:
                return pid + 1
            return pid  # start_new_session: the server is its own group leader
        return self._real_getpgid(pid)

    def _killpg(self, pgid: int, signum: int) -> None:
        if pgid == self.caller_pgid:
            raise AssertionError(f"VLLMServerProcess signalled the caller's process group {pgid}")
        self.attempts.append((pgid, signum))
        process = self.processes.get(pgid)
        if process is None and pgid not in self.orphans:
            raise ProcessLookupError(pgid)
        self.signals.append((pgid, signum))
        if signum == signal.SIGKILL:
            self.orphans.discard(pgid)
        if process is None:
            return
        try:
            if signum == signal.SIGTERM:
                process.terminate()
            elif signum == signal.SIGKILL:
                process.kill()
        except ProcessLookupError:
            pass


@pytest.fixture
def process_groups(monkeypatch) -> _ProcessGroupState:
    return _ProcessGroupState(monkeypatch)


def _completion() -> Completion:
    return Completion(
        token_ids=(12, 13),
        behavior_logprobs=(-0.2, -0.3),
        finish_reason="stop",
        policy_version=0,
        message={"role": "assistant", "content": "ok"},
        request_id="req-1",
    )


def _make_server(
    process,
    *,
    probe,
    groups,
    readiness_timeout: float = 0.2,
    terminate_grace: float = 0.05,
):
    spawn, spawn_calls = _fake_spawn(process, groups)
    server = VLLMServerProcess(
        ("vllm-server", "--enable-scale-out"),
        port=18090,
        env={"VLLM_SERVER_DEV_MODE": "1"},
        spawn=spawn,
        probe=probe,
        readiness_timeout_seconds=readiness_timeout,
        readiness_interval_seconds=0.01,
        terminate_grace_seconds=terminate_grace,
    )
    return server, spawn_calls


def _make_generator(
    service=None,
    *,
    process=None,
    probe=None,
    events=None,
    terminate_grace: float = 0.05,
    groups=None,
):
    service = service if service is not None else _FakeGeneratorService(events=events)
    process = process if process is not None else _FakeProcess(events=events)
    server, spawn_calls = _make_server(process, probe=probe, terminate_grace=terminate_grace, groups=groups)
    return GeneratorActor(service, server), process, spawn_calls


# ---------------------------------------------------------------------------
# Concurrent-endpoint marking: exactly the expected surface, all concurrent
# ---------------------------------------------------------------------------

_TRAINER_ENDPOINTS = frozenset(
    {
        "initialize",
        "train",
        "train_with_metrics",
        "train_stream_with_metrics",
        "begin_stream",
        "accumulate_stream",
        "get_dp_rank",
        "packed_stream_options",
        "accumulate_packed_stream",
        "finalize_stream",
        "abort_stream",
        "publish_weights",
        "save_checkpoint",
        "resume_state",
        "release_unused_memory",
        "close",
    }
)
_GENERATOR_ENDPOINTS = frozenset(
    {
        "health",
        "start",
        "generate",
        "probe",
        "pause",
        "resume",
        "verify_and_resume",
        "restore",
        "activate_pair",
        "current_version",
        "checksum",
        "hibernate",
        "wake_for_publish",
        "complete_wakeup",
        "close",
    }
)
_ROLLOUT_ENDPOINTS = frozenset({"run_group", "close"})
_ENVIRONMENT_ENDPOINTS = frozenset(
    {
        "device_binding",
        "score_session",
        "start_session",
        "step_session",
        "close_session",
        "close_all_sessions",
        "close",
    }
)


@pytest.mark.parametrize(
    ("actor_cls", "expected"),
    [
        (TrainerActor, _TRAINER_ENDPOINTS),
        (GeneratorActor, _GENERATOR_ENDPOINTS),
        (RolloutWorkerActor, _ROLLOUT_ENDPOINTS),
        (EnvironmentActor, _ENVIRONMENT_ENDPOINTS),
    ],
)
def test_actor_exposes_exactly_the_expected_concurrent_endpoints(actor_cls, expected):
    assert _endpoint_names(actor_cls) == set(expected)


# ---------------------------------------------------------------------------
# TrainerActor: delegation, exception forwarding, idempotent close
# ---------------------------------------------------------------------------


def test_trainer_actor_delegates_initialize():
    service = _FakeTrainerService()
    actor = TrainerActor(service)
    assert _run(_call(actor, "initialize")) is None
    assert service.calls == [("initialize",)]


def test_trainer_actor_returns_only_the_receipt_written_during_initialize():
    receipt = {"execution_source": "trainer_config"}

    class Service(_FakeTrainerService):
        async def initialize(self):
            await super().initialize()
            self.monitoring_output.state["trainer_performance"] = receipt

    service = Service()
    actor = TrainerActor(service)
    actor._worker_output = SimpleNamespace(monitor=None, state={"host": "private"})
    assert _run(_call(actor, "initialize")) == receipt
    assert service.calls == [("initialize",)]


def test_trainer_actor_train_forwards_groups_and_expected_version_verbatim():
    service = _FakeTrainerService()
    actor = TrainerActor(service)
    groups = [object(), object()]
    assert _run(_call(actor, "train", groups, 7)) == 8
    assert service.calls == [("train", groups, 7)]
    assert service.calls[0][1] is groups  # by reference: no copy, padding or re-render


def test_trainer_actor_train_with_metrics_delegates_and_returns_result_verbatim():
    result = SimpleNamespace(policy_version=8, metrics={"loss": 0.5})
    service = _FakeTrainerService(train_metrics_result=result)
    actor = TrainerActor(service)
    groups = [object(), object()]
    assert _run(_call(actor, "train_with_metrics", groups, 7)) is result
    assert service.calls == [("train_with_metrics", groups, 7)]
    assert service.calls[0][1] is groups  # by reference, like train


def test_trainer_actor_train_with_metrics_forwards_service_exceptions_unchanged():
    failure = RuntimeError("metrics exploded")
    service = _FakeTrainerService(fail=("train_with_metrics",), exception=failure)
    actor = TrainerActor(service)
    with pytest.raises(RuntimeError) as exc_info:
        _run(_call(actor, "train_with_metrics", [object()], 0))
    assert exc_info.value is failure


def test_trainer_actor_train_with_metrics_on_service_without_it_is_loud():
    """A pre-metrics trainer service has no train_with_metrics method: calling
    the endpoint is a loud AttributeError, never a silent fallback to train."""

    class _TrainOnlyService:
        def __init__(self):
            self.calls = []

        async def train(self, groups, expected_version):
            self.calls.append(("train", groups, expected_version))
            return expected_version + 1

    service = _TrainOnlyService()
    actor = TrainerActor(service)
    with pytest.raises(AttributeError):
        _run(_call(actor, "train_with_metrics", [object()], 0))
    assert service.calls == []  # the legacy train path was not touched either


def test_trainer_actor_publish_weights_forwards_version_and_returns_receipt():
    receipt = object()  # opaque canned WeightPublishReceipt
    service = _FakeTrainerService(receipt=receipt)
    actor = TrainerActor(service)
    assert _run(_call(actor, "publish_weights", 1)) is receipt
    assert service.calls == [("publish_weights", 1)]


def test_trainer_actor_save_checkpoint_and_resume_state_delegate_verbatim():
    resume = {"policy_version": 3, "data_cursor": 12}
    service = _FakeTrainerService(resume=resume)
    actor = TrainerActor(service)
    state = {"policy_version": 3, "data_cursor": 12, "step_serial": 3, "totals": {}}
    assert _run(_call(actor, "save_checkpoint", state, optimizer_updated=True)) is None
    assert _run(_call(actor, "resume_state")) is resume
    assert service.calls == [("save_checkpoint", state, True), ("resume_state",)]


def test_trainer_actor_release_unused_memory_delegates_and_returns_mapping_verbatim():
    released = {
        "allocated_before": 70,
        "reserved_before": 74,
        "allocated_after": 70,
        "reserved_after": 60,
        "released_reserved": 14,
    }
    service = _FakeTrainerService(release_result=released)
    actor = TrainerActor(service)
    assert _run(_call(actor, "release_unused_memory")) is released
    assert service.calls == [("release_unused_memory",)]


def test_trainer_actor_release_unused_memory_forwards_service_exceptions_unchanged():
    failure = RuntimeError("empty_cache exploded")
    service = _FakeTrainerService(fail=("release_unused_memory",), exception=failure)
    actor = TrainerActor(service)
    with pytest.raises(RuntimeError) as exc_info:
        _run(_call(actor, "release_unused_memory"))
    assert exc_info.value is failure


def test_trainer_actor_forwards_service_exceptions_unchanged():
    failure = RuntimeError("optimizer exploded")
    service = _FakeTrainerService(fail=("train",), exception=failure)
    actor = TrainerActor(service)
    with pytest.raises(RuntimeError) as exc_info:
        _run(_call(actor, "train", [object()], 0))
    assert exc_info.value is failure


def test_trainer_actor_close_is_idempotent():
    service = _FakeTrainerService()
    actor = TrainerActor(service)
    _run(_call(actor, "close"))
    _run(_call(actor, "close"))
    assert service.close_calls == 1


@pytest.mark.parametrize("owned", [False, True])
def test_trainer_close_timing_preserves_pg_ownership(monkeypatch, caplog, owned):
    import torch.distributed as dist

    caplog.set_level("INFO", logger="titaninfra.rl.runtime.actors")
    service = _FakeTrainerService()
    actor = TrainerActor(service)
    actor._owns_process_group = owned
    calls = []

    def destroy():
        assert service.close_calls == 1
        calls.append("pg")

    def close_monitor():
        assert calls == (["pg"] if owned else [])
        calls.append("monitor")

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "destroy_process_group", destroy)
    actor._worker_output = SimpleNamespace(monitor=None, close=close_monitor)
    _run(_call(actor, "close"))
    assert calls == (["pg", "monitor"] if owned else ["monitor"])
    assert f"pid={os.getpid()} outcome=returned pg_owned={owned}" in caplog.text
    assert ("pg_destroy_s=not_attempted" in caplog.text) is not owned
    assert "RL trainer monitoring close timing" in caplog.text


def test_trainer_close_failure_keeps_primary_exception_and_reports_phase(monkeypatch, caplog):
    import torch.distributed as dist

    caplog.set_level("INFO", logger="titaninfra.rl.runtime.actors")
    failure = RuntimeError("trainer resource close failed")
    service = _FakeTrainerService()

    async def fail_close():
        raise failure

    service.close = fail_close
    actor = TrainerActor(service)
    actor._owns_process_group = True
    monkeypatch.setattr(dist, "is_initialized", lambda: pytest.fail("service failure must precede PG inspection"))
    with pytest.raises(RuntimeError) as caught:
        _run(_call(actor, "close"))
    assert caught.value is failure
    assert "outcome=error pg_owned=True" in caplog.text
    assert "pg_destroy_s=not_attempted" in caplog.text


# ---------------------------------------------------------------------------
# RolloutWorkerActor: delegation, idempotent close
# ---------------------------------------------------------------------------


def test_rollout_worker_actor_delegates_run_group_verbatim():
    result = {"group_id": "g-1", "rollouts": []}  # opaque canned record
    service = _FakeRolloutService(result=result)
    actor = RolloutWorkerActor(service)
    sample = object()
    assert _run(_call(actor, "run_group", sample, "g-1", 4, 0)) is result
    assert service.calls == [("run_group", sample, "g-1", 4, 0)]
    assert service.calls[0][1] is sample


def test_rollout_worker_actor_close_is_idempotent():
    service = _FakeRolloutService()
    actor = RolloutWorkerActor(service)
    _run(_call(actor, "close"))
    _run(_call(actor, "close"))
    assert service.close_calls == 1


# ---------------------------------------------------------------------------
# EnvironmentActor: thin delegation, envelope passthrough, idempotent close
# ---------------------------------------------------------------------------


def _sample(sample_id="sample-1"):
    return Sample(sample_id=sample_id, messages=({"role": "user", "content": "hi"},))


def test_environment_actor_delegates_session_endpoints_verbatim():
    init = EnvInit(messages=({"role": "user", "content": "hi"},))
    step = EnvStep(done=False)
    service = _FakeEnvironmentService(init_result=init, step_result=step)
    actor = EnvironmentActor(service)
    sample = _sample()
    message = {"role": "assistant", "content": "a1"}

    assert _run(_call(actor, "start_session", "req-1", sample)) is init
    assert _run(_call(actor, "step_session", "req-1", message)) is step
    assert _run(_call(actor, "close_session", "req-1")) is None
    assert service.calls == [
        ("start_session", "req-1", sample),
        ("step_session", "req-1", message),
        ("close_session", "req-1"),
    ]
    assert service.calls[0][2] is sample  # by reference, no re-rendering


def test_environment_actor_returns_error_envelopes_unchanged():
    # Remote failures travel as values: the actor never raises, wraps or
    # rebuilds the envelope — the identical object crosses back.
    envelope = EnvRemoteError(kind="value_error", type_name="ValueError", message="bad sample")
    service = _FakeEnvironmentService(
        init_result=envelope,
        step_result=envelope,
        close_result=envelope,
    )
    actor = EnvironmentActor(service)

    assert _run(_call(actor, "start_session", "req-1", _sample())) is envelope
    assert _run(_call(actor, "step_session", "req-1", {"role": "assistant", "content": "x"})) is envelope
    assert _run(_call(actor, "close_session", "req-1")) is envelope


def test_environment_actor_close_all_sessions_returns_the_removed_count():
    service = _FakeEnvironmentService(close_all_result=3)
    actor = EnvironmentActor(service)
    assert _run(_call(actor, "close_all_sessions")) == 3
    assert service.close_all_calls == 1


def test_environment_actor_close_is_idempotent_and_delegates_to_close_all():
    service = _FakeEnvironmentService()
    actor = EnvironmentActor(service)
    _run(_call(actor, "close"))
    _run(_call(actor, "close"))
    assert service.close_all_calls == 1


def test_environment_actor_builds_its_service_from_a_factory():
    service = _FakeEnvironmentService(init_result=EnvInit(messages=({"role": "user", "content": "hi"},)))

    class _Factory:
        def __init__(self):
            self.build_calls = 0

        def build(self):
            self.build_calls += 1
            return service

    factory = _Factory()
    actor = EnvironmentActor(factory)
    assert factory.build_calls == 1
    assert isinstance(_run(_call(actor, "start_session", "req-1", _sample())), EnvInit)
    assert service.calls[0][0] == "start_session"


# ---------------------------------------------------------------------------
# _EnvironmentClient: deterministic per-session worker leases
# ---------------------------------------------------------------------------


class _EnvironmentEndpoint:
    """One session endpoint on a fake environment rank.

    ``result`` is returned verbatim (identity asserted by callers),
    ``responder`` derives the value from the call, ``error`` is raised as-is,
    and ``on_call`` observes the call before it resolves (used to prove the
    lease is popped before the close RPC). Only ``call_one`` is legal: the
    client must never fan a session call out over a rank dimension.
    """

    def __init__(self, result=None, *, responder=None, error=None, on_call=None):
        self._result = result
        self._responder = responder
        self._error = error
        self._on_call = on_call
        self.calls: list[tuple[tuple, dict]] = []

    async def call_one(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self._on_call is not None:
            self._on_call(*args, **kwargs)
        if self._error is not None:
            raise self._error
        if self._responder is not None:
            return self._responder(*args, **kwargs)
        return self._result

    async def call(self, *args, **kwargs):
        raise AssertionError("environment session calls must address one rank with call_one")


class _FakeEnvironmentRank:
    """One environment worker: its three session endpoints."""

    def __init__(self, *, init_result=None, step_result=None, close_result=None):
        self.start_session = _EnvironmentEndpoint(init_result)
        self.step_session = _EnvironmentEndpoint(step_result)
        self.close_session = _EnvironmentEndpoint(close_result)


class _FakeEnvironmentHandle:
    """Minimal multi-rank EnvironmentActor double.

    ``flatten("rank")`` returns this mesh view and ``slice(rank=i)`` returns
    rank ``i``'s endpoints; every rank records its own calls so lease routing
    is observable per worker. The rank-0 endpoint aliases keep the
    single-worker cases readable.
    """

    def __init__(self, *, ranks=1, init_result=None, step_result=None, close_result=None):
        self.ranks = [
            _FakeEnvironmentRank(
                init_result=init_result,
                step_result=step_result,
                close_result=close_result,
            )
            for _ in range(ranks)
        ]
        self.flatten_calls: list[str] = []
        self.slice_calls: list[int] = []

    def flatten(self, dimension: str) -> _FakeEnvironmentHandle:
        self.flatten_calls.append(dimension)
        return self

    def slice(self, *, rank: int) -> _FakeEnvironmentRank:
        self.slice_calls.append(rank)
        return self.ranks[rank]

    @property
    def start_session(self) -> _EnvironmentEndpoint:
        return self.ranks[0].start_session

    @property
    def step_session(self) -> _EnvironmentEndpoint:
        return self.ranks[0].step_session

    @property
    def close_session(self) -> _EnvironmentEndpoint:
        return self.ranks[0].close_session


def test_vector_actor_caches_device_evidence_and_forwards_only_lease_calls():
    from unittest.mock import AsyncMock

    binding = {"rank": 1, "device_id": "5", "device": "cuda:0", "gpu_uuid": "abc", "capacity": 4, "pid": 123}
    service = SimpleNamespace(
        start_session=AsyncMock(), step_session=AsyncMock(), score_session=AsyncMock(),
        close_session=AsyncMock(), close_all_sessions=AsyncMock(return_value=0),
    )

    class Factory:
        def build(self):
            self.device_binding = binding
            return service

    actor = EnvironmentActor(Factory())
    assert _run(_call(actor, "device_binding")) == binding
    assert _run(_call(EnvironmentActor(_FakeEnvironmentService()), "device_binding")) is None
    for method, args in (
        ("start_session", ("s", _sample(), 7, "a")),
        ("step_session", ("s", {"role": "assistant", "content": "[1]"}, "a", 1)),
        ("score_session", ("s", 7, "a", 1)),
        ("close_session", ("s", "a")),
    ):
        rpc = getattr(service, method)
        assert _run(_call(actor, method, *args)) is rpc.return_value
        rpc.assert_awaited_once_with(*args)
    _run(_call(actor, "close"))
    _run(_call(actor, "close"))
    service.close_all_sessions.assert_awaited_once_with()


def test_vector_client_pins_score_and_rejects_stale_closes_and_late_replies():
    async def exercise():
        handle = _FakeEnvironmentHandle(ranks=2)
        client = _EnvironmentClient(handle, 2)
        old, new = handle.ranks
        started = asyncio.Event()
        release = asyncio.Event()

        async def delayed(*args):
            started.set()
            await release.wait()
            return "stale"

        old.step_session = SimpleNamespace(call_one=delayed)
        new.score_session = _EnvironmentEndpoint("score")
        sample = _sample()
        await client.start_session("s", sample, 4, "a")
        assert isinstance(await client.start_session("s", sample, 4, "b"), EnvRemoteError)
        pending = asyncio.create_task(client.step_session("s", {}, "a", 1))
        await started.wait()
        await client.close_session("s", "a")
        await client.start_session("s", sample, 5, "b")
        release.set()
        assert isinstance(await pending, EnvRemoteError)
        assert isinstance(await client.step_session("s", {}, "a", 2), EnvRemoteError)
        assert isinstance(await client.score_session("s", 4, "a", 1), EnvRemoteError)
        await client.close_session("s", "a")
        await client.close_session("s")
        assert new.close_session.calls == []
        await client.step_session("s", {}, "b", 1)
        assert await client.score_session("s", 5, "b", 1) == "score"
        await client.close_session("s", "b")
        assert old.start_session.calls == [(("s", sample, 4, "a"), {})]
        assert new.start_session.calls == [(("s", sample, 5, "b"), {})]
        assert new.score_session.calls == [(("s", 5, "b", 1), {})]
        assert old.close_session.calls == [(("s", "a"), {})]
        assert new.close_session.calls == [(("s", "b"), {})]

    _run(exercise())


@pytest.mark.parametrize("cancel", [False, True])
def test_vector_start_registered_after_close_is_drained_on_its_original_rank(cancel):
    async def exercise():
        handle = _FakeEnvironmentHandle(ranks=2)
        client = _EnvironmentClient(handle, 2)
        old, new = handle.ranks
        entered, register, first_close = asyncio.Event(), asyncio.Event(), asyncio.Event()
        draining, release, drained = asyncio.Event(), asyncio.Event(), asyncio.Event()
        slots = set()
        closes = []

        async def delayed_start(sid, sample, version, lease):
            entered.set()
            await register.wait()
            slots.add((sid, lease))
            return EnvInit(sample.messages)

        async def close(sid, lease):
            closes.append((sid, lease))
            if (sid, lease) not in slots:
                first_close.set()
                return
            draining.set()
            await release.wait()
            slots.remove((sid, lease))
            drained.set()

        old.start_session = SimpleNamespace(call_one=delayed_start)
        old.close_session = SimpleNamespace(call_one=close)
        pending = asyncio.create_task(client.start_session("s", _sample(), 1, "old"))
        await entered.wait()
        if cancel:
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        else:
            await client.close_session("s", "old")
        # A queued reset may not return until close: waiting for start first deadlocks.
        await first_close.wait()
        await client.start_session("s", _sample(), 2, "new")
        register.set()
        await draining.wait()
        assert slots == {("s", "old")} and new.close_session.calls == []
        if not cancel:
            assert not pending.done()
        release.set()
        await drained.wait()
        if not cancel:
            assert isinstance(await pending, EnvRemoteError)
        assert closes == [("s", "old"), ("s", "old")] and not slots
        await client.step_session("s", {}, "new", 1)
        assert new.step_session.calls == [(("s", {}, "new", 1), {})]
        await client.close_session("s", "new")
        assert new.close_session.calls == [(("s", "new"), {})]

    _run(asyncio.wait_for(exercise(), timeout=5))


def test_environment_client_pins_each_session_to_one_worker():
    handle = _FakeEnvironmentHandle(ranks=2)
    client = _EnvironmentClient(handle, 2)
    sample = _sample()
    step = EnvStep(done=True)
    handle.ranks[1].step_session._result = step
    message = {"role": "assistant", "content": "a1"}

    _run(client.start_session("req-1", sample))
    _run(client.start_session("req-2", sample))
    # Re-starting an existing session reuses its lease instead of rerouting:
    # the remote duplicate-start answer is preserved, never dodged.
    _run(client.start_session("req-1", sample))
    assert _run(client.step_session("req-2", message)) is step
    _run(client.close_session("req-1"))
    _run(client.close_session("req-2"))

    # One slice per configured worker; a reused session never re-slices.
    assert handle.slice_calls == [0, 1]
    rank0, rank1 = handle.ranks
    assert [call[0][0] for call in rank0.start_session.calls] == ["req-1", "req-1"]
    assert [call[0][0] for call in rank1.start_session.calls] == ["req-2"]
    assert rank0.step_session.calls == []
    assert [call[0] for call in rank1.step_session.calls] == [("req-2", message)]
    assert [call[0][0] for call in rank0.close_session.calls] == ["req-1"]
    assert [call[0][0] for call in rank1.close_session.calls] == ["req-2"]


def test_concurrent_duplicate_start_reuses_the_lease_and_preserves_the_remote_error():
    init = EnvInit(messages=({"role": "user", "content": "hi"},))
    duplicate = EnvRemoteError(
        kind="value_error",
        type_name="ValueError",
        message="environment session 'req-1' is already active",
    )

    async def exercise():
        handle = _FakeEnvironmentHandle(ranks=2)
        rank0 = handle.ranks[0]
        first_entered = asyncio.Event()
        release_first = asyncio.Event()

        class _GatedStart(_EnvironmentEndpoint):
            async def call_one(self, *args, **kwargs):
                self.calls.append((args, kwargs))
                if len(self.calls) == 1:
                    first_entered.set()
                    await release_first.wait()
                    return init
                return duplicate

        rank0.start_session = _GatedStart()
        client = _EnvironmentClient(handle, 2)
        first = asyncio.create_task(client.start_session("req-1", _sample()))
        await first_entered.wait()
        # The lease already exists while the first start is in flight, so the
        # duplicate start goes to the same rank and sees the remote error.
        second = await client.start_session("req-1", _sample())
        assert second is duplicate
        release_first.set()
        assert await first is init

        assert len(rank0.start_session.calls) == 2
        assert handle.ranks[1].start_session.calls == []

    asyncio.run(exercise())


def test_unknown_step_returns_the_local_value_error_envelope_without_rpc():
    handle = _FakeEnvironmentHandle(ranks=2)
    client = _EnvironmentClient(handle, 2)
    result = _run(client.step_session("ghost", {"role": "assistant", "content": "a"}))
    # Byte-identical to EnvironmentSessionService's unknown-session answer.
    assert result == EnvRemoteError(
        kind="value_error",
        type_name="ValueError",
        message="unknown environment session 'ghost'",
    )
    assert all(rank.step_session.calls == [] for rank in handle.ranks)


def test_unknown_close_is_a_local_noop_without_rpc():
    handle = _FakeEnvironmentHandle(ranks=2)
    client = _EnvironmentClient(handle, 2)
    assert _run(client.close_session("ghost")) is None
    assert all(rank.close_session.calls == [] for rank in handle.ranks)


def test_close_pops_the_lease_before_the_remote_close():
    handle = _FakeEnvironmentHandle(ranks=2)
    client = _EnvironmentClient(handle, 2)
    _run(client.start_session("req-1", _sample()))
    observed: dict[str, bool] = {}

    def on_close(session_id):
        observed["lease_present"] = session_id in client._session_workers

    handle.ranks[0].close_session._on_call = on_close
    assert _run(client.close_session("req-1")) is None
    assert observed == {"lease_present": False}
    # The popped lease makes a racing step the local unknown answer, and a
    # second close stays local: exactly one close RPC ever left this process.
    assert _run(client.step_session("req-1", {"role": "assistant", "content": "a"})).kind == "value_error"
    assert _run(client.close_session("req-1")) is None
    assert len(handle.ranks[0].close_session.calls) == 1
    assert handle.ranks[0].step_session.calls == []


def test_close_rpc_error_returns_once_without_retry_or_failover():
    envelope = EnvRemoteError(kind="error", type_name="RuntimeError", message="env close failed")
    handle = _FakeEnvironmentHandle(ranks=2, close_result=envelope)
    client = _EnvironmentClient(handle, 2)
    _run(client.start_session("req-1", _sample()))
    _run(client.start_session("req-2", _sample()))

    assert _run(client.close_session("req-2")) is envelope
    assert len(handle.ranks[1].close_session.calls) == 1
    assert handle.ranks[0].close_session.calls == []
    # The lease is already gone, so nothing can retry (or reroute) the close.
    assert _run(client.close_session("req-2")) is None
    assert len(handle.ranks[1].close_session.calls) == 1


def test_worker_rpc_errors_propagate_without_failover():
    boom = RuntimeError("rank 1 environment blew up")
    handle = _FakeEnvironmentHandle(ranks=2)
    client = _EnvironmentClient(handle, 2)
    _run(client.start_session("req-1", _sample()))
    _run(client.start_session("req-2", _sample()))
    handle.ranks[1].step_session._error = boom

    with pytest.raises(RuntimeError) as excinfo:
        _run(client.step_session("req-2", {"role": "assistant", "content": "a"}))
    assert excinfo.value is boom
    assert handle.ranks[0].step_session.calls == []

    # The lease survives the failure: the retry stays on the pinned worker.
    handle.ranks[1].step_session._error = None
    handle.ranks[1].step_session._result = EnvStep(done=True)
    assert isinstance(
        _run(client.step_session("req-2", {"role": "assistant", "content": "a"})), EnvStep
    )
    assert handle.ranks[0].step_session.calls == []


def test_start_rpc_errors_propagate_without_reassigning_the_session():
    boom = RuntimeError("rank 1 start blew up")
    handle = _FakeEnvironmentHandle(ranks=2)
    handle.ranks[1].start_session._error = boom
    client = _EnvironmentClient(handle, 2)
    sample = _sample()
    _run(client.start_session("req-1", sample))

    with pytest.raises(RuntimeError) as excinfo:
        _run(client.start_session("req-2", sample))
    assert excinfo.value is boom
    assert handle.ranks[0].start_session.calls == [(("req-1", sample), {})]
    # The failed session keeps the lease assigned to worker 1; nothing is
    # rerouted to worker 0 after the failure.
    handle.ranks[1].start_session._error = None
    _run(client.start_session("req-2", sample))
    assert len(handle.ranks[0].start_session.calls) == 1
    assert len(handle.ranks[1].start_session.calls) == 2


@pytest.mark.parametrize(
    "workers",
    [0, -1, True, False, 1.0, "2", None],
    ids=["zero", "negative", "true", "false", "float", "string", "none"],
)
def test_environment_client_rejects_invalid_worker_counts_before_touching_the_actor(workers):
    handle = _FakeEnvironmentHandle(ranks=2)
    with pytest.raises(ValueError, match="positive integer"):
        _EnvironmentClient(handle, workers)
    assert handle.flatten_calls == []
    assert handle.slice_calls == []


def test_single_worker_client_keeps_every_session_on_rank_zero():
    handle = _FakeEnvironmentHandle(ranks=1)
    client = _EnvironmentClient(handle, 1)
    sample = _sample()
    message = {"role": "assistant", "content": "a1"}

    _run(client.start_session("req-1", sample))
    _run(client.start_session("req-2", sample))
    _run(client.step_session("req-2", message))
    _run(client.close_session("req-1"))

    assert handle.slice_calls == [0]
    assert [call[0][0] for call in handle.start_session.calls] == ["req-1", "req-2"]
    assert [call[0] for call in handle.step_session.calls] == [("req-2", message)]
    assert [call[0][0] for call in handle.close_session.calls] == ["req-1"]


def test_environment_client_returns_error_envelopes_unchanged():
    envelope = EnvRemoteError(kind="error", type_name="RuntimeError", message="env blew up")
    handle = _FakeEnvironmentHandle(init_result=envelope)
    client = _EnvironmentClient(handle, 1)
    assert _run(client.start_session("req-1", _sample())) is envelope


# ---------------------------------------------------------------------------
# RolloutWorkerActor environment-handle wiring
# ---------------------------------------------------------------------------


def test_rollout_actor_factory_receives_the_wrapped_environment_client():
    service = _FakeRolloutService(result="group")

    class _Factory:
        def __init__(self):
            self.received_environment = None

        def build(self, *, generator, environment=None):
            self.received_environment = environment
            return service

    factory = _Factory()
    init = EnvInit(messages=({"role": "user", "content": "hi"},))
    handle = _FakeEnvironmentHandle(ranks=2, init_result=init)
    RolloutWorkerActor(
        factory,
        generator=_FakeGeneratorHandle(),
        environment=handle,
        environment_workers=2,
    )

    client = factory.received_environment
    assert isinstance(client, _EnvironmentClient)
    # The configured count reaches the client: the second session lands on
    # the second environment worker.
    assert _run(client.start_session("req-1", _sample())) is init
    assert _run(client.start_session("req-2", _sample())) is init
    assert handle.slice_calls == [0, 1]
    assert [call[0][0] for call in handle.ranks[0].start_session.calls] == ["req-1"]
    assert [call[0][0] for call in handle.ranks[1].start_session.calls] == ["req-2"]


def test_rollout_actor_requires_the_environment_worker_count_for_a_handle():
    class _Factory:
        def __init__(self):
            self.build_calls = 0

        def build(self, *, generator, environment=None):
            self.build_calls += 1
            return _FakeRolloutService()

    factory = _Factory()
    with pytest.raises(ValueError, match="environment_workers"):
        RolloutWorkerActor(
            factory,
            generator=_FakeGeneratorHandle(),
            environment=_FakeEnvironmentHandle(ranks=2),
        )
    assert factory.build_calls == 0


def test_rollout_actor_rejects_a_worker_count_without_the_environment_handle():
    class _Factory:
        def __init__(self):
            self.build_calls = 0

        def build(self, *, generator, environment=None):
            self.build_calls += 1
            return _FakeRolloutService()

    factory = _Factory()
    with pytest.raises(ValueError, match="environment"):
        RolloutWorkerActor(factory, generator=_FakeGeneratorHandle(), environment_workers=2)
    assert factory.build_calls == 0


@pytest.mark.parametrize(
    "workers",
    [0, -1, True, False, 1.0, "2"],
    ids=["zero", "negative", "true", "false", "float", "string"],
)
def test_rollout_actor_rejects_invalid_environment_worker_counts_before_building(workers):
    class _Factory:
        def __init__(self):
            self.build_calls = 0

        def build(self, *, generator, environment=None):
            self.build_calls += 1
            return _FakeRolloutService()

    factory = _Factory()
    handle = _FakeEnvironmentHandle(ranks=2)
    with pytest.raises(ValueError, match="positive integer"):
        RolloutWorkerActor(
            factory,
            generator=_FakeGeneratorHandle(),
            environment=handle,
            environment_workers=workers,
        )
    assert factory.build_calls == 0
    assert handle.flatten_calls == []


def test_rollout_actor_direct_service_rejects_an_environment_handle():
    # A built service plus an environment handle is a wiring error: the handle
    # could never reach the already-constructed service.
    with pytest.raises(ValueError, match="environment"):
        RolloutWorkerActor(
            _FakeRolloutService(),
            environment=_FakeEnvironmentHandle(),
            environment_workers=1,
        )


def test_rollout_actor_direct_service_rejects_an_environment_worker_count():
    with pytest.raises(ValueError, match="environment"):
        RolloutWorkerActor(_FakeRolloutService(), environment_workers=1)


# ---------------------------------------------------------------------------
# GeneratorActor: lifecycle ownership plus thin delegation
# ---------------------------------------------------------------------------


def test_generator_actor_start_spawns_once_and_waits_for_readiness(process_groups):
    service = _FakeGeneratorService()
    probe = _FakeProbe([False, ConnectionRefusedError("still booting"), True])
    actor, process, spawn_calls = _make_generator(service, probe=probe, groups=process_groups)
    assert _run(_call(actor, "start")) is None
    assert len(spawn_calls) == 1
    command, env, start_new_session = spawn_calls[0]
    assert start_new_session is True
    assert command == ("vllm-server", "--enable-scale-out")
    assert env["VLLM_SERVER_DEV_MODE"] == "1"
    # Readiness polls the verified 0.33.1 dev-mode weight endpoint.
    assert probe.urls
    assert all(url == "http://127.0.0.1:18090/weight_info" for url in probe.urls)
    # The service's version-0 born evidence commits only after the process is ready.
    assert service.start_calls == 1
    assert _run(_call(actor, "health")) == {
        "actor_pid": os.getpid(), "server_pid": process.pid, "server_exit": None,
    }


@pytest.mark.parametrize("mode", ["stock", "paired"])
def test_managed_server_uses_only_its_configured_checksum_environment(process_groups, monkeypatch, mode):
    inherited = {
        "TITANINFRA_FULL_CHECKSUM_MODE": "paired",
        "TITANINFRA_FULL_CHECKSUM_BUFFER_MIB": "63",
        "TITANINFRA_FULL_CHECKSUM_REPLICA": "7",
    }
    for key, value in inherited.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    cache = {
        "FLASHINFER_WORKSPACE_BASE": "/cache/flashinfer",
        "TRITON_CACHE_DIR": "/cache/triton",
        "PYTHONHASHSEED": "0",
        "TORCH_COMPILE_ON_ONE_RANK": "1",
        "VLLM_COMPILE_ON_ONE_RANK": "0",
        "TORCHINDUCTOR_AUTOGRAD_CACHE": "0",
        "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
        "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR": "/cache/autotune",
    }
    for key, value in cache.items():
        monkeypatch.setenv(key, value)
    configured = (
        {}
        if mode == "stock"
        else {
            "TITANINFRA_FULL_CHECKSUM_MODE": mode,
            "TITANINFRA_FULL_CHECKSUM_BUFFER_MIB": "16",
            "TITANINFRA_FULL_CHECKSUM_REPLICA": "0",
        }
    )
    spawn, calls = _fake_spawn(_FakeProcess(), process_groups)
    server = VLLMServerProcess(("vllm-server",), port=18090, env=configured, spawn=spawn, probe=_FakeProbe([True]))
    _run(server.start())
    _run(server.close())
    child = calls[0][1]
    assert {key: child[key] for key in inherited if key in child} == configured
    assert {key: child[key] for key in cache} == cache
    assert child["CUDA_VISIBLE_DEVICES"] == "2"
    assert {key: os.environ[key] for key in inherited} == inherited


def test_generator_actor_start_raises_when_server_never_becomes_ready(process_groups):
    service = _FakeGeneratorService()
    probe = _FakeProbe([False] * 100)
    actor, process, _ = _make_generator(service, probe=probe, groups=process_groups)
    with pytest.raises(VLLMServerProcessError) as exc_info:
        _run(_call(actor, "start"))
    assert "readiness" in str(exc_info.value)
    assert process.terminate_calls == 1  # the half-started server is cleaned up
    assert service.start_calls == 0  # born evidence never commits on a dead server
    # Fail-closed terminal state: a second start is loud, never a silent success.
    with pytest.raises(VLLMServerProcessError, match="terminal"):
        _run(_call(actor, "start"))


def test_generator_actor_start_fails_fast_when_engine_exits_mid_boot(process_groups):
    # The direct server regression through the actor: the engine dies during
    # boot, start raises fast with pid + exit code, and the version-0 born
    # evidence never runs against the dead server.
    service = _FakeGeneratorService()
    process = _FakeProcess()
    probe = _ProbeThenExit(process)
    actor, _, spawn_calls = _make_generator(
        service, process=process, probe=probe, groups=process_groups
    )

    with pytest.raises(VLLMServerProcessError, match=f"process {process.pid} exited with code 1"):
        _run(asyncio.wait_for(_call(actor, "start"), timeout=5.0))

    assert probe.calls == 1
    assert service.start_calls == 0  # born evidence never commits
    assert len(spawn_calls) == 1
    # The owned group is cleaned up and the server is fail-closed afterwards.
    assert process_groups.signals == [
        (process.pid, signal.SIGTERM),
        (process.pid, signal.SIGKILL),
    ]
    with pytest.raises(VLLMServerProcessError, match="terminal"):
        _run(_call(actor, "start"))


def test_generator_actor_start_closes_server_when_born_evidence_fails(process_groups):
    failure = RuntimeError("born evidence rejected")
    service = _FakeGeneratorService(fail=("start",), exception=failure)
    events: list[str] = []
    process = _FakeProcess(events=events)
    actor, _, _ = _make_generator(service, process=process, probe=_FakeProbe([True]), groups=process_groups)
    with pytest.raises(RuntimeError) as exc_info:
        _run(_call(actor, "start"))
    assert exc_info.value is failure  # the service error propagates unchanged
    assert service.start_calls == 1
    # The owned group is terminated and finally killed before the error escapes.
    assert events == ["process.terminate", "process.kill"]
    assert process.terminate_calls == 1
    assert process.kill_calls == 1
    # The server is fail-closed afterwards: restarting cannot resurrect it.
    with pytest.raises(VLLMServerProcessError, match="terminal"):
        _run(_call(actor, "start"))


def test_generator_actor_delegates_generate_verbatim(process_groups):
    completion = _completion()
    service = _FakeGeneratorService(completion=completion)
    actor, _, _ = _make_generator(service, groups=process_groups)
    result = _run(_call(actor, "generate", "req-9", [10, 11], max_tokens=32))
    assert result is completion
    default_result = _run(_call(actor, "generate", "req-10", [20]))
    assert default_result is completion
    assert service.calls == [
        ("generate", "req-9", (10, 11), 32),
        ("generate", "req-10", (20,), None),
    ]


def test_generator_actor_forwards_service_exceptions_unchanged(process_groups):
    failure = RuntimeError("generate endpoint 500")
    service = _FakeGeneratorService(fail=("generate",), exception=failure)
    actor, _, _ = _make_generator(service, groups=process_groups)
    with pytest.raises(RuntimeError) as exc_info:
        _run(_call(actor, "generate", "req-1", [1]))
    assert exc_info.value is failure


@pytest.mark.parametrize("mode", ["success", "transport", "cancelled"])
def test_generator_actor_rechecks_owned_exit_and_keeps_failure_context(process_groups, mode):
    from titaninfra.rl.backends.vllm.errors import VLLMTransportError

    async def exercise():
        failure = VLLMTransportError("generate failed")
        errors, ownership = [], []

        async def generate(*args, **kwargs):
            process.release_exit(-9)
            if mode == "cancelled":
                raise asyncio.CancelledError
            if mode == "transport":
                raise failure from ConnectionRefusedError()
            return _completion()

        actor, process, _ = _make_generator(
            SimpleNamespace(generate=generate, start=_FakeGeneratorService().start),
            probe=_FakeProbe([True]), groups=process_groups,
        )
        await _call(actor, "start")
        actor._worker_output = SimpleNamespace(
            monitor=None, failure=errors.append, server_ownership=lambda **fields: ownership.append(fields)
        )
        if mode == "cancelled":
            with pytest.raises(asyncio.CancelledError):
                await _call(actor, "generate", "req-1", [1])
            return
        reply = await _call(actor, "generate", "req-1", [1])
        assert isinstance(reply, RolloutPolicyFailure)
        assert f"pid={process.pid} exited with code -9" in reply.reason and "req-1" in reply.reason
        assert len(errors) == 1 and isinstance(errors[0], RolloutPolicyError)
        assert ownership[0]["pid"] == process.pid and ownership[0]["owned"] is True
        if mode == "transport":
            assert errors[0].__cause__ is failure
            assert isinstance(failure.__cause__, ConnectionRefusedError)

    _run(exercise())


@pytest.mark.parametrize("managed", [False, True])
def test_generator_actor_does_not_promote_unconfirmed_transport_failure(process_groups, managed):
    from titaninfra.rl.backends.vllm.errors import VLLMTransportError

    failure = VLLMTransportError("connection refused")
    failure.__cause__ = ConnectionRefusedError()
    service = _FakeGeneratorService(fail=("generate",), exception=failure)
    if managed:
        actor, _, _ = _make_generator(service, probe=_FakeProbe([True]), groups=process_groups)
        _run(_call(actor, "start"))
    else:
        actor = GeneratorActor(service, SimpleNamespace(_process=SimpleNamespace(pid=1, returncode=0), _pgid=1))
    with pytest.raises(VLLMTransportError) as raised:
        _run(_call(actor, "generate", "r", [1]))
    assert raised.value is failure


def test_policy_failure_roundtrips_through_generator_and_rollout_actor_replies(process_groups):
    _assert_fatal_rollout_reply(process_groups, exited=False)


def test_owned_server_exit_zero_stops_rollout_before_request(process_groups):
    _assert_fatal_rollout_reply(process_groups, exited=True)


def _assert_fatal_rollout_reply(process_groups, *, exited):
    from titaninfra.rl.services.generator_pool import GeneratorPool
    from titaninfra.rl.services.rollout_router import RolloutGroupRouter

    async def exercise():
        reason = "generation weight-version drift: request r used policy 1, expected 0"
        service = _FakeGeneratorService(fail=("generate",), exception=RolloutPolicyError(reason))
        generator, process, _ = _make_generator(service, probe=_FakeProbe([True]), groups=process_groups)
        if exited:
            await _call(generator, "start")
            process.release_exit(0)
            reason = f"owned vLLM server pid={process.pid} exited with code 0 during generation for request 'r'"

        class ActorWire:
            def flatten(self, dimension):
                assert dimension == "rank"
                return self

            def slice(self, *, rank):
                assert rank == 0
                return self

            @staticmethod
            async def roundtrip(actor, method, *args, **kwargs):
                result = await _call(actor, method, *args, **kwargs)
                assert result == RolloutPolicyFailure(reason)
                return pickle.loads(pickle.dumps(result))

            @property
            def generate(self):
                async def call_one(*args, **kwargs):
                    return await self.roundtrip(generator, "generate", *args, **kwargs)

                return SimpleNamespace(call_one=call_one)

            @property
            def run_group(self):
                async def call_one(*args, **kwargs):
                    return await self.roundtrip(rollout, "run_group", *args, **kwargs)

                return SimpleNamespace(call_one=call_one)

        wire = ActorWire()
        pool = GeneratorPool.from_actors(wire)

        async def run_group(sample, group_id, group_size, policy_version):
            try:
                return await pool.generate("r", (1,))
            finally:
                pool.release_session("r")

        rollout = RolloutWorkerActor(SimpleNamespace(run_group=run_group))
        router = RolloutGroupRouter.from_actor(wire, 1)
        with pytest.raises(RolloutPolicyError) as raised:
            await router.run_group(object(), "g1-0", 1, 0)
        assert str(raised.value) == reason
        if exited:
            assert service.calls == []
        assert router.active_groups == ()
        assert pool.active_session_leases == ()

    _run(exercise())


def test_generator_actor_delegates_commit_seam_verbatim(process_groups):
    completion = _completion()
    service = _FakeGeneratorService(completion=completion)
    actor, _, _ = _make_generator(service, groups=process_groups)
    receipt = object()  # opaque canned WeightPublishReceipt

    assert _run(_call(actor, "pause")) is None  # actor mirrors the service defaults
    assert _run(_call(actor, "pause", mode="wait", clear_cache=True)) is None
    assert _run(_call(actor, "verify_and_resume", 1, receipt)) == {"policy_version": 1}
    assert _run(_call(actor, "probe", 1)) is completion
    assert _run(_call(actor, "resume")) is None
    assert _run(_call(actor, "current_version")) == "default"
    assert _run(_call(actor, "checksum")) == {"model.embed_tokens.weight": "abc123"}
    assert service.calls == [
        ("pause", "abort", True),
        ("pause", "wait", True),  # controller quiesces generation before any weight bytes move
        ("verify_and_resume", 1, receipt),
        ("probe", 1),
        ("resume",),
        ("current_version",),
        ("checksum",),
    ]


def test_generator_actor_restore_returns_service_evidence_verbatim(process_groups):
    evidence = {"restored": True, "weight_version": "3", "rank_count": 1}
    service = _FakeGeneratorService(restore_result=evidence)
    actor, _, _ = _make_generator(service, groups=process_groups)
    receipt = object()  # opaque canned WeightPublishReceipt

    assert _run(_call(actor, "restore", 3, receipt)) is evidence
    assert service.calls == [("restore", 3, receipt)]


@pytest.mark.parametrize("method", ["verify_and_resume", "restore"])
@pytest.mark.parametrize("online", [False, True])
def test_generator_pool_admission_through_rank_zero_actors(process_groups, method, online):
    from unittest.mock import AsyncMock, Mock

    from titaninfra.rl.inkling2_draft_publication import DraftVerification
    from titaninfra.rl.services.generator_pool import GeneratorPool
    from titaninfra.rl.types import WeightVerification

    def endpoint(actor, name):
        async def dispatch(*args, **kwargs):
            return await _call(actor, name, *args, **kwargs)

        return SimpleNamespace(call_one=AsyncMock(side_effect=dispatch))

    receipt = SimpleNamespace(num_generators=2)
    target, draft = "a" * 64, "b" * 64
    proof = WeightVerification(
        policy_version=2,
        previous_policy_version=0 if method == "restore" else 1,
        weight_version="2",
        checksum_count=1,
        total_tensor_count=1,
        last_full_verified_version=2,
        changed=1,
        unchanged=0,
        changed_keys=("target",),
        added=(),
        removed=(),
        inventory_sha256=target,
    )
    if online:
        receipt.draft_export = {"draft_receipt": {"policy_version": 2, "draft_version": 1}}
        pair = {**receipt.draft_export, "target_inventory_sha256": target}
        proof = DraftVerification.from_target(proof, pair, 0.0, draft)

    handles = []
    for rank in range(2):
        service = _FakeGeneratorService()
        setattr(service, method, AsyncMock(return_value=proof))
        service.activate_pair = AsyncMock(return_value=0.125 * (rank + 1))
        actor, _, _ = _make_generator(service, groups=process_groups)
        rank0 = SimpleNamespace(activate_pair=endpoint(actor, "activate_pair"))
        setattr(rank0, method, endpoint(actor, method))
        handle = Mock()
        handle.flatten.return_value.slice.return_value = rank0
        handles.append((handle, rank0, service))

    pool = GeneratorPool.from_actors([handle for handle, _, _ in handles])
    verified = _run(getattr(pool, method)(2, receipt))
    assert verified.resume_rpc_seconds == (0.25 if online else 0.0)
    for handle, rank0, service in handles:
        handle.flatten.assert_called_once_with("rank")
        handle.flatten.return_value.slice.assert_called_once_with(rank=0)
        for verify, activate in (
            (getattr(rank0, method).call_one, rank0.activate_pair.call_one),
            (getattr(service, method), service.activate_pair),
        ):
            if online:
                verify.assert_awaited_once_with(2, receipt, defer_admission=True)
                activate.assert_awaited_once_with(2, target, draft)
            else:
                verify.assert_awaited_once_with(2, receipt)
                activate.assert_not_called()


def test_generator_actor_delegates_sleep_phase_methods_verbatim(process_groups):
    service = _FakeGeneratorService()
    actor, _, _ = _make_generator(service, groups=process_groups)

    assert _run(_call(actor, "hibernate")) is None
    assert _run(_call(actor, "wake_for_publish")) is None
    assert _run(_call(actor, "complete_wakeup")) is None
    assert service.calls == [("hibernate",), ("wake_for_publish",), ("complete_wakeup",)]


def test_generator_actor_forwards_sleep_phase_exceptions_unchanged(process_groups):
    failure = RuntimeError("wake_up endpoint 500")
    service = _FakeGeneratorService(fail=("wake_for_publish",), exception=failure)
    actor, _, _ = _make_generator(service, groups=process_groups)

    with pytest.raises(RuntimeError) as exc_info:
        _run(_call(actor, "wake_for_publish"))
    assert exc_info.value is failure


def test_generator_actor_close_drains_service_then_terminates_process_idempotently(process_groups):
    events: list[str] = []
    service = _FakeGeneratorService(events=events)
    process = _FakeProcess(events=events)
    actor, _, _ = _make_generator(service, process=process, probe=_FakeProbe([True]), groups=process_groups)
    _run(_call(actor, "start"))
    _run(_call(actor, "close"))
    _run(_call(actor, "close"))
    assert events == ["service.close", "process.terminate", "process.kill"]
    assert service.close_calls == 1
    assert process.terminate_calls == 1
    assert process.kill_calls == 1
    assert process_groups.attempts == [
        (process.pid, signal.SIGTERM),
        (process.pid, signal.SIGKILL),
    ]


# ---------------------------------------------------------------------------
# VLLMServerProcess: readiness, controlled termination, idempotent close
# ---------------------------------------------------------------------------


def test_server_process_close_before_start_is_a_noop(process_groups):
    process = _FakeProcess()
    server, _ = _make_server(process, probe=_FakeProbe([True]), groups=process_groups)
    assert _run(server.close()) is None
    assert process.terminate_calls == 0
    assert process.kill_calls == 0


def test_server_process_close_terminates_and_waits_for_exit(process_groups):
    process = _FakeProcess(exit_on_terminate=True)
    server, _ = _make_server(process, probe=_FakeProbe([True]), groups=process_groups)
    _run(server.start())
    assert _run(server.close()) is None
    assert process.terminate_calls == 1
    assert process.kill_calls == 1
    # Both signals target the server's OWN group only; never the caller's.
    assert process_groups.signals == [
        (process.pid, signal.SIGTERM),
        (process.pid, signal.SIGKILL),
    ]
    assert process_groups.attempts == process_groups.signals
    assert process.pid != process_groups.caller_pgid


def test_server_process_close_accepts_an_already_dead_pid(process_groups):
    class AlreadyDeadProcess(_FakeProcess):
        def terminate(self):
            self.terminate_calls += 1
            raise ProcessLookupError("process already exited")

    process = AlreadyDeadProcess()
    process._settle(-9)
    server, _ = _make_server(process, probe=_FakeProbe([True]), groups=process_groups)
    _run(server.start())

    assert _run(server.close()) is None
    assert _run(server.close()) is None
    assert process.terminate_calls == 1
    assert process.kill_calls == 1
    assert process_groups.attempts == [
        (process.pid, signal.SIGTERM),
        (process.pid, signal.SIGKILL),
    ]


def test_server_process_spawns_into_its_own_session_and_group(process_groups):
    process = _FakeProcess()
    server, spawn_calls = _make_server(process, probe=_FakeProbe([True]), groups=process_groups)
    _run(server.start())
    # start_new_session=True was passed to the spawn factory and the server
    # was verified to lead its own process group (pgid == pid).
    assert spawn_calls[0][2] is True
    assert server._pgid == process.pid
    assert process_groups.signals == []


def test_server_process_spawn_aborts_loudly_without_group_leadership(process_groups):
    process = _FakeProcess()
    server, spawn_calls = _make_server(process, probe=_FakeProbe([True]), groups=process_groups)
    process_groups.mismatch(process.pid)  # start_new_session did not take effect

    with pytest.raises(VLLMServerProcessError, match="process-group leader"):
        _run(server.start())
    # The direct child is safely terminated and reaped, and NO process group
    # is ever signalled — least of all the caller's shared group.
    assert process.terminate_calls == 1
    assert process.kill_calls == 0
    assert process_groups.attempts == []
    assert process_groups.signals == []
    assert len(spawn_calls) == 1
    assert server._process is None  # nothing half-owned remains


def test_server_process_close_with_already_empty_group_still_signals_and_is_idempotent(
    process_groups,
):
    process = _FakeProcess()
    process._settle(-9)  # direct child long dead, group already reaped
    server, _ = _make_server(process, probe=_FakeProbe([True]), groups=process_groups)
    _run(server.start())
    process_groups.dissolve(process.pid)

    assert _run(server.close()) is None
    # Both group signals are attempted even though the direct child is gone;
    # ProcessLookupError (empty group) is the idempotent no-op.
    expected_attempts = [
        (process.pid, signal.SIGTERM),
        (process.pid, signal.SIGKILL),
    ]
    assert process_groups.attempts == expected_attempts
    assert process_groups.signals == []
    assert _run(server.close()) is None
    assert process_groups.attempts == expected_attempts


def test_server_process_close_escalates_on_timeout_and_retries_failed_reap(
    process_groups, monkeypatch
):
    process = _FakeProcess(exit_on_terminate=False)
    server, _ = _make_server(
        process,
        probe=_FakeProbe([True]),
        terminate_grace=0.02,
        groups=process_groups,
    )
    _run(server.start())

    # The first wait timeout triggers SIGKILL. If the child still has no
    # exit status, the second timeout must reach the caller and allow retry.
    with monkeypatch.context() as delayed_reap:
        delayed_reap.setattr(process, "_settle", lambda returncode: None)
        with pytest.raises(TimeoutError):
            _run(server.close())
    assert process.terminate_calls == process.kill_calls == 1

    assert _run(server.close()) is None
    assert process.terminate_calls == process.kill_calls == 2
    assert process.returncode == -9


def test_server_process_close_kills_process_that_ignores_terminate(process_groups):
    process = _FakeProcess(exit_on_terminate=False)  # wedged: survives SIGTERM
    server, _ = _make_server(process, probe=_FakeProbe([True]), terminate_grace=0.02, groups=process_groups)
    _run(server.start())
    assert _run(server.close()) is None
    assert process.terminate_calls == 1
    assert process.kill_calls == 1  # controlled escalation, no lingering server
    assert process_groups.signals == [
        (process.pid, signal.SIGTERM),
        (process.pid, signal.SIGKILL),
    ]


def test_server_process_failed_start_cleans_up_and_close_stays_idempotent(process_groups):
    process = _FakeProcess()
    server, spawn_calls = _make_server(
        process, probe=_FakeProbe([False] * 200), readiness_timeout=0.05, groups=process_groups
    )
    with pytest.raises(VLLMServerProcessError) as exc_info:
        _run(server.start())
    assert "readiness" in str(exc_info.value)
    assert len(spawn_calls) == 1
    assert spawn_calls[0][2] is True  # spawn must request its own session
    assert process.terminate_calls == 1  # failed readiness terminates the server
    assert process.kill_calls == 1
    assert process_groups.signals == [
        (process.pid, signal.SIGTERM),
        (process.pid, signal.SIGKILL),
    ]
    assert _run(server.close()) is None
    assert process.terminate_calls == 1  # close after the failed start is a no-op
    assert process.kill_calls == 1


def test_server_process_failed_start_is_terminal_and_rejects_restart(process_groups):
    process = _FakeProcess()
    server, spawn_calls = _make_server(
        process, probe=_FakeProbe([False] * 200), readiness_timeout=0.05, groups=process_groups
    )
    with pytest.raises(VLLMServerProcessError, match="readiness"):
        _run(server.start())
    assert len(spawn_calls) == 1
    assert process.terminate_calls == 1
    # Fail-closed terminal state: a second start is loud, never the silent
    # success the old `_process is not None` fast path would have returned,
    # and it never spawns a second server.
    with pytest.raises(VLLMServerProcessError, match="terminal"):
        _run(server.start())
    assert len(spawn_calls) == 1
    assert process.terminate_calls == 1
    assert process.kill_calls == 1


def test_server_process_exits_before_ready_fails_fast_and_cleans_up(process_groups):
    # Regression: the EngineCore died (GPU OOM) mid-boot, but the readiness
    # loop kept polling the full budget, holding the training GPUs. The exit
    # must fail fast — pid and exit code in hand — with no further polls.
    process = _FakeProcess()
    probe = _ProbeThenExit(process)
    server, spawn_calls = _make_server(
        process,
        probe=probe,
        groups=process_groups,
        readiness_timeout=30.0,  # must NOT be consumed
        terminate_grace=0.05,
    )

    async def exercise():
        # Far below the 30s readiness budget: a timeout here would mean the
        # death went unnoticed and the loop kept polling.
        await asyncio.wait_for(server.start(), timeout=5.0)

    with pytest.raises(VLLMServerProcessError, match=f"process {process.pid} exited with code 1"):
        _run(exercise())

    assert probe.calls == 1  # zero meaningless polls after the exit
    assert len(spawn_calls) == 1
    # The existing close path cleans the whole group and latches terminal.
    assert process_groups.signals == [
        (process.pid, signal.SIGTERM),
        (process.pid, signal.SIGKILL),
    ]
    with pytest.raises(VLLMServerProcessError, match="terminal"):
        _run(server.start())
    assert _run(server.close()) is None  # idempotent, no duplicated cleanup
    assert process_groups.attempts == process_groups.signals


def test_server_process_dead_before_ready_raises_at_the_first_not_ready_poll(process_groups):
    # Even stricter: an engine that died right after the spawn/group-ownership
    # step (returncode already recorded) is caught at the very first poll that
    # fails to report ready — one poll, not the whole 30s budget. A live
    # process whose returncode is still None is never mistaken for dead (the
    # False -> False -> True boot tests below exercise exactly that).
    process = _FakeProcess()
    process.release_exit(1)
    probe = _FakeProbe([False] * 100)
    server, _ = _make_server(
        process,
        probe=probe,
        groups=process_groups,
        readiness_timeout=30.0,
        terminate_grace=0.05,
    )

    with pytest.raises(VLLMServerProcessError, match=f"process {process.pid} exited with code 1"):
        _run(asyncio.wait_for(server.start(), timeout=5.0))

    assert len(probe.urls) == 1  # the first not-ready poll exposed the exit
    with pytest.raises(VLLMServerProcessError, match="terminal"):
        _run(server.start())


def test_server_process_close_latches_only_after_cleanup_finishes(process_groups):
    process = _FakeProcess(exit_on_terminate=False)  # wait() stays pending until released
    server, _ = _make_server(process, probe=_FakeProbe([True]), terminate_grace=30.0, groups=process_groups)
    _run(server.start())

    async def scenario():
        first = asyncio.create_task(server.close())
        await asyncio.sleep(0.05)  # the first close is inside the terminate/wait window
        second = asyncio.create_task(server.close())
        await asyncio.sleep(0.05)
        # Neither close has finished: the first is still cleaning up and the
        # second waits behind the close lock instead of latching early and
        # returning as if the server were already down.
        assert not first.done()
        assert not second.done()
        process.release_exit()
        await first
        await second

    _run(scenario())
    assert process.terminate_calls == 1
    assert process.kill_calls == 1
    assert process_groups.signals == [
        (process.pid, signal.SIGTERM),
        (process.pid, signal.SIGKILL),
    ]


def test_server_process_close_finally_kills_a_stubborn_orphan(process_groups):
    process = _FakeProcess(exit_on_terminate=True)
    server, _ = _make_server(process, probe=_FakeProbe([True]), groups=process_groups)
    process_groups.keep_orphan(process.pid)
    _run(server.start())

    _run(server.close())

    assert process_groups.attempts == [
        (process.pid, signal.SIGTERM),
        (process.pid, signal.SIGKILL),
    ]
    assert process.pid not in process_groups.orphans


def test_server_process_cancelled_close_leaves_latch_unset_and_can_retry(process_groups):
    process = _FakeProcess(exit_on_terminate=False)
    server, _ = _make_server(process, probe=_FakeProbe([True]), terminate_grace=30.0, groups=process_groups)
    _run(server.start())

    async def scenario():
        close_task = asyncio.create_task(server.close())
        await asyncio.sleep(0.05)  # terminate sent, now inside the wait window
        close_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await close_task
        # The latch was never set (cleanup did not complete), so a retry runs
        # the whole cleanup again and finishes it.
        retry = asyncio.create_task(server.close())
        await asyncio.sleep(0.05)
        process.release_exit()
        await retry

    _run(scenario())
    assert process.terminate_calls == 2  # the retried cleanup re-signals the wedged process
    assert process.kill_calls == 1  # only the completed retry performs the final group kill
    assert process_groups.attempts == [
        (process.pid, signal.SIGTERM),
        (process.pid, signal.SIGTERM),
        (process.pid, signal.SIGKILL),
    ]


# ---------------------------------------------------------------------------
# Dependency boundary: the actor layer never imports vLLM
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RUNTIME_ACTORS_MODULE = _REPO_ROOT / "titaninfra" / "rl" / "runtime" / "actors.py"


def _iter_actors_sources():
    if not _RUNTIME_ACTORS_MODULE.is_file():
        pytest.skip(f"No actor sources found at {_RUNTIME_ACTORS_MODULE}")
    return [_RUNTIME_ACTORS_MODULE]


def test_actors_layer_has_no_vllm_imports():
    """The trainer-side actor layer must not leak ``import vllm`` (design §7.2).

    The vLLM server is a separate subprocess controlled over HTTP; importing
    the ``vllm`` package in the trainer/actor process would pull inference
    dependencies into the training mesh.
    """
    violations = []
    for path in _iter_actors_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                candidates = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                candidates = [node.module]
            else:
                continue
            for name in candidates:
                if name.split(".")[0] == "vllm":
                    violations.append(f"{path.relative_to(_REPO_ROOT)}:{node.lineno}: {name}")
    assert not violations, "vLLM imports in the RL actor layer:\n" + "\n".join(violations)


def test_importing_actors_module_does_not_import_vllm():
    before = "vllm" in sys.modules
    import titaninfra.rl.runtime.actors  # noqa: F401

    assert ("vllm" in sys.modules) is before


# ---------------------------------------------------------------------------
# Picklable service factories (multi-rank spawn path, runtime seam)
# ---------------------------------------------------------------------------
#
# The runtime ships every actor its service as a picklable factory (see
# ``titaninfra.rl.runtime.monarch``); each rank unpickles it and builds its own
# service. The actor constructors detect a factory by its ``build()`` plus
# the absence of the built service's lifecycle method, so the direct
# injection shape used by every test above keeps working unchanged. The
# factories below are the minimal in-test shape of that contract: ``build``
# and nothing the services have.


class _CountingTrainerFactory:
    """Minimal trainer factory: records how many services were built."""

    def __init__(self, service):
        self._service = service
        self.build_calls = 0

    def build(self):
        self.build_calls += 1
        return self._service


class _PairGeneratorFactory:
    """Minimal generator factory: build() returns the (service, server) pair."""

    def __init__(self, service, server):
        self._service = service
        self._server = server
        self.build_calls = 0

    def build(self):
        self.build_calls += 1
        return self._service, self._server


class _RecordingRolloutFactory:
    """Minimal rollout factory: captures the generator client it receives."""

    def __init__(self, service):
        self._service = service
        self.build_calls = 0
        self.received_generator = None

    def build(self, *, generator):
        self.build_calls += 1
        self.received_generator = generator
        return self._service


class _RecordingEndpoint:
    """Stand-in for a Monarch actor endpoint on a fake generator handle.

    ``call_one`` is the supported adverb on a single-actor rank-0 slice and
    returns the bare canned value (mirroring the real client, which unwraps
    via ``call_one`` rather than treating a ValueMesh as a completion).
    """

    def __init__(self):
        self.calls: list = []

    async def call(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return "completion"

    async def call_one(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return "completion"


class _FakeGeneratorHandle:
    """Minimal GeneratorActor double: rank-0 slice exposes ``generate``.

    ``flatten``/``slice`` return the handle itself (it models the single
    generator actor), matching how the real client resolves rank 0.
    """

    def __init__(self):
        self.generate = _RecordingEndpoint()

    def flatten(self, dimension: str) -> _FakeGeneratorHandle:
        return self

    def slice(self, **coords: int) -> _FakeGeneratorHandle:
        return self


def test_trainer_actor_builds_its_service_from_a_factory_per_actor():
    service = _FakeTrainerService(receipt={"weight_version": "1"})
    factory = _CountingTrainerFactory(service)
    first, second = TrainerActor(factory), TrainerActor(factory)
    assert factory.build_calls == 2  # each rank builds its own service

    assert _run(_call(first, "train", ("groups",), 0)) == 1
    _run(_call(first, "close"))
    _run(_call(second, "close"))
    assert service.calls == [("train", ("groups",), 0)]
    assert service.close_calls == 2  # the shared fake records both actors


def test_parallel_workers_stagger_session_leases(monkeypatch):
    from types import SimpleNamespace

    import monarch.actor

    from examples.rl.inkling2_mini_grpo import build_config

    handles = [_FakeGeneratorHandle() for _ in range(8)]
    workers = []
    for rank in range(4):
        monkeypatch.setattr(monarch.actor, "current_rank", lambda rank=rank: SimpleNamespace(rank=rank))
        factory = _RecordingRolloutFactory(_FakeRolloutService())
        factory.config = build_config()
        RolloutWorkerActor(factory, generator=handles)
        workers.append(factory.received_generator)

    async def exercise():
        for step in range(2):
            for rank, worker in enumerate(workers):
                for sibling in range(4):
                    session = f"g{step + 1}-{rank}-{sibling}"
                    await worker.generate(session + "-turn-0", (7,))
                    await worker.generate(session + "-turn-1", (8,))
                    worker.release_session(session)
                assert not worker.active_session_leases
            # Every physical replica gets two sessions of two turns in each wave.
            for handle in handles:
                calls = handle.generate.calls
                assert len(calls) == (step + 1) * 4
                for a, b in zip(calls[::2], calls[1::2], strict=True):
                    assert a[0][0].removesuffix("-turn-0") == b[0][0].removesuffix("-turn-1")

    _run(exercise())


def test_rollout_actor_builds_its_service_from_a_factory_with_generator_handle():
    service = _FakeRolloutService(result="group")
    factory = _RecordingRolloutFactory(service)
    handle = _FakeGeneratorHandle()
    actor = RolloutWorkerActor(factory, generator=handle)

    assert factory.build_calls == 1
    assert factory.received_generator is not None
    # The generator client translates the narrow seam into an endpoint call.
    assert _run(factory.received_generator.generate("req-1", (7, 8))) == "completion"
    assert handle.generate.calls == [(("req-1", (7, 8)), {"max_tokens": None})]

    assert _run(_call(actor, "run_group", "sample", "g-0", 2, 0)) == "group"
    assert service.calls == [("run_group", "sample", "g-0", 2, 0)]


def test_rollout_actor_factory_without_generator_handle_is_loud():
    with pytest.raises(ValueError, match="generator"):
        RolloutWorkerActor(_RecordingRolloutFactory(_FakeRolloutService()))


def test_generator_actor_builds_service_and_server_from_a_factory(process_groups):
    service = _FakeGeneratorService(events=[])
    process = _FakeProcess(exit_on_terminate=True, events=[])
    server, spawn_calls = _make_server(process, probe=_FakeProbe([True]), groups=process_groups)
    actor = GeneratorActor(_PairGeneratorFactory(service, server))

    _run(_call(actor, "start"))
    assert len(spawn_calls) == 1  # the on-rank server came from the factory
    assert service.start_calls == 1

    _run(_call(actor, "close"))
    _run(_call(actor, "close"))
    assert service.close_calls == 1
    assert process.terminate_calls == 1


def test_generator_actor_rejects_factory_with_wrong_build_result():
    with pytest.raises(TypeError, match="service, server"):
        GeneratorActor(_CountingTrainerFactory(_FakeTrainerService()))


# ---------------------------------------------------------------------------
# Real CPU-proc environment actor (spawn_cpu_procs precedent; GPU dev node)
# ---------------------------------------------------------------------------


def test_real_cpu_proc_environment_actor_session_lifecycle():
    """One real ``spawn_cpu_procs`` mesh: session lifecycle on a real actor.

    The environment actor is CPU-only, so unlike the reserved GPU remote
    cases below this runs in the ordinary suite on the dev node: a real
    Monarch proc spawns from the picklable ``EnvironmentActorFactory`` (the
    trusted ``environment.factory`` resolves inside the worker), one session
    starts/steps/closes over ``call_one`` on the deterministic rank-0 slice,
    and the teardown sweep reports zero after the normal cleanup.
    """
    from torchtitan.rl.actors.monarch.provisioning import spawn_cpu_procs

    from examples.rl.kimi_tool_math import make_kimi_tool_math_config
    from titaninfra.config import ActorEnvironmentConfig, RLConfig
    from titaninfra.rl.runtime.monarch import EnvironmentActorFactory

    base = make_kimi_tool_math_config(dump_folder="/tmp/runs", ckpt_subdir="ckpt")
    payload = base.model_dump(mode="python")
    payload["environment"]["workers"] = 1
    config = RLConfig(**payload)
    assert isinstance(config.environment, ActorEnvironmentConfig)

    async def exercise():
        mesh = spawn_cpu_procs(1)
        try:
            actor = mesh.spawn("environment", EnvironmentActor, EnvironmentActorFactory(config))
            rank0 = actor.flatten("rank").slice(rank=0)
            sample = Sample(
                sample_id="real-1",
                messages=({"role": "user", "content": "what is 15/60?"},),
            )
            init = await rank0.start_session.call_one("sess-real-1", sample)
            assert isinstance(init, EnvInit)
            assert init.messages == sample.messages
            step = await rank0.step_session.call_one(
                "sess-real-1",
                {
                    "role": "assistant",
                    "content": '{"name": "calculator", "arguments": {"expression": "15/60"}}',
                },
            )
            assert isinstance(step, EnvStep)
            assert step.done is False
            assert step.messages[0]["content"].startswith("Observation:")
            assert await rank0.close_session.call_one("sess-real-1") is None
            # Normal cleanup already closed every session: the teardown
            # sweep finds nothing left.
            assert await rank0.close_all_sessions.call_one() == 0
            # The actor close endpoint stays idempotent across the mesh.
            await actor.close.call()
            await actor.close.call()
        finally:
            await mesh.stop()

    asyncio.run(exercise())


# ---------------------------------------------------------------------------
# Reserved remote acceptance: real Monarch spawn and real vLLM process
# ---------------------------------------------------------------------------

REMOTE_SPAWN_CASE_ID = "P2-MONARCH-ACTOR-SPAWN"
REMOTE_SERVER_PROCESS_CASE_ID = "P2-VLLM-SERVER-PROCESS"


@pytest.mark.skip(
    reason=(
        f"{REMOTE_SPAWN_CASE_ID} is reserved for the real GPU dev node. The CPU "
        "suite must not pretend to verify real Monarch mesh spawn; spawning real "
        "actors is exercised there through ProcMesh, not through these fakes."
    )
)
def test_real_monarch_spawn_remote_case():
    """Remote-only acceptance reservation for the thin actors.

    Preconditions (real GPU dev node, run by the external smoke harness in a
    later round): a Monarch proc mesh on the host and the standalone
    trainer/generator/rollout services constructible from the resolved P2 recipe.

    Assertions:
    * ``mesh.spawn("trainer", TrainerActor, service)`` and the generator/
      rollout equivalents come up and answer every endpoint in the pinned
      surface over ``.call_one``/``.call()`` messaging;
    * a service exception raised inside a concurrent endpoint reaches the
      calling future and does not silently fail the actor;
    * two concurrent ``generate`` calls overlap on one GeneratorActor;
    * mesh ``stop()`` after normal and after exceptional close leaves no
      actor, server or pending request, and ``close`` stays idempotent across
      the mesh boundary.
    """
    raise AssertionError("reserved remote case must be implemented and run on the node")


@pytest.mark.skip(
    reason=(
        f"{REMOTE_SERVER_PROCESS_CASE_ID} is reserved for the real GPU dev node. "
        "Starting a real vLLM 0.35.0 server binary is never done in the CPU suite."
    )
)
def test_real_vllm_server_process_remote_case():
    """Remote-only acceptance reservation for ``VLLMServerProcess``.

    Preconditions (real GPU dev node, run by the external smoke harness in a
    later round): the locked native vLLM 0.35.0 environment with the Kimi-VL
    model at the recipe-pinned revision and free generator GPUs disjoint from
    the trainer mesh.

    Assertions:
    * ``start()`` launches the real server with ``VLLM_SERVER_DEV_MODE=1``,
      ``--enable-scale-out``, ``--logprobs-mode processed_logprobs``, eager
      mode, bounded resources and the fixed model revision, bound to
      127.0.0.1, and returns only after ``GET /weight_info`` reports a weight
      version;
    * the weight-acceptance server carries
      ``--weight-transfer-config '{"backend":"nccl"}'``;
    * ``close()`` terminates the real process group and, when termination is
      ignored, escalates to kill, leaving no server process behind.
    """
    raise AssertionError("reserved remote case must be implemented and run on the node")


@pytest.mark.parametrize("trace_credits", [True, False])
def test_one_global_worker_shares_generation_capacity_across_replicas(trace_credits):
    from types import SimpleNamespace

    handles = [_FakeGeneratorHandle() for _ in range(3)]
    factory = _RecordingRolloutFactory(_FakeRolloutService())
    factory.config = SimpleNamespace(
        resources=SimpleNamespace(rollout_workers=1, global_rollout_pool=True, max_concurrent_rollouts=7)
    )
    RolloutWorkerActor(factory, generator=handles, trace_credits=trace_credits)
    pool = factory.received_generator._pool
    assert pool._trace_credits is trace_credits
    assert pool.num_generators == 3
    assert pool._max_inflight == 7 and pool._replica_limit == 3


@pytest.mark.parametrize("saved", [True, False])
def test_checkpoint_receipt_survives_actor_and_rank_consensus(saved):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from titaninfra.rl.runtime.monarch import _TrainerServiceAdapter

    service = _FakeTrainerService()
    service.save_checkpoint = AsyncMock(return_value=saved)
    actor = TrainerActor(service)
    state = {"policy_version": 2}
    receipt = _run(_call(actor, "save_checkpoint", state, optimizer_updated=True))
    assert receipt is saved
    call = AsyncMock(return_value={0: receipt, 1: receipt})
    adapter = _TrainerServiceAdapter(SimpleNamespace(save_checkpoint=SimpleNamespace(call=call)), trainer_ranks=2)
    assert _run(adapter.save_checkpoint(state, optimizer_updated=True)) is saved
    call.return_value = {0: None, 1: None}
    assert _run(adapter.save_checkpoint(state, optimizer_updated=True)) is None
    for ranks in ({}, {0: saved}, {0: saved, 1: not saved}, {0: saved, 1: None}, {0: int(saved), 1: int(saved)}):
        call.return_value = ranks
        with pytest.raises(RuntimeError, match="checkpoint"):
            _run(adapter.save_checkpoint(state, optimizer_updated=True))
    service.save_checkpoint.side_effect = RuntimeError("save failed")
    with pytest.raises(RuntimeError, match="save failed"):
        _run(_call(actor, "save_checkpoint", state, optimizer_updated=True))
